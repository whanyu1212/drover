"""Lane 0 reflex loop: fills, risk-mode transitions, virtual stops and order convergence."""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from drover.core.ingestion import TickUpdate
from drover.core.models import (
    Fill,
    Order,
    OrderSide,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Quote,
    SymbolPlan,
    TriggerType,
    Urgency,
)
from drover.core.store import StateStore
from drover.execution.executor import OrderAction, OrderExecutor, parse_order_ref
from drover.risk.engine import RiskEngine

logger = logging.getLogger(__name__)
_HALT_EXIT_REASON = "Flatten open position on transition to HALTED mode."


@dataclass(frozen=True)
class ReflexOutcome:
    risk_mode: PortfolioRiskMode
    stop_exits: tuple[str, ...]
    order_actions: tuple[OrderAction, ...]


async def record_fill_triggers(store: StateStore, fills: Sequence[Fill]) -> None:
    """Persist `FILL` triggers onto the whiteboard so Lane 2 reviews position changes."""
    for fill in fills:
        await asyncio.to_thread(
            store.add_trigger,
            PendingTrigger(
                type=TriggerType.FILL,
                symbol=fill.symbol,
                ts=fill.ts,
                details={
                    "side": fill.side.value,
                    "qty": fill.qty,
                    "price": fill.price,
                    "order_id": fill.order_id,
                    "ref": fill.ref,
                },
            ),
        )


class Lane0Runner:
    """Runs synchronous, zero-LLM safety and execution checks on every `Ingestor` tick."""

    def __init__(
        self,
        store: StateStore,
        risk: RiskEngine,
        executor: OrderExecutor,
    ) -> None:
        self._store = store
        self._risk = risk
        self._executor = executor

    async def on_tick(self, update: TickUpdate, *, market_open: bool = True) -> ReflexOutcome:
        """Process newly arrived market/account updates and step Lane 0 reflexes."""
        if update.fills:
            await self._record_fill_triggers(update.fills)

        risk_state, _ = await asyncio.to_thread(self._risk.update_risk_mode, at=update.at)

        actions: list[OrderAction] = []
        extra_fills: list[Fill] = []

        if risk_state.mode is PortfolioRiskMode.HALTED:
            if market_open:
                halt_plans = await self._active_halt_plan_ids(halted_at=risk_state.halted_at)
                c_actions, c_fills = await self._cancel_non_halt_orders(halt_plans, at=update.at)
                actions.extend(c_actions)
                extra_fills.extend(c_fills)
            await self._schedule_halt_flattens(at=update.at, halted_at=risk_state.halted_at)

        stop_exits: list[str] = []
        if market_open and risk_state.mode is not PortfolioRiskMode.HALTED:
            stop_exits = await self._check_stops_and_targets(at=update.at)

        if market_open:
            conv_actions, conv_fills = await self._executor.converge(
                at=update.at, risk_mode=risk_state.mode
            )
            actions.extend(conv_actions)
            extra_fills.extend(conv_fills)
        if extra_fills:
            await self._record_fill_triggers(extra_fills)

        return ReflexOutcome(
            risk_mode=risk_state.mode,
            stop_exits=tuple(stop_exits),
            order_actions=tuple(actions),
        )

    async def _record_fill_triggers(self, fills: Sequence[Fill]) -> None:
        await record_fill_triggers(self._store, fills)

    async def _active_halt_plan_ids(self, *, halted_at: datetime | None) -> dict[str, int]:
        plans = await asyncio.to_thread(self._store.plans)
        return {plan.symbol: plan.plan_id for plan in plans if _is_halt_exit_plan(plan, halted_at)}

    async def _cancel_non_halt_orders(
        self, halt_plans: dict[str, int], *, at: datetime
    ) -> tuple[list[OrderAction], list[Fill]]:
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        stale = [order for order in open_orders if not _is_halt_flatten_order(order, halt_plans)]
        if not stale:
            return [], []
        return await self._executor.cancel_orders(stale, reason="cancelled open order", at=at)

    async def _schedule_halt_flattens(self, *, at: datetime, halted_at: datetime | None) -> None:
        positions = await asyncio.to_thread(self._store.positions)
        cfg_hash = self._risk.config.config_hash()
        for pos in positions:
            if pos.qty <= 0:
                continue
            prior = await asyncio.to_thread(self._store.plan, pos.symbol)
            # Reuse only an emergency revision from this halt, including after a crash
            # between persisting the risk transition and scheduling the exits.
            if _is_halt_exit_plan(prior, halted_at):
                continue
            flatten = PlanUpdate(
                symbol=pos.symbol,
                stance=PlanStance.EXIT,
                urgency=Urgency.IMMEDIATE,
                confidence=1.0,
                thesis=prior.thesis if prior else "HALTED emergency flatten.",
                invalidation="Portfolio entered HALTED mode.",
                reason=_HALT_EXIT_REASON,
            )
            await asyncio.to_thread(
                self._store.save_plan,
                flatten,
                approved_weight=0.0,
                updated_at=at,
                config_hash=cfg_hash,
            )

    async def _check_stops_and_targets(self, *, at: datetime) -> list[str]:
        positions = {p.symbol: p for p in await asyncio.to_thread(self._store.positions)}
        quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes)}
        plans = await asyncio.to_thread(self._store.plans)
        triggered: list[str] = []
        cfg_hash = self._risk.config.config_hash()

        for plan in plans:
            if plan.stance is PlanStance.EXIT:
                continue
            held = positions.get(plan.symbol)
            quote = quotes.get(plan.symbol)
            if held is None or held.qty <= 0 or quote is None:
                continue
            breach = _level_breach(plan, quote)
            if breach is None:
                continue
            kind, level = breach
            exit_update = PlanUpdate(
                symbol=plan.symbol,
                stance=PlanStance.EXIT,
                urgency=Urgency.IMMEDIATE,
                confidence=1.0,
                thesis=plan.thesis,
                invalidation=plan.invalidation,
                reason=f"Lane 0 {kind} triggered at {quote.last_price} (level {level}).",
            )
            await asyncio.to_thread(
                self._store.save_plan,
                exit_update,
                approved_weight=0.0,
                updated_at=at,
                config_hash=cfg_hash,
            )
            await asyncio.to_thread(
                self._store.add_trigger,
                PendingTrigger(
                    type=TriggerType.STOP_EXIT,
                    symbol=plan.symbol,
                    ts=at,
                    details={
                        "kind": kind,
                        "level": level,
                        "last_price": quote.last_price,
                        "qty": held.qty,
                    },
                ),
            )
            triggered.append(plan.symbol)
            logger.warning(
                "Lane 0 %s on %s: last %s crossed %s",
                kind,
                plan.symbol,
                quote.last_price,
                level,
            )
        return triggered


def _is_halt_exit_plan(plan: SymbolPlan | None, halted_at: datetime | None) -> bool:
    return (
        plan is not None
        and plan.stance is PlanStance.EXIT
        and plan.urgency is Urgency.IMMEDIATE
        and plan.reason == _HALT_EXIT_REASON
        and halted_at is not None
        and plan.updated_at >= halted_at
    )


def _is_halt_flatten_order(order: Order, halt_plans: dict[str, int]) -> bool:
    if order.side is not OrderSide.SELL:
        return False
    parsed = parse_order_ref(order.ref)
    if parsed is None:
        return False
    plan_id, _ = parsed
    return halt_plans.get(order.symbol) == plan_id


def _level_breach(plan: SymbolPlan, quote: Quote) -> tuple[str, float] | None:
    if plan.stop_price is not None and quote.last_price <= plan.stop_price:
        return "stop_loss", plan.stop_price
    if plan.take_profit_price is not None and quote.last_price >= plan.take_profit_price:
        return "take_profit", plan.take_profit_price
    return None
