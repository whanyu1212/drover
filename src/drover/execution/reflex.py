"""Lane 0 reflex loop: fills, risk-mode transitions, virtual stops and order convergence."""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial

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
from drover.core.threading import finish_in_thread
from drover.execution.executor import (
    ActionKind,
    OrderAction,
    OrderExecutor,
    parse_order_ref,
    raise_alert,
)
from drover.risk.engine import RiskEngine

logger = logging.getLogger(__name__)
HALT_EXIT_REASON = "Flatten open position on transition to HALTED mode."


@dataclass(frozen=True)
class ReflexOutcome:
    risk_mode: PortfolioRiskMode
    stop_exits: tuple[str, ...]
    order_actions: tuple[OrderAction, ...]


async def record_fill_triggers(store: StateStore, fills: Sequence[Fill]) -> None:
    """Persist `FILL` triggers onto the whiteboard so Lane 2 reviews position changes."""
    for fill in fills:
        trigger = PendingTrigger(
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
        )
        await finish_in_thread(partial(store.add_trigger, trigger), required=False)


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

        risk_state, _ = await finish_in_thread(
            partial(self._risk.update_risk_mode, at=update.at), required=False
        )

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
        else:
            # Stops are not checked now, but alerts for positions that have since gone flat,
            # moved to EXIT or regained a fresh quote should still clear.
            guarded = await self._guarded_symbols()
            await self._resolve_stop_alerts(
                keep=set(await self._executor.stale_quotes(guarded)), at=update.at
            )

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
        to_cancel = [o for o in open_orders if not _is_halt_flatten_order(o, halt_plans)]
        unpriceable = await self._executor.refresh_quotes(
            {o.symbol for o in to_cancel if o.side is OrderSide.SELL}
        )
        # A sell that no fresh quote could replace keeps resting: it already reduces exposure.
        to_cancel = [
            o for o in to_cancel if not (o.side is OrderSide.SELL and o.symbol in unpriceable)
        ]
        if not to_cancel:
            return [], []
        return await self._executor.cancel_orders(to_cancel, reason="cancelled open order", at=at)

    async def _schedule_halt_flattens(self, *, at: datetime, halted_at: datetime | None) -> None:
        positions = await asyncio.to_thread(self._store.positions)
        cfg_hash = self._risk.config.config_hash()
        plan_updated_at = max(at, halted_at) if halted_at is not None else at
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
                reason=HALT_EXIT_REASON,
            )
            await finish_in_thread(
                partial(
                    self._store.save_plan,
                    flatten,
                    approved_weight=0.0,
                    updated_at=plan_updated_at,
                    config_hash=cfg_hash,
                ),
                required=False,
            )

    async def _guarded_symbols(self) -> set[str]:
        """Held long positions whose plan has a stop or take-profit for Lane 0 to watch."""
        positions = {p.symbol: p for p in await asyncio.to_thread(self._store.positions)}
        plans = await asyncio.to_thread(self._store.plans)
        return {
            plan.symbol
            for plan in plans
            if plan.stance is not PlanStance.EXIT
            and (plan.stop_price is not None or plan.take_profit_price is not None)
            and (held := positions.get(plan.symbol)) is not None
            and held.qty > 0
        }

    async def _resolve_stop_alerts(self, *, keep: set[str], at: datetime) -> None:
        open_alerts = await asyncio.to_thread(
            self._store.unresolved_events, ActionKind.STOP_UNPROTECTED.value
        )
        recovered = {symbol for symbol, _ in open_alerts} - keep
        if recovered:
            await finish_in_thread(
                partial(
                    self._store.resolve_events,
                    ActionKind.STOP_UNPROTECTED.value,
                    recovered,
                    at=at,
                ),
                required=False,
            )

    async def _check_stops_and_targets(self, *, at: datetime) -> list[str]:
        positions = {p.symbol: p for p in await asyncio.to_thread(self._store.positions)}
        plans = await asyncio.to_thread(self._store.plans)
        # A frozen quote can hide a breach, so refresh stale ones before checking levels.
        unprotected = await self._executor.refresh_quotes(await self._guarded_symbols())
        for symbol in sorted(unprotected):
            await raise_alert(
                self._store, ActionKind.STOP_UNPROTECTED, symbol, _STOP_UNCHECKED, at=at
            )
        await self._resolve_stop_alerts(keep=set(unprotected), at=at)
        quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes)}
        triggered: list[str] = []
        cfg_hash = self._risk.config.config_hash()

        for plan in plans:
            if plan.stance is PlanStance.EXIT:
                continue
            held = positions.get(plan.symbol)
            quote = quotes.get(plan.symbol)
            # Levels are never judged on a quote just flagged as unusable.
            if held is None or held.qty <= 0 or quote is None or plan.symbol in unprotected:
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
            await finish_in_thread(
                partial(
                    self._store.save_plan,
                    exit_update,
                    approved_weight=0.0,
                    updated_at=at,
                    config_hash=cfg_hash,
                ),
                required=False,
            )
            trigger = PendingTrigger(
                type=TriggerType.STOP_EXIT,
                symbol=plan.symbol,
                ts=at,
                details={
                    "kind": kind,
                    "level": level,
                    "last_price": quote.last_price,
                    "qty": held.qty,
                },
            )
            await finish_in_thread(partial(self._store.add_trigger, trigger), required=False)
            triggered.append(plan.symbol)
            logger.warning(
                "Lane 0 %s on %s: last %s crossed %s",
                kind,
                plan.symbol,
                quote.last_price,
                level,
            )
        return triggered


_STOP_UNCHECKED = "stop/target not checked: no fresh quote"


def _is_halt_exit_plan(plan: SymbolPlan | None, halted_at: datetime | None) -> bool:
    return (
        plan is not None
        and plan.stance is PlanStance.EXIT
        and plan.urgency is Urgency.IMMEDIATE
        and plan.reason == HALT_EXIT_REASON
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
