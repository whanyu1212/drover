"""Deterministic urgency-aware limit order convergence (spec section 8)."""

import asyncio
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

from drover.broker.base import (
    BrokerAdapter,
    BrokerApiError,
    BrokerError,
    OrderOutcomeUnknownError,
)
from drover.core.models import (
    ExecutionEvent,
    Fill,
    Order,
    OrderRequest,
    OrderSide,
    OrderStatus,
    PlanStance,
    PortfolioRiskMode,
    Position,
    Quote,
    SymbolPlan,
    Urgency,
)
from drover.core.store import StateStore
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.engine import mark_equity
from drover.risk.freshness import STALE_INPUTS_PREFIX, InputFreshness

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
_PLAN_REF_PREFIX = "plan-"
_SYNC_MARGIN = timedelta(minutes=5)
_MAX_EXIT_ATTEMPTS = 5
# Stale-input cancels refund their attempt at most this often per plan, so a flapping feed
# cannot spend the shared order-rate caps that exits also depend on.
_MAX_STALE_PAUSES = 2
_OPEN = (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)


class ActionKind(StrEnum):
    PLACED = "PLACED"
    CANCELLED = "CANCELLED"
    SKIPPED_BAND = "SKIPPED_BAND"
    SKIPPED_COLLAR = "SKIPPED_COLLAR"
    SKIPPED_STALE = "SKIPPED_STALE"
    RATE_LIMITED = "RATE_LIMITED"
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"
    REJECTED = "REJECTED"
    CANCEL_FAILED = "CANCEL_FAILED"


@dataclass(frozen=True)
class OrderAction:
    kind: ActionKind
    symbol: str
    detail: str
    order_id: str | None = None
    ref: str | None = None


def make_order_ref(plan_id: int, attempt: int) -> str:
    return f"{_PLAN_REF_PREFIX}{plan_id}:{attempt}"


def parse_order_ref(ref: str) -> tuple[int, int] | None:
    if not ref.startswith(_PLAN_REF_PREFIX):
        return None
    body = ref.removeprefix(_PLAN_REF_PREFIX)
    head, sep, tail = body.partition(":")
    if not sep or not head.isdigit() or not tail.isdigit():
        return None
    return int(head), int(tail)


class OrderExecutor:
    """Converges broker positions and open orders toward approved `SymbolPlan`s."""

    def __init__(
        self,
        broker: BrokerAdapter,
        store: StateStore,
        config: RiskConfig = DEFAULT_RISK_CONFIG,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._broker = broker
        self._store = store
        self._config = config
        # Freshness is judged when each decision is made, not at the caller's `at`: Lane 0
        # passes its tick start, and broker calls during convergence take further time.
        self._clock = clock
        self._unknown_since: dict[str, datetime] = {}
        self._attempt_floor: dict[int, int] = {}
        self._stale_blocked: frozenset[str] = frozenset()

    async def cancel_all_open(self, *, at: datetime) -> tuple[list[OrderAction], list[Fill]]:
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        return await self._cancel_orders(open_orders, reason="cancelled open order", at=at)

    async def cancel_orders(
        self, orders: Sequence[Order], *, reason: str, at: datetime
    ) -> tuple[list[OrderAction], list[Fill]]:
        """Cancel the specified open orders and reconcile broker fills."""
        return await self._cancel_orders(list(orders), reason=reason, at=at)

    async def converge(
        self, *, at: datetime, risk_mode: PortfolioRiskMode = PortfolioRiskMode.NORMAL
    ) -> tuple[list[OrderAction], list[Fill]]:
        """Step working orders and submit new limit orders toward active `SymbolPlan`s."""
        plans = await asyncio.to_thread(self._store.plans)
        cash = await asyncio.to_thread(self._store.cash)
        if not plans or cash is None:
            return [], []

        quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes)}
        positions = {p.symbol: p for p in await asyncio.to_thread(self._store.positions)}
        equity = mark_equity(cash, list(positions.values()), quotes)
        ordered = sorted(
            plans, key=lambda p: _plan_priority(p, positions.get(p.symbol), quotes, equity)
        )

        actions: list[OrderAction] = []
        discovered_fills: list[Fill] = []
        stale_blocked: dict[str, str] = {}
        for plan in ordered:
            sym_actions, sym_fills = await self._step_symbol(
                plan,
                at=at,
                risk_mode=risk_mode,
                stale_blocked=stale_blocked,
            )
            actions.extend(sym_actions)
            discovered_fills.extend(sym_fills)
        self._log_stale_blocked_change(stale_blocked)
        return actions, discovered_fills

    async def _step_symbol(
        self,
        plan: SymbolPlan,
        *,
        at: datetime,
        risk_mode: PortfolioRiskMode,
        stale_blocked: dict[str, str],
    ) -> tuple[list[OrderAction], list[Fill]]:
        if await self._awaiting_unknown_sync(plan.symbol):
            return [], []

        # 1. Cancel and reconcile any open orders from an older plan revision BEFORE reading
        # held shares, so partial fills on superseded orders are reflected in `delta`.
        actions, fills = await self._clear_superseded_orders(plan, at=at)
        if plan.stance is PlanStance.KEEP or plan.approved_weight is None:
            return actions, fills

        # A cancel acknowledgement can precede terminal broker status. Never cross an
        # older revision with a replacement while that revision can still fill.
        sym_open = await self._open_orders_for(plan.symbol)
        if any(not _matches_plan_id(order, plan.plan_id) for order in sym_open):
            return actions, fills

        delta, quote = await self._compute_share_delta(plan)
        if quote is None:
            return actions, fills

        sym_open = await self._open_orders_for(plan.symbol)
        if (buy_block := await self._buy_block(delta, plan.symbol, risk_mode)) is not None:
            if buy_block.startswith(STALE_INPUTS_PREFIX):
                stale_blocked[plan.symbol] = buy_block
            c_act, c_fills = await self._cancel_orders(
                [o for o in sym_open if o.side is OrderSide.BUY], reason=buy_block, at=at
            )
            return [*actions, *c_act], [*fills, *c_fills]

        if delta == 0:
            c_act, c_fills = await self._cancel_orders(sym_open, reason="position converged", at=at)
            return [*actions, *c_act], [*fills, *c_fills]

        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        all_orders = await asyncio.to_thread(self._store.orders)
        if sym_open:
            _, counted = await self._attempt_counts(plan.plan_id, all_orders)
            cancel_why = _working_cancel_reason(
                sym_open[0],
                desired_side=side,
                plan=plan,
                quote=quote,
                used_attempts=counted,
                config=self._config,
                at=at,
            )
            if cancel_why is None:
                return actions, fills
            w_act, w_fills = await self._cancel_orders(sym_open, reason=cancel_why, at=at)
            actions.extend(w_act)
            fills.extend(w_fills)
            if await self._open_orders_for(plan.symbol):
                return actions, fills
            delta, _ = await self._compute_share_delta(plan)
            if delta == 0:
                return actions, fills
            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            all_orders = await asyncio.to_thread(self._store.orders)

        placed = await self._try_place(
            plan=plan, side=side, qty=abs(delta), quote=quote, all_orders=all_orders, at=at
        )
        if placed is not None:
            if placed.kind is ActionKind.SKIPPED_STALE:
                stale_blocked[plan.symbol] = placed.detail
            await self._record_action(placed, at=at)
            actions.append(placed)
        return actions, fills

    async def _buy_block(self, delta: int, symbol: str, risk_mode: PortfolioRiskMode) -> str | None:
        if delta <= 0:
            return None
        if risk_mode is not PortfolioRiskMode.NORMAL:
            return f"{risk_mode} blocks open buy orders"
        return await self._stale_block(symbol)

    async def _stale_block(self, symbol: str) -> str | None:
        """Why buying `symbol` is blocked by stale inputs as of now, or None."""
        freshness = await asyncio.to_thread(
            InputFreshness.from_store, self._store, self._config, at=self._clock()
        )
        return freshness.risk_increase_block(symbol)

    async def _attempt_counts(self, plan_id: int, all_orders: list[Order]) -> tuple[int, int]:
        """Return the highest attempt number used and the attempts counted against the cap.

        A buy cancelled because inputs went stale was paused, not spent, so up to
        `_MAX_STALE_PAUSES` of them do not count; refs still advance past them because each
        attempt number is used only once.
        """
        used = max(_attempts_used(all_orders, plan_id), self._attempt_floor.get(plan_id, 0))
        paused = await asyncio.to_thread(
            self._store.count_cancellations,
            ref_prefix=f"{_PLAN_REF_PREFIX}{plan_id}:",
            reason_prefix=STALE_INPUTS_PREFIX,
        )
        return used, used - min(paused, _MAX_STALE_PAUSES)

    def _log_stale_blocked_change(self, stale_blocked: dict[str, str]) -> None:
        blocked = frozenset(stale_blocked)
        if blocked == self._stale_blocked:
            return
        if blocked:
            logger.warning(
                "degraded: %s",
                "; ".join(
                    f"{symbol} buy blocked ({stale_blocked[symbol]})" for symbol in sorted(blocked)
                ),
            )
        else:
            logger.info("no buys blocked by stale inputs")
        self._stale_blocked = blocked

    async def _clear_superseded_orders(
        self, plan: SymbolPlan, *, at: datetime
    ) -> tuple[list[OrderAction], list[Fill]]:
        sym_open = await self._open_orders_for(plan.symbol)
        if plan.stance is PlanStance.KEEP or plan.approved_weight is None:
            return await self._cancel_orders(sym_open, reason="plan switched to KEEP", at=at)
        stale = [o for o in sym_open if not _matches_plan_id(o, plan.plan_id)]
        return await self._cancel_orders(stale, reason="superseded plan revision", at=at)

    async def _open_orders_for(self, symbol: str) -> list[Order]:
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        return [o for o in open_orders if o.symbol == symbol]

    async def _compute_share_delta(self, plan: SymbolPlan) -> tuple[int, Quote | None]:
        cash = await asyncio.to_thread(self._store.cash)
        quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes)}
        quote = quotes.get(plan.symbol)
        if cash is None or quote is None or quote.last_price <= 0 or plan.approved_weight is None:
            return 0, None
        positions = {p.symbol: p for p in await asyncio.to_thread(self._store.positions)}
        equity = mark_equity(cash, list(positions.values()), quotes)
        held = positions.get(plan.symbol)
        held_qty = held.qty if held is not None else 0
        target_shares = (
            0
            if plan.stance is PlanStance.EXIT or plan.approved_weight <= 0
            else math.floor((plan.approved_weight * equity) / quote.last_price)
        )
        return target_shares - held_qty, quote

    async def _try_place(
        self,
        *,
        plan: SymbolPlan,
        side: OrderSide,
        qty: int,
        quote: Quote,
        all_orders: list[Order],
        at: datetime,
    ) -> OrderAction | None:
        used, counted = await self._attempt_counts(plan.plan_id, all_orders)
        if counted >= _max_attempts(plan):
            return None
        if _chased_past_band(plan, side, quote.last_price):
            return OrderAction(
                kind=ActionKind.SKIPPED_BAND,
                symbol=plan.symbol,
                detail=f"last {quote.last_price} ran past limit_band {plan.limit_band}",
            )
        price = _compute_limit_price(plan, side, quote.last_price, self._config)
        if price is None:
            return OrderAction(
                kind=ActionKind.SKIPPED_COLLAR,
                symbol=plan.symbol,
                detail=f"limit_band {plan.limit_band} outside sanity collar at {quote.last_price}",
            )
        if not self._within_rate_limits(all_orders, at=at):
            return OrderAction(
                kind=ActionKind.RATE_LIMITED,
                symbol=plan.symbol,
                detail="order rate cap reached",
            )
        # Recheck immediately before submitting: cancels and reconciles earlier in this pass
        # can take long enough for inputs that were fresh to expire.
        if side is OrderSide.BUY and (stale := await self._stale_block(plan.symbol)) is not None:
            return OrderAction(kind=ActionKind.SKIPPED_STALE, symbol=plan.symbol, detail=stale)

        attempt = used + 1
        ref = make_order_ref(plan.plan_id, attempt)
        self._attempt_floor[plan.plan_id] = attempt
        req = OrderRequest(symbol=plan.symbol, side=side, qty=qty, limit_price=price, ref=ref)
        try:
            order_id = await self._broker.place_limit_order(req)
        except BrokerApiError as err:
            logger.warning("order rejected for %s (%s): %s", plan.symbol, ref, err)
            return OrderAction(
                kind=ActionKind.REJECTED,
                symbol=plan.symbol,
                detail="broker rejected order",
                ref=ref,
            )
        except OrderOutcomeUnknownError:
            self._unknown_since[plan.symbol] = at
            logger.error(
                "order outcome unknown for %s (%s); pausing symbol until sync", plan.symbol, ref
            )
            return OrderAction(
                kind=ActionKind.OUTCOME_UNKNOWN,
                symbol=plan.symbol,
                detail="outcome unknown; awaiting broker sync",
                ref=ref,
            )

        submitted = Order(
            order_id=order_id,
            symbol=plan.symbol,
            side=side,
            qty=qty,
            limit_price=price,
            status=OrderStatus.SUBMITTED,
            status_code=2,
            filled_qty=0,
            avg_fill_price=None,
            ref=ref,
            created_at=at,
            updated_at=at,
        )
        await asyncio.to_thread(self._store.record_submitted_order, submitted)
        return OrderAction(
            kind=ActionKind.PLACED,
            symbol=plan.symbol,
            detail=f"{side} {qty} @ {price:.2f} ({plan.urgency})",
            order_id=order_id,
            ref=ref,
        )

    def _within_rate_limits(self, all_orders: list[Order], *, at: datetime) -> bool:
        plan_orders = [o for o in all_orders if o.ref.startswith(_PLAN_REF_PREFIX)]
        per_min = sum(1 for o in plan_orders if at - o.created_at < timedelta(minutes=1))
        if per_min >= self._config.max_orders_per_min:
            return False
        today = at.astimezone(NEW_YORK).date()
        per_day = sum(1 for o in plan_orders if o.created_at.astimezone(NEW_YORK).date() == today)
        return per_day < self._config.max_orders_per_day

    async def _cancel_orders(
        self, orders: list[Order], *, reason: str, at: datetime
    ) -> tuple[list[OrderAction], list[Fill]]:
        if not orders:
            return [], []
        actions: list[OrderAction] = []
        oldest = min(o.created_at for o in orders)
        for order in orders:
            try:
                cancelled = await self._cancel_quietly(order.order_id)
            except BrokerError:
                await self._record_action(
                    OrderAction(
                        kind=ActionKind.CANCEL_FAILED,
                        symbol=order.symbol,
                        detail="cancel outcome unknown; awaiting broker sync",
                        order_id=order.order_id,
                        ref=order.ref,
                    ),
                    at=at,
                )
                raise
            action = OrderAction(
                kind=ActionKind.CANCELLED if cancelled else ActionKind.CANCEL_FAILED,
                symbol=order.symbol,
                detail=reason if cancelled else "broker rejected cancellation",
                order_id=order.order_id,
                ref=order.ref,
            )
            await self._record_action(action, at=at)
            actions.append(action)
        fills = await self._reconcile_broker(since=oldest - _SYNC_MARGIN, at=at)
        return actions, fills

    async def _record_action(self, action: OrderAction, *, at: datetime) -> None:
        await asyncio.to_thread(
            self._store.record_execution_event,
            ExecutionEvent(
                kind=action.kind.value,
                symbol=action.symbol,
                detail=action.detail,
                order_id=action.order_id,
                ref=action.ref,
                at=at,
            ),
        )

    async def _cancel_quietly(self, order_id: str) -> bool:
        try:
            await self._broker.cancel_order(order_id)
            return True
        except BrokerApiError as err:
            logger.info("cancel %s rejected (%s); reconciling with broker", order_id, err)
            return False

    async def _awaiting_unknown_sync(self, symbol: str) -> bool:
        unknown_at = self._unknown_since.get(symbol)
        if unknown_at is None:
            return False
        last_sync = await asyncio.to_thread(self._store.last_order_sync)
        if last_sync is None or last_sync <= unknown_at:
            return True
        self._unknown_since.pop(symbol, None)
        return False

    async def _reconcile_broker(self, *, since: datetime, at: datetime) -> list[Fill]:
        orders = await self._broker.list_orders(since)
        positions = await self._broker.get_positions()
        cash = await self._broker.get_cash()
        # Only orders since `since` are listed, so this is not a full account sync.
        fills = await asyncio.to_thread(
            self._store.publish_account,
            orders,
            positions,
            cash,
            at=at,
            complete=False,
        )
        self._unknown_since.clear()
        return fills


def _working_cancel_reason(
    order: Order,
    *,
    desired_side: OrderSide,
    plan: SymbolPlan,
    quote: Quote,
    used_attempts: int,
    config: RiskConfig,
    at: datetime,
) -> str | None:
    if order.side is not desired_side:
        return "opposing side"
    if _chased_past_band(plan, order.side, quote.last_price):
        return "price left limit_band"
    if _compute_limit_price(plan, order.side, quote.last_price, config) is None:
        return "band left sanity collar"
    age_s = (at - order.created_at).total_seconds()
    max_att = _max_attempts(plan)
    if plan.urgency is Urgency.IMMEDIATE and age_s >= config.immediate_reprice_after_s:
        return "repricing IMMEDIATE order" if used_attempts < max_att else None
    if plan.urgency is Urgency.NORMAL and age_s >= config.normal_repeg_after_s:
        return "re-pegging NORMAL order" if used_attempts < max_att else "NORMAL timed out"
    if plan.urgency is Urgency.PASSIVE and age_s >= config.passive_expire_after_s:
        return "PASSIVE order expired"
    return None


def _plan_priority(
    plan: SymbolPlan,
    held: Position | None,
    quotes: dict[str, Quote],
    equity: float,
) -> int:
    if plan.stance is PlanStance.EXIT:
        return 0
    if plan.approved_weight is None:
        return 1
    q = quotes.get(plan.symbol)
    cur_mv = (held.qty * q.last_price) if (held and q) else (held.market_value if held else 0.0)
    cur_w = cur_mv / equity if equity > 0 else 0.0
    return 1 if plan.approved_weight < cur_w else 2


def _matches_plan_id(order: Order, plan_id: int) -> bool:
    parsed = parse_order_ref(order.ref)
    return parsed is not None and parsed[0] == plan_id


def _attempts_used(orders: list[Order], plan_id: int) -> int:
    return max(
        (parsed[1] for o in orders if (parsed := parse_order_ref(o.ref)) and parsed[0] == plan_id),
        default=0,
    )


def _max_attempts(plan: SymbolPlan) -> int:
    if plan.stance is PlanStance.EXIT:
        return _MAX_EXIT_ATTEMPTS
    if plan.urgency is Urgency.PASSIVE:
        return 1
    return 2


def _chased_past_band(plan: SymbolPlan, side: OrderSide, last_price: float) -> bool:
    """`IMMEDIATE`/`NORMAL` plans stop chasing if market ran past `limit_band`; `PASSIVE` rests."""
    if plan.limit_band is None or plan.stance is PlanStance.EXIT or plan.urgency is Urgency.PASSIVE:
        return False
    low, high = plan.limit_band
    return last_price > high if side is OrderSide.BUY else last_price < low


def _compute_limit_price(
    plan: SymbolPlan,
    side: OrderSide,
    last_price: float,
    config: RiskConfig,
) -> float | None:
    collar_low = math.ceil(last_price * (1.0 - config.sanity_collar_pct) * 100 - 1e-9) / 100
    collar_high = math.floor(last_price * (1.0 + config.sanity_collar_pct) * 100 + 1e-9) / 100
    bounds = _intersect_band(plan, collar_low, collar_high)
    if bounds is None:
        return None
    low_bound, high_bound = bounds
    raw = _raw_urgency_price(plan.urgency, side, last_price, config)
    return round(min(max(round(raw, 2), low_bound), high_bound), 2)


def _intersect_band(
    plan: SymbolPlan, collar_low: float, collar_high: float
) -> tuple[float, float] | None:
    if collar_low <= 0 or collar_low > collar_high:
        return None
    if plan.limit_band is None or plan.stance is PlanStance.EXIT:
        return collar_low, collar_high
    band_low = math.ceil(plan.limit_band[0] * 100 - 1e-9) / 100
    band_high = math.floor(plan.limit_band[1] * 100 + 1e-9) / 100
    low = max(collar_low, band_low)
    high = min(collar_high, band_high)
    return (low, high) if low <= high else None


def _raw_urgency_price(
    urgency: Urgency, side: OrderSide, last_price: float, config: RiskConfig
) -> float:
    if urgency is Urgency.IMMEDIATE:
        mult = (
            1.0 + config.marketable_offset_pct
            if side is OrderSide.BUY
            else 1.0 - config.marketable_offset_pct
        )
        return last_price * mult
    if urgency is Urgency.NORMAL:
        return last_price
    mult = (
        1.0 - config.passive_offset_pct
        if side is OrderSide.BUY
        else 1.0 + config.passive_offset_pct
    )
    return last_price * mult
