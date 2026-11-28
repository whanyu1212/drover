"""Deterministic urgency-aware limit order convergence (spec section 8)."""

import asyncio
import logging
import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import partial
from zoneinfo import ZoneInfo

from drover.broker.base import (
    BrokerAdapter,
    BrokerApiError,
    BrokerError,
    BrokerResponseError,
    BrokerTransportError,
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
from drover.core.threading import finish_in_thread
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.engine import mark_equity
from drover.risk.freshness import STALE_INPUTS_PREFIX, InputFreshness

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
_PLAN_REF_PREFIX = "plan-"
_SYNC_MARGIN = timedelta(minutes=5)
# After this many attempts an EXIT stops stepping on a timer and instead rests at the most
# aggressive price the sanity collar allows, moving only when the market trades through it.
_EXIT_ESCALATE_AFTER = 5
# A broker-rejected exit retries with doubling backoff instead of on every pass: rejections
# are mostly deterministic, and each retry costs broker calls that count against its limits.
_EXIT_REJECT_BACKOFF = timedelta(minutes=1)
_EXIT_REJECT_BACKOFF_MAX = timedelta(minutes=15)
_EXIT_RATE_CAPPED = "EXIT blocked by the order rate cap"
_EXIT_UNPRICEABLE = "EXIT held: no fresh quote to price it"
_REPRICE_IMMEDIATE = "repricing IMMEDIATE order"
_REPEG_NORMAL = "re-pegging NORMAL order"
_NORMAL_TIMED_OUT = "NORMAL timed out"
_PASSIVE_EXPIRED = "PASSIVE order expired"
_ESCALATED_REPRICE = "escalated EXIT repriced below market"
# Stale-input cancels refund their attempt at most this often per plan, so a flapping feed
# cannot spend the shared order-rate caps that exits also depend on.
_MAX_STALE_PAUSES = 2
_UNKNOWN_ARRIVAL_TTL = timedelta(days=1)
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
    # Alert event (never an order action): an EXIT is stuck or its position carried overnight.
    # Resolved once the position is flat or the symbol is no longer exiting.
    EXIT_BLOCKED = "EXIT_BLOCKED"
    # Alert event: a held position's stop or target cannot be checked for lack of a fresh quote.
    # Resolved once a fresh quote arrives or the position is flat.
    STOP_UNPROTECTED = "STOP_UNPROTECTED"


@dataclass(frozen=True)
class OrderAction:
    kind: ActionKind
    symbol: str
    detail: str
    order_id: str | None = None
    ref: str | None = None


@dataclass
class _PassLog:
    """What one convergence pass blocked, for logging and event de-duplication."""

    stale_blocked: dict[str, str] = field(default_factory=dict[str, str])
    rate_limited: set[str] = field(default_factory=set[str])
    skipped_band: set[tuple[str, int]] = field(default_factory=set[tuple[str, int]])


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
        # ref -> (price, when) for placements whose outcome was unknown, kept until a broker
        # sync shows the order so its arrival price can be filled in.
        self._unknown_arrival: dict[str, tuple[float, datetime]] = {}
        self._attempt_floor: dict[int, int] = {}
        self._stale_blocked: frozenset[str] = frozenset()
        # Symbols rate-limited on the previous pass: an episode is consecutive limited passes.
        self._rate_limited: set[str] = set()
        # (symbol, plan_id) skipped for limit_band on the previous pass: one event per episode.
        self._skipped_band: set[tuple[str, int]] = set()
        # plan_id -> (earliest retry, current backoff) after the broker rejected an exit.
        self._exit_backoff: dict[int, tuple[datetime, timedelta]] = {}

    async def cancel_all_open(self, *, at: datetime) -> tuple[list[OrderAction], list[Fill]]:
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        return await self._cancel_orders(open_orders, reason="cancelled open order", at=at)

    async def cancel_orders(
        self, orders: Sequence[Order], *, reason: str, at: datetime
    ) -> tuple[list[OrderAction], list[Fill]]:
        """Cancel the specified open orders and reconcile broker fills."""
        return await self._cancel_orders(list(orders), reason=reason, at=at)

    async def flag_residual_exits(self, *, at: datetime) -> list[str]:
        """Alert on EXIT plans still holding shares after the closing cancel; return symbols."""
        plans = await asyncio.to_thread(self._store.plans)
        positions = {p.symbol: p for p in await asyncio.to_thread(self._store.positions)}
        # Converge does not run after hours, so settle exits that filled into the close here.
        await self._resolve_exit_alerts(plans, positions, at=at)
        residual: list[str] = []
        for plan in plans:
            held = positions.get(plan.symbol)
            if plan.stance is not PlanStance.EXIT or held is None or held.qty <= 0:
                continue
            await self._flag_exit_blocked(
                plan.symbol,
                "EXIT unfilled at session close; position carried overnight",
                at=at,
            )
            residual.append(plan.symbol)
        return residual

    async def refresh_quotes(self, symbols: Collection[str]) -> dict[str, str]:
        """Fetch fresh quotes for any of `symbols` whose stored quote is stale or missing.

        One batched broker call covers every stale symbol. Returns every requested symbol that
        is stale afterwards, with the reason, so callers never act on them as if priced. All of
        `symbols` are rechecked, since a quote that was fresh can expire while the fetch runs.
        """
        stale = await self.stale_quotes(symbols)
        if not stale:
            return {}
        try:
            quotes = await self._broker.get_quotes(sorted(stale))
        except (BrokerTransportError, BrokerApiError, BrokerResponseError) as err:
            logger.warning("on-demand quote fetch failed for %s: %s", ", ".join(sorted(stale)), err)
            quotes = []
        if quotes:
            await finish_in_thread(
                partial(self._store.upsert_quotes, quotes, received_at=self._clock()),
                required=False,
            )
        return await self.stale_quotes(symbols)

    async def stale_quotes(self, symbols: Collection[str]) -> dict[str, str]:
        """Which of `symbols` lack a fresh, usable quote now, with the reason; no fetching."""
        if not symbols:
            return {}
        freshness = await asyncio.to_thread(
            InputFreshness.from_store, self._store, self._config, at=self._clock()
        )
        quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes, list(symbols))}
        stale: dict[str, str] = {}
        for symbol in symbols:
            quote = quotes.get(symbol)
            if (reason := freshness.quote_stale_reason(symbol)) is not None:
                stale[symbol] = reason
            elif quote is None or quote.last_price <= 0:
                stale[symbol] = f"no usable price for {symbol}"
        return stale

    async def converge(
        self, *, at: datetime, risk_mode: PortfolioRiskMode = PortfolioRiskMode.NORMAL
    ) -> tuple[list[OrderAction], list[Fill]]:
        """Step working orders and submit new limit orders toward active `SymbolPlan`s."""
        plans = await asyncio.to_thread(self._store.plans)
        inputs = await asyncio.to_thread(self._store.risk_inputs)
        cash = inputs.cash
        if cash is None:
            return [], []
        positions = {p.symbol: p for p in inputs.positions}
        await self._resolve_exit_alerts(plans, positions, at=at)
        await self._backfill_unknown_arrivals(at=at)
        if not plans:
            return [], []

        quotes = {q.symbol: q for q in inputs.quotes}
        equity = mark_equity(cash, list(positions.values()), quotes)
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        # Sells are priced only from fresh quotes; fetch any stale ones in one call up front.
        await self.refresh_quotes(
            {o.symbol for o in open_orders if o.side is OrderSide.SELL}
            | {
                p.symbol
                for p in plans
                if _reduces_position(p, positions.get(p.symbol), quotes.get(p.symbol), equity)
            }
        )
        quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes)}
        working: dict[str, tuple[int, datetime]] = {}
        for order in open_orders:
            rank = (_order_attempt(order), order.created_at)
            working[order.symbol] = min(rank, working.get(order.symbol, rank))
        # Within a priority tier, symbols with nothing working go first, then those with the
        # fewest attempts (oldest first): covering a position matters more than repricing,
        # and scarce order slots then rotate round-robin instead of favouring early symbols.
        ordered = sorted(
            plans,
            key=lambda p: (
                _plan_priority(p, positions.get(p.symbol), quotes, equity),
                p.symbol in working,
                working.get(p.symbol, (0, at)),
            ),
        )

        actions: list[OrderAction] = []
        discovered_fills: list[Fill] = []
        log = _PassLog()
        for plan in ordered:
            sym_actions, sym_fills = await self._step_symbol(
                plan, at=at, risk_mode=risk_mode, log=log
            )
            actions.extend(sym_actions)
            discovered_fills.extend(sym_fills)
        self._log_stale_blocked_change(log.stale_blocked)
        self._rate_limited = log.rate_limited
        self._skipped_band = log.skipped_band
        return actions, discovered_fills

    async def _step_symbol(
        self,
        plan: SymbolPlan,
        *,
        at: datetime,
        risk_mode: PortfolioRiskMode,
        log: _PassLog,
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

        delta, quote, sizing_block = await self._compute_share_delta(plan)
        if delta < 0 and (stale := await self._sell_quote_block(plan.symbol)) is not None:
            # A working buy now opposes the plan and rests on stale inputs: cancel it first.
            c_act, c_fills = await self._cancel_orders(
                [o for o in await self._open_orders_for(plan.symbol) if o.side is OrderSide.BUY],
                reason="opposing side",
                at=at,
            )
            await self._hold_unpriceable_sell(plan, stale, log=log, at=at)
            return [*actions, *c_act], [*fills, *c_fills]
        if quote is None:
            return actions, fills

        sym_open = await self._open_orders_for(plan.symbol)
        buy_block = await self._buy_block(delta, plan.symbol, risk_mode, sizing_block)
        if buy_block is not None:
            if buy_block.startswith(STALE_INPUTS_PREFIX):
                log.stale_blocked[plan.symbol] = buy_block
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
            if _expects_replacement(cancel_why, plan) and not self._within_rate_limits(
                all_orders, at=at, reduces_risk=side is OrderSide.SELL
            ):
                # Cancelling now would leave nothing working until a slot frees up; a
                # resting order at the old price is better than none, above all for exits.
                if plan.stance is PlanStance.EXIT:
                    await self._flag_exit_blocked(plan.symbol, _EXIT_RATE_CAPPED, at=at)
                return actions, fills
            w_act, w_fills = await self._cancel_orders(sym_open, reason=cancel_why, at=at)
            actions.extend(w_act)
            fills.extend(w_fills)
            if await self._open_orders_for(plan.symbol):
                return actions, fills
            delta, _, sizing_block = await self._compute_share_delta(plan)
            if delta == 0:
                return actions, fills
            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            all_orders = await asyncio.to_thread(self._store.orders)

        placed = await self._try_place(
            plan=plan,
            side=side,
            qty=abs(delta),
            all_orders=all_orders,
            at=at,
            sizing_block=sizing_block,
        )
        if placed is not None:
            if placed.kind is ActionKind.SKIPPED_STALE:
                log.stale_blocked[plan.symbol] = placed.detail
            await self._record_placement_outcome(placed, plan_id=plan.plan_id, log=log, at=at)
            actions.append(placed)
        return actions, fills

    async def _hold_unpriceable_sell(
        self, plan: SymbolPlan, stale: str, *, log: _PassLog, at: datetime
    ) -> None:
        """Hold a sell that has no fresh quote to price it.

        Nothing new is sent and nothing is repriced at a stale price, while any working sell
        keeps resting: cancelling it would leave the position with nothing working at all.
        Exits and full liquidations alert; discretionary trims wait quietly.
        """
        log.stale_blocked[plan.symbol] = stale
        if plan.stance is PlanStance.EXIT or plan.approved_weight == 0:
            await self._flag_exit_blocked(plan.symbol, _EXIT_UNPRICEABLE, at=at)

    async def _record_placement_outcome(
        self, action: OrderAction, *, plan_id: int, log: _PassLog, at: datetime
    ) -> None:
        """Record a placement outcome; consecutive RATE_LIMITED or SKIPPED_BAND passes are
        recorded once per episode."""
        if action.kind is ActionKind.RATE_LIMITED:
            log.rate_limited.add(action.symbol)
            if action.symbol in self._rate_limited:
                return
        elif action.kind is ActionKind.SKIPPED_BAND:
            key = (action.symbol, plan_id)
            log.skipped_band.add(key)
            if key in self._skipped_band:
                return
        await self._record_action(action, at=at)

    async def _back_off_rejected_exit(self, plan: SymbolPlan, *, at: datetime) -> None:
        prior = self._exit_backoff.get(plan.plan_id)
        wait = (
            _EXIT_REJECT_BACKOFF if prior is None else min(prior[1] * 2, _EXIT_REJECT_BACKOFF_MAX)
        )
        self._exit_backoff[plan.plan_id] = (at + wait, wait)
        await self._flag_exit_blocked(
            plan.symbol, "broker rejected the EXIT order; retrying with backoff", at=at
        )

    async def _flag_exit_blocked(self, symbol: str, detail: str, *, at: datetime) -> None:
        await raise_alert(self._store, ActionKind.EXIT_BLOCKED, symbol, detail, at=at)

    async def _resolve_exit_alerts(
        self, plans: Sequence[SymbolPlan], positions: dict[str, Position], *, at: datetime
    ) -> None:
        open_alerts = await asyncio.to_thread(
            self._store.unresolved_events, ActionKind.EXIT_BLOCKED.value
        )
        flagged = {symbol for symbol, _ in open_alerts}
        if not flagged:
            return
        still_exiting = {
            p.symbol
            for p in plans
            if p.stance is PlanStance.EXIT
            and (held := positions.get(p.symbol)) is not None
            and held.qty > 0
        }
        done = flagged - still_exiting
        if done:
            logger.info("exit alerts resolved for %s", ", ".join(sorted(done)))
            await finish_in_thread(
                partial(self._store.resolve_events, ActionKind.EXIT_BLOCKED.value, done, at=at),
                required=False,
            )

    async def _buy_block(
        self, delta: int, symbol: str, risk_mode: PortfolioRiskMode, sizing_block: str | None
    ) -> str | None:
        if delta <= 0:
            return None
        if risk_mode is not PortfolioRiskMode.NORMAL:
            return f"{risk_mode} blocks open buy orders"
        return sizing_block or await self._stale_block(symbol)

    async def _stale_block(self, symbol: str) -> str | None:
        """Why buying `symbol` is blocked by stale inputs as of now, or None."""
        inputs = await asyncio.to_thread(self._store.risk_inputs)
        freshness = InputFreshness.from_inputs(inputs, self._config, at=self._clock())
        return freshness.risk_increase_block(symbol)

    async def _sell_quote_block(self, symbol: str) -> str | None:
        """Why `symbol` cannot be priced for a sell as of now (stale or missing quote), or None.

        Unlike buys, sells ignore account age: reducing a position stays allowed while the
        account refresh lags, but never at a price Drover has not seen recently.
        """
        stale = await self.stale_quotes([symbol])
        reason = stale.get(symbol)
        return f"{STALE_INPUTS_PREFIX}{reason}" if reason is not None else None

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
                    f"{symbol} blocked ({stale_blocked[symbol]})" for symbol in sorted(blocked)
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
        superseded = [o for o in sym_open if not _matches_plan_id(o, plan.plan_id)]
        if (
            any(o.side is OrderSide.SELL for o in superseded)
            and await self._sell_quote_block(plan.symbol) is not None
        ):
            # Without a fresh quote nothing could replace them, so older sells keep resting.
            # They may cover less than the new exit needs, so a blocked exit still alerts.
            superseded = [o for o in superseded if o.side is not OrderSide.SELL]
            if plan.stance is PlanStance.EXIT or plan.approved_weight == 0:
                await self._flag_exit_blocked(plan.symbol, _EXIT_UNPRICEABLE, at=at)
        return await self._cancel_orders(superseded, reason="superseded plan revision", at=at)

    async def _open_orders_for(self, symbol: str) -> list[Order]:
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        return [o for o in open_orders if o.symbol == symbol]

    async def _compute_share_delta(self, plan: SymbolPlan) -> tuple[int, Quote | None, str | None]:
        inputs = await asyncio.to_thread(self._store.risk_inputs)
        cash = inputs.cash
        quotes = {q.symbol: q for q in inputs.quotes}
        quote = quotes.get(plan.symbol)
        if quote is not None and quote.last_price <= 0:
            quote = None
        if cash is None or plan.approved_weight is None:
            return 0, quote, None
        held = next((p for p in inputs.positions if p.symbol == plan.symbol), None)
        held_qty = held.qty if held is not None else 0
        if plan.stance is PlanStance.EXIT or plan.approved_weight <= 0:
            # Selling everything needs no price to size, so a missing quote cannot hide an exit.
            return -held_qty, quote, None
        if quote is None:
            return 0, None, None
        equity = mark_equity(cash, inputs.positions, quotes)
        delta = math.floor((plan.approved_weight * equity) / quote.last_price) - held_qty
        freshness = InputFreshness.from_inputs(inputs, self._config, at=self._clock())
        return delta, quote, freshness.risk_increase_block(plan.symbol) if delta > 0 else None

    async def _try_place(
        self,
        *,
        plan: SymbolPlan,
        side: OrderSide,
        qty: int,
        all_orders: list[Order],
        at: datetime,
        sizing_block: str | None,
    ) -> OrderAction | None:
        used, counted = await self._attempt_counts(plan.plan_id, all_orders)
        exiting = plan.stance is PlanStance.EXIT
        # Exits are never abandoned for running out of attempts; they escalate instead.
        escalated = exiting and counted >= _EXIT_ESCALATE_AFTER
        if not exiting and counted >= _max_attempts(plan):
            return None
        backoff = self._exit_backoff.get(plan.plan_id)
        if backoff is not None and at < backoff[0]:
            return None
        # Recheck freshness now, after any cancels and reconciles earlier in this pass, and
        # price from the quote read right after it rather than one read before those awaits.
        stale = (
            sizing_block or await self._stale_block(plan.symbol)
            if side is OrderSide.BUY
            else await self._sell_quote_block(plan.symbol)
        )
        quote = await asyncio.to_thread(self._store.quote, plan.symbol)
        if stale is not None or quote is None:
            if exiting or plan.approved_weight == 0:
                await self._flag_exit_blocked(plan.symbol, _EXIT_UNPRICEABLE, at=at)
            return OrderAction(
                kind=ActionKind.SKIPPED_STALE,
                symbol=plan.symbol,
                detail=stale or f"{STALE_INPUTS_PREFIX}no quote for {plan.symbol}",
            )
        if _chased_past_band(plan, side, quote.last_price):
            return OrderAction(
                kind=ActionKind.SKIPPED_BAND,
                symbol=plan.symbol,
                detail=f"last {quote.last_price} ran past limit_band {plan.limit_band}",
            )
        price = (
            _collar_edge_price(side, quote.last_price, self._config)
            if escalated
            else _compute_limit_price(plan, side, quote.last_price, self._config)
        )
        if price is None:
            if exiting:
                await self._flag_exit_blocked(
                    plan.symbol, "EXIT price falls outside the sanity collar", at=at
                )
            return OrderAction(
                kind=ActionKind.SKIPPED_COLLAR,
                symbol=plan.symbol,
                detail=f"limit_band {plan.limit_band} outside sanity collar at {quote.last_price}",
            )
        if not self._within_rate_limits(all_orders, at=at, reduces_risk=side is OrderSide.SELL):
            if exiting:
                await self._flag_exit_blocked(plan.symbol, _EXIT_RATE_CAPPED, at=at)
            return OrderAction(
                kind=ActionKind.RATE_LIMITED,
                symbol=plan.symbol,
                detail="order rate cap reached",
            )
        # Recheck immediately before submitting: cancels and reconciles earlier in this pass
        # can take long enough for inputs that were fresh to expire.

        attempt = used + 1
        ref = make_order_ref(plan.plan_id, attempt)
        self._attempt_floor[plan.plan_id] = attempt
        req = OrderRequest(symbol=plan.symbol, side=side, qty=qty, limit_price=price, ref=ref)
        try:
            order_id = await self._broker.place_limit_order(req)
        except BrokerApiError as err:
            logger.warning("order rejected for %s (%s): %s", plan.symbol, ref, err)
            if exiting:
                await self._back_off_rejected_exit(plan, at=at)
            return OrderAction(
                kind=ActionKind.REJECTED,
                symbol=plan.symbol,
                detail="broker rejected order",
                ref=ref,
            )
        except OrderOutcomeUnknownError:
            self._unknown_since[plan.symbol] = at
            self._unknown_arrival[ref] = (quote.last_price, at)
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
            arrival_price=quote.last_price,
        )
        # A live broker order now exists; persist its record even if cancelled while queued.
        await finish_in_thread(
            partial(self._store.record_submitted_order, submitted, seen_at=self._clock()),
            required=True,
        )
        self._exit_backoff.pop(plan.plan_id, None)
        if escalated:
            await self._flag_exit_blocked(
                plan.symbol,
                f"EXIT unfilled after {_EXIT_ESCALATE_AFTER} attempts; "
                "working at the sanity-collar edge",
                at=at,
            )
        return OrderAction(
            kind=ActionKind.PLACED,
            symbol=plan.symbol,
            detail=f"{side} {qty} @ {price:.2f} ({plan.urgency})",
            order_id=order_id,
            ref=ref,
        )

    def _within_rate_limits(
        self, all_orders: list[Order], *, at: datetime, reduces_risk: bool
    ) -> bool:
        """Check the order caps; orders that add risk may not use the slices kept for exits."""
        reserve_min = 0 if reduces_risk else self._config.reserved_exit_orders_per_min
        reserve_day = 0 if reduces_risk else self._config.reserved_exit_orders_per_day
        plan_orders = [o for o in all_orders if o.ref.startswith(_PLAN_REF_PREFIX)]
        per_min = sum(1 for o in plan_orders if at - o.created_at < timedelta(minutes=1))
        if per_min >= self._config.max_orders_per_min - reserve_min:
            return False
        today = at.astimezone(NEW_YORK).date()
        per_day = sum(1 for o in plan_orders if o.created_at.astimezone(NEW_YORK).date() == today)
        return per_day < self._config.max_orders_per_day - reserve_day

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
        event = ExecutionEvent(
            kind=action.kind.value,
            symbol=action.symbol,
            detail=action.detail,
            order_id=action.order_id,
            ref=action.ref,
            at=at,
        )
        await finish_in_thread(
            partial(self._store.record_execution_event, event),
            required=False,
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

    async def _backfill_unknown_arrivals(self, *, at: datetime) -> None:
        """Fill in arrival prices for unknown-outcome orders a sync has since shown.

        Orders not stored yet are retried on later passes; after a day the broker evidently
        never placed them, so the entry is dropped.
        """
        for ref, (price, since) in list(self._unknown_arrival.items()):
            found = await finish_in_thread(
                partial(self._store.set_arrival_price, ref, price),
                required=False,
            )
            if found or at - since > _UNKNOWN_ARRIVAL_TTL:
                del self._unknown_arrival[ref]

    async def _reconcile_broker(self, *, since: datetime, at: datetime) -> list[Fill]:
        orders = await self._broker.list_orders(since)
        positions = await self._broker.get_positions()
        cash = await self._broker.get_cash()
        # Only orders since `since` are listed, so this is not a full account sync. Stamped
        # when the broker answered, like ingestion's polls, not with the pass's start `at`.
        fills = await finish_in_thread(
            partial(
                self._store.publish_account,
                orders,
                positions,
                cash,
                at=self._clock(),
                complete=False,
            ),
            required=False,
        )
        self._unknown_since.clear()
        await self._backfill_unknown_arrivals(at=at)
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
    if plan.stance is PlanStance.EXIT and _order_attempt(order) > _EXIT_ESCALATE_AFTER:
        return _escalated_exit_reason(order, quote)
    if _chased_past_band(plan, order.side, quote.last_price):
        return "price left limit_band"
    if _compute_limit_price(plan, order.side, quote.last_price, config) is None:
        return "band left sanity collar"
    age_s = (at - order.created_at).total_seconds()
    max_att = _max_attempts(plan)
    if plan.urgency is Urgency.IMMEDIATE and age_s >= config.immediate_reprice_after_s:
        exiting = plan.stance is PlanStance.EXIT
        return _REPRICE_IMMEDIATE if used_attempts < max_att or exiting else None
    if plan.urgency is Urgency.NORMAL and age_s >= config.normal_repeg_after_s:
        return _REPEG_NORMAL if used_attempts < max_att else _NORMAL_TIMED_OUT
    if plan.urgency is Urgency.PASSIVE and age_s >= config.passive_expire_after_s:
        return _PASSIVE_EXPIRED
    return None


def _reduces_position(
    plan: SymbolPlan, held: Position | None, quote: Quote | None, equity: float
) -> bool:
    """Whether converging `plan` would sell part or all of a held long position."""
    if held is None or held.qty <= 0:
        return False
    if plan.stance is PlanStance.EXIT:
        return True
    return plan.approved_weight is not None and plan.approved_weight < _position_weight(
        held, quote, equity
    )


def _position_weight(held: Position, quote: Quote | None, equity: float) -> float:
    if equity <= 0:
        return 0.0
    value = held.qty * quote.last_price if quote is not None else held.market_value
    return value / equity


async def raise_alert(
    store: StateStore, kind: ActionKind, symbol: str, detail: str, *, at: datetime
) -> None:
    """Record an unresolved alert event once per symbol and reason until it is resolved."""
    open_alerts = await asyncio.to_thread(store.unresolved_events, kind.value)
    if (symbol, detail) in open_alerts:
        return
    logger.error("%s for %s: %s", kind.value, symbol, detail)
    event = ExecutionEvent(kind=kind.value, symbol=symbol, detail=detail, at=at)
    await finish_in_thread(partial(store.record_execution_event, event), required=False)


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
    cur_w = _position_weight(held, quotes.get(plan.symbol), equity) if held else 0.0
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
        return _EXIT_ESCALATE_AFTER
    if plan.urgency is Urgency.PASSIVE:
        return 1
    return 2


def _chased_past_band(plan: SymbolPlan, side: OrderSide, last_price: float) -> bool:
    """`IMMEDIATE`/`NORMAL` plans stop chasing if market ran past `limit_band`; `PASSIVE` rests."""
    if plan.limit_band is None or plan.stance is PlanStance.EXIT or plan.urgency is Urgency.PASSIVE:
        return False
    low, high = plan.limit_band
    return last_price > high if side is OrderSide.BUY else last_price < low


def _expects_replacement(cancel_reason: str, plan: SymbolPlan) -> bool:
    """Whether a working order is cancelled only to be re-placed (a timed reprice), as
    opposed to a protective cancel that must happen regardless of order capacity."""
    if cancel_reason in (_REPRICE_IMMEDIATE, _REPEG_NORMAL, _ESCALATED_REPRICE):
        return True
    # A timed-out exit escalates rather than stopping, so it is replaced too.
    return plan.stance is PlanStance.EXIT and cancel_reason in (_NORMAL_TIMED_OUT, _PASSIVE_EXPIRED)


def _escalated_exit_reason(order: Order, quote: Quote) -> str | None:
    """An escalated exit rests at the collar edge and moves only once the market trades
    through its limit, so its order use follows price moves rather than a timer."""
    limit = order.limit_price
    if order.side is OrderSide.SELL and limit is not None and quote.last_price < limit:
        return _ESCALATED_REPRICE
    return None


def _order_attempt(order: Order) -> int:
    parsed = parse_order_ref(order.ref)
    return parsed[1] if parsed is not None else 0


def _collar(last_price: float, config: RiskConfig) -> tuple[float, float]:
    """Cent-rounded sanity collar around `last_price`, rounded inward."""
    low = math.ceil(last_price * (1.0 - config.sanity_collar_pct) * 100 - 1e-9) / 100
    high = math.floor(last_price * (1.0 + config.sanity_collar_pct) * 100 + 1e-9) / 100
    return low, high


def _collar_edge_price(side: OrderSide, last_price: float, config: RiskConfig) -> float | None:
    """Most aggressive limit the sanity collar allows (its low edge to sell, high edge to buy),
    or None when cent rounding leaves no valid collar."""
    low, high = _collar(last_price, config)
    if low <= 0 or low > high:
        return None
    return low if side is OrderSide.SELL else high


def _compute_limit_price(
    plan: SymbolPlan,
    side: OrderSide,
    last_price: float,
    config: RiskConfig,
) -> float | None:
    collar_low, collar_high = _collar(last_price, config)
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
