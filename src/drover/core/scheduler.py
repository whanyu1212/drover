"""Three-lane scheduler, US session lifecycle and closed-loop core runner (spec sections 5-8)."""

import asyncio
import contextlib
import contextvars
import logging
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal, Never
from uuid import uuid4
from zoneinfo import ZoneInfo

from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import (
    SymbolContext,
    build_prompt,
    decision_role,
    submit_plan_tool,
)
from drover.agent.runtime import AgentRole, AgentRun, agent_identity, run_agent
from drover.agent.tools import ContextToolbox
from drover.broker.base import BrokerAdapter, BrokerAuthError, BrokerError
from drover.core import market_calendar
from drover.core.budget import CreditBudget
from drover.core.ingestion import Ingestor, TickUpdate, daily_bars_fresh
from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    DecisionTurn,
    Order,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    SymbolPlan,
    TriggerType,
    Urgency,
)
from drover.core.store import StateStore
from drover.core.triggers import DEFAULT_TRIGGER_CONFIG, TriggerConfig, TriggerDetector
from drover.execution.executor import OrderExecutor
from drover.execution.reflex import Lane0Runner, record_fill_triggers
from drover.research.attribution import session_report, summary_line
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.engine import PlanVerdict, RiskEngine
from drover.screener import DEFAULT_SCREENER_CONFIG, DiscoveryService, ScreenerConfig

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
HEARTBEAT_EVERY = timedelta(seconds=60)
_CONTEXT_INTRADAY_BARS = 52
_CONTEXT_DAILY_BARS = 65
_DAILY_REFRESH_COOLDOWN = timedelta(minutes=5)
_MAX_SCREEN_BROKER_RETRIES = 3

# Morning windows sit before any early close; the pre-close review window follows each
# session's own close (see `_session_windows`).
_MORNING_WINDOWS: tuple[tuple[str, time, time, TriggerType, str], ...] = (
    ("screen_pre_open", time(8, 45), time(9, 30), TriggerType.SCREEN, "pre_open"),
    ("portfolio_review_open", time(9, 35), time(10, 5), TriggerType.PORTFOLIO_REVIEW, "open"),
    ("screen_post_open", time(10, 5), time(10, 45), TriggerType.SCREEN, "post_open"),
)
_BOOTSTRAP_SCREEN_FROM = time(10, 45)
_LANE1_PRIORITY = {
    TriggerType.RISK_REVIEW: 0,
    TriggerType.PORTFOLIO_REVIEW: 1,
    TriggerType.SCREEN: 2,
}
_URGENT_LANE2 = frozenset({TriggerType.STOP_EXIT, TriggerType.FILL})
_HIGH_ROUTINE = frozenset({TriggerType.PRICE_BREAK, TriggerType.NEWS, TriggerType.VOL_SPIKE})

type DecisionRunner = Callable[[AgentRole, str, Sequence[SdkMcpTool[Any]]], Awaitable[AgentRun]]
type ScreenHandler = Callable[[PendingTrigger], Awaitable[Any]]


@dataclass(frozen=True)
class _DecisionResult:
    accepted: list[PlanUpdate]
    rejected: list[str]
    run: AgentRun
    started_at: datetime
    turn: DecisionTurn


@contextlib.asynccontextmanager
async def _lane_activity(
    store: StateStore,
    lane: Literal[0, 1, 2],
    operation: str,
    clock: Callable[[], datetime],
) -> AsyncGenerator[None]:
    await asyncio.to_thread(store.record_lane_activity, lane, operation, "running", clock())
    status: Literal["idle", "failed", "cancelled"] = "idle"
    try:
        yield
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except BaseException:
        status = "failed"
        raise
    finally:
        await asyncio.to_thread(store.record_lane_activity, lane, operation, status, clock())


async def _finish_in_thread[T](work: Callable[[], T], *, required: bool) -> T:
    """Run `work` in a worker thread and, once it has started, wait for it even if cancelled.

    A cancelled `asyncio.to_thread` returns at once while its thread keeps running, so a caller
    holding a lock around the call would release it before the worker's writes land. Here a
    cancellation is re-raised only after a started worker is done. A worker still queued behind
    a busy executor is dropped on cancellation, unless `required`, when it is waited for too.
    """
    start_gate = threading.Lock()
    started = False
    dropped = False

    def gated_work() -> T:
        nonlocal started
        with start_gate:
            if dropped:
                # Nobody sees this: the dropped worker's future is already cancelled.
                raise RuntimeError("worker dropped before it started")
            started = True
        return work()

    # An executor future rather than a task: loop shutdown cancels every task, and a required
    # write has to outlive that too.
    worker = asyncio.get_running_loop().run_in_executor(
        None, contextvars.copy_context().run, gated_work
    )
    cancellation: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            # Unlike awaiting the worker, `wait` leaves it running when this task is cancelled.
            await asyncio.wait([worker])
        except asyncio.CancelledError as err:
            cancellation = err
            if required:
                continue
            with start_gate:
                dropped = not started
            # A worker that already failed without starting falls through to be reported.
            if dropped and worker.cancel():
                raise
    failure = None if worker.cancelled() else worker.exception()
    if worker.cancelled() or isinstance(failure, asyncio.CancelledError):
        # Callers take a cancellation raised from here to mean the work is done, so one that
        # came from the executor or from the work itself must not look like it.
        raise RuntimeError(f"{work} was cancelled before it finished") from failure
    if cancellation is None:
        return worker.result()
    if failure is not None:
        logger.error("%s failed while its caller was being cancelled", work, exc_info=failure)
        raise cancellation from failure
    raise cancellation


def qoder_decision_runner(qoder_token: str) -> DecisionRunner:
    """Wrap `drover.agent.runtime.run_agent` as a `DecisionRunner`."""

    async def _run(
        role: AgentRole, prompt: str, drover_tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return await run_agent(role, prompt, drover_tools=drover_tools, qoder_token=qoder_token)

    return _run


def is_trading_day(at: datetime) -> bool:
    return market_calendar.session_at(at) is not None


def is_regular_session(at: datetime) -> bool:
    session = market_calendar.session_at(at)
    return session is not None and session.open <= at < session.close


def is_intraday_entry_window(at: datetime) -> bool:
    session = market_calendar.session_at(at)
    return session is not None and session.open <= at < session.pre_close_start


def _is_pre_close_window(at: datetime) -> bool:
    session = market_calendar.session_at(at)
    return session is not None and session.pre_close_start <= at < session.close


def _overnight_gate_label(at: datetime) -> str:
    """'15:45 ET' normally, '12:45 ET' on an early-close day."""
    session = market_calendar.session_at(at)
    if session is None:
        return "pre-close"
    return f"{session.pre_close_start:%H:%M} ET"


def _session_windows(
    session: market_calendar.Session,
) -> list[tuple[str, datetime, datetime, TriggerType, str]]:
    windows = [
        (
            key,
            datetime.combine(session.day, start, tzinfo=NEW_YORK),
            datetime.combine(session.day, end, tzinfo=NEW_YORK),
            trig_type,
            phase,
        )
        for key, start, end, trig_type, phase in _MORNING_WINDOWS
    ]
    windows.append(
        (
            "portfolio_review_pre_close",
            session.pre_close_start,
            session.close,
            TriggerType.PORTFOLIO_REVIEW,
            "pre_close",
        )
    )
    return windows


@dataclass(frozen=True)
class _PulledSymbol:
    symbol: str
    prior_plan_id: int | None
    triggers: tuple[PendingTrigger, ...]


class ThreeLaneScheduler:
    """Single-worker Lane 1 + Lane 2 dispatcher with coalesced symbol mailboxes."""

    def __init__(
        self,
        store: StateStore,
        broker: BrokerAdapter,
        risk: RiskEngine,
        executor: OrderExecutor,
        decision_runner: DecisionRunner,
        tradable_symbols_fn: Callable[[], Sequence[str]],
        regime_symbols_fn: Callable[[], Sequence[str]] = lambda: (),
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        *,
        cooldown_s: float = 45.0,
        execution_lock: asyncio.Lock | None = None,
        screen_handler: ScreenHandler | None = None,
        toolbox: ContextToolbox | None = None,
        retry_backoff_s: float = 5.0,
        max_retry_backoff_s: float = 60.0,
        credit_budget: CreditBudget | None = None,
    ) -> None:
        self._store = store
        self._broker = broker
        self._risk = risk
        self._executor = executor
        self._decision_runner = decision_runner
        self._tradable_symbols_fn = tradable_symbols_fn
        self._regime_symbols_fn = regime_symbols_fn
        self._clock = clock
        self._cooldown_s = cooldown_s
        self._execution_lock = execution_lock
        self._screen_handler = screen_handler
        self._toolbox = toolbox or ContextToolbox(store, broker, clock=clock)
        self._retry_backoff_s = retry_backoff_s
        self._max_retry_backoff_s = max_retry_backoff_s
        self._last_symbol_eval: dict[str, datetime] = {}
        self._last_daily_refresh: dict[str, datetime] = {}
        self._consecutive_failures = 0
        self._retry_not_before: datetime | None = None
        self._credit_budget = credit_budget

    async def _budget_block(self, at: datetime, *, review: bool = False) -> str | None:
        if self._credit_budget is None:
            return None
        return await asyncio.to_thread(self._credit_budget.blocked, at, review=review)

    def _lock_ctx(self) -> contextlib.AbstractAsyncContextManager[Any]:
        return (
            self._execution_lock if self._execution_lock is not None else contextlib.nullcontext()
        )

    def in_retry_backoff(self, at: datetime) -> bool:
        """Whether agent invocations are paused waiting for post-error backoff."""
        return self._retry_not_before is not None and at < self._retry_not_before

    def _note_runner_failure(self, at: datetime) -> None:
        self._consecutive_failures += 1
        delay = min(
            self._retry_backoff_s * (2 ** (self._consecutive_failures - 1)),
            self._max_retry_backoff_s,
        )
        self._retry_not_before = at + timedelta(seconds=delay)

    async def step_once(self) -> bool:
        """Process the highest-priority ready Lane 1 or Lane 2 work item, if any."""
        now = self._clock()
        pending = await asyncio.to_thread(self._store.pending_triggers)
        if not pending:
            return False

        lane1 = [t for t in pending if t.symbol is None]
        if lane1:
            async with _lane_activity(self._store, 1, "portfolio review / screening", self._clock):
                return await self._process_lane1(lane1, at=now)

        by_symbol: dict[str, list[PendingTrigger]] = {}
        for trig in pending:
            assert trig.symbol is not None
            by_symbol.setdefault(trig.symbol, []).append(trig)
        async with _lane_activity(self._store, 2, "symbol decisions", self._clock):
            return await self._process_lane2(by_symbol, at=now)

    def next_ready_in(self, at: datetime) -> float | None:
        """Seconds until the earliest pending work item is eligible after cooldown/backoff."""
        pending = self._store.pending_triggers()
        if not pending:
            return None
        backoff = (
            max(0.0, (self._retry_not_before - at).total_seconds())
            if self._retry_not_before is not None
            else 0.0
        )
        lane1 = [t for t in pending if t.symbol is None]
        if lane1:
            lead = min(
                lane1,
                key=lambda t: (_LANE1_PRIORITY.get(t.type, 9), t.ts, t.trigger_id or 0),
            )
            if lead.type is TriggerType.SCREEN:
                return backoff if self._screen_handler is not None else 0.0
            return backoff
        if any(t.type in _URGENT_LANE2 for t in pending):
            return backoff
        waits: list[float] = []
        for sym in {t.symbol for t in pending if t.symbol is not None}:
            last = self._last_symbol_eval.get(sym)
            if last is None:
                return backoff
            remaining = self._cooldown_s - (at - last).total_seconds()
            waits.append(max(remaining, 0.0))
        return max(min(waits), backoff) if waits else None

    async def run(self, stop: asyncio.Event, *, wake: asyncio.Event | None = None) -> None:
        """Drain ready triggers until `stop` is set, sleeping cleanly between bursts."""
        trigger_wake = wake or asyncio.Event()
        while not stop.is_set():
            if await self.step_once():
                continue
            trigger_wake.clear()
            if await self.step_once():
                continue
            delay = self.next_ready_in(self._clock())
            wait_s = min(delay, 5.0) if delay is not None else 5.0
            stop_task = asyncio.create_task(stop.wait())
            wake_task = asyncio.create_task(trigger_wake.wait())
            try:
                await asyncio.wait(
                    {stop_task, wake_task},
                    timeout=max(wait_s, 0.05),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for task in (stop_task, wake_task):
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task

    async def enforce_overnight_gate(
        self, *, at: datetime, symbols: Collection[str] | None = None
    ) -> list[str]:
        """Flatten holdings and cancel targets missing overnight approval (spec section 7)."""
        async with self._lock_ctx():
            positions = await asyncio.to_thread(self._store.positions)
            plans = await asyncio.to_thread(self._store.plans)
            quotes = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes)}
            cash = await asyncio.to_thread(self._store.cash)
            allowed = frozenset(symbols) if symbols is not None else None
            held_syms = {p.symbol for p in positions if p.qty > 0}
            plan_by_sym = {p.symbol: p for p in plans}
            flattened: list[str] = []
            cfg_hash = self._risk.config.config_hash()
            gate = _overnight_gate_label(at)
            closing = market_calendar.session_on_or_after(at).day

            for sym in sorted(held_syms):
                if allowed is not None and sym not in allowed:
                    continue
                plan = plan_by_sym.get(sym)
                approved = _valid_overnight_plan(plan, quotes.get(sym), closing)
                cushion_err = self._risk.overnight_cushion_violation(
                    sym, positions=positions, quotes=quotes, cash=cash
                )
                if (approved and cushion_err is None) or _already_immediate_exit(plan):
                    continue
                detail = (
                    cushion_err
                    if approved and cushion_err is not None
                    else _overnight_failure(plan, closing)
                )
                await self._save_gate_exit(
                    sym,
                    thesis=plan.thesis if plan is not None else "Pre-close overnight gate exit.",
                    reason=f"{gate} overnight gate: {detail}.",
                    at=at,
                    cfg_hash=cfg_hash,
                )
                flattened.append(sym)
                logger.warning("%s overnight gate forced EXIT on %s", gate, sym)

            for plan in plans:
                if (
                    (allowed is not None and plan.symbol not in allowed)
                    or plan.symbol in held_syms
                    or plan.stance is not PlanStance.TARGET
                    or plan.overnight_session == closing
                ):
                    continue
                await self._save_gate_exit(
                    plan.symbol,
                    thesis=plan.thesis,
                    reason=f"{gate} overnight gate: cancel non-overnight target before close.",
                    at=at,
                    cfg_hash=cfg_hash,
                )
                flattened.append(plan.symbol)
                logger.warning(
                    "%s overnight gate cancelled non-overnight target %s", gate, plan.symbol
                )

            return flattened

    async def _save_gate_exit(
        self,
        symbol: str,
        *,
        thesis: str,
        reason: str,
        at: datetime,
        cfg_hash: str,
    ) -> None:
        exit_plan = PlanUpdate(
            symbol=symbol,
            stance=PlanStance.EXIT,
            urgency=Urgency.IMMEDIATE,
            confidence=1.0,
            thesis=thesis,
            invalidation="Pre-close overnight gate.",
            reason=reason,
        )
        await asyncio.to_thread(
            self._store.save_plan,
            exit_plan,
            approved_weight=0.0,
            updated_at=at,
            config_hash=cfg_hash,
        )

    async def _process_lane1(self, lane1: list[PendingTrigger], *, at: datetime) -> bool:
        lead = min(
            lane1,
            key=lambda t: (_LANE1_PRIORITY.get(t.type, 9), t.ts, t.trigger_id or 0),
        )
        phase = lead.details.get("phase")
        bootstrap = bool(lead.details.get("bootstrap"))
        batch = [
            t
            for t in lane1
            if t.type is lead.type
            and t.details.get("phase") == phase
            and bool(t.details.get("bootstrap")) == bootstrap
        ]
        if lead.type is TriggerType.PORTFOLIO_REVIEW and phase == "pre_close":
            # A stale pre-close review is dropped unrun, so never batch it with today's: that
            # would consume today's once-per-session review along with it.
            lead_session = market_calendar.session_on_or_after(lead.ts).day
            batch = [
                t for t in batch if market_calendar.session_on_or_after(t.ts).day == lead_session
            ]
        consumed_ids = [t.trigger_id for t in batch if t.trigger_id is not None]

        if lead.type is TriggerType.SCREEN:
            return await self._run_screen(lead, consumed_ids, at=at)
        return await self._run_lane1_review(lead, consumed_ids, at=at)

    async def _run_screen(
        self, lead: PendingTrigger, consumed_ids: list[int], *, at: datetime
    ) -> bool:
        if self._screen_handler is not None and self.in_retry_backoff(at):
            return False
        if self._screen_handler is not None:
            try:
                await self._screen_handler(lead)
            except (BrokerAuthError, asyncio.CancelledError):
                raise
            except BrokerError:
                self._note_runner_failure(at)
                await asyncio.to_thread(
                    self._store.record_lane_activity, 1, "screening", "failed", self._clock()
                )
                if self._consecutive_failures < _MAX_SCREEN_BROKER_RETRIES:
                    logger.warning(
                        "SCREEN transient broker error (attempt %d/%d); backing off",
                        self._consecutive_failures,
                        _MAX_SCREEN_BROKER_RETRIES,
                        exc_info=True,
                    )
                    return False
                logger.exception(
                    "SCREEN failed after %d broker retries; keeping previous watchlist intact",
                    _MAX_SCREEN_BROKER_RETRIES,
                )
                self._consecutive_failures = 0
                self._retry_not_before = None
            except Exception:
                await asyncio.to_thread(
                    self._store.record_lane_activity, 1, "screening", "failed", self._clock()
                )
                logger.exception("SCREEN failed; keeping previous watchlist and SymbolPlans intact")
            else:
                self._consecutive_failures = 0
                self._retry_not_before = None
        await asyncio.to_thread(self._store.consume_triggers, consumed_ids)
        return True

    async def _run_lane1_review(
        self,
        lead: PendingTrigger,
        consumed_ids: list[int],
        *,
        at: datetime,
    ) -> bool:
        cash = await asyncio.to_thread(self._store.cash)
        if cash is None:
            return False

        positions = await asyncio.to_thread(self._store.positions)
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        plans = await asyncio.to_thread(self._store.plans)
        reviewed = _lane1_reviewed_symbols(positions, open_orders, plans)
        tradable = sorted(set(self._tradable_symbols_fn()) | set(reviewed))
        phase = str(lead.details.get("phase") or "")
        is_pre_close = lead.type is TriggerType.PORTFOLIO_REVIEW and phase == "pre_close"

        if is_pre_close and (
            market_calendar.session_on_or_after(lead.ts).day
            != market_calendar.session_on_or_after(at).day
        ):
            # A pre-close review still pending once its session's date has passed (retries
            # kept failing, or the core was down) is dropped: its gate would judge yesterday's
            # approvals against today's close. That session's gate ran each tick to the close.
            logger.warning("dropping the pre-close review from %s: its session has ended", lead.ts)
            await asyncio.to_thread(self._store.consume_triggers, consumed_ids)
            return True
        if not reviewed:
            await asyncio.to_thread(self._store.consume_triggers, consumed_ids)
            return True
        if self.in_retry_backoff(at):
            return False
        reserved = is_pre_close or lead.type is TriggerType.RISK_REVIEW
        if (budget_block := await self._budget_block(at, review=reserved)) is not None:
            logger.warning("skipping %s review: %s", lead.type.value, budget_block)
            await asyncio.to_thread(self._store.consume_triggers, consumed_ids)
            if is_pre_close:
                # Deterministic risk carries on without the agent: the gate still runs.
                flattened = await self.enforce_overnight_gate(at=self._clock())
                if flattened:
                    await self.converge_if_market_open()
            return True

        contexts, pulled_map = await self._build_contexts(reviewed, triggers_by_sym={}, at=at)
        run_label = f"{lead.type.value}:{phase.upper()}" if phase else lead.type.value
        prompt = await self._render_prompt(
            contexts,
            at=at,
            cash=cash,
            positions=positions,
            open_orders=open_orders,
            run_label=run_label,
            overnight_gate_warning=is_pre_close,
        )
        role = decision_role(tradable, lane=1)
        symbols = tuple(reviewed)
        decision = await self._invoke_decision(
            role, prompt, lane=1, label=run_label, symbols=symbols
        )
        if decision.turn.outcome == "failed":
            if is_pre_close:
                flattened = await self.enforce_overnight_gate(at=self._clock())
                if flattened:
                    await self.converge_if_market_open()
            return False
        run_id = await self._record_run(
            lane=1,
            role=role,
            symbols=symbols,
            prompt=prompt,
            decision=decision,
        )
        ordered = await self._order_lane1_updates(
            decision.accepted, reviewed, positions, cash.total_assets
        )
        applied_count = await self._apply_updates(
            ordered,
            expected_symbols=reviewed,
            pulled_map=pulled_map,
            consumed_ids=set(consumed_ids),
            tradable=tradable,
            rejected=decision.rejected,
            run=decision.run,
            run_id=run_id,
            bypass_min_hold=lead.type is TriggerType.RISK_REVIEW or is_pre_close,
            reject_non_overnight_target=is_pre_close,
        )
        await asyncio.to_thread(
            self._store.complete_agent_run,
            run_id,
            accepted_count=applied_count,
            rejected_errors=decision.rejected,
            consumed_trigger_ids=consumed_ids,
        )
        updated = applied_count > 0
        if is_pre_close:
            flattened = await self.enforce_overnight_gate(at=self._clock())
            updated = updated or bool(flattened)
        if updated:
            await self.converge_if_market_open()
        return True

    async def _order_lane1_updates(
        self,
        accepted: Sequence[PlanUpdate],
        reviewed: Sequence[str],
        positions: Sequence[Position],
        equity: float,
    ) -> list[PlanUpdate]:
        held_map = {p.symbol: p for p in positions}
        quotes_map = {q.symbol: q for q in await asyncio.to_thread(self._store.quotes, reviewed)}
        return sorted(
            accepted,
            key=lambda u: _lane1_apply_order(
                u, held_map.get(u.symbol), quotes_map.get(u.symbol), equity
            ),
        )

    async def _process_lane2(
        self, by_symbol: dict[str, list[PendingTrigger]], *, at: datetime
    ) -> bool:
        positions = await asyncio.to_thread(self._store.positions)
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        held_syms = {p.symbol for p in positions if p.qty > 0}
        open_syms = {o.symbol for o in open_orders}
        tradable = set(self._tradable_symbols_fn()) | held_syms

        if await self._retire_ineligible(by_symbol, tradable, held_syms, open_syms, at=at):
            return True
        if self.in_retry_backoff(at):
            return False

        symbol = self._pick_ready_symbol(by_symbol, at=at)
        if symbol is None:
            return False
        return await self._run_lane2_symbol(symbol, at=at)

    async def _retire_ineligible(
        self,
        by_symbol: dict[str, list[PendingTrigger]],
        tradable: set[str],
        held_syms: set[str],
        open_syms: set[str],
        *,
        at: datetime,
    ) -> bool:
        pre_close = _is_pre_close_window(at)
        for symbol, triggers in list(by_symbol.items()):
            ids = [t.trigger_id for t in triggers if t.trigger_id is not None]
            if (
                symbol not in tradable
                and symbol not in held_syms
                and symbol not in open_syms
                and await self._retire_if_dropped(symbol, ids)
            ):
                return True
            has_urgent = any(t.type in _URGENT_LANE2 for t in triggers)
            if pre_close and not has_urgent and symbol not in held_syms and symbol not in open_syms:
                await asyncio.to_thread(self._store.consume_triggers, ids)
                return True
        return False

    async def _retire_if_dropped(self, symbol: str, trigger_ids: Sequence[int]) -> bool:
        async with self._lock_ctx():
            positions = await asyncio.to_thread(self._store.positions)
            open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
            held_syms = {p.symbol for p in positions if p.qty > 0}
            tradable = set(self._tradable_symbols_fn()) | held_syms
            if symbol in tradable or any(o.symbol == symbol for o in open_orders):
                return False
            await asyncio.to_thread(self._store.remove_plan, symbol)
            await asyncio.to_thread(self._store.consume_triggers, trigger_ids)
            return True

    def _pick_ready_symbol(
        self, by_symbol: Mapping[str, Sequence[PendingTrigger]], *, at: datetime
    ) -> str | None:
        candidates: list[tuple[tuple[int, datetime, str], str]] = []
        cooldown = timedelta(seconds=self._cooldown_s)
        for symbol, triggers in by_symbol.items():
            urgent = [t for t in triggers if t.type in _URGENT_LANE2]
            if urgent:
                oldest = min(t.ts for t in urgent)
                candidates.append(((0, oldest, symbol), symbol))
                continue
            last_eval = self._last_symbol_eval.get(symbol)
            if last_eval is not None and at - last_eval < cooldown:
                continue
            tier = 1 if any(t.type in _HIGH_ROUTINE for t in triggers) else 2
            oldest = min(t.ts for t in triggers)
            candidates.append(((tier, oldest, symbol), symbol))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    async def _run_lane2_symbol(self, symbol: str, *, at: datetime) -> bool:
        triggers = await asyncio.to_thread(self._store.pending_triggers, symbol)
        if not triggers:
            return False
        consumed_ids = [t.trigger_id for t in triggers if t.trigger_id is not None]

        cash = await asyncio.to_thread(self._store.cash)
        if cash is None:
            return False
        positions = await asyncio.to_thread(self._store.positions)
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        held_syms = {p.symbol for p in positions if p.qty > 0}
        tradable = sorted(set(self._tradable_symbols_fn()) | held_syms)
        if (
            symbol not in tradable
            and symbol not in held_syms
            and all(o.symbol != symbol for o in open_orders)
        ):
            return await self._retire_if_dropped(symbol, consumed_ids)
        if (budget_block := await self._budget_block(at)) is not None:
            # Lane 0 already acted on stops and fills; only the agent's review is skipped.
            logger.warning("skipping %s evaluation: %s", symbol, budget_block)
            await asyncio.to_thread(self._store.consume_triggers, consumed_ids)
            return True

        contexts, pulled_map = await self._build_contexts(
            [symbol], triggers_by_sym={symbol: triggers}, at=at
        )
        pre_close_held = _is_pre_close_window(at) and symbol in held_syms
        run_label = "SYMBOL_EVAL"
        prompt = await self._render_prompt(
            contexts,
            at=at,
            cash=cash,
            positions=positions,
            open_orders=open_orders,
            run_label=run_label,
            overnight_gate_warning=pre_close_held,
        )
        role = decision_role(tradable, lane=2)
        decision = await self._invoke_decision(
            role, prompt, lane=2, label=run_label, symbols=(symbol,)
        )
        if decision.turn.outcome == "failed":
            return False

        eval_at = self._clock()
        bypass = any(t.type is TriggerType.STOP_EXIT for t in triggers) or _is_pre_close_window(
            eval_at
        )
        run_id = await self._record_run(
            lane=2,
            role=role,
            symbols=(symbol,),
            prompt=prompt,
            decision=decision,
        )
        applied_count = await self._apply_updates(
            decision.accepted,
            expected_symbols=(symbol,),
            pulled_map=pulled_map,
            consumed_ids=set(consumed_ids),
            tradable=tradable,
            rejected=decision.rejected,
            run=decision.run,
            run_id=run_id,
            bypass_min_hold=bypass,
            reject_non_overnight_target=_is_pre_close_window(eval_at),
        )
        await asyncio.to_thread(
            self._store.complete_agent_run,
            run_id,
            accepted_count=applied_count,
            rejected_errors=decision.rejected,
            consumed_trigger_ids=consumed_ids,
        )
        self._last_symbol_eval[symbol] = eval_at
        updated = applied_count > 0
        if _is_pre_close_window(eval_at):
            flattened = await self.enforce_overnight_gate(at=self._clock(), symbols=(symbol,))
            updated = updated or bool(flattened)
        if updated:
            await self.converge_if_market_open()
        return True

    async def _build_contexts(
        self,
        symbols: Sequence[str],
        *,
        triggers_by_sym: Mapping[str, Sequence[PendingTrigger]],
        at: datetime,
    ) -> tuple[list[SymbolContext], dict[str, _PulledSymbol]]:
        watchlist_by_sym = {w.symbol: w for w in await asyncio.to_thread(self._store.watchlist)}
        contexts: list[SymbolContext] = []
        pulled: dict[str, _PulledSymbol] = {}
        for symbol in symbols:
            quote = await asyncio.to_thread(self._store.quote, symbol)
            bars = await asyncio.to_thread(
                self._store.bars, symbol, BarInterval.M15, _CONTEXT_INTRADAY_BARS
            )
            daily_bars = await asyncio.to_thread(
                self._store.bars, symbol, BarInterval.DAY, _CONTEXT_DAILY_BARS
            )
            daily_received_at = (
                await asyncio.to_thread(
                    self._store.latest_bar_received_at,
                    symbol,
                    BarInterval.DAY,
                    daily_bars[-1].end,
                )
                if daily_bars
                else None
            )
            if not daily_bars_fresh(daily_bars, at=at, last_received_at=daily_received_at):
                daily_bars = await self._refresh_daily_bars(symbol, cached=daily_bars, at=at)
            prior_plan = await asyncio.to_thread(self._store.plan, symbol)
            sym_triggers = tuple(triggers_by_sym.get(symbol, ()))
            contexts.append(
                SymbolContext(
                    symbol=symbol,
                    quote=quote,
                    bars=bars,
                    triggers=sym_triggers,
                    prior_plan=prior_plan,
                    watchlist_entry=watchlist_by_sym.get(symbol),
                    daily_bars=daily_bars,
                )
            )
            pulled[symbol] = _PulledSymbol(
                symbol=symbol,
                prior_plan_id=prior_plan.plan_id if prior_plan is not None else None,
                triggers=sym_triggers,
            )
        return contexts, pulled

    async def _refresh_daily_bars(
        self, symbol: str, *, cached: list[Bar], at: datetime
    ) -> list[Bar]:
        last_try = self._last_daily_refresh.get(symbol)
        if cached and last_try is not None and at - last_try < _DAILY_REFRESH_COOLDOWN:
            return cached
        try:
            fetched = await self._broker.get_bars(symbol, BarInterval.DAY, _CONTEXT_DAILY_BARS)
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.warning("daily bar refresh failed for %s", symbol, exc_info=True)
            return cached
        self._last_daily_refresh[symbol] = at
        if not fetched:
            return cached
        await asyncio.to_thread(self._store.upsert_bars, fetched, self._clock())
        return await asyncio.to_thread(
            self._store.bars, symbol, BarInterval.DAY, _CONTEXT_DAILY_BARS
        )

    async def _render_prompt(
        self,
        contexts: Sequence[SymbolContext],
        *,
        at: datetime,
        cash: CashBalance,
        positions: Sequence[Position],
        open_orders: Sequence[Order],
        run_label: str,
        overnight_gate_warning: bool,
    ) -> str:
        regime_syms = list(self._regime_symbols_fn())
        regime_quotes: list[Quote] = []
        regime_bars: dict[str, list[Bar]] = {}
        if regime_syms:
            regime_quotes = await asyncio.to_thread(self._store.quotes, regime_syms)
            for sym in regime_syms:
                bars = await asyncio.to_thread(self._store.bars, sym, BarInterval.M15, 32)
                if bars:
                    regime_bars[sym] = bars
        risk_state = await asyncio.to_thread(self._store.risk_state)
        risk_mode = risk_state.mode if risk_state is not None else PortfolioRiskMode.NORMAL
        return build_prompt(
            contexts,
            at=at,
            cash=cash,
            positions=positions,
            regime_quotes=regime_quotes,
            risk_mode=risk_mode,
            run_label=run_label,
            risk_state=risk_state,
            risk_config=self._risk.config,
            open_orders=open_orders,
            regime_bars=regime_bars,
            overnight_gate_warning=overnight_gate_warning,
        )

    async def _invoke_decision(
        self,
        role: AgentRole,
        prompt: str,
        *,
        lane: Literal[1, 2],
        label: str,
        symbols: tuple[str, ...],
    ) -> _DecisionResult:
        accepted: list[PlanUpdate] = []
        rejected: list[str] = []
        submissions: list[PlanUpdate] = []
        tools = [
            *self._toolbox.read_tools(),
            submit_plan_tool(accepted, rejected, submissions=submissions),
        ]
        identity = agent_identity(role, tools)
        started_at = self._clock()
        try:
            run = await self._decision_runner(role, prompt, tools)
        except (BrokerAuthError, asyncio.CancelledError) as err:
            interrupted = isinstance(err, asyncio.CancelledError)
            ended_at = self._clock()
            if not interrupted:
                rejected.append("broker authentication failed")
            aborted = _DecisionResult(
                accepted=[],
                rejected=rejected,
                run=AgentRun(
                    duration_s=max(0.0, (ended_at - started_at).total_seconds()),
                    identity=identity,
                ),
                started_at=started_at,
                turn=DecisionTurn(
                    label=label,
                    available_at=None if interrupted else ended_at,
                    outcome="interrupted" if interrupted else "failed",
                    submissions=tuple(submissions),
                ),
            )
            try:
                await self._record_run(
                    lane=lane, role=role, symbols=symbols, prompt=prompt, decision=aborted
                )
            except asyncio.CancelledError:
                # Cancelled mid-write: re-raise the original error below, so an auth failure
                # still reaches the core and forces HALTED.
                logger.warning("cancelled while recording aborted Decision turn %s", label)
            except Exception:
                # An audit failure must not replace the fatal error or cancellation.
                logger.exception("failed to record aborted Decision turn %s", label)
            raise
        except Exception as exc:
            logger.exception("decision runner failed for role=%s", role.name)
            failed_at = self._clock()
            duration = max(0.0, (failed_at - started_at).total_seconds())
            self._note_runner_failure(failed_at)
            failure = _DecisionResult(
                accepted=[],
                rejected=[f"decision runner error: {type(exc).__name__}: {exc}"],
                run=AgentRun(duration_s=duration, identity=identity),
                started_at=started_at,
                turn=DecisionTurn(
                    label=label,
                    available_at=failed_at,
                    outcome="failed",
                    submissions=tuple(submissions),
                ),
            )
            await self._record_run(
                lane=lane,
                role=role,
                symbols=symbols,
                prompt=prompt,
                decision=failure,
                completed=True,
            )
            await asyncio.to_thread(
                self._store.record_lane_activity, lane, "agent decision", "failed", failed_at
            )
            return failure
        available_at = self._clock()
        self._consecutive_failures = 0
        self._retry_not_before = None
        run.identity = identity
        return _DecisionResult(
            accepted=accepted,
            rejected=rejected,
            run=run,
            started_at=started_at,
            turn=DecisionTurn(
                label=label,
                available_at=available_at,
                outcome="timed_out" if run.timed_out else "returned",
                submissions=tuple(submissions),
            ),
        )

    async def _apply_updates(
        self,
        updates: Sequence[PlanUpdate],
        *,
        expected_symbols: Sequence[str],
        pulled_map: Mapping[str, _PulledSymbol],
        consumed_ids: set[int],
        tradable: Sequence[str],
        rejected: list[str],
        run: AgentRun,
        run_id: int,
        bypass_min_hold: bool,
        reject_non_overnight_target: bool,
    ) -> int:
        if run.timed_out:
            rejected.append("agent run timed out")
            return 0
        submitted_syms = {u.symbol for u in updates}
        for sym in expected_symbols:
            if sym not in submitted_syms:
                rejected.append(f"no submit_plan call for {sym}")
        if not updates:
            if not expected_symbols:
                rejected.append("no submit_plan call")
            return 0

        applied = 0
        async with self._lock_ctx():
            eval_at = self._clock()
            for update in updates:
                err = await self._evaluate_update(
                    update,
                    pulled_map=pulled_map,
                    consumed_ids=consumed_ids,
                    tradable=tradable,
                    eval_at=eval_at,
                    run_id=run_id,
                    bypass_min_hold=bypass_min_hold,
                    reject_non_overnight_target=reject_non_overnight_target,
                )
                if err is not None:
                    rejected.append(err)
                else:
                    applied += 1
        return applied

    async def _evaluate_update(
        self,
        update: PlanUpdate,
        *,
        pulled_map: Mapping[str, _PulledSymbol],
        consumed_ids: set[int],
        tradable: Sequence[str],
        eval_at: datetime,
        run_id: int,
        bypass_min_hold: bool,
        reject_non_overnight_target: bool,
    ) -> str | None:
        if await self._superseded_mid_run(update.symbol, pulled_map, consumed_ids):
            return f"{update.symbol}: superseded by Lane 0 update during agent run"
        if (
            reject_non_overnight_target
            and update.stance is PlanStance.TARGET
            and not update.hold_overnight
        ):
            return (
                f"{update.symbol}: TARGET after {_overnight_gate_label(eval_at)} "
                "requires hold_overnight=True"
            )
        # Runs under the execution lock: a cancelled wait must not release it mid-evaluation.
        evaluation = await _finish_in_thread(
            lambda: self._risk.evaluate_plan(
                update,
                tradable_symbols=tradable,
                at=eval_at,
                bypass_min_hold=bypass_min_hold,
                originating_run_id=run_id,
            ),
            required=False,
        )
        if evaluation.verdict is PlanVerdict.REJECTED:
            return f"{update.symbol}: {evaluation.rejection_reason}"
        return None

    async def _superseded_mid_run(
        self,
        symbol: str,
        pulled_map: Mapping[str, _PulledSymbol],
        consumed_ids: set[int],
    ) -> bool:
        pulled = pulled_map.get(symbol)
        pulled_plan_id = pulled.prior_plan_id if pulled is not None else None
        current = await asyncio.to_thread(self._store.plan, symbol)
        current_id = current.plan_id if current is not None else None
        if current_id != pulled_plan_id:
            return True
        pending_now = await asyncio.to_thread(self._store.pending_triggers, symbol)
        return any(
            t.type is TriggerType.STOP_EXIT and (t.trigger_id or 0) not in consumed_ids
            for t in pending_now
        )

    async def _record_run(
        self,
        *,
        lane: Literal[1, 2],
        role: AgentRole,
        symbols: tuple[str, ...],
        prompt: str,
        decision: _DecisionResult,
        completed: bool = False,
    ) -> int:
        run = decision.run
        record = AgentRunRecord(
            lane=lane,
            role=role.name,
            symbols=symbols,
            prompt=prompt,
            tool_calls_json=run.tool_calls_json(),
            accepted_count=0,
            rejected_errors=tuple(decision.rejected),
            num_turns=run.num_turns,
            credits=run.credits,
            duration_s=run.duration_s,
            timed_out=run.timed_out,
            started_at=decision.started_at,
            completed=completed,
            model=run.model,
            system_prompt_sha256=run.identity.system_prompt_sha256 if run.identity else None,
            tools_sha256=run.identity.tools_sha256 if run.identity else None,
            sdk_version=run.identity.sdk_version if run.identity else None,
            decision_turn=decision.turn,
        )
        return await asyncio.to_thread(self._store.record_agent_run, record)

    async def converge_if_market_open(self) -> None:
        now = self._clock()
        if not is_regular_session(now):
            return
        try:
            async with self._lock_ctx():
                risk_state = await asyncio.to_thread(self._store.risk_state)
                mode = risk_state.mode if risk_state is not None else PortfolioRiskMode.NORMAL
                if mode is PortfolioRiskMode.HALTED:
                    return
                _, extra_fills = await self._executor.converge(at=now, risk_mode=mode)
                if extra_fills:
                    await record_fill_triggers(self._store, extra_fills)
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.exception("post-agent convergence failed; will retry on next tick")


class DroverCore:
    """Top-level coordinator tying ingestion, Lane 0, trigger detection and 3-lane scheduling."""

    def __init__(
        self,
        *,
        store: StateStore,
        broker: BrokerAdapter,
        ingestor: Ingestor,
        risk: RiskEngine,
        executor: OrderExecutor,
        lane0: Lane0Runner,
        detector: TriggerDetector,
        scheduler: ThreeLaneScheduler,
        execution_lock: asyncio.Lock,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        on_heartbeat: Callable[[datetime], Awaitable[None]] | None = None,
        has_screen_handler: bool = False,
        enable_discovery: bool = False,
    ) -> None:
        self._store = store
        self._broker = broker
        self._ingestor = ingestor
        self._risk = risk
        self._executor = executor
        self._lane0 = lane0
        self._detector = detector
        self._scheduler = scheduler
        self._execution_lock = execution_lock
        self._ingestor.set_account_lock(execution_lock)
        self._clock = clock
        self._on_heartbeat = on_heartbeat
        self._has_screen_handler = has_screen_handler
        self._enable_discovery = enable_discovery
        self._session_lock = asyncio.Lock()
        self._wake_event = asyncio.Event()
        self._news_wake = asyncio.Event()

    @classmethod
    def build(
        cls,
        *,
        store: StateStore,
        broker: BrokerAdapter,
        ingestor: Ingestor,
        decision_runner: DecisionRunner,
        risk_config: RiskConfig = DEFAULT_RISK_CONFIG,
        trigger_config: TriggerConfig = DEFAULT_TRIGGER_CONFIG,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        screen_handler: ScreenHandler | None = None,
        on_heartbeat: Callable[[datetime], Awaitable[None]] | None = None,
        enable_discovery: bool = False,
        screener_config: ScreenerConfig = DEFAULT_SCREENER_CONFIG,
    ) -> "DroverCore":
        """Assemble the full v1.0 deterministic core + mediated scheduler stack."""
        execution_lock = asyncio.Lock()
        risk = RiskEngine(store, risk_config)
        executor = OrderExecutor(broker, store, risk_config, clock=clock)
        lane0 = Lane0Runner(store, risk, executor)
        detector = TriggerDetector(store, broker, trigger_config)
        toolbox = ContextToolbox(store, broker, clock=clock)
        credit_budget = CreditBudget(
            store, risk_config.max_daily_credits, risk_config.reserved_review_credits
        )
        if screen_handler is None and enable_discovery:
            discovery = DiscoveryService(
                store=store,
                broker=broker,
                ingestor=ingestor,
                detector=detector,
                agent_runner=decision_runner,
                execution_lock=execution_lock,
                toolbox=toolbox,
                config=screener_config,
                clock=clock,
                credit_budget=credit_budget,
            )
            screen_handler = discovery.run_screen
        scheduler = ThreeLaneScheduler(
            store,
            broker,
            risk,
            executor,
            decision_runner,
            ingestor.tradable_symbols,
            ingestor.regime_symbols,
            clock=clock,
            cooldown_s=trigger_config.cooldown_s,
            execution_lock=execution_lock,
            screen_handler=screen_handler,
            toolbox=toolbox,
            credit_budget=credit_budget,
        )
        return cls(
            store=store,
            broker=broker,
            ingestor=ingestor,
            risk=risk,
            executor=executor,
            lane0=lane0,
            detector=detector,
            scheduler=scheduler,
            execution_lock=execution_lock,
            clock=clock,
            on_heartbeat=on_heartbeat,
            has_screen_handler=screen_handler is not None,
            enable_discovery=enable_discovery,
        )

    @property
    def scheduler(self) -> ThreeLaneScheduler:
        return self._scheduler

    async def startup(self, *, reset_risk: bool = False) -> list[Any]:
        """Rebuild state from the broker and mark the runtime running.

        Args:
            reset_risk: clear today's DEFENSIVE or HALTED mode after the rebuild (owner reset).

        Raises:
            RuntimeError: `reset_risk` is set while the kill switch file exists.
        """
        await asyncio.to_thread(self._store.start_runtime, uuid4().hex, self._clock())
        try:
            fills = await self._startup(reset_risk=reset_risk)
        except BaseException:
            await asyncio.to_thread(self._store.runtime_status, "failed", self._clock())
            raise
        await asyncio.to_thread(self._store.runtime_status, "running", self._clock())
        return fills

    async def _startup(self, *, reset_risk: bool) -> list[Any]:
        """Rebuild broker state into SQLite, initialize risk mode and prime news baselines."""
        now = self._clock()
        market_calendar.ensure_coverage(now.astimezone(NEW_YORK).date())
        persisted_watchlist = (
            await asyncio.to_thread(self._store.watchlist) if self._enable_discovery else []
        )
        if persisted_watchlist:
            self._ingestor.set_watchlist([entry.symbol for entry in persisted_watchlist])
        await asyncio.to_thread(
            self._store.record_startup_watchlist,
            self._ingestor.watchlist_symbols(),
            at=now,
            fixed=not self._enable_discovery,
            entries=persisted_watchlist,
        )
        fills = await self._ingestor.rebuild()
        if fills:
            await record_fill_triggers(self._store, fills)
        await asyncio.to_thread(self._risk.update_risk_mode, at=now)
        if reset_risk:
            await asyncio.to_thread(self._reset_risk_mode, now)
        tradable = self._ingestor.tradable_symbols()
        await self._detector.prime_quotes(await asyncio.to_thread(self._store.quotes), tradable)
        await self._detector.prime_news(tradable, at=now)
        session = market_calendar.session_at(now)
        if self._enable_discovery and session is not None:
            ny_now = now.astimezone(NEW_YORK)
            if ny_now.time() >= _BOOTSTRAP_SCREEN_FROM and now < session.pre_close_start:
                watchlist_at = await asyncio.to_thread(self._store.watchlist_updated_at)
                fresh_today = (
                    bool(persisted_watchlist)
                    and watchlist_at is not None
                    and watchlist_at.astimezone(NEW_YORK).date() == ny_now.date()
                )
                if not fresh_today:
                    day_start_utc = datetime.combine(
                        ny_now.date(), time(0, 0), tzinfo=NEW_YORK
                    ).astimezone(UTC)
                    await asyncio.to_thread(
                        self._store.enqueue_session_trigger,
                        "screen_bootstrap",
                        PendingTrigger(
                            type=TriggerType.SCREEN,
                            ts=now,
                            details={"phase": "post_open", "bootstrap": True},
                        ),
                        since_utc=day_start_utc,
                    )
        await self._maybe_heartbeat(now)
        return fills

    def _reset_risk_mode(self, at: datetime) -> None:
        """Return to NORMAL and measure the rest of the day from current equity.

        Runs after the rebuild, so equity is marked from fresh broker state. Plans the halt set
        to EXIT stay in force; the agents must re-enter.
        """
        if self._risk.kill_switch_tripped():
            raise RuntimeError(
                f"remove the kill switch file {self._risk.config.kill_switch_path} "
                "before resetting the risk mode"
            )
        prior = self._store.risk_state()
        if prior is None or prior.mode is PortfolioRiskMode.NORMAL:
            logger.info("risk mode is already NORMAL; nothing to reset")
            return
        reset = self._risk.reset_risk_mode(at=at)
        logger.warning(
            "owner reset from %s to NORMAL; the day is now measured from equity %.2f",
            prior.mode.value,
            reset.day_start_equity,
        )

    async def step(self) -> None:
        """Execute one deterministic poll -> Lane 0 -> triggers -> session -> scheduler cycle."""
        await self.tick()
        while await self._scheduler.step_once():
            pass

    async def tick(self) -> None:
        """Execute one poll -> Lane 0 -> triggers -> news -> session cycle, without agent work."""
        now = self._clock()
        update = await self._ingestor.tick()
        if update.any_data or update.poll_failed:
            await self._process_tick(update)
            if self._news_wake.is_set():
                await self._process_news()
        await self._advance_session(now)

    async def run(self, stop: asyncio.Event) -> None:
        try:
            await self._run(stop)
        except asyncio.CancelledError:
            await self._record_final_status("stopped")
            raise
        except BaseException:
            # The failure is what the operator has to act on (a lost login, above all), so
            # neither a failed status write nor a shutdown arriving during it may replace it.
            try:
                await self._record_final_status("failed")
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("could not record the core's final status as failed")
            raise
        await self._record_final_status("stopped")

    async def _record_final_status(self, status: Literal["stopped", "failed"]) -> None:
        at = self._clock()
        await _finish_in_thread(lambda: self._store.runtime_status(status, at), required=True)

    async def _run(self, stop: asyncio.Event) -> None:
        """Run ingestion/risk, news, session handling, and agent scheduling concurrently."""
        news_auth_failed = asyncio.Event()
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._fast_loop(stop))
                tg.create_task(self._session_loop(stop))
                tg.create_task(self._scheduler.run(stop, wake=self._wake_event))
                news_task = tg.create_task(self._news_loop(news_auth_failed))
                await stop.wait()
                if not news_auth_failed.is_set():
                    news_task.cancel()
        except* BrokerAuthError as err_group:
            await self._halt_after_auth_error(err_group.exceptions[0])

    async def _halt_after_auth_error(self, error: BaseException) -> Never:
        # A shutdown may arrive while waiting for in-flight execution or during the write.
        # Once authentication has failed neither cancellation point may skip the halt.
        while True:
            try:
                await self._execution_lock.acquire()
                break
            except asyncio.CancelledError:
                continue
        try:
            halted_at = self._clock()
            await _finish_in_thread(
                lambda: self._risk.update_risk_mode(
                    at=halted_at, force_halt=True, forced_reason="broker_auth_failure"
                ),
                required=True,
            )
        except asyncio.CancelledError as cancelled:
            # A required worker has finished. Retain its failure if shutdown overlapped it.
            if cancelled.__cause__ is not None:
                raise error from cancelled.__cause__
        except Exception as halt_failure:
            raise error from halt_failure
        finally:
            self._execution_lock.release()
        raise error from error.__cause__

    async def _fast_loop(self, stop: asyncio.Event) -> None:
        try:
            await self._ingestor.run(stop, on_tick=self._on_ingestor_tick)
        except Exception:
            stop.set()
            raise

    async def _session_loop(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self._advance_session(self._clock())
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=15.0)

    async def _news_loop(self, auth_failed: asyncio.Event) -> None:
        try:
            while True:
                await self._news_wake.wait()
                await self._process_news()
        except BrokerAuthError as error:
            auth_failed.set()
            await self._halt_after_auth_error(error)

    async def _process_news(self) -> None:
        # Clear before polling so ticks arriving during the batch can coalesce into a new wake.
        self._news_wake.clear()
        now = self._clock()
        if not is_regular_session(now):
            return
        risk_state = await asyncio.to_thread(self._store.risk_state)
        if risk_state is not None and risk_state.mode is PortfolioRiskMode.HALTED:
            return
        triggers = await self._detector.poll_news(self._ingestor.tradable_symbols(), at=now)
        if triggers:
            self._wake_event.set()

    async def _on_ingestor_tick(self, update: TickUpdate) -> None:
        await self._process_tick(update)
        await self._advance_session(update.at)

    async def _process_tick(self, update: TickUpdate) -> None:
        now = update.at
        market_open = is_regular_session(now)
        try:
            async with (
                self._execution_lock,
                _lane_activity(self._store, 0, "risk and execution", self._clock),
            ):
                outcome = await self._lane0.on_tick(update, market_open=market_open)
            if market_open and outcome.risk_mode is not PortfolioRiskMode.HALTED:
                tradable = self._ingestor.tradable_symbols()
                await self._detector.on_quotes(update.quotes, tradable, at=now)
                await self._detector.on_closed_bars(update.closed_bars, tradable, at=now)
                self._news_wake.set()
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.exception("tick processing failed; retrying on next tick")
        if await asyncio.to_thread(self._store.pending_triggers):
            self._wake_event.set()

    async def _advance_session(self, at: datetime) -> None:
        async with self._session_lock:
            await self._maybe_heartbeat(at)
            session = market_calendar.session_at(at)
            if session is None:
                return
            ny_date = session.day

            woke = await self._enqueue_session_windows(session, at)
            if _is_pre_close_window(at):
                await self._maybe_continuous_overnight_gate(ny_date, at)
            if at >= session.close:
                last_close = await asyncio.to_thread(
                    self._store.last_session_event, "session_close"
                )
                if last_close is None or last_close.astimezone(NEW_YORK).date() != ny_date:
                    woke = await self._run_session_close(at) or woke
            if woke:
                self._wake_event.set()

    async def _enqueue_session_windows(
        self, session: market_calendar.Session, at: datetime
    ) -> bool:
        day_start_utc = datetime.combine(session.day, time(0, 0), tzinfo=NEW_YORK).astimezone(UTC)
        woke = False
        for key, start, end, trig_type, phase in _session_windows(session):
            if trig_type is TriggerType.SCREEN and not self._has_screen_handler:
                continue
            if not (start <= at < end):
                continue
            enqueued = await asyncio.to_thread(
                self._store.enqueue_session_trigger,
                key,
                PendingTrigger(type=trig_type, ts=at, details={"phase": phase}),
                since_utc=day_start_utc,
            )
            woke = woke or enqueued is not None
        return woke

    async def _maybe_continuous_overnight_gate(self, ny_date: date, at: datetime) -> None:
        last_pre_close = await asyncio.to_thread(
            self._store.last_session_event, "portfolio_review_pre_close"
        )
        if last_pre_close is None or last_pre_close.astimezone(NEW_YORK).date() != ny_date:
            return
        pending = await asyncio.to_thread(self._store.pending_triggers)
        if any(
            t.type is TriggerType.PORTFOLIO_REVIEW for t in pending
        ) and not self._scheduler.in_retry_backoff(at):
            return
        flattened = await self._scheduler.enforce_overnight_gate(at=at)
        if flattened:
            await self._scheduler.converge_if_market_open()

    async def _run_session_close(self, at: datetime) -> bool:
        try:
            async with self._execution_lock:
                _, cancel_fills = await self._executor.cancel_all_open(at=at)
                if cancel_fills:
                    await record_fill_triggers(self._store, cancel_fills)
            poll_fills = await self._ingestor.poll_account()
            if poll_fills:
                await record_fill_triggers(self._store, poll_fills)
            async with self._execution_lock:
                remaining_open = await asyncio.to_thread(self._store.orders, open_only=True)
                if remaining_open:
                    logger.warning(
                        "session_close still has %d open orders; retrying on next tick",
                        len(remaining_open),
                    )
                    return bool(cancel_fills or poll_fills)
                # Only once every order is terminal is the position left over final.
                await self._executor.flag_residual_exits(at=at)
                cash = await asyncio.to_thread(self._store.cash)
                last_pt = await asyncio.to_thread(self._store.last_equity_time)
                if cash is not None and last_pt != at:
                    await asyncio.to_thread(self._store.save_cash, cash, at, snapshot=True)
                await self._write_session_report(at)
            await self._ingestor.poll_daily_bars()
            await asyncio.to_thread(self._store.record_session_event, "session_close", at)
            logger.info("completed session_close housekeeping")
            return True
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.exception("session_close failed; will retry on next tick")
            return False

    async def _write_session_report(self, at: datetime) -> None:
        """Attribute the session once its orders are final and the closing equity is saved."""
        try:
            report = await asyncio.to_thread(session_report, self._store, at)
            if report is None:
                return
            await asyncio.to_thread(self._store.save_session_report, report, generated_at=at)
        except Exception:
            # Building or saving the report must never block close housekeeping or stop the
            # core; the failure is logged in full.
            logger.exception("session attribution report failed")
            return
        logger.info("%s", summary_line(report))

    async def _maybe_heartbeat(self, at: datetime) -> None:
        last = await asyncio.to_thread(self._store.last_heartbeat)
        if last is not None and at - last < HEARTBEAT_EVERY:
            return
        await asyncio.to_thread(self._store.record_heartbeat, at)
        if self._on_heartbeat is not None:
            try:
                await self._on_heartbeat(at)
            except Exception:
                logger.exception("on_heartbeat callback failed")


def _lane1_reviewed_symbols(
    positions: Sequence[Position],
    open_orders: Sequence[Order],
    plans: Sequence[SymbolPlan],
) -> list[str]:
    held_syms = {p.symbol for p in positions if p.qty > 0}
    open_syms = {o.symbol for o in open_orders}
    active_syms = {
        p.symbol
        for p in plans
        if p.stance is not PlanStance.EXIT and (p.approved_weight or 0.0) > 0
    }
    return sorted(held_syms | open_syms | active_syms)


def _valid_overnight_plan(plan: SymbolPlan | None, quote: Quote | None, closing: date) -> bool:
    """Whether `plan` may hold through the `closing` session's close."""
    if plan is None or plan.stance is PlanStance.EXIT or plan.overnight_session != closing:
        return False
    if plan.stop_price is None:
        return False
    return quote is None or plan.stop_price < quote.last_price


def _overnight_failure(plan: SymbolPlan | None, closing: date) -> str:
    approved_for = plan.overnight_session if plan is not None else None
    if approved_for is not None and approved_for != closing:
        return f"hold_overnight approval for the {approved_for} close has lapsed"
    return "hold_overnight/stop_price not satisfied"


def _already_immediate_exit(plan: SymbolPlan | None) -> bool:
    return plan is not None and plan.stance is PlanStance.EXIT and plan.urgency is Urgency.IMMEDIATE


def _lane1_apply_order(
    update: PlanUpdate,
    held: Position | None,
    quote: Quote | None,
    equity: float,
) -> int:
    if update.stance is PlanStance.EXIT:
        return 0
    if update.stance is PlanStance.KEEP:
        return 1
    assert update.target_weight is not None
    if held is None or held.qty <= 0 or equity <= 0:
        return 3
    mv = held.qty * quote.last_price if quote is not None else held.market_value
    current_weight = mv / equity
    return 2 if update.target_weight < current_weight else 3
