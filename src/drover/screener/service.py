"""Coordinator for Lane 1 `SCREEN` discovery, shortlist execution and symbol priming."""

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from typing import Any, Literal

from qoder_agent_sdk import SdkMcpTool

from drover.agent.runtime import AgentRole, AgentRun, agent_identity
from drover.agent.shortlist import (
    NEW_YORK,
    build_shortlist_prompt,
    shortlist_role,
    submit_watchlist_tool,
)
from drover.agent.tools import ContextToolbox
from drover.broker.base import BrokerAdapter, BrokerAuthError, BrokerError
from drover.core.budget import CreditBudget
from drover.core.ingestion import Ingestor
from drover.core.models import (
    AgentRunRecord,
    BarInterval,
    MacroEvent,
    PendingTrigger,
    PortfolioRiskMode,
    Quote,
    WatchlistEntry,
    WatchlistSubmission,
)
from drover.core.store import StateStore
from drover.core.threading import finish_in_thread
from drover.core.triggers import TriggerDetector
from drover.screener.config import DEFAULT_SCREENER_CONFIG, ScreenerConfig
from drover.screener.ranker import (
    candidates_to_watchlist,
    reconcile_watchlist,
    run_quant_screen,
)

logger = logging.getLogger(__name__)

type AgentRunner = Callable[[AgentRole, str, Sequence[SdkMcpTool[Any]]], Awaitable[AgentRun]]


class DiscoveryService:
    """Runs Pass-1/2 screening, the Shortlist agent, atomic swap and post-screen priming."""

    def __init__(
        self,
        *,
        store: StateStore,
        broker: BrokerAdapter,
        ingestor: Ingestor,
        detector: TriggerDetector,
        agent_runner: AgentRunner,
        execution_lock: asyncio.Lock | None = None,
        toolbox: ContextToolbox | None = None,
        config: ScreenerConfig = DEFAULT_SCREENER_CONFIG,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        intraday_interval: BarInterval = BarInterval.M15,
        intraday_bars: int = 52,
        daily_bars: int = 65,
        credit_budget: CreditBudget | None = None,
    ) -> None:
        self._store = store
        self._broker = broker
        self._ingestor = ingestor
        self._detector = detector
        self._agent_runner = agent_runner
        self._execution_lock = execution_lock
        self._toolbox = toolbox or ContextToolbox(store, broker, clock=clock)
        self._config = config
        self._clock = clock
        self._intraday_interval = intraday_interval
        self._intraday_bars = intraday_bars
        self._daily_bars = daily_bars
        self._credit_budget = credit_budget

    def _lock_ctx(self) -> contextlib.AbstractAsyncContextManager[Any]:
        return (
            self._execution_lock if self._execution_lock is not None else contextlib.nullcontext()
        )

    async def run_screen(self, trigger: PendingTrigger) -> list[WatchlistEntry]:
        """Execute one `SCREEN` trigger and update the active watchlist safely."""
        phase: Literal["pre_open", "post_open"] = (
            "post_open" if trigger.details.get("phase") == "post_open" else "pre_open"
        )
        quant = await run_quant_screen(self._broker, self._config, phase=phase)
        snapshots_at = self._clock()

        prior_watchlist = await asyncio.to_thread(self._store.watchlist)
        bootstrap = bool(trigger.details.get("bootstrap"))
        watchlist_at = await asyncio.to_thread(self._store.watchlist_updated_at)
        positions = await asyncio.to_thread(self._store.positions)
        open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
        cash = await asyncio.to_thread(self._store.cash)
        risk_state = await asyncio.to_thread(self._store.risk_state)
        regime_syms = self._ingestor.regime_symbols()
        regime_quotes = (
            await asyncio.to_thread(self._store.quotes, regime_syms) if regime_syms else []
        )
        macro_events = await self._best_effort_macro_calendar()

        pinned_initial = {p.symbol for p in positions if p.qty > 0} | {
            o.symbol for o in open_orders
        }
        effective_max = max(self._config.max_watchlist_size, len(pinned_initial))
        pool_size = len({c.symbol for c in quant.candidates} | pinned_initial)
        effective_min = min(self._config.min_watchlist_size, max(1, pool_size))

        prompt_at = self._clock()
        unrestricted = bootstrap or (
            phase == "post_open"
            and not _watchlist_fresh_today(prior_watchlist, watchlist_at, prompt_at)
        )
        screen_id = await asyncio.to_thread(
            self._store.record_screen,
            phase=phase,
            bootstrap=unrestricted,
            at=snapshots_at,
            universe_count=quant.universe_count,
            candidates=quant.candidates,
        )
        prompt = build_shortlist_prompt(
            phase=phase,
            at=prompt_at,
            universe_count=quant.universe_count,
            candidates=quant.candidates,
            bootstrap=unrestricted,
            sector_movers=quant.sector_movers,
            prior_watchlist=prior_watchlist,
            pinned_symbols=pinned_initial,
            positions=positions,
            open_orders=open_orders,
            cash=cash,
            regime_quotes=regime_quotes,
            macro_events=macro_events,
            risk_mode=risk_state.mode if risk_state else PortfolioRiskMode.NORMAL,
            min_picks=effective_min,
            max_picks=effective_max,
            max_post_open_replacements=self._config.max_post_open_replacements,
        )
        role = shortlist_role(
            min_picks=effective_min,
            max_picks=effective_max,
            excluded_symbols=self._config.excluded_symbols,
        )

        accepted, rejected, run, started_at, runner_failed = await self._invoke_shortlist(
            role,
            prompt,
            min_picks=effective_min,
            max_picks=effective_max,
        )
        if run.timed_out:
            rejected.append("shortlist run timed out")

        agent_succeeded = not runner_failed and not run.timed_out and bool(accepted)
        consumed_ids = (trigger.trigger_id,) if trigger.trigger_id is not None else ()

        if agent_succeeded:
            candidate_entries = [item.to_entry() for item in accepted[-1].entries]
        elif prior_watchlist:
            logger.warning(
                "shortlist %s did not produce a valid submission; preserving prior watchlist",
                phase,
            )
            await self._record_run(
                role=role,
                symbols=tuple(entry.symbol for entry in prior_watchlist),
                prompt=prompt,
                run=run,
                accepted_count=0,
                rejected=rejected,
                started_at=started_at,
                consumed_ids=consumed_ids,
            )
            return list(prior_watchlist)
        elif quant.candidates:
            logger.warning(
                "shortlist %s failed on empty watchlist; seeding top quant picks",
                phase,
            )
            seed_count = min(max(effective_min, min(10, effective_max)), len(quant.candidates))
            candidate_entries = candidates_to_watchlist(quant.candidates, count=seed_count)
        else:
            await self._record_run(
                role=role,
                symbols=(),
                prompt=prompt,
                run=run,
                accepted_count=0,
                rejected=rejected,
                started_at=started_at,
                consumed_ids=consumed_ids,
            )
            return []

        reference_prices = await self._resolve_reference_prices(
            quant_prices=quant.snapshot_prices,
            candidate_entries=candidate_entries,
            prior_watchlist=prior_watchlist,
            pinned_symbols=pinned_initial,
            phase=phase,
        )
        final_entries, prior_syms = await self._commit_watchlist(
            candidate_entries,
            quant_candidates=quant.candidates,
            phase=phase,
            bootstrap=unrestricted,
            reference_prices=reference_prices,
            snapshots_at=snapshots_at,
            screen_id=screen_id,
        )
        await self._record_run(
            role=role,
            symbols=tuple(entry.symbol for entry in final_entries),
            prompt=prompt,
            run=run,
            accepted_count=len(final_entries) if agent_succeeded else 0,
            rejected=rejected,
            started_at=started_at,
            consumed_ids=consumed_ids,
        )

        added_syms = [entry.symbol for entry in final_entries if entry.symbol not in prior_syms]
        if added_syms:
            await self._prime_added_symbols(added_syms)
        return final_entries

    async def _best_effort_macro_calendar(self) -> list[MacroEvent]:
        try:
            return await self._broker.get_macro_calendar(limit=6)
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.warning("macro calendar read failed during screen", exc_info=True)
            return []

    async def _invoke_shortlist(
        self,
        role: AgentRole,
        prompt: str,
        *,
        min_picks: int,
        max_picks: int,
    ) -> tuple[list[WatchlistSubmission], list[str], AgentRun, datetime, bool]:
        accepted: list[WatchlistSubmission] = []
        rejected: list[str] = []
        tools = [
            *self._toolbox.shortlist_read_tools(),
            submit_watchlist_tool(
                accepted,
                rejected,
                min_picks=min_picks,
                max_picks=max_picks,
                excluded_symbols=self._config.excluded_symbols,
            ),
        ]
        identity = agent_identity(role, tools)
        started_at = self._clock()
        budget_block = (
            await asyncio.to_thread(self._credit_budget.blocked, started_at)
            if self._credit_budget is not None
            else None
        )
        if budget_block is not None:
            # Handled like a failed run: keep the prior watchlist, or seed quant picks.
            logger.warning("shortlist skipped: %s", budget_block)
            skipped = AgentRun(identity=identity)
            return [], [f"shortlist skipped: {budget_block}"], skipped, started_at, True
        try:
            run = await self._agent_runner(role, prompt, tools)
        except (BrokerAuthError, asyncio.CancelledError):
            raise
        except Exception as exc:
            logger.exception("shortlist runner failed")
            failed_at = self._clock()
            duration = max(0.0, (failed_at - started_at).total_seconds())
            await asyncio.to_thread(
                self._store.record_lane_activity, 1, "screening", "failed", failed_at
            )
            return (
                [],
                [f"shortlist runner error: {type(exc).__name__}: {exc}"],
                AgentRun(duration_s=duration, identity=identity),
                started_at,
                True,
            )
        run.identity = identity
        return accepted, rejected, run, started_at, False

    async def _resolve_reference_prices(
        self,
        *,
        quant_prices: Mapping[str, float],
        candidate_entries: Sequence[WatchlistEntry],
        prior_watchlist: Sequence[WatchlistEntry],
        pinned_symbols: Collection[str],
        phase: Literal["pre_open", "post_open"],
    ) -> dict[str, float]:
        prices = dict(quant_prices)
        missing = sorted(
            (
                {e.symbol for e in candidate_entries}
                | {e.symbol for e in prior_watchlist}
                | set(pinned_symbols)
            )
            - set(prices)
        )
        if not missing:
            return prices
        try:
            snapshots = await self._broker.get_market_snapshots(missing)
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.warning("reference snapshot lookup failed for %s", missing, exc_info=True)
            return prices
        for snap in snapshots:
            if phase == "pre_open" and snap.pre_price is not None and snap.pre_price > 0:
                prices[snap.symbol] = snap.pre_price
            elif snap.last_price > 0:
                prices[snap.symbol] = snap.last_price
        return prices

    async def _commit_watchlist(
        self,
        candidate_entries: Sequence[WatchlistEntry],
        *,
        quant_candidates: Sequence[Any],
        phase: Literal["pre_open", "post_open"],
        bootstrap: bool = False,
        reference_prices: Mapping[str, float],
        snapshots_at: datetime,
        screen_id: int,
    ) -> tuple[list[WatchlistEntry], set[str]]:
        async with self._lock_ctx():
            positions = await asyncio.to_thread(self._store.positions)
            open_orders = await asyncio.to_thread(self._store.orders, open_only=True)
            prior_watchlist = await asyncio.to_thread(self._store.watchlist)
            watchlist_at = await asyncio.to_thread(self._store.watchlist_updated_at)
            stored_quotes = await asyncio.to_thread(self._store.quotes)
            prior_syms = {entry.symbol for entry in prior_watchlist}
            pinned = {p.symbol for p in positions if p.qty > 0} | {o.symbol for o in open_orders}
            commit_at = self._clock()
            commit_ny_date = commit_at.astimezone(NEW_YORK).date()
            today_stored = [
                q for q in stored_quotes if q.ts.astimezone(NEW_YORK).date() == commit_ny_date
            ]
            if phase == "pre_open":
                quotes_by_symbol = {q.symbol: q.last_price for q in today_stored}
                quotes_by_symbol.update(reference_prices)
            else:
                quotes_by_symbol = {q.symbol: q.last_price for q in today_stored}
                quotes_by_symbol.update(reference_prices)
                quotes_by_symbol.update(
                    {q.symbol: q.last_price for q in today_stored if q.ts >= snapshots_at}
                )

            effective_bootstrap = bootstrap or (
                phase == "post_open"
                and not _watchlist_fresh_today(prior_watchlist, watchlist_at, commit_at)
            )
            final_entries = reconcile_watchlist(
                candidate_entries,
                prior_watchlist=prior_watchlist,
                pinned_symbols=pinned,
                quotes_by_symbol=quotes_by_symbol,
                phase=phase,
                bootstrap=effective_bootstrap,
                config=self._config,
                fallback_candidates=quant_candidates,
            )
            await finish_in_thread(
                partial(
                    self._store.replace_watchlist,
                    final_entries,
                    updated_at=commit_at,
                    screen_id=screen_id,
                ),
                required=False,
            )
            self._ingestor.set_watchlist([entry.symbol for entry in final_entries])

            plans = await asyncio.to_thread(self._store.plans)
            active_tradable = set(self._ingestor.tradable_symbols()) | pinned
            dropped_syms = (prior_syms | {p.symbol for p in plans}) - active_tradable
            for sym in sorted(dropped_syms):
                await finish_in_thread(partial(self._store.remove_plan, sym), required=False)
                pending = await asyncio.to_thread(self._store.pending_triggers, sym)
                ids = [t.trigger_id for t in pending if t.trigger_id is not None]
                if ids:
                    await finish_in_thread(
                        partial(self._store.consume_triggers, ids), required=False
                    )
            return final_entries, prior_syms

    async def _record_run(
        self,
        *,
        role: AgentRole,
        symbols: tuple[str, ...],
        prompt: str,
        run: AgentRun,
        accepted_count: int,
        rejected: Sequence[str],
        started_at: datetime,
        consumed_ids: Sequence[int],
    ) -> None:
        record = AgentRunRecord(
            lane=1,
            role=role.name,
            symbols=symbols,
            prompt=prompt,
            tool_calls_json=run.tool_calls_json(),
            accepted_count=accepted_count,
            rejected_errors=tuple(rejected),
            num_turns=run.num_turns,
            credits=run.credits,
            duration_s=run.duration_s,
            timed_out=run.timed_out,
            started_at=started_at,
            model=run.model,
            system_prompt_sha256=run.identity.system_prompt_sha256 if run.identity else None,
            tools_sha256=run.identity.tools_sha256 if run.identity else None,
            sdk_version=run.identity.sdk_version if run.identity else None,
        )
        await asyncio.to_thread(
            self._store.record_agent_run, record, consumed_trigger_ids=consumed_ids
        )

    async def _prime_added_symbols(self, added_syms: Sequence[str]) -> None:
        for sym in added_syms:
            for interval, count in (
                (self._intraday_interval, self._intraday_bars),
                (BarInterval.DAY, self._daily_bars),
            ):
                if count <= 0:
                    continue
                try:
                    bars = await self._broker.get_bars(sym, interval, count)
                    if bars:
                        await asyncio.to_thread(self._store.upsert_bars, bars, self._clock())
                except BrokerAuthError:
                    raise
                except BrokerError:
                    logger.warning(
                        "post-screen %s backfill failed for %s", interval, sym, exc_info=True
                    )

        quotes: list[Quote] = []
        try:
            quotes = await self._broker.get_quotes(added_syms)
            if quotes:
                await asyncio.to_thread(
                    self._store.upsert_quotes, quotes, received_at=self._clock()
                )
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.warning("post-screen quote prime failed for %s", added_syms, exc_info=True)

        tradable = self._ingestor.tradable_symbols()
        if quotes:
            await self._detector.prime_quotes(quotes, tradable)
        await self._detector.prime_news(added_syms, at=self._clock())


def _watchlist_fresh_today(
    watchlist: Sequence[WatchlistEntry],
    updated_at: datetime | None,
    at: datetime,
) -> bool:
    return (
        bool(watchlist)
        and updated_at is not None
        and updated_at.astimezone(NEW_YORK).date() == at.astimezone(NEW_YORK).date()
    )
