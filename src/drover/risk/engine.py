"""Pure-code graduated portfolio risk engine and `PlanUpdate` gate (spec section 8)."""

import logging
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo

from drover.core import market_calendar
from drover.core.models import (
    CashBalance,
    Fill,
    OrderSide,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskInputs,
    RiskStateSnapshot,
    RiskTransition,
    RiskTransitionReason,
    SymbolPlan,
    TriggerType,
    Urgency,
)
from drover.core.store import StateStore
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.freshness import InputFreshness, unreconciled_market_value

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
_URGENCY_RANK = {Urgency.PASSIVE: 0, Urgency.NORMAL: 1, Urgency.IMMEDIATE: 2}
_MODE_RANK = {
    PortfolioRiskMode.NORMAL: 0,
    PortfolioRiskMode.DEFENSIVE: 1,
    PortfolioRiskMode.HALTED: 2,
}


class PlanVerdict(StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class PlanEvaluation:
    verdict: PlanVerdict
    plan: SymbolPlan | None
    adjustments: tuple[str, ...] = ()
    rejection_reason: str | None = None


def mark_equity(
    cash: CashBalance,
    positions: Sequence[Position],
    quotes: Mapping[str, Quote],
) -> float:
    """Reprice reconciled holdings, or keep broker equity when broker views disagree.

    Replace the market value embedded in broker equity to avoid counting any price
    move already in that balance a second time. Balance and positions can straddle
    a fill; never replace the broker's market value with a materially different basket.
    """
    if unreconciled_market_value(cash, positions):
        return cash.total_assets
    live_mv = sum(
        p.qty * quotes[p.symbol].last_price if p.symbol in quotes else p.market_value
        for p in positions
    )
    return cash.total_assets + (live_mv - cash.market_value)


class RiskEngine:
    """Evaluates portfolio drawdown state and clamps/approves agent `PlanUpdate`s."""

    def __init__(self, store: StateStore, config: RiskConfig = DEFAULT_RISK_CONFIG) -> None:
        self._store = store
        self._config = config
        # Risk-mode steps read the prior state and write the next one from worker threads; a
        # step that outlives its cancelled caller must not write a stale mode over a newer halt.
        self._mode_lock = threading.Lock()

    @property
    def config(self) -> RiskConfig:
        return self._config

    def kill_switch_tripped(self) -> bool:
        path = self._config.kill_switch_path
        return path is not None and path.exists()

    def update_risk_mode(
        self,
        *,
        at: datetime,
        force_halt: bool = False,
        forced_reason: Literal["forced_halt", "broker_auth_failure"] = "forced_halt",
    ) -> tuple[RiskStateSnapshot, PendingTrigger | None]:
        """Step the NORMAL, DEFENSIVE and HALTED state machine and persist it."""
        with self._mode_lock:
            return self._step_risk_mode(at=at, forced_reason=forced_reason if force_halt else None)

    def _step_risk_mode(
        self, *, at: datetime, forced_reason: RiskTransitionReason | None
    ) -> tuple[RiskStateSnapshot, PendingTrigger | None]:
        inputs = self._store.risk_inputs()
        cash = inputs.cash
        if cash is None:
            raise RuntimeError("cannot evaluate risk mode before cash is loaded into StateStore")
        quotes = {q.symbol: q for q in inputs.quotes}
        positions = inputs.positions
        equity = mark_equity(cash, positions, quotes)
        prior = self._store.risk_state()
        rollover = prior is not None and _new_ny_session(prior.updated_at, at)

        gap = bool(unreconciled_market_value(cash, positions))
        baseline_reconciled = False
        if prior is None or rollover:
            day_start = _day_start_equity(cash, positions, quotes, equity, at)
            peak = max(day_start, equity)
            base_mode = PortfolioRiskMode.NORMAL
            provisional = gap
        else:
            baseline_reconciled = prior.day_start_provisional and not gap
            day_start = (
                _day_start_equity(cash, positions, quotes, equity, at)
                if baseline_reconciled
                else prior.day_start_equity
            )
            peak = max(prior.session_peak_equity, day_start, equity)
            base_mode = prior.mode
            provisional = prior.day_start_provisional and gap

        computed, cause = self._target_mode(
            equity, day_start=day_start, peak=peak, forced_reason=forced_reason
        )
        next_mode = computed if _MODE_RANK[computed] > _MODE_RANK[base_mode] else base_mode
        # A tick older than the stored state still applies its mode, but must not pull the
        # stored time back: across New York midnight the next tick would then look like a new
        # day and clear a halt.
        updated_at = at if prior is None else max(at, prior.updated_at)
        halted_at = None
        if next_mode is PortfolioRiskMode.HALTED:
            halted_at = (
                prior.halted_at or updated_at
                if prior is not None and base_mode is PortfolioRiskMode.HALTED
                else updated_at
            )
        snapshot = RiskStateSnapshot(
            mode=next_mode,
            day_start_equity=day_start,
            session_peak_equity=peak,
            updated_at=updated_at,
            halted_at=halted_at,
            day_start_provisional=provisional,
        )
        reason = cause if next_mode is not base_mode else None
        if reason is None:
            if prior is None:
                reason = "initial"
            elif rollover:
                reason = "session_rollover"
            elif baseline_reconciled:
                reason = "baseline_reconciled"
        self._save_mode(snapshot, inputs, equity, prior, reason)

        trigger: PendingTrigger | None = None
        if base_mode is PortfolioRiskMode.NORMAL and next_mode is PortfolioRiskMode.DEFENSIVE:
            day_ret = (equity - day_start) / day_start
            dd = (equity - peak) / peak
            trigger = self._store.add_trigger(
                PendingTrigger(
                    type=TriggerType.RISK_REVIEW,
                    ts=at,
                    details={"day_return": round(day_ret, 4), "drawdown": round(dd, 4)},
                )
            )
            logger.warning(
                "entered DEFENSIVE risk mode (day %.2f%%, dd %.2f%%)", day_ret * 100, dd * 100
            )
        elif base_mode is not PortfolioRiskMode.HALTED and next_mode is PortfolioRiskMode.HALTED:
            logger.error("entered HALTED risk mode (%s) at equity %.2f", reason, equity)
        return snapshot, trigger

    def _save_mode(
        self,
        state: RiskStateSnapshot,
        inputs: RiskInputs,
        equity: float,
        prior: RiskStateSnapshot | None,
        reason: RiskTransitionReason | None,
    ) -> None:
        if reason is None:
            self._store.save_risk_state(state)
            return
        cash = inputs.cash
        assert cash is not None
        held_receipts = [inputs.quote_receipts.get(p.symbol) for p in inputs.positions if p.qty]
        transition = RiskTransition(
            at=state.updated_at,
            previous_mode=prior.mode if prior is not None else None,
            mode=state.mode,
            reason=reason,
            equity=equity,
            day_start_equity=state.day_start_equity,
            session_peak_equity=state.session_peak_equity,
            broker_equity=cash.total_assets,
            broker_market_value=cash.market_value,
            position_market_value=sum(p.market_value for p in inputs.positions),
            account_received_at=inputs.account_received_at,
            cash_received_at=inputs.cash_received_at,
            oldest_held_quote_at=min((t for t in held_receipts if t is not None), default=None),
            missing_held_quotes=held_receipts.count(None),
            day_start_provisional=state.day_start_provisional,
        )
        self._store.save_risk_state(state, transition=transition)

    def reset_risk_mode(self, *, at: datetime) -> RiskStateSnapshot:
        """Owner reset back to NORMAL, anchored to current live equity."""
        with self._mode_lock:
            inputs = self._store.risk_inputs()
            cash = inputs.cash
            if cash is None:
                raise RuntimeError("cannot reset risk mode before cash is loaded into StateStore")
            quotes = {q.symbol: q for q in inputs.quotes}
            equity = mark_equity(cash, inputs.positions, quotes)
            snapshot = RiskStateSnapshot(
                mode=PortfolioRiskMode.NORMAL,
                day_start_equity=equity,
                session_peak_equity=equity,
                updated_at=at,
            )
            self._save_mode(snapshot, inputs, equity, self._store.risk_state(), "owner_reset")
        return snapshot

    def evaluate_plan(
        self,
        update: PlanUpdate,
        *,
        tradable_symbols: Collection[str],
        at: datetime,
        bypass_min_hold: bool = False,
        originating_run_id: int | None = None,
    ) -> PlanEvaluation:
        """Check `update` against portfolio risk rules; clamp weights/stops or reject.

        `originating_run_id` is stored on the saved plan with the engine's adjustments, so
        every order can be traced back to the agent run that proposed it.
        """
        if update.symbol not in tradable_symbols:
            return _reject(f"{update.symbol} is not on the active watchlist or holdings")
        inputs = self._store.risk_inputs()
        cash = inputs.cash
        if cash is None:
            return _reject("account cash is not loaded")

        quotes = {q.symbol: q for q in inputs.quotes}
        positions = inputs.positions
        equity = mark_equity(cash, positions, quotes)
        if equity <= 0:
            return _reject(f"non-positive portfolio equity {equity:.2f}")

        risk_state = self._store.risk_state()
        mode = risk_state.mode if risk_state is not None else PortfolioRiskMode.NORMAL
        if mode is PortfolioRiskMode.HALTED:
            return _reject("portfolio is HALTED; new agent plans are rejected")

        held = next((p for p in positions if p.symbol == update.symbol), None)
        quote = quotes.get(update.symbol)
        current_weight = _position_weight(held, quote, equity)
        prior_plan = self._store.plan(update.symbol)

        if update.stance is PlanStance.KEEP:
            return self._approve_keep(
                update,
                held=held,
                quote=quote,
                prior=prior_plan,
                current_weight=current_weight,
                at=at,
                originating_run_id=originating_run_id,
            )
        if update.stance is PlanStance.EXIT:
            hold_err = self._check_min_hold(
                update.symbol, held=held, mode=mode, at=at, bypass=bypass_min_hold
            )
            if hold_err is not None:
                return _reject(hold_err)
            if (
                prior_plan is not None
                and prior_plan.stance is PlanStance.EXIT
                and _URGENCY_RANK[update.urgency] <= _URGENCY_RANK[prior_plan.urgency]
            ):
                # Already exiting at least this urgently: keep the plan so its working order,
                # attempt count and escalation carry on instead of restarting from scratch.
                return PlanEvaluation(verdict=PlanVerdict.APPROVED, plan=prior_plan)
            saved = self._store.save_plan(
                update,
                approved_weight=0.0,
                updated_at=at,
                config_hash=self._config.config_hash(),
                originating_run_id=originating_run_id,
            )
            return PlanEvaluation(verdict=PlanVerdict.APPROVED, plan=saved)

        return self._evaluate_target(
            update,
            mode=mode,
            equity=equity,
            positions=positions,
            quotes=quotes,
            held=held,
            quote=quote,
            prior_plan=prior_plan,
            current_weight=current_weight,
            freshness=InputFreshness.from_inputs(inputs, self._config, at=at),
            bypass_min_hold=bypass_min_hold,
            originating_run_id=originating_run_id,
        )

    def _approve_keep(
        self,
        update: PlanUpdate,
        *,
        held: Position | None,
        quote: Quote | None,
        prior: SymbolPlan | None,
        current_weight: float,
        at: datetime,
        originating_run_id: int | None,
    ) -> PlanEvaluation:
        adjustments: list[str] = []
        stop = update.stop_price
        if stop is not None and quote is not None and stop >= quote.last_price:
            return _reject(f"KEEP stop_price {stop} must be below last_price {quote.last_price}")
        if stop is None and held is not None and held.qty > 0 and prior and prior.stop_price:
            stop = prior.stop_price
            adjustments.append(f"carried forward stop_price {stop}")
        tp = update.take_profit_price
        if (
            self._config.min_stop_tighten_profit_pct is not None
            and held is not None
            and held.qty > 0
            and held.avg_cost > 0
            and quote is not None
            and quote.last_price > 0
            and prior is not None
        ):
            unrealized_pct = (quote.last_price - held.avg_cost) / held.avg_cost
            if (
                stop is not None
                and prior.stop_price is not None
                and stop > prior.stop_price
                and prior.stop_price < quote.last_price
                and unrealized_pct < self._config.min_stop_tighten_profit_pct
                and (quote.last_price - stop) / quote.last_price < self._config.min_stop_buffer_pct
            ):
                stop = prior.stop_price
                adjustments.append(
                    f"preserved stop_price {prior.stop_price} "
                    f"(tightening inside {self._config.min_stop_buffer_pct * 100:.1f}% buffer "
                    f"while uPnL < +{self._config.min_stop_tighten_profit_pct * 100:.1f}%)"
                )
            if (
                tp is not None
                and prior.take_profit_price is not None
                and tp < prior.take_profit_price
                and (tp - held.avg_cost) / held.avg_cost < self._config.min_stop_tighten_profit_pct
            ):
                tp = prior.take_profit_price
                adjustments.append(
                    f"preserved take_profit_price {prior.take_profit_price} "
                    f"(lowering below +{self._config.min_stop_tighten_profit_pct * 100:.1f}% "
                    "above cost)"
                )

        hold_overnight = self._enforce_overnight_cushion(
            update.hold_overnight,
            held=held,
            quote=quote,
            effective_weight=current_weight,
            adjustments=adjustments,
        )
        effective = update.model_copy(
            update={"stop_price": stop, "take_profit_price": tp, "hold_overnight": hold_overnight}
        )
        saved = self._store.save_plan(
            effective,
            approved_weight=None,
            updated_at=at,
            config_hash=self._config.config_hash(),
            originating_run_id=originating_run_id,
            adjustments=adjustments,
        )
        return PlanEvaluation(
            verdict=PlanVerdict.APPROVED, plan=saved, adjustments=tuple(adjustments)
        )

    def _evaluate_target(
        self,
        update: PlanUpdate,
        *,
        mode: PortfolioRiskMode,
        equity: float,
        positions: Sequence[Position],
        quotes: Mapping[str, Quote],
        held: Position | None,
        quote: Quote | None,
        prior_plan: SymbolPlan | None,
        current_weight: float,
        freshness: InputFreshness,
        bypass_min_hold: bool,
        originating_run_id: int | None,
    ) -> PlanEvaluation:
        at = freshness.at
        assert update.target_weight is not None and update.stop_price is not None
        if quote is None or quote.last_price <= 0:
            return _reject(f"missing live quote for {update.symbol}")
        if update.stop_price >= quote.last_price:
            return _reject(
                f"stop_price {update.stop_price} must be below last_price {quote.last_price}"
            )
        if mode is PortfolioRiskMode.DEFENSIVE and update.target_weight > current_weight:
            return _reject(
                f"DEFENSIVE blocks increasing {update.symbol} above {current_weight:.3f}"
            )
        if (
            update.target_weight > current_weight
            and (block := freshness.risk_increase_block(update.symbol)) is not None
        ):
            return _reject(block)
        is_new_entry = (
            current_weight <= 0.0
            and update.target_weight > 0.0
            and not (
                prior_plan is not None
                and prior_plan.stance is PlanStance.TARGET
                and (prior_plan.approved_weight or 0.0) > 0.0
            )
        )
        if (
            is_new_entry
            and (pace_err := self._check_entry_pace(update.symbol, positions=positions, at=at))
            is not None
        ):
            return _reject(pace_err)
        if (
            is_new_entry
            and (cooldown_err := self._check_reentry_cooldown(update.symbol, at=at)) is not None
        ):
            return _reject(cooldown_err)

        adjustments: list[str] = []
        requested = self._clamp_extended_weight(
            update.target_weight,
            quote=quote,
            current_weight=current_weight,
            adjustments=adjustments,
        )
        if requested is None:
            return _reject("extended move cap blocks adding above current weight")
        approved_weight = self._clamp_weight(
            update.symbol,
            requested=requested,
            positions=positions,
            quotes=quotes,
            equity=equity,
            adjustments=adjustments,
        )
        if approved_weight <= 0.0 and current_weight <= 0.0:
            return _reject("no remaining gross exposure budget")

        delta_weight = approved_weight - current_weight
        if 0.0 < delta_weight < self._config.no_trade_band_weight:
            return _reject(
                f"weight increase +{delta_weight * 100:.2f}% is inside the "
                f"{self._config.no_trade_band_weight * 100:.2f}% no-trade band"
            )
        if delta_weight < 0.0:
            hold_err = self._check_min_hold(
                update.symbol, held=held, mode=mode, at=at, bypass=bypass_min_hold
            )
            if hold_err is not None:
                return _reject(hold_err)

        stop_price = _clamp_stop_price(
            update.stop_price,
            last_price=quote.last_price,
            limit_band=update.limit_band,
            max_distance_pct=self._config.max_stop_distance_pct,
            adjustments=adjustments,
        )
        hold_overnight = self._enforce_overnight_cushion(
            update.hold_overnight,
            held=held,
            quote=quote,
            effective_weight=approved_weight,
            adjustments=adjustments,
        )
        effective = update.model_copy(
            update={"stop_price": stop_price, "hold_overnight": hold_overnight}
        )
        saved = self._store.save_plan(
            effective,
            approved_weight=approved_weight,
            updated_at=at,
            config_hash=self._config.config_hash(),
            originating_run_id=originating_run_id,
            adjustments=adjustments,
        )
        return PlanEvaluation(
            verdict=PlanVerdict.APPROVED, plan=saved, adjustments=tuple(adjustments)
        )

    def _clamp_extended_weight(
        self,
        requested: float,
        *,
        quote: Quote,
        current_weight: float,
        adjustments: list[str],
    ) -> float | None:
        if requested <= current_weight:
            return requested
        day_limit = self._config.max_extended_day_gain_pct
        day_extended = (
            day_limit is not None
            and quote.prev_close > 0
            and (quote.last_price - quote.prev_close) / quote.prev_close > day_limit
        )
        intraday_limit = self._config.max_extended_intraday_gain_pct
        intraday_extended = (
            intraday_limit is not None
            and quote.open > 0
            and (quote.last_price - quote.open) / quote.open > intraday_limit
        )
        if not (day_extended or intraday_extended):
            return requested
        cap = max(current_weight, self._config.extended_entry_max_weight)
        if cap <= current_weight:
            return None
        if requested > cap:
            adjustments.append(f"clamped weight {requested:.3f} -> {cap:.3f} (extended move cap)")
            return cap
        return requested

    def overnight_cushion_failure(
        self,
        *,
        held: Position | None,
        quote: Quote | None,
        effective_weight: float,
    ) -> str | None:
        """Return a violation message if an overnight holding lacks the profit cushion."""
        min_profit = self._config.min_overnight_profit_pct
        if (
            min_profit is None
            or held is None
            or held.qty <= 0
            or held.avg_cost <= 0
            or quote is None
            or quote.last_price <= 0
        ):
            return None
        unrealized_pct = (quote.last_price - held.avg_cost) / held.avg_cost
        if (
            unrealized_pct < min_profit
            and effective_weight > self._config.overnight_unprofitable_max_weight
        ):
            return f"uPnL {unrealized_pct * 100:+.2f}% < {min_profit * 100:.1f}% cushion"
        return None

    def overnight_cushion_violation(
        self,
        symbol: str,
        *,
        positions: Sequence[Position],
        quotes: Mapping[str, Quote],
        cash: CashBalance | None,
    ) -> str | None:
        """Check overnight cushion for a currently held `symbol` against live marks."""
        if cash is None:
            return None
        held = next((p for p in positions if p.symbol == symbol), None)
        if held is None or held.qty <= 0:
            return None
        equity = mark_equity(cash, positions, quotes)
        weight = _position_weight(held, quotes.get(symbol), equity)
        return self.overnight_cushion_failure(
            held=held, quote=quotes.get(symbol), effective_weight=weight
        )

    def _enforce_overnight_cushion(
        self,
        hold_overnight: bool,
        *,
        held: Position | None,
        quote: Quote | None,
        effective_weight: float,
        adjustments: list[str],
    ) -> bool:
        if not hold_overnight:
            return False
        violation = self.overnight_cushion_failure(
            held=held, quote=quote, effective_weight=effective_weight
        )
        if violation is not None:
            adjustments.append(f"cleared hold_overnight ({violation})")
            return False
        return True

    def _check_reentry_cooldown(self, symbol: str, *, at: datetime) -> str | None:
        cooldown = self._config.reentry_cooldown_minutes
        if cooldown is None or cooldown <= 0:
            return None
        last_sell = max(
            (
                f.ts
                for f in self._store.fills()
                if f.symbol == symbol and f.side is OrderSide.SELL and f.ts <= at
            ),
            default=None,
        )
        if last_sell is None:
            return None
        elapsed = at - last_sell
        required = timedelta(minutes=cooldown)
        if elapsed < required:
            mins = elapsed.total_seconds() / 60
            return f"{symbol} exited {mins:.1f}m ago < {cooldown}m re-entry cooldown"
        return None

    def _clamp_weight(
        self,
        symbol: str,
        *,
        requested: float,
        positions: Sequence[Position],
        quotes: Mapping[str, Quote],
        equity: float,
        adjustments: list[str],
    ) -> float:
        weight = requested
        if weight > self._config.max_symbol_weight:
            adjustments.append(
                f"clamped weight {weight:.3f} -> {self._config.max_symbol_weight:.3f} (symbol cap)"
            )
            weight = self._config.max_symbol_weight
        other_committed = self._committed_other_exposure(symbol, positions, quotes, equity)
        remaining_gross = max(0.0, round(self._config.max_gross_exposure - other_committed, 6))
        if weight > remaining_gross:
            adjustments.append(
                f"clamped weight {weight:.3f} -> {remaining_gross:.3f} (gross exposure cap)"
            )
            weight = remaining_gross
        return weight

    def _committed_other_exposure(
        self,
        symbol: str,
        positions: Sequence[Position],
        quotes: Mapping[str, Quote],
        equity: float,
    ) -> float:
        pos_by_sym = {p.symbol: p for p in positions}
        plan_by_sym = {p.symbol: p for p in self._store.plans()}
        other_symbols = (set(pos_by_sym) | set(plan_by_sym)) - {symbol}
        total = 0.0
        for other in other_symbols:
            actual = _position_weight(pos_by_sym.get(other), quotes.get(other), equity)
            plan = plan_by_sym.get(other)
            planned = plan.approved_weight if plan and plan.approved_weight is not None else 0.0
            total += max(actual, planned)
        return total

    def _check_min_hold(
        self,
        symbol: str,
        *,
        held: Position | None,
        mode: PortfolioRiskMode,
        at: datetime,
        bypass: bool,
    ) -> str | None:
        if bypass or mode is not PortfolioRiskMode.NORMAL or held is None or held.qty <= 0:
            return None
        if self._config.min_hold_minutes <= 0:
            return None
        last_buy = max(
            (f.ts for f in self._store.fills() if f.symbol == symbol and f.side is OrderSide.BUY),
            default=None,
        )
        if last_buy is None:
            return None
        elapsed = at - last_buy
        required = timedelta(minutes=self._config.min_hold_minutes)
        if elapsed < required:
            mins = elapsed.total_seconds() / 60
            return (
                f"{symbol} held {mins:.1f}m < {self._config.min_hold_minutes}m minimum hold period"
            )
        return None

    def _check_entry_pace(
        self,
        symbol: str,
        *,
        positions: Sequence[Position],
        at: datetime,
    ) -> str | None:
        limit = self._config.max_new_entries_per_window
        if limit is None:
            return None
        cutoff = at - timedelta(minutes=self._config.entry_pace_window_minutes)
        recent_count = _count_recent_new_entries(
            self._store.fills(),
            self._store.plans(),
            positions=positions,
            excluding_symbol=symbol,
            cutoff=cutoff,
            at=at,
        )
        if recent_count >= limit:
            return (
                f"entry pace limit: {recent_count} new entries in the last "
                f"{self._config.entry_pace_window_minutes}m (max {limit})"
            )
        return None

    def _target_mode(
        self,
        equity: float,
        *,
        day_start: float,
        peak: float,
        forced_reason: RiskTransitionReason | None,
    ) -> tuple[PortfolioRiskMode, RiskTransitionReason | None]:
        if forced_reason is not None:
            return PortfolioRiskMode.HALTED, forced_reason
        if self.kill_switch_tripped():
            return PortfolioRiskMode.HALTED, "kill_switch"
        day_loss = (day_start - equity) / day_start if day_start > 0 else 0.0
        drawdown = (peak - equity) / peak if peak > 0 else 0.0
        if day_loss >= self._config.halted_day_loss_pct:
            return PortfolioRiskMode.HALTED, "day_loss_limit"
        if day_loss >= self._config.defensive_day_loss_pct:
            return PortfolioRiskMode.DEFENSIVE, "day_loss_limit"
        if drawdown >= self._config.defensive_drawdown_pct:
            return PortfolioRiskMode.DEFENSIVE, "drawdown_limit"
        return PortfolioRiskMode.NORMAL, None


def _day_start_equity(
    cash: CashBalance,
    positions: Sequence[Position],
    quotes: Mapping[str, Quote],
    equity: float,
    at: datetime,
) -> float:
    """The equity a new day's P&L is measured from, on its first evaluation at `at`.

    During the session (the core was down at the open) the day runs from the prior close, not
    from now. Outside it the live mark is used: before the open a quote's prev_close can still
    be the close before last, and after the close the session is already over.
    """
    session = market_calendar.session_at(at)
    if session is None or not session.open <= at < session.close:
        return equity
    if unreconciled_market_value(cash, positions):
        return equity
    prior_mv = sum(_prior_close_value(p, quotes.get(p.symbol), session.day) for p in positions)
    return cash.total_assets + (prior_mv - cash.market_value)


def _prior_close_value(position: Position, quote: Quote | None, day: date) -> float:
    if quote is None:
        return position.market_value
    if quote.ts.astimezone(NEW_YORK).date() == day and quote.prev_close > 0:
        return position.qty * quote.prev_close
    # A quote not refreshed since an earlier session has a close no later than the prior one as
    # its last price (its prev_close is older still); a zero prev_close is unusable.
    return position.qty * quote.last_price


def _new_ny_session(previous: datetime, current: datetime) -> bool:
    return current.astimezone(NEW_YORK).date() > previous.astimezone(NEW_YORK).date()


def _position_weight(held: Position | None, quote: Quote | None, equity: float) -> float:
    if held is None or held.qty <= 0 or equity <= 0:
        return 0.0
    mv = held.qty * quote.last_price if quote is not None else held.market_value
    return max(0.0, mv / equity)


def _clamp_stop_price(
    stop_price: float,
    *,
    last_price: float,
    limit_band: tuple[float, float] | None,
    max_distance_pct: float,
    adjustments: list[str],
) -> float:
    stop_ref = min(last_price, limit_band[0]) if limit_band is not None else last_price
    min_stop = round(stop_ref * (1.0 - max_distance_pct), 2)
    if stop_price < min_stop:
        adjustments.append(f"tightened stop_price {stop_price} -> {min_stop}")
        return min_stop
    return stop_price


def _reject(reason: str) -> PlanEvaluation:
    return PlanEvaluation(verdict=PlanVerdict.REJECTED, plan=None, rejection_reason=reason)


def _count_recent_new_entries(
    fills: Sequence[Fill],
    plans: Sequence[SymbolPlan],
    *,
    positions: Sequence[Position],
    excluding_symbol: str,
    cutoff: datetime,
    at: datetime,
) -> int:
    """Count filled new positions and still-flat pending TARGET plans inside `(cutoff, at]`."""
    relevant_fills = sorted((f for f in fills if f.ts <= at), key=lambda f: f.ts)
    net_fills: dict[str, int] = {}
    for fill in relevant_fills:
        delta = fill.qty if fill.side is OrderSide.BUY else -fill.qty
        net_fills[fill.symbol] = net_fills.get(fill.symbol, 0) + delta

    # Positions opened before the recorded fill history (e.g. >1 day ago or seeded at start)
    # still have positive shares in `positions` without a prior recorded BUY fill.
    held_qty: dict[str, int] = {
        p.symbol: max(0, p.qty - net_fills.get(p.symbol, 0)) for p in positions if p.qty > 0
    }
    recent_filled_entries = 0
    for fill in relevant_fills:
        prev = held_qty.get(fill.symbol, 0)
        if fill.side is OrderSide.BUY:
            if prev <= 0 and fill.ts > cutoff:
                recent_filled_entries += 1
            held_qty[fill.symbol] = prev + fill.qty
        else:
            held_qty[fill.symbol] = max(0, prev - fill.qty)

    currently_held = {p.symbol for p in positions if p.qty > 0}
    pending_new_entries = sum(
        1
        for plan in plans
        if plan.symbol != excluding_symbol
        and plan.symbol not in currently_held
        and held_qty.get(plan.symbol, 0) <= 0
        and plan.stance is PlanStance.TARGET
        and (plan.approved_weight or 0.0) > 0.0
        and cutoff < plan.updated_at <= at
    )
    return recent_filled_entries + pending_new_entries
