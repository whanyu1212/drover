"""SQLite state store: the core's single source of truth and shared whiteboard (spec section 4).

One writer only: the core process owns the writable connection. The dashboard opens the file
with `read_only=True` (`?mode=ro`). The schema is versioned with `PRAGMA user_version` so new
tables arrive as append-only migrations.

Times are stored as UTC epoch microseconds and returned as UTC-aware datetimes.
"""

import hashlib
import json
import logging
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby
from pathlib import Path
from typing import Any, Literal, cast

from drover.core.market_calendar import NEW_YORK
from drover.core.models import (
    AccountObservation,
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    CoreRuntime,
    DashboardState,
    DecisionTurn,
    EquitySnapshot,
    ExecutionEvent,
    Fill,
    LaneActivity,
    Order,
    OrderEvent,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RankedCandidate,
    ReceivedBar,
    ReceivedQuote,
    RiskInputs,
    RiskStateSnapshot,
    RiskTransition,
    ScreenRecord,
    SessionActivity,
    SessionReport,
    SessionSummary,
    SymbolPlan,
    TriggerType,
    Urgency,
    WatchlistEntry,
    WatchlistRevision,
)

logger = logging.getLogger(__name__)

_MIGRATIONS: list[str] = [
    """
    CREATE TABLE bars (
        symbol TEXT NOT NULL,
        interval TEXT NOT NULL,
        end_us INTEGER NOT NULL,
        open REAL NOT NULL,
        high REAL NOT NULL,
        low REAL NOT NULL,
        close REAL NOT NULL,
        volume INTEGER NOT NULL,
        closed INTEGER NOT NULL,
        PRIMARY KEY (symbol, interval, end_us)
    );
    CREATE TABLE quotes (
        symbol TEXT PRIMARY KEY,
        last_price REAL NOT NULL,
        prev_close REAL NOT NULL,
        open REAL NOT NULL,
        high REAL NOT NULL,
        low REAL NOT NULL,
        volume INTEGER NOT NULL,
        ts_us INTEGER NOT NULL
    );
    CREATE TABLE positions (
        symbol TEXT PRIMARY KEY,
        qty INTEGER NOT NULL,
        avg_cost REAL NOT NULL,
        market_value REAL NOT NULL
    );
    CREATE TABLE cash (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        cash REAL NOT NULL,
        buying_power REAL NOT NULL,
        total_assets REAL NOT NULL,
        market_value REAL NOT NULL,
        ts_us INTEGER NOT NULL
    );
    CREATE TABLE equity_snapshots (
        ts_us INTEGER PRIMARY KEY,
        total_assets REAL NOT NULL,
        cash REAL NOT NULL,
        market_value REAL NOT NULL
    );
    CREATE TABLE orders (
        order_id TEXT PRIMARY KEY,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        limit_price REAL,
        status TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        filled_qty INTEGER NOT NULL,
        avg_fill_price REAL,
        ref TEXT NOT NULL,
        created_us INTEGER NOT NULL,
        updated_us INTEGER NOT NULL
    );
    CREATE INDEX orders_by_status ON orders (status);
    CREATE TABLE fills (
        order_id TEXT NOT NULL,
        cum_qty INTEGER NOT NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        price REAL NOT NULL,
        ts_us INTEGER NOT NULL,
        ref TEXT NOT NULL,
        PRIMARY KEY (order_id, cum_qty)
    );
    """,
    """
    CREATE TABLE sync_state (
        key TEXT PRIMARY KEY,
        ts_us INTEGER NOT NULL
    );
    """,
    """
    CREATE TABLE watchlist (
        symbol TEXT PRIMARY KEY,
        thesis TEXT NOT NULL,
        watch_levels_json TEXT NOT NULL,
        stop_price REAL,
        screen_score REAL NOT NULL,
        updated_us INTEGER NOT NULL
    );
    CREATE TABLE plan_history (
        plan_id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        stance TEXT NOT NULL,
        requested_weight REAL,
        approved_weight REAL,
        urgency TEXT NOT NULL,
        limit_low REAL,
        limit_high REAL,
        stop_price REAL,
        take_profit_price REAL,
        watch_levels_json TEXT NOT NULL,
        hold_overnight INTEGER NOT NULL,
        confidence REAL NOT NULL,
        thesis TEXT NOT NULL,
        invalidation TEXT NOT NULL,
        reason TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        updated_us INTEGER NOT NULL
    );
    CREATE INDEX plan_history_by_symbol ON plan_history (symbol, plan_id DESC);
    CREATE TABLE symbol_plans (
        symbol TEXT PRIMARY KEY,
        plan_id INTEGER NOT NULL REFERENCES plan_history (plan_id),
        stance TEXT NOT NULL,
        requested_weight REAL,
        approved_weight REAL,
        urgency TEXT NOT NULL,
        limit_low REAL,
        limit_high REAL,
        stop_price REAL,
        take_profit_price REAL,
        watch_levels_json TEXT NOT NULL,
        hold_overnight INTEGER NOT NULL,
        confidence REAL NOT NULL,
        thesis TEXT NOT NULL,
        invalidation TEXT NOT NULL,
        reason TEXT NOT NULL,
        config_hash TEXT NOT NULL,
        updated_us INTEGER NOT NULL
    );
    CREATE TABLE risk_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        mode TEXT NOT NULL,
        day_start_equity REAL NOT NULL,
        session_peak_equity REAL NOT NULL,
        updated_us INTEGER NOT NULL
    );
    CREATE TABLE triggers (
        trigger_id INTEGER PRIMARY KEY AUTOINCREMENT,
        type TEXT NOT NULL,
        symbol TEXT,
        ts_us INTEGER NOT NULL,
        details_json TEXT NOT NULL,
        consumed_by_run_id INTEGER
    );
    CREATE INDEX pending_triggers_idx ON triggers (consumed_by_run_id, symbol, ts_us);
    CREATE TABLE agent_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        lane INTEGER NOT NULL,
        role TEXT NOT NULL,
        symbols_json TEXT NOT NULL,
        prompt TEXT NOT NULL,
        tool_calls_json TEXT NOT NULL,
        accepted_count INTEGER NOT NULL,
        rejected_json TEXT NOT NULL,
        num_turns INTEGER,
        credits REAL,
        duration_s REAL NOT NULL,
        timed_out INTEGER NOT NULL,
        started_us INTEGER NOT NULL
    );
    """,
    """
    ALTER TABLE risk_state ADD COLUMN halted_us INTEGER;
    UPDATE risk_state SET halted_us = updated_us WHERE mode = 'HALTED';
    """,
    """
    CREATE TABLE core_runtime (
        id INTEGER PRIMARY KEY CHECK (id = 1), instance_id TEXT NOT NULL,
        started_us INTEGER NOT NULL, status TEXT NOT NULL, updated_us INTEGER NOT NULL
    );
    CREATE TABLE lane_activity (
        lane INTEGER PRIMARY KEY, operation TEXT NOT NULL, status TEXT NOT NULL,
        updated_us INTEGER NOT NULL, instance_id TEXT
    );
    CREATE TABLE execution_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, symbol TEXT NOT NULL,
        detail TEXT NOT NULL, order_id TEXT, ref TEXT, at_us INTEGER NOT NULL, resolved_us INTEGER
    );
    CREATE TABLE quote_receipts (symbol TEXT PRIMARY KEY, received_us INTEGER NOT NULL);
    """,
    # v6: provenance for audit, replay and attribution. Existing rows keep NULL / '[]'.
    # originating_run_id holds an agent_runs.run_id (NULL for core-written plans).
    """
    ALTER TABLE plan_history ADD COLUMN originating_run_id INTEGER;
    ALTER TABLE plan_history ADD COLUMN adjustments_json TEXT NOT NULL DEFAULT '[]';
    ALTER TABLE symbol_plans ADD COLUMN originating_run_id INTEGER;
    ALTER TABLE symbol_plans ADD COLUMN adjustments_json TEXT NOT NULL DEFAULT '[]';
    ALTER TABLE orders ADD COLUMN arrival_price REAL;
    ALTER TABLE equity_snapshots ADD COLUMN spy_price REAL;
    ALTER TABLE equity_snapshots ADD COLUMN risk_mode TEXT;
    ALTER TABLE agent_runs ADD COLUMN completed INTEGER NOT NULL DEFAULT 1;
    """,
    # v7: one end-of-session attribution report per New York session date.
    """
    CREATE TABLE session_reports (
        session_date TEXT PRIMARY KEY,
        report_version INTEGER NOT NULL,
        generated_us INTEGER NOT NULL,
        report_json TEXT NOT NULL
    );
    """,
    # v8: point-in-time recording for replay. History tables are append-only; existing rows
    # keep NULL in the new columns. account_binding holds a hash of the broker account ID.
    """
    CREATE TABLE quote_history (
        quote_id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        last_price REAL NOT NULL,
        prev_close REAL NOT NULL,
        open REAL NOT NULL,
        high REAL NOT NULL,
        low REAL NOT NULL,
        volume INTEGER NOT NULL,
        ts_us INTEGER NOT NULL,
        received_us INTEGER NOT NULL
    );
    CREATE INDEX quote_history_by_symbol ON quote_history (symbol, received_us);
    CREATE TABLE order_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT NOT NULL,
        status TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        filled_qty INTEGER NOT NULL,
        avg_fill_price REAL,
        broker_updated_us INTEGER NOT NULL,
        seen_us INTEGER NOT NULL,
        source TEXT NOT NULL
    );
    CREATE INDEX order_events_by_order ON order_events (order_id, event_id);
    CREATE TABLE bar_history (
        revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        interval TEXT NOT NULL,
        end_us INTEGER NOT NULL,
        open REAL NOT NULL,
        high REAL NOT NULL,
        low REAL NOT NULL,
        close REAL NOT NULL,
        volume INTEGER NOT NULL,
        closed INTEGER NOT NULL,
        received_us INTEGER NOT NULL
    );
    CREATE INDEX bar_history_by_bar ON bar_history (symbol, interval, end_us, revision_id);
    ALTER TABLE agent_runs ADD COLUMN model TEXT;
    ALTER TABLE agent_runs ADD COLUMN system_prompt_sha256 TEXT;
    ALTER TABLE agent_runs ADD COLUMN tools_sha256 TEXT;
    ALTER TABLE agent_runs ADD COLUMN sdk_version TEXT;
    CREATE TABLE screen_history (
        screen_id INTEGER PRIMARY KEY AUTOINCREMENT,
        phase TEXT NOT NULL,
        bootstrap INTEGER NOT NULL,
        at_us INTEGER NOT NULL,
        universe_count INTEGER NOT NULL,
        candidates_json TEXT NOT NULL
    );
    CREATE TABLE watchlist_history (
        revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
        updated_us INTEGER NOT NULL,
        source TEXT NOT NULL,
        screen_id INTEGER REFERENCES screen_history (screen_id),
        symbols_json TEXT NOT NULL,
        entries_json TEXT NOT NULL
    );
    ALTER TABLE equity_snapshots ADD COLUMN account_sync_age_s REAL;
    ALTER TABLE equity_snapshots ADD COLUMN spy_quote_age_s REAL;
    ALTER TABLE equity_snapshots ADD COLUMN max_position_quote_age_s REAL;
    ALTER TABLE equity_snapshots ADD COLUMN missing_position_quotes INTEGER;
    CREATE TABLE account_binding (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        account_sha256 TEXT NOT NULL,
        bound_us INTEGER NOT NULL
    );
    """,
    # v9: account publications retain cash and the entire position snapshot for replay.
    """
    CREATE TABLE account_history (
        observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        received_us INTEGER NOT NULL,
        complete INTEGER NOT NULL CHECK (complete IN (0, 1)),
        cash REAL NOT NULL,
        buying_power REAL NOT NULL,
        total_assets REAL NOT NULL,
        market_value REAL NOT NULL
    );
    CREATE INDEX account_history_by_receipt ON account_history (received_us, observation_id);
    CREATE TABLE account_position_history (
        observation_id INTEGER NOT NULL REFERENCES account_history (observation_id),
        symbol TEXT NOT NULL,
        qty INTEGER NOT NULL,
        avg_cost REAL NOT NULL,
        market_value REAL NOT NULL,
        PRIMARY KEY (observation_id, symbol)
    );
    """,
    # v10: structured Decision turns for replay; legacy and Shortlist runs remain NULL.
    "ALTER TABLE agent_runs ADD COLUMN decision_turn_json TEXT;",
    # v11: record portfolio risk transitions and their inputs from this migration onward.
    """
    ALTER TABLE risk_state ADD COLUMN day_start_provisional INTEGER NOT NULL DEFAULT 0;
    CREATE TABLE risk_transitions (
        transition_id INTEGER PRIMARY KEY,
        at_us INTEGER NOT NULL,
        previous_mode TEXT,
        mode TEXT NOT NULL,
        reason TEXT NOT NULL,
        equity REAL NOT NULL,
        day_start_equity REAL NOT NULL,
        session_peak_equity REAL NOT NULL,
        broker_equity REAL NOT NULL,
        broker_market_value REAL NOT NULL,
        position_market_value REAL NOT NULL,
        account_received_us INTEGER,
        cash_received_us INTEGER,
        oldest_held_quote_us INTEGER,
        missing_held_quotes INTEGER NOT NULL,
        day_start_provisional INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX risk_transitions_by_time ON risk_transitions (at_us, transition_id);
    """,
]

STATE_SCHEMA_VERSION = len(_MIGRATIONS)

_ORDER_SYNC_KEY = "orders"
_HEARTBEAT_KEY = "heartbeat"
_ACCOUNT_SYNC_KEY = "account_updated"
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_SESSION_KEY_PREFIX = "session:"
# Benchmark recorded on equity snapshots for attribution.
BENCHMARK_SYMBOL = "US.SPY"
_OPEN_STATUSES = (OrderStatus.SUBMITTED.value, OrderStatus.PARTIALLY_FILLED.value)
# Execution events that stay open until resolved and surface as dashboard issues meanwhile.
ALERT_KINDS = (
    "OUTCOME_UNKNOWN",
    "CANCEL_FAILED",
    "EXIT_BLOCKED",
    "STOP_UNPROTECTED",
    "AGENT_BUDGET_EXHAUSTED",
)
_ALERT_KIND_SQL = ", ".join("?" * len(ALERT_KINDS))


class AccountBindingError(RuntimeError):
    """The state database was created for a different broker account."""


def account_fingerprint(account_id: str) -> str:
    """A SHA-256 of the account ID, so the ID itself is never stored.

    It guards against opening the wrong file, not against disclosure: an account ID is a
    short number, so the hash is easy to reverse by enumeration.
    """
    return hashlib.sha256(f"drover-account:{account_id}".encode()).hexdigest()


def _us(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000)


def _dt(micros: int) -> datetime:
    return datetime.fromtimestamp(micros / 1_000_000, UTC)


def _exact_us(moment: datetime) -> int:
    # As-of comparisons must distinguish adjacent microseconds without float rounding.
    return (moment.astimezone(UTC) - _UTC_EPOCH) // timedelta(microseconds=1)


def _optional_us(moment: datetime | None) -> int | None:
    return None if moment is None else _exact_us(moment)


def _optional_dt(micros: int | None) -> datetime | None:
    return None if micros is None else _UTC_EPOCH + timedelta(microseconds=micros)


class StateStore:
    """Market data, account state, active SymbolPlans and audit history in one SQLite file."""

    def __init__(self, path: Path, *, read_only: bool = False, immutable: bool = False) -> None:
        """Open the state database.

        Args:
            path: the SQLite file.
            read_only: open with `?mode=ro`, without migrating.
            immutable: with `read_only`, read a standalone copy that no process is writing.
                A copied WAL database has no `-wal` or `-shm` file and a read-only
                connection cannot create them, so SQLite must be told to skip them.

        Raises:
            ValueError: `immutable` is set without `read_only`.
        """
        if immutable and not read_only:
            raise ValueError("an immutable state database must be opened read-only")
        self._path = path
        self._read_only = read_only
        self._lock = threading.RLock()
        if read_only:
            mode = "mode=ro&immutable=1" if immutable else "mode=ro"
            self._db = sqlite3.connect(
                f"{path.resolve().as_uri()}?{mode}", uri=True, check_same_thread=False
            )
            self._db.row_factory = sqlite3.Row
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        # The core process is the only writer and shares this connection across worker
        # threads (Lane 0 ingestion + Lane 1/2 agent reads), serialized via `self._lock`.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def schema_version(self) -> int:
        with self._lock:
            return int(self._db.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        with self._lock:
            version = self.schema_version
            if version > STATE_SCHEMA_VERSION:
                # Older code would write rows that no longer fit the newer columns.
                raise RuntimeError(
                    f"state database is schema v{version}, newer than this code's "
                    f"v{STATE_SCHEMA_VERSION}; run the matching Drover version"
                )
            for number, script in enumerate(_MIGRATIONS[version:], start=version + 1):
                # executescript commits first; the version bump is part of the same script.
                self._db.executescript(
                    f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;"
                )

    def bind_account(self, account_id: str, *, at: datetime) -> None:
        """Tie this database to one broker account, or refuse to run against another.

        An unbound database (new, or created before schema v8) is bound to the first account
        that opens it.

        Raises:
            AccountBindingError: The database is bound to a different account.
        """
        fingerprint = account_fingerprint(account_id)
        with self._transaction() as db:
            row = db.execute("SELECT account_sha256 FROM account_binding WHERE id=1").fetchone()
            if row is not None:
                if row["account_sha256"] != fingerprint:
                    raise AccountBindingError(
                        f"{self._path} belongs to account {row['account_sha256'][:12]}, "
                        f"not {fingerprint[:12]}; pass the matching --account or another --db"
                    )
                return
            db.execute("INSERT INTO account_binding VALUES (1, ?, ?)", (fingerprint, _us(at)))
            has_history = db.execute(
                "SELECT EXISTS (SELECT 1 FROM orders) OR EXISTS (SELECT 1 FROM equity_snapshots)"
            ).fetchone()[0]
        if has_history:
            logger.warning(
                "bound existing state database %s to account %s; it was unbound, so its "
                "history is assumed to belong to this account",
                self._path,
                fingerprint[:12],
            )
        else:
            logger.info("bound state database %s to account %s", self._path, fingerprint[:12])

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        with self._lock:
            if self._db.in_transaction:
                # Nested store operations participate in their caller's atomic publication.
                yield self._db
            else:
                with self._db:
                    self._db.execute("BEGIN")
                    yield self._db

    @contextmanager
    def read_snapshot(self) -> Generator[None]:
        """Pin one SQLite snapshot for reads made on this read-only store."""
        if not self._read_only:
            raise ValueError("read_snapshot requires a read-only state store")
        with self._transaction() as db:
            # BEGIN defers snapshot acquisition until the first database read.
            db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
            yield

    # Bars and quotes

    def upsert_bars(self, bars: Sequence[Bar], now: datetime) -> list[Bar]:
        """Store bars and return the ones that closed since they were last seen.

        A bar counts as closed once its end is at or before `now`. The newest bar may
        still be forming; it is stored and later overwritten until it closes. `now` is also
        the receipt time: every new or changed version is appended to `bar_history` with it,
        so pass the time the bars arrived.
        """
        newly_closed: list[Bar] = []
        with self._transaction() as db:
            for bar in bars:
                closed = bar.end <= now
                key = (bar.symbol, bar.interval.value, _us(bar.end))
                row = db.execute(
                    "SELECT open, high, low, close, volume, closed FROM bars "
                    "WHERE symbol=? AND interval=? AND end_us=?",
                    key,
                ).fetchone()
                if closed and (row is None or not row["closed"]):
                    newly_closed.append(bar)
                values = (bar.open, bar.high, bar.low, bar.close, bar.volume, int(closed))
                if row is not None and tuple(row) == values and _has_bar_history(db, key):
                    continue
                db.execute(
                    """INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)
                    ON CONFLICT (symbol, interval, end_us) DO UPDATE SET
                        open=excluded.open, high=excluded.high, low=excluded.low,
                        close=excluded.close, volume=excluded.volume, closed=excluded.closed""",
                    (*key, *values),
                )
                db.execute(
                    "INSERT INTO bar_history (symbol, interval, end_us, open, high, low, close, "
                    "volume, closed, received_us) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (*key, *values, _us(now)),
                )
        return newly_closed

    def bars(self, symbol: str, interval: BarInterval, limit: int) -> list[Bar]:
        """The latest `limit` bars for a symbol, oldest first."""
        with self._lock:
            rows = self._db.execute(
                """SELECT * FROM bars WHERE symbol=? AND interval=?
                ORDER BY end_us DESC LIMIT ?""",
                (symbol, interval.value, limit),
            ).fetchall()
        return [
            Bar(
                symbol=row["symbol"],
                interval=BarInterval(row["interval"]),
                end=_dt(row["end_us"]),
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
            )
            for row in reversed(rows)
        ]

    def bar_history(self, symbol: str, interval: BarInterval) -> list[ReceivedBar]:
        """Every version of each bar as received, including forming ones, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM bar_history WHERE symbol=? AND interval=? ORDER BY revision_id",
                (symbol, interval.value),
            ).fetchall()
        return [
            ReceivedBar(
                bar=Bar(
                    symbol=row["symbol"],
                    interval=BarInterval(row["interval"]),
                    end=_dt(row["end_us"]),
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                ),
                closed=bool(row["closed"]),
                received_at=_dt(row["received_us"]),
            )
            for row in rows
        ]

    def latest_bar_received_at(
        self, symbol: str, interval: BarInterval, end: datetime
    ) -> datetime | None:
        """When `bar_history` last recorded a version of `(symbol, interval, end)`."""
        with self._lock:
            row = self._db.execute(
                "SELECT received_us FROM bar_history "
                "WHERE symbol=? AND interval=? AND end_us=? "
                "ORDER BY revision_id DESC LIMIT 1",
                (symbol, interval.value, _us(end)),
            ).fetchone()
        return _dt(row["received_us"]) if row is not None else None

    def upsert_quotes(
        self, quotes: Sequence[Quote], *, received_at: datetime | None = None
    ) -> None:
        with self._transaction() as db:
            db.executemany(
                "INSERT OR REPLACE INTO quotes VALUES (?,?,?,?,?,?,?,?)",
                [
                    (
                        q.symbol,
                        q.last_price,
                        q.prev_close,
                        q.open,
                        q.high,
                        q.low,
                        q.volume,
                        _us(q.ts),
                    )
                    for q in quotes
                ],
            )

            if received_at is not None:
                db.executemany(
                    "INSERT OR REPLACE INTO quote_receipts VALUES (?,?)",
                    [(quote.symbol, _us(received_at)) for quote in quotes],
                )
                db.executemany(
                    "INSERT INTO quote_history (symbol, last_price, prev_close, open, high, low, "
                    "volume, ts_us, received_us) VALUES (?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            q.symbol,
                            q.last_price,
                            q.prev_close,
                            q.open,
                            q.high,
                            q.low,
                            q.volume,
                            _us(q.ts),
                            _us(received_at),
                        )
                        for q in quotes
                    ],
                )
                self._save_sync_time("quotes_received", received_at)

    def quote_history(
        self,
        symbol: str | None = None,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[ReceivedQuote]:
        """Read quotes in insertion order within the half-open receipt window."""
        query = "SELECT * FROM quote_history"
        conditions: list[str] = []
        params: list[str | int] = []
        if symbol is not None:
            conditions.append("symbol=?")
            params.append(symbol)
        if since is not None:
            conditions.append("received_us >= ?")
            params.append(_us(since))
        if until is not None:
            conditions.append("received_us < ?")
            params.append(_us(until))
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        with self._lock:
            rows = self._db.execute(f"{query} ORDER BY quote_id", params).fetchall()
        return [
            ReceivedQuote(quote=_row_to_quote(row), received_at=_dt(row["received_us"]))
            for row in rows
        ]

    def quote(self, symbol: str) -> Quote | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM quotes WHERE symbol=?", (symbol,)).fetchone()
        return _row_to_quote(row) if row is not None else None

    def quotes(self, symbols: Sequence[str] | None = None, *, limit: int = -1) -> list[Quote]:
        with self._lock:
            if symbols is None:
                rows = self._db.execute(
                    "SELECT * FROM quotes ORDER BY symbol LIMIT ?", (limit,)
                ).fetchall()
            elif not symbols:
                return []
            else:
                placeholders = ",".join("?" for _ in symbols)
                rows = self._db.execute(
                    f"SELECT * FROM quotes WHERE symbol IN ({placeholders}) ORDER BY symbol",
                    tuple(symbols),
                ).fetchall()
        return [_row_to_quote(row) for row in rows]

    # Account

    def publish_account(
        self,
        orders: Sequence[Order],
        positions: Sequence[Position],
        cash: CashBalance,
        *,
        at: datetime,
        snapshot: bool = False,
        equity_every: timedelta | None = None,
        complete: bool = True,
    ) -> list[Fill]:
        """Publish a broker refresh and its receipt history atomically.

        Pass `complete=False` when `orders` covers only a recent window: the refresh is still
        applied, but it does not count as a full account sync for freshness checks.
        """
        with self._transaction() as db:
            had_prior_account = (
                db.execute("SELECT 1 FROM sync_state WHERE key=?", (_ACCOUNT_SYNC_KEY,)).fetchone()
                is not None
            )
            old_positions = {
                row["symbol"]: int(row["qty"])
                for row in db.execute("SELECT symbol, qty FROM positions").fetchall()
            }
            old_orders = _snapshot_orders_for_reconcile(db, orders)
            fills = self.apply_orders(orders, synced_at=at)
            self.replace_positions(positions)
            if had_prior_account:
                new_positions = {p.symbol: p.qty for p in positions}
                _reconcile_partial_cancels(
                    db,
                    orders,
                    old_positions,
                    new_positions,
                    old_orders,
                    fills,
                    at=at,
                )
            last = self.last_equity_time()
            due = equity_every is not None and (last is None or at - last >= equity_every)
            if complete:
                # Saved first so a snapshot taken from this refresh records a sync age of 0.
                self._save_sync_time(_ACCOUNT_SYNC_KEY, at)
            self.save_cash(cash, at, snapshot=snapshot or bool(fills) or due)
            for order in orders:
                self._db.execute(
                    "UPDATE execution_events SET resolved_us=? WHERE kind='OUTCOME_UNKNOWN' "
                    "AND ref=? AND resolved_us IS NULL",
                    (_us(at), order.ref),
                )
                if order.status in (OrderStatus.FILLED, OrderStatus.CANCELLED):
                    self._db.execute(
                        "UPDATE execution_events SET resolved_us=? WHERE kind='CANCEL_FAILED' "
                        "AND order_id=? AND resolved_us IS NULL",
                        (_us(at), order.order_id),
                    )
            _append_account_observation(db, received_at=at, complete=complete)
        return fills

    def account_history(
        self,
        *,
        as_of: datetime,
        since: datetime | None = None,
        limit: int = -1,
    ) -> list[AccountObservation]:
        """Read the latest observations inside inclusive bounds, oldest first.

        The default limit of -1 includes every observation inside the window.
        """
        if as_of.utcoffset() is None:
            raise ValueError("account history cutoff must be timezone-aware")
        lower_bound = ""
        params = (_exact_us(as_of),)
        if since is not None:
            if since.utcoffset() is None:
                raise ValueError("account history start must be timezone-aware")
            lower_bound = "AND received_us >= ? "
            params += (_exact_us(since),)
        with self._lock:
            rows: list[sqlite3.Row] = self._db.execute(
                "WITH receipts AS (SELECT * FROM account_history WHERE received_us <= ? "
                f"{lower_bound}ORDER BY received_us DESC, observation_id DESC LIMIT ?) "
                "SELECT h.*, p.symbol, p.qty, p.avg_cost, p.market_value AS position_market_value "
                "FROM receipts AS h LEFT JOIN account_position_history AS p USING (observation_id) "
                "ORDER BY h.received_us, h.observation_id, p.symbol",
                (*params, limit),
            ).fetchall()
        observations: list[AccountObservation] = []
        for observation_id, grouped_rows in groupby(rows, key=lambda row: row["observation_id"]):
            batch = list(grouped_rows)
            receipt = batch[0]
            observations.append(
                AccountObservation(
                    observation_id=observation_id,
                    received_at=_UTC_EPOCH + timedelta(microseconds=receipt["received_us"]),
                    complete=bool(receipt["complete"]),
                    cash=_row_to_cash(receipt),
                    positions=tuple(
                        Position(
                            symbol=row["symbol"],
                            qty=row["qty"],
                            avg_cost=row["avg_cost"],
                            market_value=row["position_market_value"],
                        )
                        for row in batch
                        if row["symbol"] is not None
                    ),
                )
            )
        return observations

    def replace_positions(self, positions: Sequence[Position]) -> None:
        """Replace the whole position snapshot: the broker is the truth."""
        with self._transaction() as db:
            db.execute("DELETE FROM positions")
            db.executemany(
                "INSERT INTO positions VALUES (?,?,?,?)",
                [(p.symbol, p.qty, p.avg_cost, p.market_value) for p in positions],
            )

    def positions(self, *, limit: int = -1) -> list[Position]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM positions ORDER BY symbol LIMIT ?", (limit,)
            ).fetchall()
        return [
            Position(
                symbol=row["symbol"],
                qty=row["qty"],
                avg_cost=row["avg_cost"],
                market_value=row["market_value"],
            )
            for row in rows
        ]

    def active_trigger_symbols(self, *, include_target_plans: bool = False) -> set[str]:
        """Atomically read symbols with active holdings, open orders, or target plans."""
        with self._lock:
            symbols = {
                row["symbol"]
                for row in self._db.execute("SELECT symbol FROM positions WHERE qty > 0").fetchall()
            }
            symbols.update(
                row["symbol"]
                for row in self._db.execute(
                    "SELECT DISTINCT symbol FROM orders WHERE status IN (?, ?)",
                    _OPEN_STATUSES,
                ).fetchall()
            )
            if include_target_plans:
                symbols.update(
                    row["symbol"]
                    for row in self._db.execute(
                        "SELECT symbol FROM symbol_plans WHERE stance=? AND approved_weight > 0",
                        (PlanStance.TARGET.value,),
                    ).fetchall()
                )
        return symbols

    def save_cash(self, cash: CashBalance, at: datetime, *, snapshot: bool) -> None:
        """Store the latest balance; with `snapshot`, also add it to the equity curve."""
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO cash VALUES (1,?,?,?,?,?)",
                (cash.cash, cash.buying_power, cash.total_assets, cash.market_value, _us(at)),
            )
            if snapshot:
                spy = db.execute(
                    "SELECT last_price FROM quotes WHERE symbol=?", (BENCHMARK_SYMBOL,)
                ).fetchone()
                risk = db.execute("SELECT mode FROM risk_state WHERE id=1").fetchone()
                quality = _snapshot_quality(db, at)
                db.execute(
                    "INSERT OR REPLACE INTO equity_snapshots "
                    "(ts_us, total_assets, cash, market_value, spy_price, risk_mode, "
                    "account_sync_age_s, spy_quote_age_s, max_position_quote_age_s, "
                    "missing_position_quotes) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        _us(at),
                        cash.total_assets,
                        cash.cash,
                        cash.market_value,
                        spy["last_price"] if spy is not None else None,
                        risk["mode"] if risk is not None else None,
                        *quality,
                    ),
                )

    def last_equity_time(self) -> datetime | None:
        with self._lock:
            row = self._db.execute("SELECT MAX(ts_us) FROM equity_snapshots").fetchone()
        return _dt(row[0]) if row[0] is not None else None

    def cash(self) -> CashBalance | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM cash WHERE id=1").fetchone()
        return _row_to_cash(row) if row is not None else None

    def equity_points(self) -> list[tuple[datetime, float]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT ts_us, total_assets FROM equity_snapshots ORDER BY ts_us"
            ).fetchall()
        return [(_dt(row["ts_us"]), row["total_assets"]) for row in rows]

    # Orders and fills

    def apply_orders(self, orders: Sequence[Order], *, synced_at: datetime) -> list[Fill]:
        """Store the broker's view of orders and return fills not recorded before.

        A fill is the increase in an order's filled quantity over what the store last
        held, keyed on (order id, cumulative quantity), so a restart neither repeats nor
        loses one. `synced_at` is when the broker was asked; it is saved in the same
        transaction, so the next sync can reach back over any gap.
        """
        fills: list[Fill] = []
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO sync_state VALUES (?, ?)",
                (_ORDER_SYNC_KEY, _us(synced_at)),
            )
            for order in orders:
                row = db.execute(
                    "SELECT qty, status, status_code, filled_qty, avg_fill_price "
                    "FROM orders WHERE order_id=?",
                    (order.order_id,),
                ).fetchone()
                if (
                    row is not None
                    and order.status is OrderStatus.CANCELLED
                    and row["filled_qty"] > 0
                    and row["filled_qty"] >= order.filled_qty
                    and order.qty < row["qty"]
                ):
                    order = order.model_copy(
                        update={
                            "qty": row["qty"],
                            "filled_qty": row["filled_qty"],
                            "avg_fill_price": (
                                row["avg_fill_price"]
                                if row["filled_qty"] > order.filled_qty
                                or order.avg_fill_price is None
                                else order.avg_fill_price
                            ),
                        }
                    )
                if (
                    row is None
                    or row["status"] != order.status.value
                    or row["status_code"] != order.status_code
                    or row["filled_qty"] != order.filled_qty
                ):
                    _insert_order_event(db, order, seen_at=synced_at, source="sync")
                old_qty = row["filled_qty"] if row else 0
                old_avg = row["avg_fill_price"] if row and row["avg_fill_price"] else 0.0
                fill = _new_fill(order, old_qty, old_avg)
                if fill is not None:
                    inserted = db.execute(
                        "INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?)",
                        (
                            fill.order_id,
                            order.filled_qty,
                            fill.symbol,
                            fill.side.value,
                            fill.qty,
                            fill.price,
                            _us(fill.ts),
                            fill.ref,
                        ),
                    ).rowcount
                    if inserted:
                        fills.append(fill)
                # The broker's view replaces every column except Drover's own arrival price.
                db.execute(
                    f"INSERT INTO orders ({_ORDER_COLUMNS}) VALUES ({_ORDER_PLACEHOLDERS}) "
                    "ON CONFLICT (order_id) DO UPDATE SET "
                    + ", ".join(f"{c}=excluded.{c}" for c in _ORDER_BROKER_COLUMNS[1:])
                    + ", arrival_price=COALESCE(excluded.arrival_price, orders.arrival_price)",
                    _order_tuple(order),
                )
        return fills

    def record_submitted_order(self, order: Order, *, seen_at: datetime) -> None:
        """Record a newly placed order immediately so convergence sees it before the next sync.

        `seen_at` is when the broker acknowledged the placement, for `order_events`.
        """
        with self._transaction() as db:
            inserted = db.execute(
                f"INSERT OR IGNORE INTO orders ({_ORDER_COLUMNS}) VALUES ({_ORDER_PLACEHOLDERS})",
                _order_tuple(order),
            ).rowcount
            # A sync that already stored the order also recorded its first state.
            if inserted:
                _insert_order_event(db, order, seen_at=seen_at, source="submitted")

    def set_arrival_price(self, ref: str, price: float) -> bool:
        """Fill in the arrival price of an order first seen through a broker sync.

        Returns whether an order with `ref` is stored yet; until it is, the caller keeps the
        price for a later sync.
        """
        with self._transaction() as db:
            db.execute(
                "UPDATE orders SET arrival_price=? WHERE ref=? AND arrival_price IS NULL",
                (price, ref),
            )
            return db.execute("SELECT 1 FROM orders WHERE ref=?", (ref,)).fetchone() is not None

    def orders(
        self, *, open_only: bool = False, limit: int | None = None, current_first: bool = False
    ) -> list[Order]:
        query = "SELECT * FROM orders"
        params: tuple[str | int, ...] = ()
        if open_only:
            query += " WHERE status IN (?, ?)"
            params = _OPEN_STATUSES
        if current_first:
            query += " ORDER BY CASE WHEN status IN (?, ?) THEN 0 ELSE 1 END, created_us DESC"
            params = (*params, *_OPEN_STATUSES)
        else:
            query += " ORDER BY created_us DESC"
        if limit is not None:
            query += " LIMIT ?"
            params = (*params, limit)
        with self._lock:
            rows = self._db.execute(query, params).fetchall()
        return [_row_to_order(row) for row in rows]

    def order_events(self, order_id: str | None = None) -> list[OrderEvent]:
        """Each order state as first seen, oldest first."""
        query = "SELECT * FROM order_events"
        params: tuple[str, ...] = ()
        if order_id is not None:
            query += " WHERE order_id=?"
            params = (order_id,)
        with self._lock:
            rows = self._db.execute(f"{query} ORDER BY event_id", params).fetchall()
        return [
            OrderEvent(
                order_id=row["order_id"],
                status=OrderStatus(row["status"]),
                status_code=row["status_code"],
                filled_qty=row["filled_qty"],
                avg_fill_price=row["avg_fill_price"],
                broker_updated_at=_dt(row["broker_updated_us"]),
                seen_at=_dt(row["seen_us"]),
                source=cast(Literal["submitted", "sync"], row["source"]),
            )
            for row in rows
        ]

    def _save_sync_time(self, key: str, at: datetime) -> None:
        with self._transaction() as db:
            db.execute("INSERT OR REPLACE INTO sync_state VALUES (?, ?)", (key, _us(at)))

    def _read_sync_time(self, key: str) -> datetime | None:
        with self._lock:
            row = self._db.execute("SELECT ts_us FROM sync_state WHERE key=?", (key,)).fetchone()
        return _dt(row["ts_us"]) if row else None

    def last_order_sync(self) -> datetime | None:
        """When the broker's orders were last stored, or None before the first sync."""
        return self._read_sync_time(_ORDER_SYNC_KEY)

    def last_account_update(self) -> datetime | None:
        """When a complete account refresh (orders, positions and cash) was last stored."""
        return self._read_sync_time(_ACCOUNT_SYNC_KEY)

    def quote_receipts(self, symbols: Sequence[str] | None = None) -> dict[str, datetime]:
        """When the latest quote for each symbol was received from the broker."""
        with self._lock:
            query = "SELECT symbol, received_us FROM quote_receipts"
            if symbols is not None:
                if not symbols:
                    return {}
                query += " WHERE symbol IN (" + ",".join("?" for _ in symbols) + ")"
            rows = self._db.execute(query, tuple(symbols or ())).fetchall()
        return {row["symbol"]: _dt(row["received_us"]) for row in rows}

    def record_heartbeat(self, at: datetime) -> None:
        self._save_sync_time(_HEARTBEAT_KEY, at)

    def last_heartbeat(self) -> datetime | None:
        return self._read_sync_time(_HEARTBEAT_KEY)

    def record_session_event(self, event_key: str, at: datetime) -> None:
        self._save_sync_time(f"{_SESSION_KEY_PREFIX}{event_key}", at)

    def last_session_event(self, event_key: str) -> datetime | None:
        return self._read_sync_time(f"{_SESSION_KEY_PREFIX}{event_key}")

    def oldest_open_order_time(self) -> datetime | None:
        with self._lock:
            row = self._db.execute(
                "SELECT MIN(created_us) FROM orders WHERE status IN (?, ?)", _OPEN_STATUSES
            ).fetchone()
        return _dt(row[0]) if row[0] is not None else None

    def fills(self, *, limit: int | None = None) -> list[Fill]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM fills ORDER BY ts_us, cum_qty"
                if limit is None
                else "SELECT * FROM (SELECT * FROM fills "
                "ORDER BY ts_us DESC, cum_qty DESC LIMIT ?) "
                "ORDER BY ts_us, cum_qty",
                () if limit is None else (limit,),
            ).fetchall()
        return [_row_to_fill(row) for row in rows]

    def fills_by_cumulative_qty(self) -> dict[tuple[str, int], Fill]:
        """Each fill keyed by its order ID and the cumulative filled quantity it reached."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM fills ORDER BY order_id, cum_qty").fetchall()
        return {(row["order_id"], row["cum_qty"]): _row_to_fill(row) for row in rows}

    # Watchlist

    def replace_watchlist(
        self,
        entries: Sequence[WatchlistEntry],
        *,
        updated_at: datetime,
        screen_id: int | None = None,
    ) -> None:
        """Replace the active watchlist and append it to `watchlist_history`.

        `screen_id` names the `screen_history` pass that produced it, when there was one.
        """
        stamp = _us(updated_at)
        with self._transaction() as db:
            _insert_watchlist_revision(
                db, stamp, "screen", screen_id, [e.symbol for e in entries], entries
            )
            db.execute("DELETE FROM watchlist")
            db.executemany(
                "INSERT INTO watchlist VALUES (?,?,?,?,?,?)",
                [
                    (
                        e.symbol,
                        e.thesis,
                        json.dumps(list(e.watch_levels)),
                        e.stop_price,
                        e.screen_score,
                        stamp,
                    )
                    for e in entries
                ],
            )

    def watchlist(self, *, limit: int = -1) -> list[WatchlistEntry]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM watchlist ORDER BY screen_score DESC, symbol ASC LIMIT ?", (limit,)
            ).fetchall()
        return [
            WatchlistEntry(
                symbol=row["symbol"],
                thesis=row["thesis"],
                watch_levels=_decode_floats(row["watch_levels_json"]),
                stop_price=row["stop_price"],
                screen_score=row["screen_score"],
            )
            for row in rows
        ]

    def record_startup_watchlist(
        self,
        symbols: Collection[str],
        *,
        at: datetime,
        fixed: bool,
        entries: Sequence[WatchlistEntry] = (),
    ) -> None:
        """Record the watchlist a starting core trades, which may never enter `watchlist`.

        `fixed` marks the operator's `--fixed-watchlist`; otherwise it is discovery mode's
        stored or seed watchlist, in force until the next screen commits. Pass the stored
        `entries` when there are any, so their theses and levels are kept too.
        """
        source: Literal["fixed", "startup"] = "fixed" if fixed else "startup"
        with self._transaction() as db:
            _insert_watchlist_revision(db, _us(at), source, None, sorted(symbols), entries)

    def watchlist_history(self) -> list[WatchlistRevision]:
        """Every watchlist revision, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM watchlist_history ORDER BY revision_id"
            ).fetchall()
        return [_row_to_watchlist_revision(row) for row in rows]

    def record_screen(
        self,
        *,
        phase: Literal["pre_open", "post_open"],
        bootstrap: bool,
        at: datetime,
        universe_count: int,
        candidates: Sequence[RankedCandidate],
    ) -> int:
        """Append one screen pass with its ranked candidates; return its `screen_id`."""
        with self._transaction() as db:
            cursor = db.execute(
                "INSERT INTO screen_history (phase, bootstrap, at_us, universe_count, "
                "candidates_json) VALUES (?,?,?,?,?)",
                (
                    phase,
                    int(bootstrap),
                    _us(at),
                    universe_count,
                    json.dumps([c.model_dump(mode="json") for c in candidates]),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("sqlite INSERT INTO screen_history returned no lastrowid")
            return cursor.lastrowid

    def screen_history(self) -> list[ScreenRecord]:
        """Every recorded screen pass, oldest first."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM screen_history ORDER BY screen_id").fetchall()
        return [_row_to_screen(row) for row in rows]

    def watchlist_updated_at(self) -> datetime | None:
        with self._lock:
            row = self._db.execute("SELECT MAX(updated_us) FROM watchlist").fetchone()
        return _dt(int(row[0])) if row is not None and row[0] is not None else None

    # SymbolPlans (Whiteboard + append-only plan_history)

    def save_plan(
        self,
        update: PlanUpdate,
        *,
        approved_weight: float | None,
        updated_at: datetime,
        config_hash: str = "",
        originating_run_id: int | None = None,
        adjustments: Sequence[str] = (),
    ) -> SymbolPlan:
        """Append a new revision to `plan_history` and update the active `symbol_plans` row.

        `originating_run_id` names the agent run that proposed it and `adjustments` the risk
        engine's changes to that proposal; both are None/empty for core-written plans.
        """
        requested_weight = 0.0 if update.stance is PlanStance.EXIT else update.target_weight
        limit_low = update.limit_band[0] if update.limit_band is not None else None
        limit_high = update.limit_band[1] if update.limit_band is not None else None
        levels_json = json.dumps(list(update.watch_levels))
        stamp = _us(updated_at)
        # Validate the persisted SymbolPlan before touching SQLite so rejected inputs
        # cannot commit an unreadable row or overwrite the active plan.
        provisional = SymbolPlan(
            plan_id=1,
            symbol=update.symbol,
            stance=update.stance,
            requested_weight=requested_weight,
            approved_weight=approved_weight,
            urgency=update.urgency,
            limit_band=update.limit_band,
            stop_price=update.stop_price,
            take_profit_price=update.take_profit_price,
            watch_levels=update.watch_levels,
            hold_overnight=update.hold_overnight,
            confidence=update.confidence,
            thesis=update.thesis,
            invalidation=update.invalidation,
            reason=update.reason,
            config_hash=config_hash,
            updated_at=_dt(stamp),
            originating_run_id=originating_run_id,
            adjustments=tuple(adjustments),
        )
        values = (
            update.symbol,
            update.stance.value,
            requested_weight,
            approved_weight,
            update.urgency.value,
            limit_low,
            limit_high,
            update.stop_price,
            update.take_profit_price,
            levels_json,
            int(update.hold_overnight),
            update.confidence,
            update.thesis,
            update.invalidation,
            update.reason,
            config_hash,
            stamp,
            originating_run_id,
            json.dumps(list(adjustments)),
        )
        columns = (
            "symbol, stance, requested_weight, approved_weight, urgency, "
            "limit_low, limit_high, stop_price, take_profit_price, "
            "watch_levels_json, hold_overnight, confidence, "
            "thesis, invalidation, reason, config_hash, updated_us, "
            "originating_run_id, adjustments_json"
        )
        placeholders = ", ".join("?" * len(values))
        with self._transaction() as db:
            cursor = db.execute(
                f"INSERT INTO plan_history ({columns}) VALUES ({placeholders})", values
            )
            plan_id = cursor.lastrowid
            if plan_id is None:
                raise RuntimeError("sqlite INSERT INTO plan_history returned no lastrowid")
            db.execute(
                f"INSERT OR REPLACE INTO symbol_plans (plan_id, {columns}) "
                f"VALUES (?, {placeholders})",
                (plan_id, *values),
            )
        return provisional.model_copy(update={"plan_id": plan_id})

    def plan(self, symbol: str) -> SymbolPlan | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM symbol_plans WHERE symbol=?", (symbol,)
            ).fetchone()
        return _row_to_plan(row) if row is not None else None

    def plans(self, *, limit: int = -1) -> list[SymbolPlan]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM symbol_plans ORDER BY symbol LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_plan(row) for row in rows]

    def plan_history(
        self, symbol: str | None = None, *, limit: int = 50, as_of: datetime | None = None
    ) -> list[SymbolPlan]:
        """Past plan revisions, newest (plan_id DESC) first, through an optional cutoff."""
        conditions: list[str] = []
        params: list[str | int] = []
        if symbol is not None:
            conditions.append("symbol=?")
            params.append(symbol)
        if as_of is not None:
            conditions.append("updated_us <= ?")
            params.append(_us(as_of))
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM plan_history{where} ORDER BY plan_id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [_row_to_plan(row) for row in rows]

    def remove_plan(self, symbol: str) -> None:
        """Remove the active whiteboard slot for a flat symbol; `plan_history` stays intact."""
        with self._transaction() as db:
            db.execute("DELETE FROM symbol_plans WHERE symbol=?", (symbol,))

    # Portfolio risk state

    def risk_inputs(self, *, quote_symbols: Sequence[str] | None = None) -> RiskInputs:
        """Read valuation inputs from one snapshot, optionally limiting the quote universe."""
        with self._transaction() as db:
            cash = db.execute("SELECT * FROM cash WHERE id=1").fetchone()
            risk = self.risk_state()
            return RiskInputs(
                cash=_row_to_cash(cash) if cash is not None else None,
                cash_received_at=_dt(cash["ts_us"]) if cash is not None else None,
                positions=tuple(self.positions()),
                quotes=tuple(self.quotes(quote_symbols)),
                quote_receipts=self.quote_receipts(quote_symbols),
                account_received_at=self.last_account_update(),
                day_start_provisional=risk is not None and risk.day_start_provisional,
            )

    def save_risk_state(
        self, state: RiskStateSnapshot, *, transition: RiskTransition | None = None
    ) -> None:
        """Persist the current state and, when provided, its transition atomically."""
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO risk_state VALUES (1,?,?,?,?,?,?)",
                (
                    state.mode.value,
                    state.day_start_equity,
                    state.session_peak_equity,
                    _us(state.updated_at),
                    _us(state.halted_at) if state.halted_at is not None else None,
                    state.day_start_provisional,
                ),
            )
            if transition is not None:
                db.execute(
                    """INSERT INTO risk_transitions (
                        at_us, previous_mode, mode, reason, equity, day_start_equity,
                        session_peak_equity, broker_equity, broker_market_value,
                        position_market_value, account_received_us, cash_received_us,
                        oldest_held_quote_us, missing_held_quotes, day_start_provisional
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        _exact_us(transition.at),
                        transition.previous_mode,
                        transition.mode,
                        transition.reason,
                        transition.equity,
                        transition.day_start_equity,
                        transition.session_peak_equity,
                        transition.broker_equity,
                        transition.broker_market_value,
                        transition.position_market_value,
                        _optional_us(transition.account_received_at),
                        _optional_us(transition.cash_received_at),
                        _optional_us(transition.oldest_held_quote_at),
                        transition.missing_held_quotes,
                        transition.day_start_provisional,
                    ),
                )

    def risk_transitions(self, since: datetime, until: datetime) -> list[RiskTransition]:
        """Read transitions in chronological and insertion order within [since, until)."""
        with self._lock:
            if self.schema_version < 11:
                return []
            rows = self._db.execute(
                "SELECT * FROM risk_transitions WHERE at_us >= ? AND at_us < ? "
                "ORDER BY at_us, transition_id",
                (_exact_us(since), _exact_us(until)),
            ).fetchall()
        return [_row_to_risk_transition(row) for row in rows]

    def risk_state(self) -> RiskStateSnapshot | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM risk_state WHERE id=1").fetchone()
        if row is None:
            return None
        columns = row.keys()
        return RiskStateSnapshot(
            mode=PortfolioRiskMode(row["mode"]),
            day_start_equity=row["day_start_equity"],
            session_peak_equity=row["session_peak_equity"],
            updated_at=_dt(row["updated_us"]),
            halted_at=_dt(row["halted_us"]) if row["halted_us"] is not None else None,
            day_start_provisional=(
                "day_start_provisional" in columns and bool(row["day_start_provisional"])
            ),
        )

    # Triggers and agent run audit log

    def add_trigger(self, trigger: PendingTrigger) -> PendingTrigger:
        with self._transaction() as db:
            return _insert_trigger(db, trigger)

    def enqueue_session_trigger(
        self,
        event_key: str,
        trigger: PendingTrigger,
        *,
        since_utc: datetime,
    ) -> PendingTrigger | None:
        """Atomically record a once-per-session event and enqueue its trigger."""
        sync_key = f"{_SESSION_KEY_PREFIX}{event_key}"
        with self._transaction() as db:
            row = db.execute("SELECT ts_us FROM sync_state WHERE key=?", (sync_key,)).fetchone()
            if row is not None and row["ts_us"] >= _us(since_utc):
                return None
            db.execute(
                "INSERT OR REPLACE INTO sync_state VALUES (?, ?)", (sync_key, _us(trigger.ts))
            )
            return _insert_trigger(db, trigger)

    def pending_triggers(self, symbol: str | None = None) -> list[PendingTrigger]:
        """Unconsumed triggers ordered oldest first."""
        with self._lock:
            if symbol is None:
                rows = self._db.execute(
                    """SELECT * FROM triggers WHERE consumed_by_run_id IS NULL
                    ORDER BY ts_us ASC, trigger_id ASC"""
                ).fetchall()
            else:
                rows = self._db.execute(
                    """SELECT * FROM triggers
                    WHERE consumed_by_run_id IS NULL AND symbol=?
                    ORDER BY ts_us ASC, trigger_id ASC""",
                    (symbol,),
                ).fetchall()
        return [_row_to_trigger(row) for row in rows]

    def trigger_history(self, trigger_type: TriggerType) -> list[tuple[PendingTrigger, int | None]]:
        """Every trigger of one type with the run that consumed it, oldest first.

        The run ID is 0 for a trigger the core retired without a run, and None while pending.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM triggers WHERE type=? ORDER BY ts_us, trigger_id",
                (trigger_type.value,),
            ).fetchall()
        return [(_row_to_trigger(row), row["consumed_by_run_id"]) for row in rows]

    def execution_alerts_as_of(self, at: datetime) -> list[ExecutionEvent]:
        """Read execution alerts already open at a historical observation."""
        stamp = _us(at)
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM execution_events WHERE kind IN ({_ALERT_KIND_SQL}) "
                "AND at_us <= ? AND (resolved_us IS NULL OR resolved_us > ?) "
                "ORDER BY event_id",
                (*ALERT_KINDS, stamp, stamp),
            ).fetchall()
        return [_row_to_event(row) for row in rows]

    def pre_close_review_history(
        self, since: datetime, until: datetime
    ) -> tuple[list[tuple[PendingTrigger, int | None]], list[AgentRunRecord]]:
        """Read pre-close triggers and their review attempts in a half-open time window.

        Include attempts with the structured pre-close label that never consumed a trigger.
        A trigger retains its consumed run ID even if the run is outside the window.
        """
        window = (_us(since), _us(until))
        trigger_selection = (
            "SELECT * FROM triggers WHERE type=? AND ts_us >= ? AND ts_us < ? "
            "AND json_extract(details_json, '$.phase')='pre_close'"
        )
        trigger_params = (TriggerType.PORTFOLIO_REVIEW.value, *window)
        with self._transaction() as db:
            version = self.schema_version
            if version < 3:  # Triggers and runs arrived together in v3.
                return [], []
            trigger_rows = db.execute(
                f"{trigger_selection} ORDER BY ts_us, trigger_id", trigger_params
            ).fetchall()
            unlinked_attempts = ""
            if version >= 10:
                unlinked_attempts = (
                    "OR (json_extract(agent_runs.decision_turn_json, '$.label')"
                    "='PORTFOLIO_REVIEW:PRE_CLOSE' AND NOT EXISTS ("
                    "SELECT 1 FROM triggers WHERE consumed_by_run_id=agent_runs.run_id))"
                )
            run_rows = db.execute(
                f"WITH reviews AS ({trigger_selection}) "
                "SELECT * FROM agent_runs WHERE started_us >= ? AND started_us < ? "
                "AND (run_id IN (SELECT consumed_by_run_id FROM reviews) "
                f"{unlinked_attempts}) ORDER BY started_us, run_id",
                (*trigger_params, *window),
            ).fetchall()
        return (
            [(_row_to_trigger(row), row["consumed_by_run_id"]) for row in trigger_rows],
            [_row_to_agent_run(row) for row in run_rows],
        )

    def consume_triggers(self, trigger_ids: Sequence[int]) -> None:
        """Mark unconsumed triggers handled by core without overwriting an `agent_runs` link."""
        if not trigger_ids:
            return
        with self._transaction() as db:
            _mark_triggers_consumed(db, 0, trigger_ids, only_unconsumed=True)

    def record_agent_run(
        self, record: AgentRunRecord, *, consumed_trigger_ids: Sequence[int] = ()
    ) -> int:
        """Persist an agent run and atomically mark its triggers consumed."""
        decision = record.decision_turn
        with self._transaction() as db:
            cursor = db.execute(
                """INSERT INTO agent_runs (
                    lane, role, symbols_json, prompt, tool_calls_json,
                    accepted_count, rejected_json, num_turns, credits,
                    duration_s, timed_out, started_us, completed,
                    model, system_prompt_sha256, tools_sha256, sdk_version, decision_turn_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    record.lane,
                    record.role,
                    json.dumps(list(record.symbols)),
                    record.prompt,
                    record.tool_calls_json,
                    record.accepted_count,
                    json.dumps(list(record.rejected_errors)),
                    record.num_turns,
                    record.credits,
                    record.duration_s,
                    int(record.timed_out),
                    _us(record.started_at),
                    int(record.completed),
                    record.model,
                    record.system_prompt_sha256,
                    record.tools_sha256,
                    record.sdk_version,
                    json.dumps(decision.model_dump(mode="json")) if decision is not None else None,
                ),
            )
            run_id = cursor.lastrowid
            if run_id is None:
                raise RuntimeError("sqlite INSERT INTO agent_runs returned no lastrowid")
            if consumed_trigger_ids:
                _mark_triggers_consumed(db, run_id, consumed_trigger_ids)
        return run_id

    def session_activity(self, since: datetime, until: datetime) -> SessionActivity:
        """Fills, orders created, plan revisions, events, equity and agent spend.

        The window is half-open: [since, until).
        """
        window = (_us(since), _us(until))
        with self._lock:
            fills = self._db.execute(
                "SELECT * FROM fills WHERE ts_us >= ? AND ts_us < ? ORDER BY ts_us, cum_qty", window
            ).fetchall()
            orders = self._db.execute(
                "SELECT * FROM orders WHERE created_us >= ? AND created_us < ? ORDER BY created_us",
                window,
            ).fetchall()
            plans = self._db.execute(
                "SELECT * FROM plan_history WHERE updated_us >= ? AND updated_us < ? "
                "ORDER BY plan_id",
                window,
            ).fetchall()
            events = self._db.execute(
                "SELECT * FROM execution_events WHERE at_us >= ? AND at_us < ? ORDER BY event_id",
                window,
            ).fetchall()
            equity = self._db.execute(
                "SELECT * FROM equity_snapshots WHERE ts_us >= ? AND ts_us < ? ORDER BY ts_us",
                window,
            ).fetchall()
            runs = self._db.execute(
                "SELECT COUNT(*), COALESCE(SUM(credits), 0) FROM agent_runs "
                "WHERE started_us >= ? AND started_us < ?",
                window,
            ).fetchone()
        return SessionActivity(
            fills=tuple(_row_to_fill(row) for row in fills),
            orders=tuple(_row_to_order(row) for row in orders),
            plan_revisions=tuple(_row_to_plan(row) for row in plans),
            events=tuple(_row_to_event(row) for row in events),
            equity=tuple(_row_to_equity(row) for row in equity),
            agent_runs=int(runs[0]),
            agent_credits=float(runs[1]),
        )

    def save_session_report(self, report: SessionReport, *, generated_at: datetime) -> None:
        """Store a session's report, replacing any earlier one for the same date."""
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO session_reports VALUES (?,?,?,?)",
                (
                    report.session_date.isoformat(),
                    report.report_version,
                    _us(generated_at),
                    report.model_dump_json(),
                ),
            )

    def session_report(self, session_date: date) -> SessionReport | None:
        with self._lock:
            row = self._db.execute(
                "SELECT report_json FROM session_reports WHERE session_date=?",
                (session_date.isoformat(),),
            ).fetchone()
        return SessionReport.model_validate_json(row["report_json"]) if row else None

    def credits_since(self, since: datetime) -> float:
        """Agent credits spent by runs started at or after `since` (unreported counts as 0)."""
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(SUM(credits), 0) FROM agent_runs WHERE started_us >= ?",
                (_us(since),),
            ).fetchone()
        return float(row[0])

    def complete_agent_run(
        self,
        run_id: int,
        *,
        accepted_count: int,
        rejected_errors: Sequence[str],
        consumed_trigger_ids: Sequence[int] = (),
    ) -> None:
        """Record a run's outcome once its proposals are applied, and consume its triggers.

        A run is inserted before its plans are applied so they can name it; until this is
        called its triggers stay pending, so a failure in between retries them.
        """
        with self._transaction() as db:
            db.execute(
                "UPDATE agent_runs SET accepted_count=?, rejected_json=?, completed=1 "
                "WHERE run_id=?",
                (accepted_count, json.dumps(list(rejected_errors)), run_id),
            )
            if consumed_trigger_ids:
                _mark_triggers_consumed(db, run_id, consumed_trigger_ids)

    def agent_runs(self, *, limit: int = 50) -> list[AgentRunRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM agent_runs ORDER BY run_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_agent_run(row) for row in rows]

    def start_runtime(self, instance_id: str, at: datetime) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO core_runtime VALUES (1,?,?,?,?)",
                (instance_id, _us(at), "starting", _us(at)),
            )
            db.execute("DELETE FROM lane_activity")
            db.execute("DELETE FROM sync_state WHERE key=?", (_HEARTBEAT_KEY,))

    def runtime_status(
        self, status: Literal["starting", "running", "stopped", "failed"], at: datetime
    ) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE core_runtime SET status=?, updated_us=? WHERE id=1", (status, _us(at))
            )

    def record_lane_activity(
        self,
        lane: Literal[0, 1, 2],
        operation: str,
        status: Literal["running", "idle", "failed", "cancelled"],
        at: datetime,
    ) -> None:
        with self._transaction() as db:
            # An invocation may handle its own failure and return normally. Preserve that result
            # until the next invocation starts, rather than letting context cleanup erase it.
            previous = db.execute(
                "SELECT status FROM lane_activity WHERE lane=?", (lane,)
            ).fetchone()
            if status == "idle" and previous is not None and previous[0] == "failed":
                return
            row = db.execute("SELECT instance_id FROM core_runtime WHERE id=1").fetchone()
            db.execute(
                "INSERT OR REPLACE INTO lane_activity VALUES (?,?,?,?,?)",
                (lane, operation, status, _us(at), row[0] if row else None),
            )

    def count_cancellations(self, *, ref_prefix: str, reason_prefix: str) -> int:
        """Count orders cancelled with a reason starting `reason_prefix`, by ref prefix."""
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM execution_events WHERE kind='CANCELLED' "
                "AND substr(ref, 1, ?) = ? AND substr(detail, 1, ?) = ?",
                (len(ref_prefix), ref_prefix, len(reason_prefix), reason_prefix),
            ).fetchone()
        return int(row[0])

    def unresolved_events(self, kind: str) -> set[tuple[str, str]]:
        """`(symbol, detail)` of every unresolved execution event of `kind`."""
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT symbol, detail FROM execution_events "
                "WHERE kind=? AND resolved_us IS NULL",
                (kind,),
            ).fetchall()
        return {(row["symbol"], row["detail"]) for row in rows}

    def resolve_events(self, kind: str, symbols: Collection[str], *, at: datetime) -> None:
        """Mark every unresolved `kind` event for `symbols` as resolved at `at`."""
        with self._transaction() as db:
            db.executemany(
                "UPDATE execution_events SET resolved_us=? "
                "WHERE kind=? AND symbol=? AND resolved_us IS NULL",
                [(_us(at), kind, symbol) for symbol in symbols],
            )

    def record_execution_event(self, event: ExecutionEvent) -> None:
        """Persist fixed execution descriptions; callers must never pass broker exception text."""
        with self._transaction() as db:
            db.execute(
                "INSERT INTO execution_events "
                "(kind,symbol,detail,order_id,ref,at_us,resolved_us) VALUES (?,?,?,?,?,?,?)",
                (
                    event.kind,
                    event.symbol,
                    event.detail,
                    event.order_id,
                    event.ref,
                    _us(event.at),
                    _us(event.resolved_at) if event.resolved_at else None,
                ),
            )

    def dashboard_state(
        self, *, limit: int = 100, equity_limit: int = 2500, at: datetime | None = None
    ) -> DashboardState:
        """Read bounded dashboard state from one SQLite snapshot, including on a WAL reader."""
        if not 1 <= limit <= 500 or not 1 <= equity_limit <= 5000:
            raise ValueError("dashboard limits require 1..500 rows and 1..5000 equity points")
        with self._lock:
            self._db.execute("BEGIN")
            try:
                runtime_row = self._db.execute("SELECT * FROM core_runtime WHERE id=1").fetchone()
                runtime = (
                    CoreRuntime(
                        instance_id=runtime_row["instance_id"],
                        started_at=_dt(runtime_row["started_us"]),
                        status=runtime_row["status"],
                        updated_at=_dt(runtime_row["updated_us"]),
                    )
                    if runtime_row
                    else None
                )
                lanes = self._db.execute("SELECT * FROM lane_activity ORDER BY lane").fetchall()
                events = self._db.execute(
                    "SELECT * FROM execution_events ORDER BY CASE WHEN resolved_us IS NULL "
                    f"AND kind IN ({_ALERT_KIND_SQL}) THEN 0 ELSE 1 END, "
                    "event_id DESC LIMIT ?",
                    (*ALERT_KINDS, limit),
                ).fetchall()
                equity = self._db.execute(
                    "SELECT * FROM equity_snapshots ORDER BY ts_us DESC LIMIT ?", (equity_limit,)
                ).fetchall()
                triggers = self._db.execute(
                    "SELECT * FROM triggers WHERE consumed_by_run_id IS NULL "
                    "ORDER BY ts_us, trigger_id LIMIT ?",
                    (limit,),
                ).fetchall()
                receipts = self._db.execute(
                    "SELECT * FROM quote_receipts ORDER BY symbol LIMIT ?", (limit,)
                ).fetchall()
                positions = self.positions(limit=limit + 1)
                watchlist = self.watchlist(limit=limit + 1)
                # A fixed or seed startup watchlist can supersede the last screen without
                # updating the watchlist table. Older databases may only have that table.
                revision = self._db.execute(
                    "SELECT symbols_json FROM watchlist_history ORDER BY revision_id DESC LIMIT 1"
                ).fetchone()
                active = (
                    _decode_strings(revision["symbols_json"])
                    if revision is not None
                    else tuple(entry.symbol for entry in watchlist)
                )
                tradable = tuple(sorted(set(active) | {p.symbol for p in positions}))
                quotes = tuple(self.quotes(limit=limit))
                agent_runs = tuple(self.agent_runs(limit=limit))
                run_ids = [run.run_id for run in agent_runs if run.run_id is not None]
                consumed_by_run: dict[int, list[PendingTrigger]] = {}
                if run_ids:
                    placeholders = ",".join("?" for _ in run_ids)
                    ct_rows = self._db.execute(
                        f"SELECT * FROM triggers WHERE consumed_by_run_id IN ({placeholders}) "
                        "ORDER BY ts_us, trigger_id",
                        tuple(run_ids),
                    ).fetchall()
                    for row in ct_rows:
                        rid = int(row["consumed_by_run_id"])
                        consumed_by_run.setdefault(rid, []).append(_row_to_trigger(row))
                plan_hist_rows = self._db.execute(
                    "SELECT * FROM plan_history ORDER BY plan_id DESC LIMIT ?", (limit * 2,)
                ).fetchall()
                screen_rows = self._db.execute(
                    "SELECT * FROM screen_history ORDER BY screen_id DESC LIMIT ?",
                    (min(limit, 20),),
                ).fetchall()
                rev_rows = self._db.execute(
                    "SELECT * FROM watchlist_history ORDER BY revision_id DESC LIMIT ?",
                    (min(limit, 20),),
                ).fetchall()
                rt_rows = (
                    self._db.execute(
                        "SELECT * FROM risk_transitions "
                        "ORDER BY at_us DESC, transition_id DESC LIMIT ?",
                        (min(limit, 50),),
                    ).fetchall()
                    if self.schema_version >= 11
                    else []
                )
                plans = tuple(self.plans(limit=limit))
                spark_symbols = sorted(
                    set(tradable) | {p.symbol for p in plans} | {q.symbol for q in quotes}
                )
                sparkline_bars: dict[str, tuple[float, ...]] = {}
                if spark_symbols:
                    placeholders = ",".join("?" for _ in spark_symbols)
                    bar_rows = self._db.execute(
                        "SELECT symbol, close FROM ("
                        "  SELECT symbol, close, end_us, "
                        "  ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY end_us DESC) AS rn "
                        f"  FROM bars WHERE interval = ? AND symbol IN ({placeholders})"
                        ") WHERE rn <= 24 ORDER BY symbol, end_us ASC",
                        (BarInterval.M15.value, *spark_symbols),
                    ).fetchall()
                    grouped_bars: dict[str, list[float]] = {}
                    for row in bar_rows:
                        grouped_bars.setdefault(row["symbol"], []).append(float(row["close"]))
                    sparkline_bars = {sym: tuple(vals) for sym, vals in grouped_bars.items()}
                return DashboardState(
                    tradable_symbols=tradable[:limit],
                    buy_inputs=self.risk_inputs(quote_symbols=tradable)
                    if len(tradable) <= limit
                    else None,
                    cash=self.cash(),
                    positions=tuple(positions[:limit]),
                    quotes=quotes,
                    plans=plans,
                    watchlist=tuple(watchlist[:limit]),
                    risk_state=self.risk_state(),
                    orders=tuple(self.orders(limit=limit, current_first=True)),
                    open_order_count=self._db.execute(
                        "SELECT COUNT(*) FROM orders WHERE status IN (?, ?)", _OPEN_STATUSES
                    ).fetchone()[0],
                    unresolved_execution_count=self._db.execute(
                        "SELECT COUNT(*) FROM execution_events WHERE resolved_us IS NULL "
                        f"AND kind IN ({_ALERT_KIND_SQL})",
                        ALERT_KINDS,
                    ).fetchone()[0],
                    fills=tuple(self.fills(limit=limit)),
                    triggers=tuple(_row_to_trigger(row) for row in triggers),
                    agent_runs=agent_runs,
                    equity=tuple(_row_to_equity(row) for row in reversed(equity)),
                    runtime=runtime,
                    lane_activity=tuple(
                        LaneActivity(
                            lane=row["lane"],
                            operation=row["operation"],
                            status=row["status"],
                            updated_at=_dt(row["updated_us"]),
                            instance_id=row["instance_id"],
                        )
                        for row in lanes
                    ),
                    execution_events=tuple(_row_to_event(row) for row in events),
                    account_updated_at=self._read_sync_time(_ACCOUNT_SYNC_KEY),
                    quotes_received_at=self._read_sync_time("quotes_received"),
                    quote_receipts={row["symbol"]: _dt(row["received_us"]) for row in receipts},
                    heartbeat_at=self.last_heartbeat(),
                    consumed_triggers={rid: tuple(items) for rid, items in consumed_by_run.items()},
                    plan_history=tuple(_row_to_plan(row) for row in plan_hist_rows),
                    screens=tuple(_row_to_screen(row) for row in screen_rows),
                    watchlist_revisions=tuple(_row_to_watchlist_revision(row) for row in rev_rows),
                    risk_transitions=tuple(_row_to_risk_transition(row) for row in rt_rows),
                    sparkline_bars=sparkline_bars,
                    session_summary=_session_summary(self._db, at) if at is not None else None,
                )
            finally:
                self._db.rollback()


def _session_summary(db: sqlite3.Connection, at: datetime) -> SessionSummary:
    """Compute full NY-session aggregates in SQLite independently of display row limits."""
    ny_day = at.astimezone(NEW_YORK).date()
    start_us = _us(datetime.combine(ny_day, time(0), tzinfo=NEW_YORK))
    end_us = _us(datetime.combine(ny_day + timedelta(days=1), time(0), tzinfo=NEW_YORK))

    run_rows = db.execute(
        "SELECT credits, rejected_json FROM agent_runs WHERE started_us >= ? AND started_us < ?",
        (start_us, end_us),
    ).fetchall()
    credits_list = [float(r["credits"]) for r in run_rows if r["credits"] is not None]
    rejected_errors = tuple(err for r in run_rows for err in _decode_strings(r["rejected_json"]))

    plan_rows = db.execute(
        "SELECT stance, adjustments_json FROM plan_history "
        "WHERE updated_us >= ? AND updated_us < ? AND originating_run_id IS NOT NULL",
        (start_us, end_us),
    ).fetchall()
    keeps = sum(1 for r in plan_rows if r["stance"] == PlanStance.KEEP.value)
    plan_adjustments = tuple(
        adjs
        for r in plan_rows
        if (adjs := tuple(str(item) for item in json.loads(r["adjustments_json"])))
    )

    fill_rows = db.execute(
        "SELECT f.side, f.qty, f.price, o.arrival_price "
        "FROM fills f JOIN orders o ON f.order_id = o.order_id "
        "WHERE f.ts_us >= ? AND f.ts_us < ? "
        "AND o.arrival_price IS NOT NULL AND o.arrival_price > 0",
        (start_us, end_us),
    ).fetchall()
    weighted = 0.0
    value = 0.0
    for row in fill_rows:
        arrival = float(row["arrival_price"])
        price = float(row["price"])
        qty = int(row["qty"])
        sign = 1.0 if row["side"] == OrderSide.BUY.value else -1.0
        notional = qty * price
        weighted += sign * (price - arrival) / arrival * 1e4 * notional
        value += notional

    return SessionSummary(
        runs=len(run_rows),
        credits=sum(credits_list) if credits_list else None,
        rejected_errors=rejected_errors,
        plan_adjustments=plan_adjustments,
        keeps=keeps,
        avg_slippage_bps=round(weighted / value, 2) if value > 0 else None,
    )


def _insert_trigger(db: sqlite3.Connection, trigger: PendingTrigger) -> PendingTrigger:
    cursor = db.execute(
        """INSERT INTO triggers (type, symbol, ts_us, details_json, consumed_by_run_id)
        VALUES (?,?,?,?,NULL)""",
        (
            trigger.type.value,
            trigger.symbol,
            _us(trigger.ts),
            json.dumps(trigger.details),
        ),
    )
    trigger_id = cursor.lastrowid
    if trigger_id is None:
        raise RuntimeError("sqlite INSERT INTO triggers returned no lastrowid")
    return trigger.model_copy(update={"trigger_id": trigger_id, "ts": _dt(_us(trigger.ts))})


def _mark_triggers_consumed(
    db: sqlite3.Connection,
    run_id: int,
    trigger_ids: Sequence[int],
    *,
    only_unconsumed: bool = False,
) -> None:
    placeholders = ",".join("?" for _ in trigger_ids)
    guard = " AND consumed_by_run_id IS NULL" if only_unconsumed else ""
    db.execute(
        f"UPDATE triggers SET consumed_by_run_id=? WHERE trigger_id IN ({placeholders}){guard}",
        (run_id, *trigger_ids),
    )


def _append_account_observation(
    db: sqlite3.Connection, *, received_at: datetime, complete: bool
) -> None:
    # Copy the state just published within the same transaction.
    cursor = db.execute(
        "INSERT INTO account_history "
        "(received_us, complete, cash, buying_power, total_assets, market_value) "
        "SELECT ?, ?, cash, buying_power, total_assets, market_value FROM cash WHERE id=1",
        (_exact_us(received_at), complete),
    )
    observation_id = cursor.lastrowid
    if cursor.rowcount != 1 or observation_id is None:
        raise RuntimeError("account publication did not record an observation")
    db.execute(
        "INSERT INTO account_position_history "
        "(observation_id, symbol, qty, avg_cost, market_value) "
        "SELECT ?, symbol, qty, avg_cost, market_value FROM positions",
        (observation_id,),
    )


def _row_to_cash(row: sqlite3.Row) -> CashBalance:
    return CashBalance(
        cash=row["cash"],
        buying_power=row["buying_power"],
        total_assets=row["total_assets"],
        market_value=row["market_value"],
    )


def _row_to_risk_transition(row: sqlite3.Row) -> RiskTransition:
    return RiskTransition(
        at=_UTC_EPOCH + timedelta(microseconds=row["at_us"]),
        previous_mode=row["previous_mode"],
        mode=row["mode"],
        reason=row["reason"],
        equity=row["equity"],
        day_start_equity=row["day_start_equity"],
        session_peak_equity=row["session_peak_equity"],
        broker_equity=row["broker_equity"],
        broker_market_value=row["broker_market_value"],
        position_market_value=row["position_market_value"],
        account_received_at=_optional_dt(row["account_received_us"]),
        cash_received_at=_optional_dt(row["cash_received_us"]),
        oldest_held_quote_at=_optional_dt(row["oldest_held_quote_us"]),
        missing_held_quotes=row["missing_held_quotes"],
        day_start_provisional=bool(row["day_start_provisional"]),
    )


def _row_to_quote(row: sqlite3.Row) -> Quote:
    return Quote(
        symbol=row["symbol"],
        last_price=row["last_price"],
        prev_close=row["prev_close"],
        open=row["open"],
        high=row["high"],
        low=row["low"],
        volume=row["volume"],
        ts=_dt(row["ts_us"]),
    )


def _row_to_fill(row: sqlite3.Row) -> Fill:
    return Fill(
        order_id=row["order_id"],
        symbol=row["symbol"],
        side=OrderSide(row["side"]),
        qty=row["qty"],
        price=row["price"],
        ts=_dt(row["ts_us"]),
        ref=row["ref"],
    )


def _row_to_order(row: sqlite3.Row) -> Order:
    return Order(
        order_id=row["order_id"],
        symbol=row["symbol"],
        side=OrderSide(row["side"]),
        qty=row["qty"],
        limit_price=row["limit_price"],
        status=OrderStatus(row["status"]),
        status_code=row["status_code"],
        filled_qty=row["filled_qty"],
        avg_fill_price=row["avg_fill_price"],
        ref=row["ref"],
        created_at=_dt(row["created_us"]),
        updated_at=_dt(row["updated_us"]),
        arrival_price=row["arrival_price"],
    )


def _row_to_event(row: sqlite3.Row) -> ExecutionEvent:
    return ExecutionEvent(
        event_id=row["event_id"],
        kind=row["kind"],
        symbol=row["symbol"],
        detail=row["detail"],
        order_id=row["order_id"],
        ref=row["ref"],
        at=_dt(row["at_us"]),
        resolved_at=_dt(row["resolved_us"]) if row["resolved_us"] else None,
    )


def _row_to_equity(row: sqlite3.Row) -> EquitySnapshot:
    return EquitySnapshot(
        at=_dt(row["ts_us"]),
        total_assets=row["total_assets"],
        cash=row["cash"],
        market_value=row["market_value"],
        spy_price=row["spy_price"],
        risk_mode=PortfolioRiskMode(row["risk_mode"]) if row["risk_mode"] else None,
        account_sync_age_s=row["account_sync_age_s"],
        spy_quote_age_s=row["spy_quote_age_s"],
        max_position_quote_age_s=row["max_position_quote_age_s"],
        missing_position_quotes=row["missing_position_quotes"],
    )


def _row_to_plan(row: sqlite3.Row) -> SymbolPlan:
    low = row["limit_low"]
    high = row["limit_high"]
    band = (float(low), float(high)) if low is not None and high is not None else None
    return SymbolPlan(
        plan_id=row["plan_id"],
        symbol=row["symbol"],
        stance=PlanStance(row["stance"]),
        requested_weight=row["requested_weight"],
        approved_weight=row["approved_weight"],
        urgency=Urgency(row["urgency"]),
        limit_band=band,
        stop_price=row["stop_price"],
        take_profit_price=row["take_profit_price"],
        watch_levels=_decode_floats(row["watch_levels_json"]),
        hold_overnight=bool(row["hold_overnight"]),
        confidence=row["confidence"],
        thesis=row["thesis"],
        invalidation=row["invalidation"],
        reason=row["reason"],
        config_hash=row["config_hash"],
        updated_at=_dt(row["updated_us"]),
        originating_run_id=row["originating_run_id"],
        adjustments=tuple(str(item) for item in json.loads(row["adjustments_json"])),
    )


def _row_to_watchlist_revision(row: sqlite3.Row) -> WatchlistRevision:
    return WatchlistRevision(
        revision_id=row["revision_id"],
        updated_at=_dt(row["updated_us"]),
        source=cast(Literal["screen", "fixed", "startup"], row["source"]),
        screen_id=row["screen_id"],
        symbols=_decode_strings(row["symbols_json"]),
        entries=tuple(
            WatchlistEntry.model_validate(entry) for entry in json.loads(row["entries_json"])
        ),
    )


def _row_to_screen(row: sqlite3.Row) -> ScreenRecord:
    return ScreenRecord(
        screen_id=row["screen_id"],
        phase=cast(Literal["pre_open", "post_open"], row["phase"]),
        bootstrap=bool(row["bootstrap"]),
        at=_dt(row["at_us"]),
        universe_count=row["universe_count"],
        candidates=tuple(
            RankedCandidate.model_validate(c) for c in json.loads(row["candidates_json"])
        ),
    )


def _row_to_trigger(row: sqlite3.Row) -> PendingTrigger:
    raw: Any = json.loads(row["details_json"])
    details = dict(cast(dict[str, Any], raw)) if isinstance(raw, dict) else {}
    return PendingTrigger(
        trigger_id=row["trigger_id"],
        type=TriggerType(row["type"]),
        symbol=row["symbol"],
        ts=_dt(row["ts_us"]),
        details=details,
    )


def _row_to_agent_run(row: sqlite3.Row) -> AgentRunRecord:
    columns = row.keys()
    decision = row["decision_turn_json"] if "decision_turn_json" in columns else None
    return AgentRunRecord(
        run_id=row["run_id"],
        lane=cast(Literal[1, 2], int(row["lane"])),
        role=row["role"],
        symbols=_decode_strings(row["symbols_json"]),
        prompt=row["prompt"],
        tool_calls_json=row["tool_calls_json"],
        accepted_count=row["accepted_count"],
        rejected_errors=_decode_strings(row["rejected_json"]),
        num_turns=row["num_turns"],
        credits=row["credits"],
        duration_s=row["duration_s"],
        timed_out=bool(row["timed_out"]),
        started_at=_dt(row["started_us"]),
        completed=bool(row["completed"]) if "completed" in columns else True,
        model=row["model"] if "model" in columns else None,
        system_prompt_sha256=row["system_prompt_sha256"]
        if "system_prompt_sha256" in columns
        else None,
        tools_sha256=row["tools_sha256"] if "tools_sha256" in columns else None,
        sdk_version=row["sdk_version"] if "sdk_version" in columns else None,
        decision_turn=DecisionTurn.model_validate_json(decision) if decision is not None else None,
    )


def _decode_floats(payload: str) -> tuple[float, ...]:
    raw: Any = json.loads(payload)
    if not isinstance(raw, list):
        return ()
    return tuple(float(item) for item in cast(list[Any], raw))


def _decode_strings(payload: str) -> tuple[str, ...]:
    raw: Any = json.loads(payload)
    if not isinstance(raw, list):
        return ()
    return tuple(str(item) for item in cast(list[Any], raw))


_ORDER_BROKER_COLUMNS = (
    "order_id",
    "symbol",
    "side",
    "qty",
    "limit_price",
    "status",
    "status_code",
    "filled_qty",
    "avg_fill_price",
    "ref",
    "created_us",
    "updated_us",
)
_ORDER_COLUMNS = ", ".join((*_ORDER_BROKER_COLUMNS, "arrival_price"))
_ORDER_PLACEHOLDERS = ", ".join("?" * (len(_ORDER_BROKER_COLUMNS) + 1))


def _order_tuple(order: Order) -> tuple[Any, ...]:
    return (
        order.order_id,
        order.symbol,
        order.side.value,
        order.qty,
        order.limit_price,
        order.status.value,
        order.status_code,
        order.filled_qty,
        order.avg_fill_price,
        order.ref,
        _us(order.created_at),
        _us(order.updated_at),
        order.arrival_price,
    )


def _has_bar_history(db: sqlite3.Connection, key: tuple[str, str, int]) -> bool:
    """Whether a bar has any history; a bar cached before v8 has none until re-received."""
    return (
        db.execute(
            "SELECT 1 FROM bar_history WHERE symbol=? AND interval=? AND end_us=? LIMIT 1", key
        ).fetchone()
        is not None
    )


def _insert_order_event(
    db: sqlite3.Connection,
    order: Order,
    *,
    seen_at: datetime,
    source: Literal["submitted", "sync"],
) -> None:
    db.execute(
        "INSERT INTO order_events (order_id, status, status_code, filled_qty, avg_fill_price, "
        "broker_updated_us, seen_us, source) VALUES (?,?,?,?,?,?,?,?)",
        (
            order.order_id,
            order.status.value,
            order.status_code,
            order.filled_qty,
            order.avg_fill_price,
            _us(order.updated_at),
            _us(seen_at),
            source,
        ),
    )


def _insert_watchlist_revision(
    db: sqlite3.Connection,
    stamp: int,
    source: Literal["screen", "fixed", "startup"],
    screen_id: int | None,
    symbols: Sequence[str],
    entries: Sequence[WatchlistEntry],
) -> None:
    db.execute(
        "INSERT INTO watchlist_history (updated_us, source, screen_id, symbols_json, "
        "entries_json) VALUES (?,?,?,?,?)",
        (
            stamp,
            source,
            screen_id,
            json.dumps(list(symbols)),
            json.dumps([e.model_dump(mode="json") for e in entries]),
        ),
    )


def _snapshot_quality(
    db: sqlite3.Connection, at: datetime
) -> tuple[float | None, float | None, float | None, int]:
    """Account sync age, SPY quote age, oldest held-position quote age, held symbols unquoted.

    Ages are seconds from receipt to `at`, matching the trading-side freshness gate.
    """
    stamp = _us(at)

    def age(received_us: int | None) -> float | None:
        # Data received after a snapshot's logical time (the session-close snapshot is
        # labelled with the tick that started the close) counts as fresh, not negative.
        if received_us is None:
            return None
        return max(stamp - received_us, 0) / 1_000_000

    sync = db.execute("SELECT ts_us FROM sync_state WHERE key=?", (_ACCOUNT_SYNC_KEY,)).fetchone()
    spy = db.execute(
        "SELECT received_us FROM quote_receipts WHERE symbol=?", (BENCHMARK_SYMBOL,)
    ).fetchone()
    held = db.execute(
        "SELECT r.received_us FROM positions p "
        "LEFT JOIN quote_receipts r ON r.symbol = p.symbol WHERE p.qty != 0"
    ).fetchall()
    received = [row["received_us"] for row in held if row["received_us"] is not None]
    return (
        age(sync["ts_us"] if sync is not None else None),
        age(spy["received_us"] if spy is not None else None),
        age(min(received)) if received else None,
        len(held) - len(received),
    )


def _snapshot_orders_for_reconcile(
    db: sqlite3.Connection, orders: Sequence[Order]
) -> dict[str, tuple[int, int, float | None, float | None]]:
    if not orders:
        return {}
    order_ids = [order.order_id for order in orders]
    placeholders = ",".join("?" for _ in order_ids)
    rows = db.execute(
        f"SELECT order_id, qty, filled_qty, avg_fill_price, arrival_price "
        f"FROM orders WHERE order_id IN ({placeholders})",
        tuple(order_ids),
    ).fetchall()
    return {
        str(row["order_id"]): (
            int(row["qty"]),
            int(row["filled_qty"]),
            float(row["avg_fill_price"]) if row["avg_fill_price"] is not None else None,
            float(row["arrival_price"]) if row["arrival_price"] is not None else None,
        )
        for row in rows
    }


def _matching_partial_cancel(
    orders: Sequence[Order],
    old_orders: Mapping[str, tuple[int, int, float | None, float | None]],
    *,
    symbol: str,
    unexplained: int,
) -> tuple[Order, int, int, int, float | None, float | None] | None:
    candidates: list[tuple[Order, int, int, int, float | None, float | None]] = []
    for order in orders:
        if order.symbol != symbol or order.status is not OrderStatus.CANCELLED:
            continue
        prior = old_orders.get(order.order_id)
        if prior is None:
            continue
        old_qty, old_filled, old_avg, old_arrival = prior
        if order.filled_qty not in (0, old_filled) or order.qty >= old_qty:
            continue
        missing_fill = (old_qty - order.qty) - old_filled
        if missing_fill <= 0:
            continue
        signed = missing_fill if order.side is OrderSide.BUY else -missing_fill
        if signed == unexplained:
            candidates.append((order, missing_fill, old_qty, old_filled, old_avg, old_arrival))
    return candidates[0] if len(candidates) == 1 else None


def _resolve_reconcile_price(
    db: sqlite3.Connection,
    order: Order,
    old_arrival: float | None,
) -> float | None:
    """Pick a limit-compliant fill price estimate when moomoo drops cum_qty/avg_fill_price."""
    if order.limit_price is not None and order.limit_price > 0:
        return round(float(order.limit_price), 4)
    quote_row = db.execute(
        "SELECT last_price FROM quotes WHERE symbol=?", (order.symbol,)
    ).fetchone()
    quote_price = float(quote_row["last_price"]) if quote_row is not None else None
    price = next(
        (
            float(p)
            for p in (quote_price, old_arrival, order.arrival_price)
            if p is not None and p > 0
        ),
        None,
    )
    return round(price, 4) if price is not None else None


def _reconcile_partial_cancels(
    db: sqlite3.Connection,
    orders: Sequence[Order],
    old_positions: Mapping[str, int],
    new_positions: Mapping[str, int],
    old_orders: Mapping[str, tuple[int, int, float | None, float | None]],
    fills: list[Fill],
    *,
    at: datetime,
) -> None:
    """Recover fills lost when moomoo shrinks a partially filled order's qty upon cancellation."""
    explained: defaultdict[str, int] = defaultdict(int)
    for fill in fills:
        explained[fill.symbol] += fill.qty if fill.side is OrderSide.BUY else -fill.qty
    for symbol in sorted(set(old_positions) | set(new_positions)):
        unexplained = (new_positions.get(symbol, 0) - old_positions.get(symbol, 0)) - explained[
            symbol
        ]
        if unexplained == 0:
            continue
        match = _matching_partial_cancel(orders, old_orders, symbol=symbol, unexplained=unexplained)
        if match is None:
            continue
        order, missing_fill, old_qty, old_filled, old_avg, old_arrival = match
        fill_price = _resolve_reconcile_price(db, order, old_arrival)
        if fill_price is None:
            logger.warning(
                "cannot reconcile partial-fill-on-cancel for %s order %s: no positive price",
                symbol,
                order.order_id,
            )
            continue
        new_cum = old_filled + missing_fill
        inserted = db.execute(
            "INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?)",
            (
                order.order_id,
                new_cum,
                order.symbol,
                order.side.value,
                missing_fill,
                fill_price,
                _us(order.updated_at),
                order.ref,
            ),
        ).rowcount
        if not inserted:
            continue
        prior_total = (old_avg or 0.0) * old_filled
        new_avg = round((prior_total + fill_price * missing_fill) / new_cum, 4)
        reconciled = order.model_copy(
            update={"qty": old_qty, "filled_qty": new_cum, "avg_fill_price": new_avg}
        )
        db.execute(
            "UPDATE orders SET qty=?, filled_qty=?, avg_fill_price=? WHERE order_id=?",
            (old_qty, new_cum, new_avg, order.order_id),
        )
        _insert_order_event(db, reconciled, seen_at=at, source="sync")
        fills.append(
            Fill(
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                qty=missing_fill,
                price=fill_price,
                ts=order.updated_at,
                ref=order.ref,
            )
        )
        logger.warning(
            "reconciled partial-fill-on-cancel (estimated price): %s %s %d @ %.4f "
            "(%s, order %s shrank %d -> %d)",
            order.side.value,
            order.symbol,
            missing_fill,
            fill_price,
            order.ref,
            order.order_id,
            old_qty,
            order.qty,
        )


def _new_fill(order: Order, old_qty: int, old_avg: float) -> Fill | None:
    delta = order.filled_qty - old_qty
    if delta <= 0 or order.avg_fill_price is None:
        return None
    # The broker reports a running average; the price of this increment follows from it.
    price = (order.avg_fill_price * order.filled_qty - old_avg * old_qty) / delta
    return Fill(
        order_id=order.order_id,
        symbol=order.symbol,
        side=order.side,
        qty=delta,
        price=round(price, 4),
        ts=order.updated_at,
        ref=order.ref,
    )
