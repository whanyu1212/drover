"""SQLite state store: the core's single source of truth and shared whiteboard (spec section 4).

One writer only: the core process owns the writable connection. The dashboard opens the file
with `read_only=True` (`?mode=ro`). The schema is versioned with `PRAGMA user_version` so new
tables arrive as append-only migrations.

Times are stored as UTC epoch microseconds and returned as UTC-aware datetimes.
"""

import json
import sqlite3
import threading
from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    CoreRuntime,
    DashboardState,
    EquitySnapshot,
    ExecutionEvent,
    Fill,
    LaneActivity,
    Order,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskStateSnapshot,
    SessionActivity,
    SessionReport,
    SymbolPlan,
    TriggerType,
    Urgency,
    WatchlistEntry,
)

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
]

STATE_SCHEMA_VERSION = len(_MIGRATIONS)

_ORDER_SYNC_KEY = "orders"
_HEARTBEAT_KEY = "heartbeat"
_ACCOUNT_SYNC_KEY = "account_updated"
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


def _us(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000)


def _dt(micros: int) -> datetime:
    return datetime.fromtimestamp(micros / 1_000_000, UTC)


class StateStore:
    """Market data, account state, active SymbolPlans and audit history in one SQLite file."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self._read_only = read_only
        self._lock = threading.RLock()
        if read_only:
            self._db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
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

    # Bars and quotes

    def upsert_bars(self, bars: Sequence[Bar], now: datetime) -> list[Bar]:
        """Store bars and return the ones that closed since they were last seen.

        A bar counts as closed once its end is at or before `now`. The newest bar may
        still be forming; it is stored and later overwritten until it closes.
        """
        newly_closed: list[Bar] = []
        with self._transaction() as db:
            for bar in bars:
                closed = bar.end <= now
                key = (bar.symbol, bar.interval.value, _us(bar.end))
                row = db.execute(
                    "SELECT closed FROM bars WHERE symbol=? AND interval=? AND end_us=?", key
                ).fetchone()
                if closed and (row is None or not row["closed"]):
                    newly_closed.append(bar)
                db.execute(
                    """INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)
                    ON CONFLICT (symbol, interval, end_us) DO UPDATE SET
                        open=excluded.open, high=excluded.high, low=excluded.low,
                        close=excluded.close, volume=excluded.volume, closed=excluded.closed""",
                    (*key, bar.open, bar.high, bar.low, bar.close, bar.volume, int(closed)),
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
                self._save_sync_time("quotes_received", received_at)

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
        """Publish a broker refresh and its successful receipt time atomically.

        Pass `complete=False` when `orders` covers only a recent window: the refresh is still
        applied, but it does not count as a full account sync for freshness checks.
        """
        with self._transaction():
            fills = self.apply_orders(orders, synced_at=at)
            self.replace_positions(positions)
            last = self.last_equity_time()
            due = equity_every is not None and (last is None or at - last >= equity_every)
            self.save_cash(cash, at, snapshot=snapshot or bool(fills) or due)
            if complete:
                self._save_sync_time(_ACCOUNT_SYNC_KEY, at)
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
        return fills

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
                db.execute(
                    "INSERT OR REPLACE INTO equity_snapshots "
                    "(ts_us, total_assets, cash, market_value, spy_price, risk_mode) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        _us(at),
                        cash.total_assets,
                        cash.cash,
                        cash.market_value,
                        spy["last_price"] if spy is not None else None,
                        risk["mode"] if risk is not None else None,
                    ),
                )

    def last_equity_time(self) -> datetime | None:
        with self._lock:
            row = self._db.execute("SELECT MAX(ts_us) FROM equity_snapshots").fetchone()
        return _dt(row[0]) if row[0] is not None else None

    def cash(self) -> CashBalance | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM cash WHERE id=1").fetchone()
        if row is None:
            return None
        return CashBalance(
            cash=row["cash"],
            buying_power=row["buying_power"],
            total_assets=row["total_assets"],
            market_value=row["market_value"],
        )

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
                    "SELECT filled_qty, avg_fill_price FROM orders WHERE order_id=?",
                    (order.order_id,),
                ).fetchone()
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

    def record_submitted_order(self, order: Order) -> None:
        """Record a newly placed order immediately so convergence sees it before the next sync."""
        with self._transaction() as db:
            db.execute(
                f"INSERT OR IGNORE INTO orders ({_ORDER_COLUMNS}) VALUES ({_ORDER_PLACEHOLDERS})",
                _order_tuple(order),
            )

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

    def quote_receipts(self) -> dict[str, datetime]:
        """When the latest quote for each symbol was received from the broker."""
        with self._lock:
            rows = self._db.execute("SELECT symbol, received_us FROM quote_receipts").fetchall()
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

    # Watchlist

    def replace_watchlist(self, entries: Sequence[WatchlistEntry], *, updated_at: datetime) -> None:
        stamp = _us(updated_at)
        with self._transaction() as db:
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

    def plan_history(self, symbol: str | None = None, *, limit: int = 50) -> list[SymbolPlan]:
        """Past plan revisions, newest (`plan_id DESC`) first."""
        with self._lock:
            if symbol is None:
                rows = self._db.execute(
                    "SELECT * FROM plan_history ORDER BY plan_id DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT * FROM plan_history WHERE symbol=? ORDER BY plan_id DESC LIMIT ?",
                    (symbol, limit),
                ).fetchall()
        return [_row_to_plan(row) for row in rows]

    def remove_plan(self, symbol: str) -> None:
        """Remove the active whiteboard slot for a flat symbol; `plan_history` stays intact."""
        with self._transaction() as db:
            db.execute("DELETE FROM symbol_plans WHERE symbol=?", (symbol,))

    # Portfolio risk state

    def save_risk_state(self, state: RiskStateSnapshot) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO risk_state VALUES (1,?,?,?,?,?)",
                (
                    state.mode.value,
                    state.day_start_equity,
                    state.session_peak_equity,
                    _us(state.updated_at),
                    _us(state.halted_at) if state.halted_at is not None else None,
                ),
            )

    def risk_state(self) -> RiskStateSnapshot | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM risk_state WHERE id=1").fetchone()
        if row is None:
            return None
        return RiskStateSnapshot(
            mode=PortfolioRiskMode(row["mode"]),
            day_start_equity=row["day_start_equity"],
            session_peak_equity=row["session_peak_equity"],
            updated_at=_dt(row["updated_us"]),
            halted_at=_dt(row["halted_us"]) if row["halted_us"] is not None else None,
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
        with self._transaction() as db:
            cursor = db.execute(
                """INSERT INTO agent_runs (
                    lane, role, symbols_json, prompt, tool_calls_json,
                    accepted_count, rejected_json, num_turns, credits,
                    duration_s, timed_out, started_us, completed
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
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
        return [
            AgentRunRecord(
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
                completed=bool(row["completed"]),
            )
            for row in rows
        ]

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

    def dashboard_state(self, *, limit: int = 100, equity_limit: int = 2500) -> DashboardState:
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
                return DashboardState(
                    cash=self.cash(),
                    positions=tuple(self.positions(limit=limit)),
                    quotes=tuple(self.quotes(limit=limit)),
                    plans=tuple(self.plans(limit=limit)),
                    watchlist=tuple(self.watchlist(limit=limit)),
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
                    agent_runs=tuple(self.agent_runs(limit=limit)),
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
                )
            finally:
                self._db.rollback()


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
