"""SQLite state store: the core's single source of truth (spec section 4).

One writer only: the core's ingestion task owns the connection. The dashboard will open the
file read-only. The schema is versioned with `PRAGMA user_version`; later milestones add
their tables (events, the decision log) as further migrations.

Times are stored as UTC epoch microseconds and returned as UTC-aware datetimes.
"""

import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    Position,
    Quote,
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
]

_ORDER_SYNC_KEY = "orders"
_OPEN_STATUSES = (OrderStatus.SUBMITTED.value, OrderStatus.PARTIALLY_FILLED.value)


def _us(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000)


def _dt(micros: int) -> datetime:
    return datetime.fromtimestamp(micros / 1_000_000, UTC)


class StateStore:
    """Positions, cash, orders, fills, bars and quotes in one SQLite file."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # The ingestion task is the only writer but may call in from worker threads
        # (asyncio.to_thread), one call at a time.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._migrate()

    def close(self) -> None:
        self._db.close()

    @property
    def schema_version(self) -> int:
        return int(self._db.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        version = self.schema_version
        for number, script in enumerate(_MIGRATIONS[version:], start=version + 1):
            # executescript commits first; the version bump is part of the same script.
            self._db.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        with self._db:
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

    def upsert_quotes(self, quotes: Sequence[Quote]) -> None:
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

    def quote(self, symbol: str) -> Quote | None:
        row = self._db.execute("SELECT * FROM quotes WHERE symbol=?", (symbol,)).fetchone()
        if row is None:
            return None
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

    # Account

    def replace_positions(self, positions: Sequence[Position]) -> None:
        """Replace the whole position snapshot: the broker is the truth."""
        with self._transaction() as db:
            db.execute("DELETE FROM positions")
            db.executemany(
                "INSERT INTO positions VALUES (?,?,?,?)",
                [(p.symbol, p.qty, p.avg_cost, p.market_value) for p in positions],
            )

    def positions(self) -> list[Position]:
        rows = self._db.execute("SELECT * FROM positions ORDER BY symbol").fetchall()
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
                db.execute(
                    "INSERT OR REPLACE INTO equity_snapshots VALUES (?,?,?,?)",
                    (_us(at), cash.total_assets, cash.cash, cash.market_value),
                )

    def last_equity_time(self) -> datetime | None:
        row = self._db.execute("SELECT MAX(ts_us) FROM equity_snapshots").fetchone()
        return _dt(row[0]) if row[0] is not None else None

    def cash(self) -> CashBalance | None:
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
                db.execute(
                    "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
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
                    ),
                )
        return fills

    def orders(self, *, open_only: bool = False) -> list[Order]:
        query = "SELECT * FROM orders"
        params: tuple[str, ...] = ()
        if open_only:
            query += " WHERE status IN (?, ?)"
            params = _OPEN_STATUSES
        rows = self._db.execute(query + " ORDER BY created_us DESC", params).fetchall()
        return [
            Order(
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
            )
            for row in rows
        ]

    def last_order_sync(self) -> datetime | None:
        """When the broker's orders were last stored, or None before the first sync."""
        row = self._db.execute(
            "SELECT ts_us FROM sync_state WHERE key=?", (_ORDER_SYNC_KEY,)
        ).fetchone()
        return _dt(row["ts_us"]) if row else None

    def oldest_open_order_time(self) -> datetime | None:
        row = self._db.execute(
            "SELECT MIN(created_us) FROM orders WHERE status IN (?, ?)", _OPEN_STATUSES
        ).fetchone()
        return _dt(row[0]) if row[0] is not None else None

    def fills(self) -> list[Fill]:
        rows = self._db.execute("SELECT * FROM fills ORDER BY ts_us, cum_qty").fetchall()
        return [
            Fill(
                order_id=row["order_id"],
                symbol=row["symbol"],
                side=OrderSide(row["side"]),
                qty=row["qty"],
                price=row["price"],
                ts=_dt(row["ts_us"]),
                ref=row["ref"],
            )
            for row in rows
        ]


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
