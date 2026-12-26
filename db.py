"""SQLite persistence layer with strict UNIQUE idempotency constraints and transactions.

All monetary and gold-gram values are stored as TEXT strings quantized via Decimal
to guarantee zero floating-point drift at rest.
"""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Iterator

from config import get_settings
from money import format_inr

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS price_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    price_per_gram TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'INR',
    source TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sips (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    request_hash TEXT NOT NULL,
    user_id TEXT NOT NULL,
    amount_inr TEXT NOT NULL,
    frequency TEXT NOT NULL CHECK(frequency IN ('daily', 'weekly', 'monthly')),
    start_date TEXT NOT NULL,
    anchor_day INTEGER NOT NULL CHECK(anchor_day BETWEEN 1 AND 31),
    next_due_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active', 'paused', 'cancelled')) DEFAULT 'active',
    instalments_executed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS purchases (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    request_hash TEXT NOT NULL,
    user_id TEXT NOT NULL,
    amount_inr TEXT NOT NULL,
    gold_value_inr TEXT NOT NULL,
    gst_inr TEXT NOT NULL,
    gst_rate TEXT NOT NULL,
    price_per_gram TEXT NOT NULL,
    gold_grams TEXT NOT NULL,
    price_source TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'confirmed',
    source_sip_id TEXT NULL REFERENCES sips(id),
    sip_due_date TEXT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_purchases_user_id ON purchases(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_purchases_source_sip_id ON purchases(source_sip_id);
CREATE INDEX IF NOT EXISTS idx_sips_user_id ON sips(user_id, created_at);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_request_hash(*parts: str) -> str:
    """Create a deterministic SHA-256 hash for idempotency payload verification."""
    canonical = "|".join(parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or get_settings().db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(target),
        timeout=15.0,
        isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Acquire an immediate write lock so concurrent duplicate keys serialize cleanly."""
    conn.execute("BEGIN IMMEDIATE;")
    try:
        yield conn
        if conn.in_transaction:
            conn.execute("COMMIT;")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise


def init_db(db_path: Path | None = None) -> None:
    """Create tables/indexes and seed initial price cache if empty."""
    settings = get_settings()
    target = db_path or settings.db_path
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
        row = conn.execute("SELECT COUNT(*) AS cnt FROM price_cache;").fetchone()
        if row is not None and int(row["cnt"]) == 0:
            conn.execute(
                """
                INSERT INTO price_cache (price_per_gram, currency, source, fetched_at)
                VALUES (?, ?, ?, ?);
                """,
                (
                    format_inr(settings.default_gold_price_per_gram),
                    settings.currency,
                    "seed_reference",
                    utc_now_iso(),
                ),
            )


def cache_price(
    conn: sqlite3.Connection,
    price_per_gram: Decimal,
    source: str,
    *,
    max_rows: int = 100,
) -> dict[str, str]:
    fetched_at = utc_now_iso()
    formatted = format_inr(price_per_gram)
    conn.execute(
        """
        INSERT INTO price_cache (price_per_gram, currency, source, fetched_at)
        VALUES (?, 'INR', ?, ?);
        """,
        (formatted, source, fetched_at),
    )
    if max_rows > 0:
        conn.execute(
            """
            DELETE FROM price_cache
            WHERE id NOT IN (
                SELECT id FROM price_cache ORDER BY id DESC LIMIT ?
            );
            """,
            (max_rows,),
        )
    return {
        "price_per_gram": formatted,
        "currency": "INR",
        "source": source,
        "fetched_at": fetched_at,
    }


def get_latest_cached_price(conn: sqlite3.Connection) -> dict[str, str] | None:
    row = conn.execute(
        """
        SELECT price_per_gram, currency, source, fetched_at
        FROM price_cache
        ORDER BY id DESC
        LIMIT 1;
        """
    ).fetchone()
    if row is None:
        return None
    return {
        "price_per_gram": row["price_per_gram"],
        "currency": row["currency"],
        "source": row["source"],
        "fetched_at": row["fetched_at"],
    }


def row_to_purchase_dict(row: sqlite3.Row, *, idempotent_replay: bool = False) -> dict[str, object]:
    return {
        "id": row["id"],
        "idempotency_key": row["idempotency_key"],
        "user_id": row["user_id"],
        "amount_inr": row["amount_inr"],
        "gold_value_inr": row["gold_value_inr"],
        "gst_inr": row["gst_inr"],
        "gst_rate": row["gst_rate"],
        "price_per_gram": row["price_per_gram"],
        "gold_grams": row["gold_grams"],
        "price_source": row["price_source"],
        "status": row["status"],
        "source_sip_id": row["source_sip_id"],
        "sip_due_date": row["sip_due_date"],
        "created_at": row["created_at"],
        "idempotent_replay": idempotent_replay,
    }


def row_to_sip_dict(row: sqlite3.Row, *, idempotent_replay: bool = False) -> dict[str, object]:
    return {
        "id": row["id"],
        "idempotency_key": row["idempotency_key"],
        "user_id": row["user_id"],
        "amount_inr": row["amount_inr"],
        "frequency": row["frequency"],
        "start_date": row["start_date"],
        "anchor_day": int(row["anchor_day"]),
        "next_due_date": row["next_due_date"],
        "status": row["status"],
        "instalments_executed": int(row["instalments_executed"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "idempotent_replay": idempotent_replay,
    }
