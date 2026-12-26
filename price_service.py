"""Resilient 24K digital gold price provider with TTL caching and SQLite fallback."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

import httpx

from config import get_settings
from db import cache_price, get_latest_cached_price
from logger import log_event
from money import ZERO, format_inr, quantize_inr


class PriceUnavailableError(RuntimeError):
    """Raised when both the live price feed and SQLite cache are unavailable."""


@dataclass(frozen=True)
class GoldPriceQuote:
    price_per_gram: Decimal
    price_source: str
    currency: str
    fetched_at: str


def _is_cache_fresh(cached: dict[str, str], ttl_seconds: int) -> bool:
    if ttl_seconds <= 0:
        return False
    try:
        fetched = datetime.fromisoformat(cached["fetched_at"])
        if fetched.tzinfo is None:
            fetched = fetched.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - fetched).total_seconds()
        return age <= ttl_seconds
    except (KeyError, ValueError):
        return False


def _fetch_live_price_from_api(url: str, timeout_seconds: int) -> Decimal:
    """Fetch price_per_gram from an external JSON API without touching floats."""
    response = httpx.get(url, timeout=timeout_seconds)
    response.raise_for_status()
    data = json.loads(response.text, parse_float=Decimal)

    raw_price: object = None
    if isinstance(data, dict):
        for key in ("price_per_gram", "price", "rate", "gold_price"):
            if key in data:
                raw_price = data[key]
                break

    if raw_price is None or isinstance(raw_price, bool):
        raise ValueError("Live price response missing numeric price_per_gram field.")

    try:
        parsed = raw_price if isinstance(raw_price, Decimal) else Decimal(str(raw_price))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid price value received: {raw_price!r}") from exc

    if not parsed.is_finite() or parsed <= ZERO:
        raise ValueError(f"Non-positive gold price received: {parsed}")
    return quantize_inr(parsed)


def get_gold_price(
    conn: sqlite3.Connection,
    *,
    simulate_price_outage: bool = False,
    user_id: str | None = None,
) -> GoldPriceQuote:
    """Return current 24K gold price per gram with TTL caching and fallback."""
    settings = get_settings()
    reason: str | None = None
    latest_cached = get_latest_cached_price(conn)

    if simulate_price_outage:
        reason = "simulated_outage"
    elif settings.gold_price_api_url:
        # Serve fresh cached live_api quote to avoid hammering upstream or bloating SQLite
        if (
            latest_cached is not None
            and latest_cached["source"] == "live_api"
            and _is_cache_fresh(latest_cached, settings.price_cache_ttl_seconds)
        ):
            return GoldPriceQuote(
                price_per_gram=Decimal(latest_cached["price_per_gram"]),
                price_source="live_api",
                currency=latest_cached["currency"],
                fetched_at=latest_cached["fetched_at"],
            )
        try:
            live_price = _fetch_live_price_from_api(
                settings.gold_price_api_url,
                settings.price_timeout_seconds,
            )
            cached = cache_price(
                conn,
                live_price,
                source="live_api",
                max_rows=settings.price_cache_max_rows,
            )
            return GoldPriceQuote(
                price_per_gram=Decimal(cached["price_per_gram"]),
                price_source="live_api",
                currency=cached["currency"],
                fetched_at=cached["fetched_at"],
            )
        except Exception as exc:  # noqa: BLE001 — degrade gracefully to cached rate
            reason = f"live_api_error: {type(exc).__name__}: {exc}"
    else:
        ref_price = quantize_inr(settings.default_gold_price_per_gram)
        ref_str = format_inr(ref_price)
        # Reuse existing reference row instead of writing on every read
        if (
            latest_cached is not None
            and latest_cached["price_per_gram"] == ref_str
            and latest_cached["source"] in ("live_reference", "seed_reference")
        ):
            return GoldPriceQuote(
                price_per_gram=ref_price,
                price_source="live_reference",
                currency=latest_cached["currency"],
                fetched_at=latest_cached["fetched_at"],
            )
        cached = cache_price(
            conn,
            ref_price,
            source="live_reference",
            max_rows=settings.price_cache_max_rows,
        )
        return GoldPriceQuote(
            price_per_gram=Decimal(cached["price_per_gram"]),
            price_source="live_reference",
            currency=cached["currency"],
            fetched_at=cached["fetched_at"],
        )

    # Fallback path: read latest cached price from SQLite
    if latest_cached is None:
        log_event(
            "price_unavailable",
            level="ERROR",
            user_id=user_id,
            payload={"reason": reason},
        )
        raise PriceUnavailableError("Gold price feed is temporarily unavailable and cache is empty.")

    log_event(
        "price_fallback_used",
        level="WARNING",
        user_id=user_id,
        payload={
            "reason": reason,
            "fallback_price_per_gram": latest_cached["price_per_gram"],
            "original_source": latest_cached["source"],
            "cached_at": latest_cached["fetched_at"],
            "price_source": "cached_fallback",
        },
    )
    return GoldPriceQuote(
        price_per_gram=Decimal(latest_cached["price_per_gram"]),
        price_source="cached_fallback",
        currency=latest_cached["currency"],
        fetched_at=latest_cached["fetched_at"],
    )
