"""Resilient 24K digital gold price provider with SQLite cached fallback."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import httpx

from config import get_settings
from db import cache_price, get_latest_cached_price
from logger import log_event
from money import ZERO, quantize_inr


class PriceUnavailableError(RuntimeError):
    """Raised when both the live price feed and SQLite cache are unavailable."""


@dataclass(frozen=True)
class GoldPriceQuote:
    price_per_gram: Decimal
    price_source: str
    currency: str
    fetched_at: str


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
    """Return current 24K gold price per gram with automatic cached fallback."""
    settings = get_settings()
    reason: str | None = None

    if simulate_price_outage:
        reason = "simulated_outage"
    elif settings.gold_price_api_url:
        try:
            live_price = _fetch_live_price_from_api(
                settings.gold_price_api_url,
                settings.price_timeout_seconds,
            )
            cached = cache_price(conn, live_price, source="live_api")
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
        cached = cache_price(conn, ref_price, source="live_reference")
        return GoldPriceQuote(
            price_per_gram=Decimal(cached["price_per_gram"]),
            price_source="live_reference",
            currency=cached["currency"],
            fetched_at=cached["fetched_at"],
        )

    # Fallback path: read latest cached price from SQLite
    fallback = get_latest_cached_price(conn)
    if fallback is None:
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
            "fallback_price_per_gram": fallback["price_per_gram"],
            "original_source": fallback["source"],
            "cached_at": fallback["fetched_at"],
            "price_source": "cached_fallback",
        },
    )
    return GoldPriceQuote(
        price_per_gram=Decimal(fallback["price_per_gram"]),
        price_source="cached_fallback",
        currency=fallback["currency"],
        fetched_at=fallback["fetched_at"],
    )
