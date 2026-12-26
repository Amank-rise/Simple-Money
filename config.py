"""Central configuration and business-rule constants for Kuber.AI Digital Gold backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


def load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing env vars."""
    if not env_path.is_file():
        return
    try:
        content = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_decimal(name: str, default: str) -> Decimal:
    raw = os.getenv(name, default).strip()
    return Decimal(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    app_name: str = "Kuber.AI Digital Gold Backend"
    app_version: str = "1.0.0"

    # Storage paths
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    db_path: Path = Path(os.getenv("DB_PATH", "data/kuber.db"))
    log_path: Path = Path(os.getenv("LOG_PATH", "data/app.log"))

    # Business rules (strict Decimal constants — no floats anywhere)
    min_purchase_inr: Decimal = _env_decimal("MIN_PURCHASE_INR", "10.00")
    max_purchase_inr: Decimal = _env_decimal("MAX_PURCHASE_INR", "200000.00")
    gst_rate: Decimal = _env_decimal("GST_RATE", "0.03")
    currency: str = "INR"
    gold_purity: str = "24K 999.9"

    # Gold price source & cache TTL
    gold_price_api_url: str = os.getenv("GOLD_PRICE_API_URL", "").strip()
    default_gold_price_per_gram: Decimal = _env_decimal("DEFAULT_GOLD_PRICE_PER_GRAM", "13450.00")
    price_timeout_seconds: int = _env_int("PRICE_TIMEOUT_SECONDS", 5)
    price_cache_ttl_seconds: int = _env_int("PRICE_CACHE_TTL_SECONDS", 60)
    price_cache_max_rows: int = _env_int("PRICE_CACHE_MAX_ROWS", 100)

    # Optional LLM configuration (Gemini free tier preferred, Groq fallback)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
    llm_timeout_seconds: int = _env_int("LLM_TIMEOUT_SECONDS", 8)
    llm_circuit_failure_threshold: int = _env_int("LLM_CIRCUIT_FAILURE_THRESHOLD", 3)
    llm_circuit_reset_seconds: int = _env_int("LLM_CIRCUIT_RESET_SECONDS", 60)

    # Rate limiting (sliding window per client key)
    rate_limit_enabled: bool = _env_bool("RATE_LIMIT_ENABLED", True)
    rate_limit_default_rpm: int = _env_int("RATE_LIMIT_DEFAULT_RPM", 120)
    rate_limit_chat_rpm: int = _env_int("RATE_LIMIT_CHAT_RPM", 30)
    rate_limit_window_seconds: int = _env_int("RATE_LIMIT_WINDOW_SECONDS", 60)

    # Log rotation
    log_max_bytes: int = _env_int("LOG_MAX_BYTES", 10 * 1024 * 1024)
    log_backup_count: int = _env_int("LOG_BACKUP_COUNT", 3)

    # Time-sensitive knowledge anchor (explicitly surfaced instead of silently going stale)
    itr_cycle_label: str = "FY 2025-26 (AY 2026-27)"
    itr_belated_deadline: str = "December 31, 2026"
    knowledge_as_of: str = "December 2026"


def get_settings() -> Settings:
    """Build settings from the current environment (fresh read supports tests)."""
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    return Settings(
        data_dir=data_dir,
        db_path=Path(os.getenv("DB_PATH", str(data_dir / "kuber.db"))),
        log_path=Path(os.getenv("LOG_PATH", str(data_dir / "app.log"))),
        min_purchase_inr=_env_decimal("MIN_PURCHASE_INR", "10.00"),
        max_purchase_inr=_env_decimal("MAX_PURCHASE_INR", "200000.00"),
        gst_rate=_env_decimal("GST_RATE", "0.03"),
        gold_price_api_url=os.getenv("GOLD_PRICE_API_URL", "").strip(),
        default_gold_price_per_gram=_env_decimal("DEFAULT_GOLD_PRICE_PER_GRAM", "13450.00"),
        price_timeout_seconds=_env_int("PRICE_TIMEOUT_SECONDS", 5),
        price_cache_ttl_seconds=_env_int("PRICE_CACHE_TTL_SECONDS", 60),
        price_cache_max_rows=_env_int("PRICE_CACHE_MAX_ROWS", 100),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip(),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 8),
        llm_circuit_failure_threshold=_env_int("LLM_CIRCUIT_FAILURE_THRESHOLD", 3),
        llm_circuit_reset_seconds=_env_int("LLM_CIRCUIT_RESET_SECONDS", 60),
        rate_limit_enabled=_env_bool("RATE_LIMIT_ENABLED", True),
        rate_limit_default_rpm=_env_int("RATE_LIMIT_DEFAULT_RPM", 120),
        rate_limit_chat_rpm=_env_int("RATE_LIMIT_CHAT_RPM", 30),
        rate_limit_window_seconds=_env_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        log_max_bytes=_env_int("LOG_MAX_BYTES", 10 * 1024 * 1024),
        log_backup_count=_env_int("LOG_BACKUP_COUNT", 3),
    )
