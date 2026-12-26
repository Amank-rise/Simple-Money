"""Structured JSON-lines logger writing to both data/app.log and stdout.

Every record carries:
  timestamp, level, request_id, user_id, event, payload
so a single user's entire journey can be reconstructed via GET /logs/{user_id}.
"""

from __future__ import annotations

import json
import sys
import threading
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from config import get_settings

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)

_log_lock = threading.Lock()


def _json_default(obj: Any) -> str:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def log_event(
    event: str,
    *,
    payload: dict[str, Any] | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
    level: str = "INFO",
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Emit a single structured JSON-line event to stdout and the configured log file."""
    target_path = log_path or get_settings().log_path
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "request_id": request_id if request_id is not None else request_id_var.get(),
        "user_id": user_id if user_id is not None else user_id_var.get(),
        "event": event,
        "payload": payload or {},
    }
    line = json.dumps(record, ensure_ascii=False, default=_json_default)

    with _log_lock:
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            # Never crash a financial request if disk logging hits a transient error.
            pass
        try:
            sys.stdout.write(line + "\n")
        except UnicodeEncodeError:
            safe_line = json.dumps(record, ensure_ascii=True, default=_json_default)
            sys.stdout.write(safe_line + "\n")
        sys.stdout.flush()

    return record


def read_user_logs(user_id: str, *, log_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all JSON-line events matching user_id in chronological order."""
    target_path = log_path or get_settings().log_path
    if not target_path.exists():
        return []

    events: list[dict[str, Any]] = []
    with _log_lock:
        with target_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("user_id") == user_id:
                    events.append(entry)
    return events
