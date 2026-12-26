"""Structured JSON-lines logger writing to both data/app.log and stdout.

Includes size-based log rotation (app.log -> app.log.1 ... app.log.N) and
bounded per-user reads so disk and memory stay bounded over time.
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


def _rotate_if_needed(target_path: Path, max_bytes: int, backup_count: int) -> None:
    if max_bytes <= 0 or backup_count <= 0 or not target_path.exists():
        return
    try:
        if target_path.stat().st_size < max_bytes:
            return
        for idx in range(backup_count, 0, -1):
            dst = target_path.with_name(f"{target_path.name}.{idx}")
            if idx == backup_count and dst.exists():
                dst.unlink()
            if idx > 1:
                prev = target_path.with_name(f"{target_path.name}.{idx - 1}")
                if prev.exists():
                    prev.replace(dst)
            else:
                target_path.replace(dst)
    except OSError:
        pass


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
    settings = get_settings()
    target_path = log_path or settings.log_path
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
            _rotate_if_needed(target_path, settings.log_max_bytes, settings.log_backup_count)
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


def read_user_logs(
    user_id: str,
    *,
    log_path: Path | None = None,
    limit: int = 500,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Return JSON-line events matching user_id across rotated backups in chronological order."""
    settings = get_settings()
    target_path = log_path or settings.log_path
    files: list[Path] = []
    for idx in range(settings.log_backup_count, 0, -1):
        rotated = target_path.with_name(f"{target_path.name}.{idx}")
        if rotated.exists():
            files.append(rotated)
    if target_path.exists():
        files.append(target_path)

    if not files:
        return []

    events: list[dict[str, Any]] = []
    matched = 0
    end_index = offset + limit if limit > 0 else None

    with _log_lock:
        for file_path in files:
            try:
                with file_path.open("r", encoding="utf-8") as handle:
                    for raw_line in handle:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if entry.get("user_id") != user_id:
                            continue
                        if matched >= offset:
                            events.append(entry)
                        matched += 1
                        if end_index is not None and matched >= end_index:
                            return events
            except OSError:
                continue
    return events
