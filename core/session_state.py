"""Crash-recovery snapshot of the task queue.

Every command drives the same Chrome, so Jarvis runs tasks one at a time and often has a
queue waiting. If Jarvis is killed (crash, power loss, a closed terminal) that queue would
normally be lost. This module persists the in-flight command and the pending queue to a small
JSON file in ``config.STATE_DIR`` and marks whether the last exit was clean. On the next start
Jarvis reads it back: if the previous run ended abnormally with work still queued, it tells the
user what was interrupted and offers to re-queue it.

The snapshot holds only the command text the user typed - no page content, no credentials.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config import STATE_DIR

logger = logging.getLogger("jarvis.session")

_STORE = STATE_DIR / "session.json"


@dataclass(frozen=True, slots=True)
class RecoveredSession:
    """An abnormally-ended previous run with unfinished work."""

    current: str | None  # the command running when Jarvis stopped
    queue: tuple[str, ...]  # commands still queued
    saved_at: datetime

    def commands(self) -> list[str]:
        """All unfinished commands, the interrupted one first, ready to re-queue."""
        pending = [self.current] if self.current else []
        pending.extend(self.queue)
        return pending

    def describe(self) -> str:
        commands = self.commands()
        when = self.saved_at.strftime("%Y-%m-%d %H:%M")
        head = f"Jarvis did not shut down cleanly (last active {when}). {len(commands)} unfinished command(s):"
        return "\n".join([head, *(f"  - {text}" for text in commands)])


class SessionStore:
    """Persists the live queue for crash recovery (thread-safe, atomic writes)."""

    def __init__(self, store: Path = _STORE) -> None:
        self._store = store
        self._lock = threading.RLock()

    def save(self, current: str | None, queue: list[str] | tuple[str, ...]) -> None:
        """Record the running command and queue, flagged as not-yet-cleanly-exited."""
        self._write({
            "updated": datetime.now().isoformat(timespec="seconds"),
            "clean_exit": False,
            "current": current,
            "queue": list(queue),
        })

    def mark_clean_exit(self) -> None:
        """Flag a clean shutdown, so the next start does not offer recovery."""
        self._write({"updated": datetime.now().isoformat(timespec="seconds"), "clean_exit": True, "current": None, "queue": []})

    def recover(self) -> RecoveredSession | None:
        """Return unfinished work from an abnormal previous exit, or ``None``."""
        with self._lock:
            if not self._store.is_file():
                return None
            try:
                data = json.loads(self._store.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        if not isinstance(data, dict) or data.get("clean_exit", True):
            return None
        current = data.get("current") or None
        queue = tuple(str(item) for item in data.get("queue") or [] if str(item).strip())
        if not current and not queue:
            return None
        try:
            saved_at = datetime.fromisoformat(str(data.get("updated")))
        except (TypeError, ValueError):
            saved_at = datetime.now()
        return RecoveredSession(str(current) if current else None, queue, saved_at)

    def clear(self) -> None:
        with self._lock:
            try:
                self._store.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("Could not clear the session store: %s", exc)

    def _write(self, payload: dict) -> None:
        with self._lock:
            temporary = self._store.with_name(self._store.name + ".tmp")
            try:
                temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                temporary.replace(self._store)
            except OSError as exc:
                logger.debug("Could not write the session store: %s", exc)
