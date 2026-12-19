"""Deadline tracker: a durable to-do list of dated tasks.

Jarvis pulls due dates out of email triage
(or the user types them), records them here, and tells the user what is due soon or overdue -
including inside the morning briefing. State is a small JSON file in ``config.STATE_DIR`` that
survives restarts; it is never auto-purged.

The date parser understands the ways due dates are actually written: ISO (``2026-10-10``),
``10/10``, ``today`` / ``tomorrow`` / ``tonight``, weekday names (``Friday``, ``next Tue``) and
``in 3 days`` / ``in 2 weeks``. :meth:`DeadlineTracker.ingest_text` turns lines like
``Project report - due Friday`` into tracked deadlines.

``python -m core.deadlines`` prints the current upcoming/overdue list.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from config import STATE_DIR

logger = logging.getLogger("jarvis.deadlines")

_STORE = STATE_DIR / "deadlines.json"
_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_DUE_SPLIT_RE = re.compile(r"\s*(?:[-–:]|\bdue\b|\bby\b)\s*", re.IGNORECASE)
_END_OF_DAY = (23, 59)
_EPOCH = datetime(1970, 1, 1)  # sentinel for a not-yet-stamped "added" time


@dataclass(frozen=True, slots=True)
class Deadline:
    """One dated task."""

    id: str
    title: str
    due: datetime
    source: str = ""  # e.g. "email", "manual"
    added: datetime = _EPOCH  # replaced with the real time on add()
    done: bool = False

    def days_left(self, now: datetime | None = None) -> int:
        """Whole days until due (negative if overdue), by calendar date."""
        now = now or datetime.now()
        return (self.due.date() - now.date()).days

    def when(self, now: datetime | None = None) -> str:
        days = self.days_left(now)
        if days < 0:
            return f"overdue by {-days} day(s)"
        if days == 0:
            return "due today"
        if days == 1:
            return "due tomorrow"
        return f"due in {days} days ({self.due:%a %b %d})"

    def to_json(self) -> dict[str, str | bool]:
        return {"id": self.id, "title": self.title, "due": self.due.isoformat(),
                "source": self.source, "added": self.added.isoformat(), "done": self.done}

    @classmethod
    def from_json(cls, data: dict) -> Deadline | None:
        try:
            return cls(
                id=str(data["id"]), title=str(data["title"]), due=datetime.fromisoformat(str(data["due"])),
                source=str(data.get("source", "")), added=datetime.fromisoformat(str(data.get("added", "1970-01-01"))),
                done=bool(data.get("done", False)),
            )
        except (KeyError, ValueError):
            return None


class DeadlineTracker:
    """A persistent, thread-safe list of dated tasks."""

    def __init__(self, store: Path = _STORE) -> None:
        self._store = store
        self._lock = threading.RLock()
        self._items: dict[str, Deadline] = {}
        self._load()

    def add(self, title: str, due: datetime, *, source: str = "manual") -> Deadline:
        """Add (or update) a deadline. Same title + due date is treated as the same item."""
        title = " ".join(title.split()).strip() or "(untitled)"
        key = _key(title, due)
        with self._lock:
            deadline = Deadline(id=key, title=title, due=due, source=source, added=datetime.now(),
                                done=self._items[key].done if key in self._items else False)
            self._items[key] = deadline
            self._save()
        return deadline

    def ingest_text(self, text: str, *, source: str = "", now: datetime | None = None) -> list[Deadline]:
        """Parse ``"<title> due <when>"`` lines into deadlines. Lines without a date are skipped."""
        added: list[Deadline] = []
        for line in text.splitlines():
            parsed = parse_deadline_line(line, now=now)
            if parsed is not None:
                title, due = parsed
                added.append(self.add(title, due, source=source or "ingested"))
        return added

    def mark_done(self, id_or_title: str) -> bool:
        with self._lock:
            key = self._resolve(id_or_title)
            if key is None:
                return False
            self._items[key] = replace(self._items[key], done=True)
            self._save()
            return True

    def remove(self, id_or_title: str) -> bool:
        with self._lock:
            key = self._resolve(id_or_title)
            if key is None:
                return False
            del self._items[key]
            self._save()
            return True

    def clear_done(self) -> int:
        with self._lock:
            done = [key for key, item in self._items.items() if item.done]
            for key in done:
                del self._items[key]
            if done:
                self._save()
            return len(done)

    def all(self, *, include_done: bool = False) -> list[Deadline]:
        with self._lock:
            items = [item for item in self._items.values() if include_done or not item.done]
        return sorted(items, key=lambda item: item.due)

    def upcoming(self, within_days: int = 7, *, now: datetime | None = None) -> list[Deadline]:
        now = now or datetime.now()
        horizon = now.date() + timedelta(days=within_days)
        return [item for item in self.all() if now.date() <= item.due.date() <= horizon]

    def overdue(self, *, now: datetime | None = None) -> list[Deadline]:
        now = now or datetime.now()
        return [item for item in self.all() if item.due.date() < now.date()]

    def report(self, *, within_days: int = 7, now: datetime | None = None) -> str:
        now = now or datetime.now()
        overdue = self.overdue(now=now)
        upcoming = self.upcoming(within_days=within_days, now=now)
        if not overdue and not upcoming:
            return "No deadlines in the tracker for the next week."
        lines: list[str] = []
        if overdue:
            lines.append("Overdue:")
            lines += [f"  - {item.title} ({item.when(now)})" + (f" [{item.source}]" if item.source else "") for item in overdue]
        if upcoming:
            lines.append(f"Due within {within_days} days:")
            lines += [f"  - {item.title} - {item.when(now)}" + (f" [{item.source}]" if item.source else "") for item in upcoming]
        return "\n".join(lines)

    def summary(self, *, within_days: int = 7, now: datetime | None = None) -> str:
        """One-line-ish summary for the briefing / Discord."""
        now = now or datetime.now()
        overdue = self.overdue(now=now)
        upcoming = self.upcoming(within_days=within_days, now=now)
        if not overdue and not upcoming:
            return "Nothing due in the next week."
        bits = []
        if overdue:
            bits.append(f"{len(overdue)} overdue")
        if upcoming:
            soonest = min(upcoming, key=lambda item: item.due)
            bits.append(f"{len(upcoming)} due soon (next: {soonest.title}, {soonest.when(now)})")
        return "; ".join(bits) + "."

    # ------------------------------------------------------------------ persistence

    def _resolve(self, id_or_title: str) -> str | None:
        if id_or_title in self._items:
            return id_or_title
        needle = " ".join(id_or_title.split()).lower()
        return next((key for key, item in self._items.items() if item.title.lower() == needle), None)

    def _load(self) -> None:
        if not self._store.is_file():
            return
        try:
            data = json.loads(self._store.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read the deadline store (%s); starting empty.", exc)
            return
        for entry in data if isinstance(data, list) else []:
            deadline = Deadline.from_json(entry) if isinstance(entry, dict) else None
            if deadline is not None:
                self._items[deadline.id] = deadline

    def _save(self) -> None:
        payload = json.dumps([item.to_json() for item in sorted(self._items.values(), key=lambda item: item.due)], indent=2)
        temporary = self._store.with_name(self._store.name + ".tmp")
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(self._store)
        except OSError as exc:
            logger.warning("Could not save the deadline store: %s", exc)


def parse_deadline_line(line: str, *, now: datetime | None = None) -> tuple[str, datetime] | None:
    """Parse ``"<title> due <when>"`` into ``(title, due)``; returns ``None`` without a usable date."""
    line = line.strip().lstrip("-*• ").strip()
    if not line:
        return None
    parts = _DUE_SPLIT_RE.split(line, maxsplit=1)
    if len(parts) == 2 and parts[0].strip():
        title, when = parts[0], parts[1]
        due = parse_when(when, now=now)
        if due is not None:
            return title.strip(), due
    # No "due" keyword: try a trailing date on the whole line.
    due = parse_when(line, now=now)
    if due is not None:
        title = _DUE_SPLIT_RE.split(line, maxsplit=1)[0].strip() or line
        return title, due
    return None


def parse_when(text: str, *, now: datetime | None = None) -> datetime | None:
    """Parse a due-date phrase into a datetime (end of that day unless a time is given)."""
    now = now or datetime.now()
    raw = text.strip().lower().strip(".")
    if not raw:
        return None

    iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})(?:[ t](\d{1,2}):(\d{2}))?\b", raw)
    if iso:
        year, month, day = int(iso[1]), int(iso[2]), int(iso[3])
        hour, minute = (int(iso[4]), int(iso[5])) if iso[4] else _END_OF_DAY
        return _safe(year, month, day, hour, minute)

    slash = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", raw)
    if slash:
        month, day = int(slash[1]), int(slash[2])
        year = int(slash[3]) + (2000 if slash[3] and len(slash[3]) == 2 else 0) if slash[3] else now.year
        candidate = _safe(year, month, day, *_END_OF_DAY)
        if candidate and not slash[3] and candidate.date() < now.date():
            candidate = _safe(year + 1, month, day, *_END_OF_DAY)  # a bare MM/DD in the past means next year
        return candidate

    if "today" in raw or "tonight" in raw:
        return now.replace(hour=23, minute=59, second=0, microsecond=0)
    if "tomorrow" in raw:
        return (now + timedelta(days=1)).replace(hour=23, minute=59, second=0, microsecond=0)

    rel = re.search(r"in (\d{1,3}) (day|week)s?", raw)
    if rel:
        delta = int(rel[1]) * (7 if rel[2] == "week" else 1)
        return (now + timedelta(days=delta)).replace(hour=23, minute=59, second=0, microsecond=0)

    for name, index in _WEEKDAYS.items():
        if re.search(rf"\b{name}\b", raw):
            ahead = (index - now.weekday()) % 7
            if ahead == 0 or "next" in raw:
                ahead += 7 if ("next" in raw or ahead == 0) else 0
            ahead = ahead or 7  # "monday" on a Monday means the next one
            return (now + timedelta(days=ahead)).replace(hour=23, minute=59, second=0, microsecond=0)
    return None


def _safe(year: int, month: int, day: int, hour: int, minute: int) -> datetime | None:
    try:
        return datetime(year, month, day, hour, minute)
    except ValueError:
        return None


def _key(title: str, due: datetime) -> str:
    import hashlib

    return hashlib.sha1(f"{title.lower()}|{due.date().isoformat()}".encode()).hexdigest()[:12]


def _main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", DeadlineTracker().report())
    return 0


if __name__ == "__main__":
    sys.exit(_main())
