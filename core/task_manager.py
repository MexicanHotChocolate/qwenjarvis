"""Thread-safe task queue and status tracker for Jarvis.

Front ends (the CLI today) submit commands; a single asyncio worker runs them one at a
time, because every command drives the same Chrome window. The manager records the
running task (including the agent's current step), the queue and the last finished task,
and turns that into the instantaneous ``/update`` report without touching the browser.
All state sits behind a lock, so commands may be submitted from any thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal

from core.browser_manager import CdpStatus

logger = logging.getLogger("jarvis.tasks")

TaskKind = Literal[
    "task", "gemini", "vision", "mail", "briefing", "scroll", "deadlines", "audit", "test", "diagnostics", "native"
]
TaskStatus = Literal["success", "failed", "incomplete", "cancelled", "error"]

# Slash-command prefix -> task kind. Everything else is a natural-language browser task.
COMMAND_PREFIXES: dict[str, TaskKind] = {
    "/gemini": "gemini",
    "/vision": "vision",
    "/mail": "mail",
    "/briefing": "briefing",
    "/brief": "briefing",
    "/scroll": "scroll",
    "/deadlines": "deadlines",
    "/deadline": "deadlines",
    "/audit": "audit",
    "/test": "test",  # Free Roam (runs until Ctrl+C)
    "/diagnostics": "diagnostics",  # the chaos-mode subsystem check (formerly /test)
    "/diag": "diagnostics",
}
GEMINI_PREFIX = "/gemini"  # kept for compatibility with existing imports

# Friendly label shown in the queue / status for each kind (payload appended where useful).
_KIND_LABELS: dict[str, str] = {
    "gemini": "Gemini",
    "vision": "Vision audit",
    "mail": "Email",
    "briefing": "Morning briefing",
    "scroll": "Scroll",
    "deadlines": "Deadlines",
    "audit": "Self-audit",
    "test": "Free Roam (/test)",
    "diagnostics": "System diagnostics",
}


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    """Result of one command, as returned by the agent runner."""

    instruction: str
    status: TaskStatus
    result: str
    steps: int
    duration_s: float
    source: TaskKind = "task"


@dataclass(frozen=True, slots=True)
class QueuedTask:
    """A command waiting for (or undergoing) execution."""

    id: int
    text: str  # exactly what the user typed, e.g. "/gemini explain photosynthesis"
    kind: TaskKind
    payload: str  # the browser instruction, or the Gemini prompt without the prefix
    queued_at: datetime

    @property
    def label(self) -> str:
        if self.kind == "task":
            return self.payload
        base = _KIND_LABELS.get(self.kind, self.kind)
        return f"{base}: {self.payload}" if self.payload else base


@dataclass(frozen=True, slots=True)
class RunningTask:
    task: QueuedTask
    started_at: datetime
    started_monotonic: float
    step: int = 0
    step_detail: str = ""

    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_monotonic


@dataclass(frozen=True, slots=True)
class CompletedTask:
    task: QueuedTask
    status: str
    summary: str
    finished_at: datetime
    duration_s: float


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    """Instantaneous state of Jarvis for the ``/update`` report."""

    generated_at: datetime
    current: RunningTask | None
    queue: tuple[QueuedTask, ...]
    last_completed: CompletedTask | None
    model: str
    cdp: CdpStatus

    @property
    def state(self) -> str:
        return "running" if self.current is not None else "idle"

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the Discord status embed (``WebhookNotifier.send_status``)."""
        current = None
        if self.current is not None:
            elapsed = self.current.elapsed_s()
            current = {
                "label": self.current.task.label,
                "kind": self.current.task.kind,
                "elapsed_s": round(elapsed, 1),
                "elapsed": format_duration(elapsed),
                "step": self.current.step,
                "step_detail": self.current.step_detail,
            }
        last = None
        if self.last_completed is not None:
            last = {
                "label": self.last_completed.task.label,
                "status": self.last_completed.status,
                "summary": self.last_completed.summary,
                "finished_at": self.last_completed.finished_at.isoformat(timespec="seconds"),
                "ago": format_ago(self.last_completed.finished_at, self.generated_at),
            }
        return {
            "state": self.state,
            "generated_at": self.generated_at.isoformat(timespec="seconds"),
            "current": current,
            "queue": [{"position": index, "label": task.label} for index, task in enumerate(self.queue, start=1)],
            "queue_count": len(self.queue),
            "last_completed": last,
            "model": self.model,
            "cdp": {"port": self.cdp.port, "active": self.cdp.active, "browser": self.cdp.browser},
        }

    def render(self) -> str:
        """Multi-line report for the terminal."""
        lines = [f"Jarvis status at {self.generated_at.strftime('%H:%M:%S')}"]
        if self.current is None:
            lines.append("  Status : Idle")
        else:
            running = self.current
            lines.append(f"  Status : Running for {format_duration(running.elapsed_s())}: {running.task.label}")
            if running.step:
                detail = f": {running.step_detail}" if running.step_detail else ""
                lines.append(f"           step {running.step}{detail}")
            elif running.step_detail:  # before the first agent step, e.g. "opening Outlook"
                lines.append(f"           {running.step_detail}")
        if self.queue:
            lines.append(f"  Queue  : {len(self.queue)} task(s)")
            lines.extend(f"           {index}. {task.label}" for index, task in enumerate(self.queue[:10], start=1))
            if len(self.queue) > 10:
                lines.append(f"           ... and {len(self.queue) - 10} more")
        else:
            lines.append("  Queue  : empty")
        lines.append(f"  Model  : {self.model}")
        cdp_state = "active" if self.cdp.active else "NOT reachable"
        browser = f" ({self.cdp.browser})" if self.cdp.active and self.cdp.browser else ""
        lines.append(f"  Chrome : CDP {cdp_state} on port {self.cdp.port}{browser}")
        if self.last_completed is not None:
            last = self.last_completed
            lines.append(
                f"  Last   : {last.status}, {format_ago(last.finished_at, self.generated_at)}: {last.task.label}"
            )
        return "\n".join(lines)


def parse_command(text: str) -> tuple[TaskKind, str]:
    """Split typed text into ``(kind, payload)``.

    ``/gemini <prompt>`` -> ``("gemini", prompt)``, ``/mail triage`` -> ``("mail", "triage")``,
    and so on for every prefix in :data:`COMMAND_PREFIXES`. Anything else is a browser task.
    """
    stripped = text.strip()
    head, _, rest = stripped.partition(" ")
    kind = COMMAND_PREFIXES.get(head.lower())
    if kind is not None:
        return kind, rest.strip()
    return "task", stripped


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def format_ago(moment: datetime, now: datetime) -> str:
    return f"{format_duration((now - moment).total_seconds())} ago"


Executor = Callable[[QueuedTask], Awaitable[TaskOutcome]]
StartedCallback = Callable[[QueuedTask], None]
FinishedCallback = Callable[[QueuedTask, TaskOutcome | None, BaseException | None], None]


class TaskManager:
    """Queues commands, runs them one at a time and reports status."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._queue: deque[QueuedTask] = deque()
        self._ids = itertools.count(1)
        self._current: RunningTask | None = None
        self._current_future: asyncio.Future[TaskOutcome] | None = None
        self._last: CompletedTask | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wakeup: asyncio.Event | None = None
        self._on_done: dict[int, FinishedCallback] = {}  # per-submission completion callbacks (e.g. the Discord bot)

    # ------------------------------------------------------------------ queue

    def submit(self, text: str, *, on_done: FinishedCallback | None = None) -> tuple[QueuedTask, int]:
        """Queue ``text`` and return the task with its queue position (1 = next up).

        Args:
            on_done: optional ``(task, outcome, error)`` callback run when this task finishes,
                in addition to the worker's global ``on_finished`` (used to reply in Discord).

        Raises:
            ValueError: if the command is empty (e.g. ``/gemini`` without a prompt).
        """
        kind, payload = parse_command(text)
        if not payload:
            if kind == "gemini":
                raise ValueError("Usage: /gemini <prompt>")
            if kind == "mail":
                raise ValueError("Usage: /mail triage | /mail compose <to> | <topic>")
            if kind == "task":
                raise ValueError("The task is empty.")
            # vision, briefing, scroll, deadlines all work with no argument (sensible defaults).
        task = QueuedTask(id=next(self._ids), text=text.strip(), kind=kind, payload=payload, queued_at=datetime.now())
        with self._lock:
            self._queue.append(task)
            position = len(self._queue)
            if on_done is not None:
                self._on_done[task.id] = on_done
        self._wake()
        return task, position

    def clear_queue(self) -> int:
        """Drop every pending task; returns how many were dropped."""
        with self._lock:
            for task in self._queue:
                self._on_done.pop(task.id, None)
            dropped = len(self._queue)
            self._queue.clear()
        return dropped

    def pending(self) -> tuple[QueuedTask, ...]:
        with self._lock:
            return tuple(self._queue)

    @property
    def is_idle(self) -> bool:
        with self._lock:
            return self._current is None and not self._queue

    @property
    def current(self) -> RunningTask | None:
        with self._lock:
            return self._current

    # ------------------------------------------------------------------ status

    def record_step(self, step: int, detail: str) -> None:
        """Note the running agent's current step (called from the step callback)."""
        with self._lock:
            if self._current is not None:
                self._current = replace(self._current, step=step, step_detail=detail)

    def snapshot(self, *, model: str, cdp: CdpStatus) -> StatusSnapshot:
        with self._lock:
            return StatusSnapshot(
                generated_at=datetime.now(),
                current=self._current,
                queue=tuple(self._queue),
                last_completed=self._last,
                model=model,
                cdp=cdp,
            )

    # ------------------------------------------------------------------ execution

    async def run_worker(
        self,
        execute: Executor,
        *,
        on_started: StartedCallback | None = None,
        on_finished: FinishedCallback | None = None,
    ) -> None:
        """Run queued tasks one at a time until cancelled."""
        self._loop = asyncio.get_running_loop()
        self._wakeup = asyncio.Event()
        while True:
            task = self._pop()
            if task is None:
                self._wakeup.clear()
                task = self._pop()  # re-check: a submit may have landed just before clear()
                if task is None:
                    await self._wakeup.wait()
                    continue
            await self._run_one(task, execute, on_started, on_finished)

    def cancel_current(self) -> bool:
        """Cancel the running task (the worker moves on to the next one)."""
        with self._lock:
            future = self._current_future
        if future is None or future.done():
            return False
        future.cancel()
        return True

    async def shutdown(self, timeout_s: float = 15.0) -> None:
        """Drop the queue and stop the running task, giving it ``timeout_s`` to clean up."""
        self.clear_queue()
        with self._lock:
            future = self._current_future
        if future is None or future.done():
            return
        future.cancel()
        with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
            await asyncio.wait_for(asyncio.shield(future), timeout=timeout_s)

    def _pop(self) -> QueuedTask | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _wake(self) -> None:
        loop, event = self._loop, self._wakeup
        if loop is None or event is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):  # loop shutting down
            loop.call_soon_threadsafe(event.set)

    async def _run_one(
        self,
        task: QueuedTask,
        execute: Executor,
        on_started: StartedCallback | None,
        on_finished: FinishedCallback | None,
    ) -> None:
        started = RunningTask(task=task, started_at=datetime.now(), started_monotonic=time.monotonic())
        future = asyncio.ensure_future(execute(task))
        with self._lock:
            self._current = started
            self._current_future = future
        _safe_call(on_started, task)
        try:
            await asyncio.wait({future})
        except asyncio.CancelledError:
            # The worker itself is being cancelled (shutdown): stop the task as well.
            future.cancel()
            raise
        finally:
            with self._lock:
                self._current = None
                self._current_future = None

        outcome: TaskOutcome | None = None
        error: BaseException | None = None
        if future.cancelled():
            error = asyncio.CancelledError()
            status, summary = "cancelled", "Cancelled by user."
        elif future.exception() is not None:
            error = future.exception()
            status, summary = "error", f"{type(error).__name__}: {error}"
        else:
            outcome = future.result()
            status, summary = outcome.status, outcome.result
        with self._lock:
            self._last = CompletedTask(
                task=task,
                status=status,
                summary=summary,
                finished_at=datetime.now(),
                duration_s=time.monotonic() - started.started_monotonic,
            )
            per_task = self._on_done.pop(task.id, None)
        _safe_call(on_finished, task, outcome, error)
        _safe_call(per_task, task, outcome, error)


def _safe_call(callback: Callable[..., Any] | None, *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:  # a display problem must never stop the worker
        logger.exception("Task callback failed")
