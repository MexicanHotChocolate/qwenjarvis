"""Interactive, non-blocking terminal front end (``Jarvis > ``).

stdin is read on a daemon thread and handed to the asyncio loop, so the agent, the
webhook notifier and the prompt all progress independently. Commands are queued in the
:class:`~core.task_manager.TaskManager` and run one at a time; anything typed while a
task runs is queued behind it, and ``/update`` reports status instantly without touching
the browser. Ctrl+C cancels the running task; at an idle prompt it exits Jarvis.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Coroutine
from types import FrameType
from typing import TYPE_CHECKING, Any

from core.task_manager import COMMAND_PREFIXES

if TYPE_CHECKING:
    from core.agent_runner import AgentRunner
    from core.session_state import SessionStore
    from core.task_manager import QueuedTask, TaskManager, TaskOutcome
    from interfaces.webhook_notifier import WebhookNotifier

PROMPT = "Jarvis > "
_EXIT_WORDS = frozenset({"exit", "quit", "bye", "/exit", "/quit"})
_HELP_WORDS = frozenset({"help", "?", "/help"})
_UPDATE_WORDS = frozenset({"/update", "update", "/status", "status"})
_CANCEL_WORDS = frozenset({"cancel", "stop", "/cancel", "/stop"})
_CLEAR_WORDS = frozenset({"clear", "/clear"})
# Friendly phrases that map to a slash command, so the user can type what reads naturally.
_ALIASES: dict[str, str] = {
    "approve send": "/mail send",
    "confirm send": "/mail send",
    "send draft": "/mail send",
    "send it": "/mail send",
    "cancel draft": "/mail discard",
    "discard draft": "/mail discard",
    "discard": "/mail discard",
    "triage": "/mail triage",
    "check mail": "/mail triage",
    "check email": "/mail triage",
    "brief me": "/briefing",
}
_DOUBLE_INTERRUPT_S = 5.0  # a second Ctrl+C within this window while cancelling quits Jarvis
_STATUS_STYLE: dict[str, tuple[str, str]] = {
    "success": ("✔", "32"),
    "failed": ("✖", "31"),
    "incomplete": ("◐", "33"),
    "cancelled": ("■", "33"),
    "error": ("✖", "31"),
}

HELP_TEXT = """\
Type a task in plain English, for example:
  check the weather today, then search YouTube for funny cat videos, then open Hacker News
Tasks that name a portal (Outlook, or any you add in config.py) start there, already signed in.
If a task gets stuck, Jarvis asks the Gemini vision relay to read the screen and keeps going.
Commands:
  /gemini <prompt>            ask Gemini in the Jarvis Chrome and print its answer
  /vision [goal]              have Gemini read the current screen (visual audit)
  /mail triage                read and sort the Outlook unread inbox
  /mail compose <to> | <topic>  draft + tone-check an email and stage it (never auto-sent)
  confirm send / discard draft  send the staged draft, or throw it away
  /briefing                   spoken morning brief: weather + inbox + deadlines
  /audit            self-check: report config, subsystems, memory and capture status
  /test             Free Roam: silently explores GitHub / Hacker News / YouTube until Ctrl+C,
                    saving pruned direct links ("take a break" / "free roam" also work)
  /diagnostics      chaos-mode check: weather + Wikipedia APIs, web navigation, the local model
  make it longer / make it more formal  rewrite the staged draft (re-staged, still never sent)
  /scroll up|down|bottom|top  drive the current page's scroll
  /deadlines [add <text>|done <title>|clear]  show or edit tracked deadlines
  /update                     show what Jarvis is doing right now (also posted to Discord)
  cancel                      stop the running task (Ctrl+C does the same)
  clear                       drop queued tasks
  help / exit                 show this help / quit Jarvis
Anything typed while a task runs is queued behind it. Jarvis never sends an email on its own."""


def enable_ansi_colors() -> bool:
    """Enable VT escape sequences on the Windows console. Returns True when colors are safe to print."""
    if not getattr(sys.stdout, "isatty", lambda: False)():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL

        enable_vt_processing = 0x0004
        enabled = False
        for std_handle in (wintypes.DWORD(-11 & 0xFFFFFFFF), wintypes.DWORD(-12 & 0xFFFFFFFF)):  # stdout, stderr
            handle = kernel32.GetStdHandle(std_handle)
            mode = wintypes.DWORD()
            if not handle or not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                continue
            if mode.value & enable_vt_processing or kernel32.SetConsoleMode(handle, mode.value | enable_vt_processing):
                enabled = True
        return enabled
    except (AttributeError, OSError, ValueError):
        return False


class _StdinReader(threading.Thread):
    """Daemon thread that forwards stdin lines to the event loop.

    It reads the raw stream (``sys.stdin.buffer.raw``) rather than ``sys.stdin``. A
    daemon thread blocked inside Python's buffered reader can abort the interpreter at
    exit ("could not acquire lock for <stdin> at interpreter shutdown").
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        deliver: Callable[[str, str | None], None],
        interrupted_recently: Callable[[], bool],
    ) -> None:
        super().__init__(name="jarvis-stdin", daemon=True)
        self._loop = loop
        self._deliver = deliver
        self._interrupted_recently = interrupted_recently

    def run(self) -> None:
        stream = _raw_stdin()
        if stream is None:
            self._post("eof", None)
            return
        while True:
            try:
                data: Any = stream.readline()
            except (OSError, ValueError):
                data = b""
            if data:
                text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else str(data)
                self._post("line", text.rstrip("\r\n"))
                continue
            # On Windows, Ctrl+C aborts a pending console read, and that surfaces here as an
            # empty read. Give the main thread a moment to record the SIGINT before treating it as EOF.
            time.sleep(0.3)
            if self._interrupted_recently():
                continue
            self._post("eof", None)
            return

    def _post(self, kind: str, text: str | None) -> None:
        with contextlib.suppress(RuntimeError):  # loop already closed during shutdown
            self._loop.call_soon_threadsafe(self._deliver, kind, text)


def _raw_stdin() -> Any:
    stdin = sys.stdin
    if stdin is None:
        return None
    buffer = getattr(stdin, "buffer", None)
    if buffer is None:
        return stdin
    return getattr(buffer, "raw", buffer)


class _Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def __call__(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text


class JarvisCLI:
    """Reads commands from the terminal, queues them and prints results as they finish."""

    def __init__(
        self,
        runner: AgentRunner,
        tasks: TaskManager,
        notifier: WebhookNotifier | None = None,
        *,
        color: bool | None = None,
        session: SessionStore | None = None,
    ) -> None:
        self._runner = runner
        self._tasks = tasks
        self._notifier = notifier
        self._session = session
        self._style = _Style(enable_ansi_colors() if color is None else color)
        self._events: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue()
        self._background: set[asyncio.Task[None]] = set()
        self._last_sigint = 0.0
        self._cancel_requested_at = 0.0
        self._stdin_closed = False

    async def run(self) -> None:
        """Run the prompt loop until the user exits, stdin closes, or Ctrl+C is pressed while idle."""
        loop = asyncio.get_running_loop()
        previous_handler = self._install_sigint_handler(loop)
        _StdinReader(loop, self._post_event, self._interrupted_recently).start()
        worker = asyncio.create_task(
            self._tasks.run_worker(self._execute, on_started=self._on_started, on_finished=self._on_finished),
            name="jarvis-worker",
        )
        print(self._style("Type a task, /gemini <prompt>, /update, or 'help'. Ctrl+C cancels a running task.", "2"))
        self._show_prompt()
        try:
            while True:
                kind, text = await self._events.get()
                if kind == "interrupt":
                    if not self._on_interrupt():
                        break
                elif kind == "eof":
                    self._stdin_closed = True
                    if self._tasks.is_idle:
                        print()
                        break
                elif kind == "idle":
                    if self._stdin_closed:
                        break
                    self._show_prompt()
                elif kind == "line" and not self._on_line(text or ""):
                    break
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGINT, previous_handler)
            await self._shutdown(worker)

    # ------------------------------------------------------------------ input handling

    def _post_event(self, kind: str, text: str | None) -> None:
        self._events.put_nowait((kind, text))

    def _install_sigint_handler(self, loop: asyncio.AbstractEventLoop) -> Any:
        def handler(signum: int, frame: FrameType | None) -> None:
            self._last_sigint = time.monotonic()
            loop.call_soon_threadsafe(self._post_event, "interrupt", None)

        try:
            return signal.signal(signal.SIGINT, handler)
        except ValueError:  # not on the main thread: keep Python's default Ctrl+C behaviour
            return None

    def _interrupted_recently(self) -> bool:
        return time.monotonic() - self._last_sigint < 2.0

    def _on_line(self, text: str) -> bool:
        """Handle one typed line. Returns False when Jarvis should exit."""
        line = text.strip()
        if not line:
            if self._tasks.is_idle:
                self._show_prompt()
            return True
        line = _ALIASES.get(line.lower(), line)  # "confirm send" -> "/mail send", etc.
        word = line.lower()
        head = word.split()[0]
        if word in _EXIT_WORDS:
            return False
        if word in _UPDATE_WORDS:
            self._spawn(self._report_status())  # shows the prompt again when done
            return True
        if word in _HELP_WORDS:
            print(HELP_TEXT)
        elif word in _CANCEL_WORDS:
            if self._cancel_current():
                self._note("Cancelling the current task...", "33")
            else:
                self._note("No task is running.", "2")
        elif word in _CLEAR_WORDS:
            self._note(f"Dropped {self._tasks.clear_queue()} queued task(s).", "2")
        elif head.startswith("/") and head not in COMMAND_PREFIXES:
            self._note(f"Unknown command {line.split()[0]}. Type help for the list.", "31")
        else:
            busy = not self._tasks.is_idle
            try:
                task, position = self._tasks.submit(line)
            except ValueError as exc:
                self._note(str(exc), "33")
            else:
                self._save_state()
                if busy:
                    self._note(f"Queued (position {position}): {task.label}", "36")
                return True
        if self._tasks.is_idle:
            self._show_prompt()
        return True

    def _on_interrupt(self) -> bool:
        """Handle Ctrl+C. Returns False when Jarvis should exit."""
        if self._tasks.current is None:
            print()
            return False
        now = time.monotonic()
        if self._cancel_requested_at and now - self._cancel_requested_at < _DOUBLE_INTERRUPT_S:
            self._note("Second Ctrl+C: shutting Jarvis down.", "31")
            return False
        dropped = self._tasks.clear_queue()
        self._cancel_current()
        suffix = f" and {dropped} queued task(s)" if dropped else ""
        self._note(f"Cancelling the current task{suffix}... (press Ctrl+C again to quit Jarvis)", "33")
        return True

    # ------------------------------------------------------------------ task execution

    async def _execute(self, task: QueuedTask) -> TaskOutcome:
        return await self._runner.execute(task, self._notifier)

    def _on_started(self, task: QueuedTask) -> None:
        self._cancel_requested_at = 0.0
        action = "Asking Gemini" if task.kind == "gemini" else "Running"
        self._note(f"▶ {action}: {task.label}", "2")
        self._save_state()

    def _on_finished(self, task: QueuedTask, outcome: TaskOutcome | None, error: BaseException | None) -> None:
        self._print_result(task, outcome, error)
        self._save_state()
        if self._tasks.is_idle:
            self._post_event("idle", None)

    def _save_state(self) -> None:
        """Persist the live queue for crash recovery (best-effort; never interrupts the CLI)."""
        if self._session is None:
            return
        try:
            running = self._tasks.current
            self._session.save(running.task.text if running else None, [task.text for task in self._tasks.pending()])
        except Exception:
            pass

    def _cancel_current(self) -> bool:
        if self._tasks.current is None:
            return False
        self._runner.request_stop()
        if self._tasks.cancel_current():
            self._cancel_requested_at = time.monotonic()
            return True
        return False

    async def _report_status(self) -> None:
        """The ``/update`` report: instant, read-only, printed here and posted to Discord."""
        try:
            snapshot = await self._runner.status_snapshot()
        except Exception as exc:
            self._note(f"Could not build the status report: {exc}", "31")
        else:
            print(self._style(snapshot.render(), "93"), flush=True)
            if self._notifier is not None:
                await self._notifier.send_status(snapshot.as_dict())
        if self._tasks.is_idle:
            self._show_prompt()

    def _spawn(self, coroutine: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _shutdown(self, worker: asyncio.Task[None]) -> None:
        self._runner.request_stop()
        await self._tasks.shutdown(timeout_s=15.0)  # lets browser-use drop its CDP connection cleanly
        if self._session is not None:
            self._session.mark_clean_exit()  # a clean shutdown: the next start should not offer recovery
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker
        for task in list(self._background):
            task.cancel()
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)

    # ------------------------------------------------------------------ output

    def _show_prompt(self) -> None:
        print(self._style(PROMPT, "1;36"), end="", flush=True)

    def _note(self, message: str, color: str) -> None:
        print(self._style(message, color), flush=True)

    def _print_result(self, task: QueuedTask, outcome: TaskOutcome | None, error: BaseException | None) -> None:
        if isinstance(error, asyncio.CancelledError):
            status, text = "cancelled", "Task cancelled."
        elif error is not None:
            status, text = "error", f"{type(error).__name__}: {error}"
        elif outcome is not None:
            status, text = outcome.status, outcome.result
        else:
            status, text = "error", "No result."
        icon, color = _STATUS_STYLE.get(status, ("•", "0"))
        header = f"{icon} {status}"
        if outcome is not None:
            header += " · Gemini" if outcome.source == "gemini" else f" · {outcome.steps} step(s)"
            header += f" · {outcome.duration_s:.1f}s"
        width = max(40, shutil.get_terminal_size((100, 24)).columns - 4)
        print()
        print(self._style(f"┌─ {header}", color))
        for paragraph in text.splitlines() or [""]:
            for line in textwrap.wrap(paragraph, width=width, replace_whitespace=False) or [""]:
                print(self._style("│ ", color) + line)
        print(self._style("└" + "─" * min(width, 60), color), flush=True)
