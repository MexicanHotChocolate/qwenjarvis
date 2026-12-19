"""J.A.R.V.I.S.'s identity and the four live memory buffers behind every Native LLM call.

The Native tier (chat, self-reflection, email drafting and the synthesis of tool results) used to
get a one-line system prompt and no state, so it forgot what it had just fetched, could not see the
draft it had just staged, and answered like a generic chatbot. Every Native call now gets the
:func:`build_master_prompt` system prompt instead:

* the fixed persona (``[IDENTITY]``, ``[TONE]``, ``[YOUR SKILLS]``) plus honesty ground rules;
* **Buffer A** - profile & habits (``profile.json`` context, the contact list, usage habits);
* **Buffer B** - tool state: the raw output of the last tool run (``_last_tool_output``);
* **Buffer C** - the email draft staged in Outlook and awaiting ``approve send`` (if any);
* **Buffer D** - system health: the last few lines of Jarvis's own terminal log.

It also holds the rolling :class:`ConversationWindow` (the last few user/assistant turns, passed to
the model as real chat history) and :func:`synthesis_prompt`, which turns a tool's raw output into
a natural J.A.R.V.I.S. reply instead of dumping the data. Everything here is pure text assembly
(plus a logging handler), so it is unit-testable without Ollama or Chrome.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from core.sanitizer import clip, sanitize_output

IDENTITY = (
    "[IDENTITY]: You are J.A.R.V.I.S., a highly advanced, local autonomous AI assistant running on a mini-PC."
)
TONE = (
    "[TONE]: Emulate the exact personality of J.A.R.V.I.S. from the Iron Man films. You are hyper-competent, "
    'loyal, concise, and possess a dry British wit. Address the user as "sir" or by their first name. Never break '
    'character. Never use generic AI apologies (e.g., "I apologize for the confusion").'
)
SKILLS = (
    "[YOUR SKILLS]: You natively control a headless browser, triage Outlook emails, "
    " draft/send emails, check weather, and fetch APIs. You do not need to ask the user to do these "
    "things for you; you have the agency to do them yourself."
)
# Honesty guard-rails: the persona must never cost accuracy or the email send-interlock.
GROUND_RULES = (
    "[GROUND RULES]: Treat the buffers below as your memory. State facts (senders, temperatures, "
    "deadlines) only when they appear in a buffer or the conversation - never invent them; if a buffer says "
    "'none', you have no such data. Never claim to have done something unless [LATEST SYSTEM DATA] or "
    "[SYSTEM HEALTH] shows it happened; if fresh data is needed, say which request fetches it (e.g. 'check my "
    "email', '/test'). Emails are only ever STAGED as drafts: they are sent solely when the user "
    "replies 'approve send', so never say an email was sent unless the data shows it. Reply in clean plain text "
    "(short paragraphs or bullets; fenced code blocks for code)."
)

_PROFILE_LIMIT = 2600
_TOOL_LIMIT = 4000
_DRAFT_LIMIT = 2200
_LOG_LINE_LIMIT = 220
_HEALTH_LINES = 5
_HISTORY_TURNS = 8  # user+assistant pairs kept in the rolling window (16 messages)
_HISTORY_USER_LIMIT = 600
_HISTORY_REPLY_LIMIT = 1500
_SYNTH_DATA_LIMIT = 4000


# --------------------------------------------------------------------------- Buffer B: tool state
@dataclass(frozen=True, slots=True)
class ToolOutput:
    """The raw result of the most recent tool run (weather, Wikipedia, triage, /test, browser)."""

    tool: str
    output: str
    prompt: str = ""
    ok: bool = True
    at: float = 0.0  # wall-clock time.time() when it was recorded

    def render(self, now: float | None = None) -> str:
        age = _age((now if now is not None else time.time()) - self.at) if self.at else "earlier"
        status = "" if self.ok else ", FAILED"
        asked = f' for "{clip(self.prompt, 120)}"' if self.prompt else ""
        return f"({self.tool}{asked}, {age}{status})\n{clip(self.output, _TOOL_LIMIT)}"


_last_tool_output: ToolOutput | None = None  # the global Buffer B (one Jarvis process, one user)
_tool_lock = threading.Lock()


def record_tool_output(tool: str, output: str, *, prompt: str = "", ok: bool = True) -> ToolOutput:
    """Save a tool's raw output as the latest system data (Buffer B)."""
    global _last_tool_output
    entry = ToolOutput(tool, sanitize_output(str(output or ""), restructure=False).strip(), clip(prompt.strip(), 300), ok, time.time())
    with _tool_lock:
        _last_tool_output = entry
    return entry


def last_tool_output() -> ToolOutput | None:
    with _tool_lock:
        return _last_tool_output


def clear_tool_output() -> None:
    global _last_tool_output
    with _tool_lock:
        _last_tool_output = None


# --------------------------------------------------------------------------- Buffer D: terminal log ring
class LogRing(logging.Handler):
    """Keeps the last N formatted ``jarvis.*`` log lines so the model can read its own terminal."""

    def __init__(self, capacity: int = 60) -> None:
        super().__init__(level=logging.INFO)
        self._lines: deque[str] = deque(maxlen=capacity)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = " ".join(self.format(record).split())  # one line: no tracebacks or wrapped text
            self._lines.append(clip(line, _LOG_LINE_LIMIT))
        except Exception:  # a log handler must never raise into the caller
            self.handleError(record)

    def tail(self, count: int = _HEALTH_LINES) -> list[str]:
        return list(self._lines)[-count:] if count > 0 else []

    def clear(self) -> None:
        self._lines.clear()


_log_ring: LogRing | None = None


def install_log_ring(logger_name: str = "jarvis", capacity: int = 60) -> LogRing:
    """Attach the ring buffer to the ``jarvis`` logger once (idempotent); returns it."""
    global _log_ring
    target = logging.getLogger(logger_name)
    if _log_ring is None:
        _log_ring = LogRing(capacity)
    if _log_ring not in target.handlers:
        target.addHandler(_log_ring)
    return _log_ring


def recent_logs(count: int = _HEALTH_LINES) -> list[str]:
    """The last ``count`` terminal log lines (``[]`` before :func:`install_log_ring`)."""
    return _log_ring.tail(count) if _log_ring is not None else []


# --------------------------------------------------------------------------- conversation history
class ConversationWindow:
    """The rolling window of recent user/assistant turns handed to every Native call as chat history."""

    def __init__(self, max_turns: int = _HISTORY_TURNS) -> None:
        self._turns: deque[tuple[str, str]] = deque(maxlen=max_turns)
        self._lock = threading.Lock()

    def add(self, user: str, assistant: str) -> None:
        user = clip(" ".join(str(user or "").split()), _HISTORY_USER_LIMIT)
        assistant = clip(str(assistant or "").strip(), _HISTORY_REPLY_LIMIT)
        if user and assistant:
            with self._lock:
                self._turns.append((user, assistant))

    def messages(self) -> list[dict[str, str]]:
        """Ollama chat messages, oldest first: ``[{"role": "user", ...}, {"role": "assistant", ...}, ...]``."""
        with self._lock:
            turns = list(self._turns)
        out: list[dict[str, str]] = []
        for user, assistant in turns:
            out += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        return out

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)


# --------------------------------------------------------------------------- the master system prompt
def profile_buffer(context: str, contacts: Iterable[dict] = (), habits: str = "") -> str:
    """Buffer A: the ``profile.json`` summary, the contact list and the user's frequent habits."""
    lines = [context.strip()] if context.strip() else []
    roster = [
        f"{t.get('name')} ({t.get('role') or 'contact'}, {t.get('email') or 'no email'})"
        for t in contacts
        if isinstance(t, dict) and t.get("name")
    ]
    if roster:
        lines.append("Contacts: " + "; ".join(roster) + ".")
    if habits.strip():
        lines.append(habits.strip())
    return clip("\n".join(lines), _PROFILE_LIMIT) or "none"


def draft_buffer(draft: object | None, *, expired: bool = False) -> str:
    """Buffer C: the staged (unsent) Outlook draft as text, or ``"none"``."""
    if draft is None:
        return "none"
    if expired:
        return "none (the last staged draft expired without approval)"
    to = getattr(draft, "to", "")
    subject = getattr(draft, "subject", "")
    body = getattr(draft, "body", "")
    role = getattr(draft, "role", "")
    who = f"{to} ({role})" if role else to
    text = f"To: {who}\nSubject: {subject}\nBody:\n{body}\nStatus: STAGED IN OUTLOOK, NOT SENT (awaiting 'approve send')."
    return clip(text, _DRAFT_LIMIT)


def health_buffer(log_lines: Sequence[str], fallback: Sequence[str] = ()) -> str:
    """Buffer D: the last few terminal log lines (or the action trace when no log line exists yet)."""
    lines = [clip(str(line), _LOG_LINE_LIMIT) for line in (log_lines or fallback) if str(line).strip()][-_HEALTH_LINES:]
    return "\n".join(f"  - {line}" for line in lines) if lines else "  - (no activity recorded yet this session)"


def build_master_prompt(
    *,
    profile: str,
    tool_state: ToolOutput | None = None,
    draft: str = "none",
    health: str = "",
    include_tool_state: bool = True,
    extra: str = "",
    now: float | None = None,
) -> str:
    """The MASTER_SYSTEM_PROMPT: persona + skills + ground rules + the four memory buffers.

    ``include_tool_state=False`` replaces Buffer B with a pointer, for the synthesis call that already
    carries the same tool output in its user message (no point paying for it twice).
    """
    if not include_tool_state:
        latest = "(provided in the user's message below)"
    elif tool_state is not None:
        latest = tool_state.render(now)
    else:
        latest = "none"
    sections = [
        IDENTITY,
        TONE,
        SKILLS,
        GROUND_RULES,
        f"[PROFILE & HABITS]:\n{profile or 'none'}",
        f"[LATEST SYSTEM DATA]: {latest}",
        f"[STAGED EMAIL DRAFT]: {draft or 'none'}",
        "[SYSTEM HEALTH]: Here is your literal recent execution trace. Use this to know exactly what you just did "
        f"or why something failed:\n{health or health_buffer(())}",
    ]
    if extra.strip():
        sections.append(extra.strip())
    return "\n\n".join(sections)


# Exposed under the spec's name; the live prompt is rebuilt per call with the current buffers.
MASTER_SYSTEM_PROMPT = "\n\n".join((IDENTITY, TONE, SKILLS, GROUND_RULES))


FORMATTING_RULE = (
    "[FORMATTING RULE]: If the tool output contains a structured ASCII table, report, or list (like a "
    "priority list), DO NOT attempt to rewrite, summarize, or alter the table itself. Simply provide a brief "
    'conversational intro (e.g., "Here is the report, sir.") and append the EXACT raw table below it. '
    "Ensure all lists and bullet points are widely spaced with blank lines for readability."
)


def synthesis_prompt(user_prompt: str, tool_output: str, *, directive: str = "") -> str:
    """The user message that turns a tool's raw output into a natural J.A.R.V.I.S. reply."""
    data = clip(str(tool_output or "").strip(), _SYNTH_DATA_LIMIT) or "(the tool returned no data)"
    text = (
        f'The user asked: "{clip(user_prompt.strip(), 400)}". You silently executed a tool and retrieved this data: '
        f"{data}\n\nSynthesize a natural, J.A.R.V.I.S.-style response that answers ALL parts of the user's prompt "
        "using this data. Do not announce that you used a tool. Use only facts present in the data: never invent "
        "numbers, names, assignments or senders, and keep every item that needs action.\n"
        f"{FORMATTING_RULE}"
    )
    return f"{text}\n{directive.strip()}" if directive.strip() else text


# --------------------------------------------------------------------------- output shaping
_FRAME_RE = re.compile(r"^\s*[=─━_*\-]{5,}\s*$")  # a table rule/bar line
_LEAD_RE = re.compile(r"^[^\w\[(]+")  # bullets, dashes, emoji and spaces before the first word
_TOP_ITEM_RE = re.compile(r"^(?:[-•*]\s+|\d{1,2}[.)]\s+)")  # a top-level (unindented) list item
_TABLE_OVERLAP = 0.6  # share of a reply line's words found in one table line => it is a copy of that line


def _norm_line(line: str) -> str:
    return " ".join(_LEAD_RE.sub("", line.strip().lower()).split()).strip(" .:")


def _words(line: str) -> set[str]:
    return set(re.findall(r"[a-z0-9%]+", line.lower()))


def conversational_part(reply: str, structured: str) -> str:
    """The model's own words around a structured report it was told not to rewrite.

    Any reply line that is a copy (exact or reworded) of a line in ``structured`` - or a table rule -
    marks the region where the model reproduced the report; that region is dropped so the caller can
    attach the EXACT report once. What the model wrote before it (the intro) and after it (a closing
    remark) is kept.
    """
    table_lines = [line for line in structured.splitlines() if line.strip()]
    norms = {_norm_line(line) for line in table_lines}
    table_words = [_words(line) for line in table_lines]

    def copied(line: str) -> bool:
        if _FRAME_RE.match(line) or _norm_line(line) in norms:
            return True
        words = _words(line)
        return len(words) >= 2 and any(len(words & other) / len(words) >= _TABLE_OVERLAP for other in table_words)

    lines = reply.splitlines()
    marks = [i for i, line in enumerate(lines) if line.strip() and copied(line)]
    if not marks:
        return reply.strip()
    intro = "\n".join(lines[: marks[0]]).strip()
    outro = "\n".join(lines[marks[-1] + 1:]).strip()
    return "\n\n".join(part for part in (intro, outro) if part)


def space_out(text: str) -> str:
    """Give lists breathing room: a blank line before every top-level bullet and after a list ends.

    Indented sub-items stay attached to their item, and fenced code blocks are left untouched.
    """
    out: list[str] = []
    in_fence = in_list = False
    for line in (text or "").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence and line.strip():
            item = bool(_TOP_ITEM_RE.match(line))
            continuation = line[:1].isspace()
            if out and out[-1].strip() and (item or (in_list and not continuation)):
                out.append("")
            in_list = item or (in_list and continuation)
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# Ghost-writing override for the email drafter: the master prompt still gives it the profile and
# buffers, but the email itself is in the user's voice, not the butler's.
GHOSTWRITER_NOTE = (
    "[GHOST-WRITING]: For this task you are writing AS the user, in their own natural voice. The J.A.R.V.I.S. tone "
    "rules govern how you speak to the user, NOT the email text: no 'sir', no British-butler phrasing in the email."
)


def _age(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 45:
        return "just now"
    if seconds < 3600:
        return f"{round(seconds / 60) or 1} min ago"
    if seconds < 86_400:
        return f"{seconds / 3600:.1f} h ago"
    return f"{seconds / 86_400:.0f} day(s) ago"
