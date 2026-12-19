"""'Eye in the Sky': borrow the signed-in Gemini web session as an on-demand visual cortex.

The local model (qwen2.5) is text-only - it reads the serialized DOM but cannot *see* the
page. When a task stalls, loops, or lands on something the DOM does not explain well (a
canvas, an image-only control, an unexpected modal), Jarvis takes a clean screenshot of the
tab and asks the user's own Gemini session to describe it, then feeds that description back
to the local model as a ``[VISION RADAR]`` note. This adds real visual grounding at zero API
cost and with no extra VRAM: Gemini is multimodal and already authenticated in the Jarvis
Chrome.

The screenshot is written only to ``config.CAPTURE_DIR`` (``vision_snapshot.png``), uploaded
to Gemini over CDP (:meth:`core.gemini_bridge.GeminiBridge.ask` with ``image=``), and the
reply is sanitized before it is handed back. :meth:`VisionRelay.analyze` never raises: on any
failure it returns a report with ``ok=False`` and a reason, so the agent simply continues
without vision instead of crashing.

``python -m core.vision_relay "<goal>"`` screenshots the active tab and prints Gemini's
reading (requires the Jarvis Chrome to be signed in to Google).
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config import ConfigError, get_settings
from core.browser_controls import BrowserControlError, cdp_page
from core.browser_manager import BrowserLaunchError, BrowserManager
from core.gemini_bridge import GeminiBridge, GeminiError, GeminiLoginRequired
from core.sanitizer import clip, sanitize_output

logger = logging.getLogger("jarvis.vision")

SNAPSHOT_NAME = "vision_snapshot.png"
STALL_SNAPSHOT_NAME = "stall_snapshot.png"  # base name/category; recover() adds a timestamp
RADAR_PREFIX = "[VISION RADAR]: Gemini reports visual layout ->"


def _stall_snapshot_name() -> str:
    """A unique, sandbox-safe ``stall_snapshot_<timestamp>.png`` (category ``stall``)."""
    return f"stall_snapshot_{datetime.now():%Y%m%d_%H%M%S}_{int(time.monotonic() * 1000) % 1000:03d}.png"

# The multimodal query Gemini answers about the screenshot. {goal} is the agent's current goal.
_VISION_QUERY = (
    "Analyze this screen capture of my browser. Identify all visible UI controls, input fields, "
    "modals, and data points relevant to this goal: {goal}. Output a concise spatial and actionable "
    "breakdown: list the key clickable elements and fields with their on-screen location (e.g. top-left, "
    "center, right sidebar), note any dialog or popup that is blocking, and suggest the single best next "
    "action. Keep it under 200 words and do not include code."
)
# The explicit recovery prompt used when the agent has stalled (repeated a step 4 times). It
# demands a single, directly executable line so the note fed back to the small model is tiny and
# unambiguous (context bloat was making the 7B ignore long recovery advice).
_RECOVERY_QUERY = (
    "You are resolving an autonomous browser agent stall. The agent is working on this task: '{task}'. "
    "Here is a screenshot of its current screen. Return EXACTLY 1 line of executable instruction in this format:\n"
    "ACTION [click|navigate|input] | TARGET [CSS selector or URL] | VALUE [optional text]\n"
    "Do not explain. Do not add any other text. If nothing can unblock it, reply exactly: ACTION none | TARGET none | VALUE none"
)
# Pulls the single ACTION|TARGET|VALUE line out of Gemini's reply.
_ACTION_LINE_RE = re.compile(r"ACTION\s*\|?.*?TARGET\s*\|?.*", re.IGNORECASE)
_GIVE_UP_LINE_RE = re.compile(r"ACTION\s*\|?\s*none\b", re.IGNORECASE)
_MAX_SUMMARY_CHARS = 1500
# Phrases that mean Gemini could not actually help, so Jarvis must abort rather than retry.
_GAVE_UP_RE = re.compile(
    r"\b(?:i\s+)?(?:can(?:'|’)?t|cannot|can not|unable to|not able to)\s+(?:help|tell|determine|see|identify|find|assist)"
    r"|\bno (?:visible |obvious )?(?:error|element|button|blocker|issue)\b"
    r"|\bnot enough (?:information|context|detail)\b"
    r"|\b(?:unclear|hard to tell|difficult to determine)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class VisionReport:
    """Result of one visual audit."""

    goal: str
    ok: bool
    summary: str  # Gemini's reading, sanitized ("" when it failed)
    detail: str  # why it failed, for the user ("" on success)
    snapshot_path: Path | None
    elapsed_s: float

    @property
    def radar_line(self) -> str:
        """The note fed back to the local model (or a short failure note)."""
        if self.ok and self.summary:
            return f"{RADAR_PREFIX} {self.summary}"
        return f"{RADAR_PREFIX} (vision unavailable: {self.detail or 'no description produced'})"

    @property
    def concise_action(self) -> str:
        """The single ``ACTION | TARGET | VALUE`` recovery line, or the first non-empty line."""
        match = _ACTION_LINE_RE.search(self.summary or "")
        if match:
            return clip(" ".join(match.group(0).split()), 300)
        first = next((line.strip() for line in (self.summary or "").splitlines() if line.strip()), "")
        return clip(first, 300)

    @property
    def gave_up(self) -> bool:
        """True when Gemini succeeded but effectively said it cannot help (so Jarvis should abort)."""
        if not self.ok:
            return False
        if _GIVE_UP_LINE_RE.search(self.summary):  # the explicit "ACTION none" sentinel
            return True
        # Free-text "I can't help" only counts when Gemini did not also give a real action line.
        return bool(_GAVE_UP_RE.search(self.summary)) and not _ACTION_LINE_RE.search(self.summary)

    @property
    def helpful(self) -> bool:
        """A usable visual resolution: Gemini answered and did not give up."""
        return self.ok and not self.gave_up


class VisionRelay:
    """Screenshots the active tab and has the signed-in Gemini session describe it."""

    def __init__(
        self,
        browser_manager: BrowserManager,
        gemini_bridge: GeminiBridge,
        *,
        snapshot_name: str = SNAPSHOT_NAME,
    ) -> None:
        self._browser = browser_manager
        self._gemini = gemini_bridge
        self._snapshot_name = snapshot_name

    async def recover(self, task: str, *, target_id: str | None = None) -> VisionReport:
        """Stall-recovery audit: screenshot to a timestamped ``stall_snapshot_*.png`` and ask the
        concise recovery prompt. Timestamped names let the capture sandbox's 10-image FIFO keep a
        short rolling history of stalls instead of overwriting a single file."""
        prompt = _RECOVERY_QUERY.format(task=clip((task or "the current task").strip(), 300))
        return await self.analyze(task, target_id=target_id, prompt=prompt, snapshot_name=_stall_snapshot_name())

    async def analyze(
        self, goal: str, *, target_id: str | None = None, prompt: str | None = None, snapshot_name: str | None = None
    ) -> VisionReport:
        """Capture ``target_id`` (or the active tab) and return Gemini's visual breakdown.

        Never raises: failures come back as a report with ``ok=False`` and a reason.
        """
        goal = (goal or "understand the current screen").strip()
        started = time.monotonic()
        try:
            snapshot = await self._capture(target_id, snapshot_name or self._snapshot_name)
        except (BrowserControlError, BrowserLaunchError) as exc:
            return self._failed(goal, f"could not screenshot the page ({exc})", None, started)

        query = prompt or _VISION_QUERY.format(goal=clip(goal, 300))
        try:
            reply = await self._gemini.ask(query, image=snapshot)
        except GeminiLoginRequired as exc:
            return self._failed(goal, str(exc), snapshot, started)
        except GeminiError as exc:
            return self._failed(goal, f"Gemini could not read the screenshot ({exc})", snapshot, started)
        except Exception as exc:  # defensive: vision must never crash the task
            logger.exception("Vision relay failed")
            return self._failed(goal, f"unexpected error ({type(exc).__name__})", snapshot, started)

        summary = clip(sanitize_output(reply.text, restructure=False), _MAX_SUMMARY_CHARS)
        if not summary:
            return self._failed(goal, "Gemini returned no description", snapshot, started)
        elapsed = time.monotonic() - started
        logger.info("Vision radar ready in %.1f s (%d chars).", elapsed, len(summary))
        return VisionReport(goal, True, summary, "", snapshot, elapsed)

    async def _capture(self, target_id: str | None, snapshot_name: str) -> Path:
        async with cdp_page(self._browser, target_id) as page:
            return await page.screenshot(snapshot_name)

    def _failed(self, goal: str, detail: str, snapshot: Path | None, started: float) -> VisionReport:
        logger.info("Vision radar unavailable: %s", detail)
        return VisionReport(goal, False, "", detail, snapshot, time.monotonic() - started)


async def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s [%(name)s] %(message)s")
    logging.getLogger("cdp_use").setLevel(logging.WARNING)
    goal = " ".join(argv) or "understand the current screen"
    try:
        settings = get_settings()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    browser = BrowserManager(settings)
    try:
        await browser.ensure_running()
    except BrowserLaunchError as exc:
        logger.error("%s", exc)
        return 1
    relay = VisionRelay(browser, GeminiBridge(browser, response_timeout_s=settings.gemini_timeout))
    report = await relay.analyze(goal)
    if report.ok:
        logger.info("Snapshot: %s", report.snapshot_path)
        print(report.radar_line)
        return 0
    logger.error("Vision failed: %s", report.detail)
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
