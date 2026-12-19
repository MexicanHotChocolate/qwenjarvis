"""Low-level CDP helpers for modern, reactive web pages.

browser-use drives the agent loop, but some jobs need direct, scripted control of a tab:
loading an infinite feed before reading it, forcing a virtualized table (a long
mailbox, a big report) to mount all its rows, taking a clean screenshot for the
vision relay, or clicking a button whose markup shifts between visits. These helpers talk
to Chrome over the DevTools Protocol (``cdp_use``) on the same port 9222 session everything
else uses.

:class:`CDPPage` wraps one attached tab ``(client, session_id)`` and offers:

* :meth:`CDPPage.smart_scroll` - wheel-scroll an infinite feed, stopping when it stops growing.
* :meth:`CDPPage.unfreeze_virtual_dom` - sweep the page so virtualized rows render, then return to the top.
* :meth:`CDPPage.safe_click_with_retry` - try a list of selectors (CSS, ``:has-text(...)`` or the
  exact ``:text-is(...)``) with jitter.
* :meth:`CDPPage.insert_text` / :meth:`CDPPage.press_key` - type into the focused field as real input.
* :meth:`CDPPage.screenshot` - save the viewport to the capture sandbox.

Use :func:`cdp_page` to attach to a tab::

    async with cdp_page(browser_manager, target_id) as page:
        await page.smart_scroll("down", max_swipes=8)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cdp_use.client import CDPClient

from core import artifacts
from core.browser_manager import BrowserManager

logger = logging.getLogger("jarvis.controls")

_DEFAULT_PAUSE_S = 0.6
_EVALUATE_TIMEOUT_S = 10.0
_SEND_TIMEOUT_S = 10.0  # cap on any single CDP call, so input dispatch can never hang forever
_WHEEL_FRACTION = 0.85  # of the viewport height per wheel "swipe"
# key -> (code, Windows virtual key code, text it types) for CDPPage.press_key.
_KEYS: dict[str, tuple[str, int, str]] = {
    "Enter": ("Enter", 13, "\r"),
    "Tab": ("Tab", 9, ""),
    ";": ("Semicolon", 186, ";"),
}

# Metrics of the page's main scroller, used to tell whether a scroll moved or grew the page.
_METRICS_JS = r"""
(() => {
  const se = document.scrollingElement || document.documentElement || document.body;
  return JSON.stringify({
    x: se.scrollLeft, y: se.scrollTop, scrollHeight: se.scrollHeight,
    clientHeight: se.clientHeight, clientWidth: se.clientWidth,
    atBottom: se.scrollTop + se.clientHeight >= se.scrollHeight - 2,
    atTop: se.scrollTop <= 2,
  });
})()
"""

# Centre point of the first visible element matching a CSS selector, optionally filtered by
# :has-text("..."). Returns {x, y} in viewport pixels, or null. Shared shape with portals.py.
_LOCATE_JS = r"""
(selector) => {
  const visible = (el) => {
    const box = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    return box.width > 0 && box.height > 0 && style.visibility !== 'hidden' && style.display !== 'none' &&
      parseFloat(style.opacity || '1') > 0.05 && box.bottom > 0 && box.right > 0 &&
      box.top < innerHeight && box.left < innerWidth;
  };
  const enabled = (el) => !el.disabled && el.getAttribute('aria-disabled') !== 'true';
  const label = (el) => ((el.innerText || el.value || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim());
  // :has-text("x") = label contains x; :text-is("x") = label is exactly x (both case-insensitive).
  const match = selector.match(/^(.*?):(has-text|text-is)\((["'])(.*)\3\)\s*$/);
  let nodes;
  try { nodes = [...document.querySelectorAll(match ? (match[1].trim() || '*') : selector)]; }
  catch (error) { return null; }
  if (match) {
    const needle = match[4].toLowerCase();
    nodes = nodes.filter((el) => match[2] === 'text-is' ? label(el).toLowerCase() === needle : label(el).toLowerCase().includes(needle));
  }
  const target = nodes.find((el) => visible(el) && enabled(el));
  if (!target) return null;
  target.scrollIntoView({block: 'center', inline: 'center'});
  const box = target.getBoundingClientRect();
  return JSON.stringify({x: box.left + box.width / 2, y: box.top + box.height / 2,
    w: box.width, h: box.height, label: label(target).slice(0, 80)});
}
"""


@dataclass(frozen=True, slots=True)
class ScrollResult:
    """Outcome of a scroll operation."""

    swipes: int  # how many scroll steps actually moved the page
    grew: bool  # the scrollable height increased (new content loaded)
    reached_end: bool  # the page is now at the bottom (down) or top (up)
    start_height: int
    end_height: int


@dataclass(frozen=True, slots=True)
class ClickResult:
    """Outcome of :meth:`CDPPage.safe_click_with_retry`."""

    clicked: bool
    selector: str | None = None
    label: str = ""
    attempts: int = 0


class BrowserControlError(RuntimeError):
    """A CDP page control could not run (page navigating, tab gone, script failed)."""


class CDPPage:
    """One attached tab, with scripted scroll/click/screenshot helpers over CDP."""

    def __init__(self, client: CDPClient, session_id: str) -> None:
        self._client = client
        self._session_id = session_id

    async def evaluate(self, expression: str, *, arg: Any = None) -> Any:
        """Evaluate JS in the page. ``arg`` (JSON-serialisable) is passed if ``expression`` is a function."""
        call = f"({expression})({json.dumps(arg)})" if arg is not None else expression
        try:
            result = await asyncio.wait_for(
                self._client.send_raw(
                    "Runtime.evaluate", {"expression": call, "returnByValue": True, "awaitPromise": True},
                    session_id=self._session_id,
                ),
                timeout=_EVALUATE_TIMEOUT_S,
            )
        except (RuntimeError, TimeoutError) as exc:
            raise BrowserControlError(f"Page script did not run: {exc}") from exc
        if result.get("exceptionDetails"):
            detail = result["exceptionDetails"].get("text", "unknown error")
            raise BrowserControlError(f"Page script failed: {detail}")
        return (result.get("result") or {}).get("value")

    async def metrics(self) -> dict[str, Any]:
        raw = await self.evaluate(_METRICS_JS)
        try:
            data = json.loads(raw) if isinstance(raw, str) else {}
        except json.JSONDecodeError:
            data = {}
        if not data:
            raise BrowserControlError("Could not read the page's scroll metrics.")
        return data

    async def current_url(self) -> str:
        return str(await self.evaluate("location.href") or "")

    async def smart_scroll(
        self, direction: str = "down", *, max_swipes: int = 5, pause_s: float = _DEFAULT_PAUSE_S
    ) -> ScrollResult:
        """Wheel-scroll an infinite feed, stopping early when it no longer moves or grows.

        Handles YouTube, news feeds and similar lazy lists: each swipe sends a
        real mouse-wheel event (so lazy loaders fire), then waits ``pause_s`` for content.
        """
        if direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")
        sign = 1 if direction == "down" else -1
        start = await self.metrics()
        center_x = max(1, int(start["clientWidth"] / 2))
        center_y = max(1, int(start["clientHeight"] / 2))
        delta = max(200, int(start["clientHeight"] * _WHEEL_FRACTION)) * sign
        moved = 0
        previous = start
        for _ in range(max(1, max_swipes)):
            await self._wheel(center_x, center_y, delta)
            await asyncio.sleep(pause_s)
            current = await self.metrics()
            if abs(current["y"] - previous["y"]) < 2 and current["scrollHeight"] == previous["scrollHeight"]:
                break  # the page did not move and no new content loaded
            moved += 1
            previous = current
            if (direction == "down" and current["atBottom"]) or (direction == "up" and current["atTop"]):
                break
        end = previous
        reached = bool(end["atBottom"]) if direction == "down" else bool(end["atTop"])
        return ScrollResult(moved, end["scrollHeight"] > start["scrollHeight"], reached, int(start["scrollHeight"]), int(end["scrollHeight"]))

    async def _scroll_to_y(self, y: int) -> None:
        """Scroll the main scroller to absolute offset ``y`` (0 = top)."""
        await self.evaluate(
            "(y) => { const se = document.scrollingElement || document.documentElement || document.body; se.scrollTo({top: y}); }",
            arg=y,
        )

    async def scroll_to(self, where: str) -> ScrollResult:
        """Jump to ``"top"`` or ``"bottom"``; ``"bottom"`` keeps loading until the feed stops growing."""
        if where == "top":
            await self._scroll_to_y(0)
            await asyncio.sleep(0.2)
            metrics = await self.metrics()
            return ScrollResult(1, False, bool(metrics["atTop"]), int(metrics["scrollHeight"]), int(metrics["scrollHeight"]))
        if where == "bottom":
            start = await self.metrics()
            last = start
            total = 0
            for _ in range(20):  # cap: do not scroll an endless feed forever
                result = await self.smart_scroll("down", max_swipes=3)
                total += result.swipes
                now = await self.metrics()
                if now["atBottom"] or (now["scrollHeight"] == last["scrollHeight"] and result.swipes == 0):
                    last = now
                    break
                last = now
            return ScrollResult(total, last["scrollHeight"] > start["scrollHeight"], bool(last["atBottom"]), int(start["scrollHeight"]), int(last["scrollHeight"]))
        raise ValueError("where must be 'top' or 'bottom'")

    async def unfreeze_virtual_dom(self, *, passes: int = 1, step_fraction: float = 0.85) -> int:
        """Micro-scroll from top to bottom and back so virtualized rows mount in the DOM.

        Virtualized tables (long mailboxes, big reports) only render the rows
        near the viewport. Sweeping the whole height forces every row to mount at least once
        so a following scrape sees them. Returns the greatest scroll height observed.
        """
        metrics = await self.metrics()
        tallest = int(metrics["scrollHeight"])
        step = max(120, int(metrics["clientHeight"] * step_fraction))
        for _ in range(max(1, passes)):
            await self._scroll_to_y(0)
            await asyncio.sleep(0.15)
            position = 0
            for _ in range(200):  # hard cap against a pathologically tall page
                position += step
                await self._scroll_to_y(position)
                await asyncio.sleep(0.12)
                current = await self.metrics()
                tallest = max(tallest, int(current["scrollHeight"]))
                if current["atBottom"]:
                    break
            await self._scroll_to_y(0)
            await asyncio.sleep(0.15)
        return tallest

    async def safe_click_with_retry(
        self,
        selectors: Sequence[str],
        *,
        attempts_per_selector: int = 2,
        jitter_px: int = 3,
        jitter_s: tuple[float, float] = (0.05, 0.25),
    ) -> ClickResult:
        """Try each selector in turn (with small positional/timing jitter) until one clicks.

        Cascading selectors survive brittle markup: pass several candidates for the same
        control and the first visible, enabled match is clicked like a real user would.
        """
        attempts = 0
        for selector in selectors:
            for _ in range(max(1, attempts_per_selector)):
                located = await self.evaluate(_LOCATE_JS, arg=selector)
                if not located:
                    break  # this selector matches nothing visible; move to the next
                attempts += 1
                try:
                    point = json.loads(located)
                except (json.JSONDecodeError, TypeError):
                    break
                x = float(point["x"]) + random.uniform(-jitter_px, jitter_px)
                y = float(point["y"]) + random.uniform(-jitter_px, jitter_px)
                await self._click(x, y)
                await asyncio.sleep(random.uniform(*jitter_s))
                return ClickResult(True, selector, str(point.get("label", "")), attempts)
        return ClickResult(False, None, "", attempts)

    async def insert_text(self, text: str) -> None:
        """Type ``text`` into the focused element as real input (fires the page's input events)."""
        if text:
            await self._send("Input.insertText", {"text": text})

    async def press_key(self, key: str) -> None:
        """Press one named key (``Enter``, ``Tab``, ``;``) on the focused element."""
        code, vk, text = _KEYS[key]
        down: dict[str, Any] = {"type": "keyDown" if text else "rawKeyDown", "key": key, "code": code,
                                "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
        if text:
            down.update(text=text, unmodifiedText=text)
        await self._send("Input.dispatchKeyEvent", down)
        await self._send("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": code,
                                                    "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk})

    async def screenshot(self, name: str = "vision_snapshot.png", *, full_page: bool = False) -> Path:
        """Capture the tab to ``name`` in the capture sandbox and return the path."""
        params: dict[str, Any] = {"format": "png", "captureBeyondViewport": full_page}
        try:
            shot = await asyncio.wait_for(
                self._client.send_raw("Page.captureScreenshot", params, session_id=self._session_id), timeout=_EVALUATE_TIMEOUT_S
            )
        except (RuntimeError, TimeoutError) as exc:
            raise BrowserControlError(f"Screenshot failed: {exc}") from exc
        data = shot.get("data")
        if not data:
            raise BrowserControlError("Screenshot returned no data.")
        import base64

        return artifacts.write_bytes(name, base64.b64decode(data))

    async def _send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """One CDP call with a hard timeout, so input dispatch can never block the task forever.

        Chrome only delivers input events and screenshots to the foreground tab; :func:`cdp_page`
        activates the target on attach so these calls complete instead of hanging.
        """
        try:
            return await asyncio.wait_for(self._client.send_raw(method, params, session_id=self._session_id), timeout=_SEND_TIMEOUT_S)
        except (RuntimeError, TimeoutError) as exc:
            raise BrowserControlError(f"CDP {method} did not complete: {exc}") from exc

    async def _wheel(self, x: int, y: int, delta_y: int) -> None:
        await self._send("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x, "y": y, "deltaX": 0, "deltaY": delta_y})

    async def _click(self, x: float, y: float) -> None:
        await self._send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        for event in ("mousePressed", "mouseReleased"):
            await self._send("Input.dispatchMouseEvent", {"type": event, "x": x, "y": y, "button": "left", "clickCount": 1})


@contextlib.asynccontextmanager
async def cdp_page(browser_manager: BrowserManager, target_id: str | None = None) -> AsyncIterator[CDPPage]:
    """Attach a :class:`CDPPage` to ``target_id`` (or the active page tab) over CDP.

    Raises:
        BrowserControlError: Chrome is not answering, or there is no page to attach to.
    """
    version = await browser_manager.probe()
    if version is None:
        raise BrowserControlError(f"Chrome is not answering on {browser_manager.cdp_url}.")
    if target_id is None:
        tabs = await browser_manager.list_tabs()
        if not tabs:
            raise BrowserControlError("No open page to control.")
        target_id = str(tabs[0]["id"])
    async with CDPClient(str(version["webSocketDebuggerUrl"])) as client:
        attached = await client.send_raw("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        session_id = str(attached["sessionId"])
        try:
            # Chrome delivers input events and screenshots only to the foreground tab, so bring the
            # tab we are about to drive to the front (it is the tab Jarvis is already working on).
            with contextlib.suppress(Exception):
                await client.send_raw("Target.activateTarget", {"targetId": target_id})
            with contextlib.suppress(Exception):
                await client.send_raw("Page.enable", {}, session_id=session_id)
            yield CDPPage(client, session_id)
        finally:
            with contextlib.suppress(Exception):
                await client.send_raw("Target.detachFromTarget", {"sessionId": session_id})
