"""Direct Gemini automation over CDP for the ``/gemini <prompt>`` command.

Instead of letting the local model navigate step by step, Jarvis drives
gemini.google.com itself. It attaches to the Jarvis Chrome over the DevTools Protocol
(port 9222), opens Gemini in a tab of its own, checks that the profile is signed in,
types the prompt, waits until the answer has finished streaming and scrapes the last
response. The user's own signed-in Google session is used; Jarvis never handles
credentials.

Page structure, verified on gemini.google.com in October 2026:
  prompt box   rich-textarea div.ql-editor[contenteditable="true"][role="textbox"]
  send button  the button inside .send-button.submit (aria-label "Send message")
  generating   the send button turns into aria-label "Stop response"
  answers      model-response ... message-content .markdown
  signed out   a visible "Sign in" button in the top bar
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cdp_use.client import CDPClient

from config import PORTAL_URLS
from core.browser_manager import BrowserManager
from core.sanitizer import sanitize_output

logger = logging.getLogger("jarvis.gemini")

GEMINI_URL = PORTAL_URLS["gemini"]
LOGIN_REQUIRED_MESSAGE = "Gemini login required. Please open Jarvis Chrome and sign into your Google account."

_PAGE_POLL_S = 0.5
_ANSWER_POLL_S = 1.0
_SEND_CONFIRM_S = 10.0
_EMPTY_ANSWER_POLLS = 8  # polls without text after generation stopped before giving up on text
_STABLE_POLLS_WITH_STOP_BUTTON = 1
_STABLE_POLLS_WITHOUT_STOP_BUTTON = 3  # other UI languages: rely on the text no longer changing

# Material icon ligatures that leak into innerText from code-block toolbars.
_ICON_WORDS = frozenset({"content_copy", "copy code", "copied!", "expand_more", "expand_less", "more_vert", "thumb_up", "thumb_down"})

_JS_HELPERS = r"""
const jarvisVisible = (el) => {
  if (!el) return false;
  const box = el.getBoundingClientRect();
  const style = getComputedStyle(el);
  return box.width > 0 && box.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
};
const jarvisEditor = () => [...document.querySelectorAll(
  'rich-textarea div.ql-editor[contenteditable="true"], div.ql-editor[contenteditable="true"], [contenteditable="true"][role="textbox"]'
)].find(jarvisVisible) || null;
// Rendered answer -> markdown, so lists, headings and code survive (innerText drops bullets).
const jarvisMarkdown = (root) => {
  const out = [];
  const skip = new Set(['button', 'mat-icon', 'svg', 'style', 'script', 'sources-carousel-inline', 'source-footnote']);
  const blocks = new Set(['p', 'div', 'ul', 'ol', 'table', 'tr', 'blockquote', 'section', 'response-element']);
  const walk = (node, inline) => {
    if (node.nodeType === Node.TEXT_NODE) { out.push(node.textContent); return; }
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const tag = node.tagName.toLowerCase();
    if (skip.has(tag)) return;
    if (tag === 'br') { out.push('\n'); return; }
    if (tag === 'code-block') {  // header span holds the language label, e.g. "Python"
      const label = node.querySelector('.code-block-decoration span');
      const language = label ? label.innerText.trim().toLowerCase().replace(/[^a-z0-9+#.-]/g, '') : '';
      const pre = node.querySelector('pre');
      out.push('\n```' + language + '\n' + (pre ? pre.innerText : node.innerText).replace(/\n+$/, '') + '\n```\n');
      return;
    }
    if (tag === 'pre') { out.push('\n```\n' + node.innerText.replace(/\n+$/, '') + '\n```\n'); return; }
    if (/^h[1-6]$/.test(tag)) { out.push('\n\n**' + node.innerText.trim() + '**\n'); return; }
    if (tag === 'strong' || tag === 'b') { out.push('**' + node.innerText.trim() + '**'); return; }
    if (tag === 'code') { out.push('`' + node.innerText + '`'); return; }
    if (tag === 'li') {
      const list = node.parentElement;
      const ordered = !!list && list.tagName.toLowerCase() === 'ol';
      let depth = 0;
      for (let up = list && list.parentElement; up; up = up.parentElement) {
        if (/^(ul|ol)$/i.test(up.tagName)) depth++;
      }
      const number = ordered ? [...list.children].indexOf(node) + parseInt(list.getAttribute('start') || '1', 10) : 0;
      out.push('\n' + '  '.repeat(depth) + (ordered ? number + '. ' : '- '));
      node.childNodes.forEach((child) => walk(child, true));
      return;
    }
    if (tag === 'td' || tag === 'th') out.push(' | ');
    const block = blocks.has(tag) && !inline;
    if (block) out.push('\n');
    node.childNodes.forEach((child) => walk(child, inline && tag !== 'ul' && tag !== 'ol'));
    if (block) out.push('\n');
  };
  walk(root, false);
  return out.join('').replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
};
"""

# Counts signs that an image attachment is staged in the composer (best-effort: Gemini's
# preview markup is not contractual). Spliced into the page state so _attach_image can confirm.
_ATTACHMENT_COUNT_JS = r"""
  let attachments = 0;
  document.querySelectorAll('input[type="file"]').forEach((input) => { attachments += (input.files ? input.files.length : 0); });
  attachments += document.querySelectorAll(
    '[data-test-id*="file" i], [class*="file-preview" i], [class*="attachment" i], [aria-label*="remove" i] img, ' +
    'uploader-file-preview, file-preview, [class*="thumbnail" i]'
  ).length;
"""

_STATE_JS = (
    "(() => {"
    + _JS_HELPERS
    + r"""
  const signInWords = /^(sign in|log in|anmelden|iniciar sesi[oó]n|se connecter|accedi|entrar|inloggen|zaloguj si[eę]|войти|ログイン|로그인|登录|登入)$/i;
  const signIn = [...document.querySelectorAll('a, button')].some((el) => jarvisVisible(el) &&
    (signInWords.test((el.innerText || '').trim()) || signInWords.test((el.getAttribute('aria-label') || '').trim())));
  const generating = [...document.querySelectorAll('button')].some((b) => jarvisVisible(b) &&
    (/stop/i.test(b.getAttribute('aria-label') || '') ||
     !!b.querySelector('mat-icon[fonticon="stop"], mat-icon[data-mat-icon-name="stop"], [data-test-id="stop-button"]')));
  const responses = document.querySelectorAll('model-response');
  const last = responses.length ? responses[responses.length - 1] : null;
  const body = last && (last.querySelector('message-content .markdown') || last.querySelector('.markdown') ||
    last.querySelector('message-content'));
"""
    + _ATTACHMENT_COUNT_JS
    + r"""
  return JSON.stringify({
    url: location.href,
    ready: document.readyState,
    stale: window.__jarvisStale === true,
    hasEditor: !!jarvisEditor(),
    signIn,
    generating,
    userQueries: document.querySelectorAll('user-query').length,
    responses: responses.length,
    text: body ? jarvisMarkdown(body) : '',
    dialog: [...document.querySelectorAll('[role="dialog"], [role="alertdialog"]')].some(jarvisVisible),
    attachments,
  });
})()"""
)

_FOCUS_JS = (
    "(() => {"
    + _JS_HELPERS
    + r"""
  const editor = jarvisEditor();
  if (!editor) return false;
  editor.focus();
  const range = document.createRange();
  range.selectNodeContents(editor);  // typing then replaces any leftover draft
  const selection = window.getSelection();
  selection.removeAllRanges();
  selection.addRange(range);
  return true;
})()"""
)

_EDITOR_TEXT_JS = "(() => {" + _JS_HELPERS + " const editor = jarvisEditor(); return editor ? editor.innerText : ''; })()"

# Opens Gemini's image uploader when the file input is not already in the DOM. Clicks the
# first visible "upload/add image/file" control or matching menu item. Returns true if it
# clicked something, so the caller can re-check for the <input type=file> and try once more.
_OPEN_UPLOAD_JS = (
    "(() => {"
    + _JS_HELPERS
    + r"""
  const wanted = /upload|add files?|add image|insert image|photo|picture|attach|choose file/i;
  const nodes = [...document.querySelectorAll('button, [role="button"], [role="menuitem"], [aria-label]')];
  const target = nodes.find((el) => jarvisVisible(el) &&
    (wanted.test(el.getAttribute('aria-label') || '') || wanted.test((el.innerText || '').trim())));
  if (!target) return false;
  target.click();
  return true;
})()"""
)

_SEND_BUTTON_JS = (
    "(() => {"
    + _JS_HELPERS
    + r"""
  const button = [...document.querySelectorAll('.send-button.submit button, button[aria-label*="Send" i], button.send-button')]
    .find((b) => jarvisVisible(b) && !b.disabled && b.getAttribute('aria-disabled') !== 'true');
  if (!button) return null;
  button.scrollIntoView({block: 'nearest', inline: 'nearest'});
  const box = button.getBoundingClientRect();
  return JSON.stringify({x: box.left + box.width / 2, y: box.top + box.height / 2});
})()"""
)


@dataclass(frozen=True, slots=True)
class GeminiReply:
    prompt: str
    text: str
    complete: bool  # False when the answer was still streaming at the timeout
    elapsed_s: float


class GeminiError(RuntimeError):
    """Gemini could not be driven (page did not load, prompt not accepted, ...)."""


class GeminiLoginRequired(GeminiError):
    """The Jarvis Chrome profile is not signed in to Google."""


class GeminiBridge:
    """Sends prompts to gemini.google.com in the Jarvis Chrome and returns the answers."""

    def __init__(
        self,
        browser_manager: BrowserManager,
        *,
        response_timeout_s: float = 240.0,
        page_timeout_s: float = 30.0,
        allow_signed_out: bool = False,
    ) -> None:
        """
        Args:
            browser_manager: Provides the CDP endpoint (and relaunches Chrome if needed).
            response_timeout_s: How long to wait for Gemini to finish an answer.
            page_timeout_s: How long to wait for the Gemini page and its prompt box.
            allow_signed_out: Use Gemini's signed-out chat instead of reporting
                ``GeminiLoginRequired`` when a "Sign in" button is visible.
        """
        self._browser = browser_manager
        self._response_timeout_s = response_timeout_s
        self._page_timeout_s = page_timeout_s
        self._allow_signed_out = allow_signed_out
        self._tab_id: str | None = None

    async def ask(self, prompt: str, *, image: Path | str | None = None) -> GeminiReply:
        """Send ``prompt`` to Gemini (optionally with an image) and return its answer.

        Args:
            image: A local image file to attach before sending. Used by the vision relay to
                have Gemini read a screenshot of the browser. The file must exist on disk.

        Raises:
            GeminiLoginRequired: the profile is signed out (message for the user included).
            GeminiError: Gemini could not be loaded, the image could not be attached, or the
                prompt was not accepted.
        """
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("The Gemini prompt is empty.")
        image_path = Path(image) if image is not None else None
        if image_path is not None and not image_path.is_file():
            raise GeminiError(f"The image to send to Gemini does not exist: {image_path}")
        started = time.monotonic()
        await self._browser.ensure_running()
        version = await self._browser.probe()
        if version is None:
            raise GeminiError(f"Chrome is not answering on {self._browser.cdp_url}.")

        async with CDPClient(str(version["webSocketDebuggerUrl"])) as client:
            target_id = await self._gemini_tab(client)
            attached = await client.send_raw("Target.attachToTarget", {"targetId": target_id, "flatten": True})
            session_id = attached["sessionId"]
            try:
                await client.send_raw("Target.activateTarget", {"targetId": target_id})
                # Mark the current document so the polls below can tell the fresh page from the old one.
                with contextlib.suppress(Exception):
                    await self._evaluate(client, session_id, "window.__jarvisStale = true")
                await client.send_raw("Page.navigate", {"url": GEMINI_URL}, session_id=session_id)
                page = await self._wait_for_prompt_box(client, session_id)
                if image_path is not None:
                    await self._attach_image(client, session_id, image_path)
                await self._type(client, session_id, prompt)
                await self._submit(client, session_id, page)
                logger.info("Prompt sent to Gemini; waiting for the answer...")
                raw, complete = await self._wait_for_answer(client, session_id, page["responses"])
            finally:
                with contextlib.suppress(Exception):
                    await client.send_raw("Target.detachFromTarget", {"sessionId": session_id})

        text = _clean_answer(raw)
        if not text:
            text = "(Gemini returned no text. The answer may be an image or a file; see the Jarvis Chrome window.)"
        elapsed = time.monotonic() - started
        logger.info("Gemini answered in %.1f s%s.", elapsed, "" if complete else " (still streaming at the timeout)")
        return GeminiReply(prompt=prompt, text=text, complete=complete, elapsed_s=elapsed)

    async def _gemini_tab(self, client: CDPClient) -> str:
        """Reuse the tab Jarvis opened for Gemini last time, or open a new one.

        The user's own Gemini tabs are never taken over.
        """
        if self._tab_id is not None:
            targets = (await client.send_raw("Target.getTargets")).get("targetInfos", [])
            if any(target.get("targetId") == self._tab_id and target.get("type") == "page" for target in targets):
                return self._tab_id
        created = await client.send_raw("Target.createTarget", {"url": "about:blank"})
        self._tab_id = str(created["targetId"])
        return self._tab_id

    async def _wait_for_prompt_box(self, client: CDPClient, session_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self._page_timeout_s
        state: dict[str, Any] | None = None
        ready_polls = 0
        while time.monotonic() < deadline:
            await asyncio.sleep(_PAGE_POLL_S)
            state = await self._state(client, session_id)
            if state is None or state["stale"]:
                continue
            host = urlparse(str(state["url"])).hostname or ""
            if host == "accounts.google.com" or host.endswith(".accounts.google.com"):
                raise GeminiLoginRequired(LOGIN_REQUIRED_MESSAGE)
            if state["signIn"] and not self._allow_signed_out:
                raise GeminiLoginRequired(LOGIN_REQUIRED_MESSAGE)
            if state["hasEditor"] and state["ready"] == "complete":
                ready_polls += 1
                if ready_polls >= 2:  # the account area renders slightly after the prompt box
                    return state
            else:
                ready_polls = 0
        if state and state.get("dialog"):
            raise GeminiError("Gemini is showing a dialog that needs your attention in the Jarvis Chrome window.")
        raise GeminiError("Gemini did not finish loading (no prompt box appeared). Check the Jarvis Chrome window.")

    async def _attach_image(self, client: CDPClient, session_id: str, image_path: Path) -> None:
        """Attach a local image to the composer via CDP ``DOM.setFileInputFiles``.

        Gemini may only mount its hidden ``<input type=file>`` after its upload menu is
        opened, so if none is present Jarvis clicks the upload control and looks again. The
        file is injected straight into the input (no OS file dialog). The preview chip is
        confirmed best-effort; Gemini's preview markup is not contractual, so a missing
        confirmation logs a warning rather than failing the request.
        """
        node = await self._file_input_node(client, session_id)
        for _ in range(4):
            if node:
                break
            if not await self._evaluate(client, session_id, _OPEN_UPLOAD_JS):
                break
            await asyncio.sleep(0.6)
            node = await self._file_input_node(client, session_id)
        if not node:
            raise GeminiError("Could not find Gemini's image upload control (the page layout may have changed).")
        await client.send_raw("DOM.setFileInputFiles", {"files": [str(image_path)], "nodeId": node}, session_id=session_id)

        deadline = time.monotonic() + self._page_timeout_s
        while time.monotonic() < deadline:
            await asyncio.sleep(_PAGE_POLL_S)
            state = await self._state(client, session_id)
            if state and int(state.get("attachments") or 0) > 0:
                logger.info("Attached %s to the Gemini prompt.", image_path.name)
                await asyncio.sleep(1.0)  # let the upload finish processing before the text is sent
                return
        logger.warning("Could not confirm the image attachment in Gemini; sending the prompt anyway.")

    async def _file_input_node(self, client: CDPClient, session_id: str) -> int:
        """Return the DOM nodeId of a file input, or 0 if there is none right now."""
        with contextlib.suppress(Exception):
            await client.send_raw("DOM.enable", {}, session_id=session_id)
        try:
            document = await client.send_raw("DOM.getDocument", {"depth": -1}, session_id=session_id)
            root = document["root"]["nodeId"]
            found = await client.send_raw(
                "DOM.querySelector", {"nodeId": root, "selector": 'input[type="file"]'}, session_id=session_id
            )
        except (RuntimeError, KeyError):
            return 0
        return int(found.get("nodeId") or 0)

    async def _type(self, client: CDPClient, session_id: str, prompt: str) -> None:
        if not await self._evaluate(client, session_id, _FOCUS_JS):
            raise GeminiError("Could not focus Gemini's prompt box.")
        await client.send_raw("Input.insertText", {"text": prompt}, session_id=session_id)
        await asyncio.sleep(0.3)
        typed = str(await self._evaluate(client, session_id, _EDITOR_TEXT_JS) or "")
        if _squash(prompt)[:40] not in _squash(typed):
            raise GeminiError("Gemini's prompt box did not accept the text.")

    async def _submit(self, client: CDPClient, session_id: str, page: dict[str, Any]) -> None:
        """Click the send button (a real mouse event), falling back to the Enter key."""
        for method in ("button", "enter"):
            if method == "button":
                position = await self._evaluate(client, session_id, _SEND_BUTTON_JS)
                if not position:
                    continue
                point = json.loads(position)
                await self._click(client, session_id, float(point["x"]), float(point["y"]))
            else:
                await self._press_enter(client, session_id)
            if await self._wait_until_sent(client, session_id, page["userQueries"], page["responses"]):
                return
        raise GeminiError("Gemini did not accept the prompt (the send button did not respond).")

    async def _wait_until_sent(self, client: CDPClient, session_id: str, queries_before: int, responses_before: int) -> bool:
        deadline = time.monotonic() + _SEND_CONFIRM_S
        while time.monotonic() < deadline:
            await asyncio.sleep(_PAGE_POLL_S)
            state = await self._state(client, session_id)
            if state and (
                state["userQueries"] > queries_before or state["responses"] > responses_before or state["generating"]
            ):
                return True
        return False

    async def _wait_for_answer(self, client: CDPClient, session_id: str, responses_before: int) -> tuple[str, bool]:
        """Poll until the new answer stops streaming. Returns ``(text, complete)``."""
        deadline = time.monotonic() + self._response_timeout_s
        last_text = ""
        stable_polls = 0
        empty_polls = 0
        saw_stop_button = False
        while time.monotonic() < deadline:
            await asyncio.sleep(_ANSWER_POLL_S)
            state = await self._state(client, session_id)
            if state is None or state["responses"] <= responses_before:
                continue
            text = str(state["text"]).strip()
            if state["generating"]:
                saw_stop_button = True
                stable_polls = empty_polls = 0
                last_text = text
                continue
            if not text:
                empty_polls += 1
                if empty_polls >= _EMPTY_ANSWER_POLLS:
                    return "", True
                continue
            stable_polls = stable_polls + 1 if text == last_text else 0
            last_text = text
            needed = _STABLE_POLLS_WITH_STOP_BUTTON if saw_stop_button else _STABLE_POLLS_WITHOUT_STOP_BUTTON
            if stable_polls >= needed:
                return text, True
        return last_text, False

    async def _state(self, client: CDPClient, session_id: str) -> dict[str, Any] | None:
        try:
            raw = await self._evaluate(client, session_id, _STATE_JS)
        except (GeminiError, RuntimeError):  # page still navigating: no execution context yet
            return None
        if not isinstance(raw, str):
            return None
        try:
            state = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return state if isinstance(state, dict) else None

    @staticmethod
    async def _evaluate(client: CDPClient, session_id: str, expression: str) -> Any:
        result = await client.send_raw(
            "Runtime.evaluate", {"expression": expression, "returnByValue": True}, session_id=session_id
        )
        if result.get("exceptionDetails"):
            raise GeminiError(f"Page script failed: {result['exceptionDetails'].get('text', 'unknown error')}")
        return (result.get("result") or {}).get("value")

    @staticmethod
    async def _click(client: CDPClient, session_id: str, x: float, y: float) -> None:
        await client.send_raw("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}, session_id=session_id)
        for event in ("mousePressed", "mouseReleased"):
            await client.send_raw(
                "Input.dispatchMouseEvent",
                {"type": event, "x": x, "y": y, "button": "left", "clickCount": 1},
                session_id=session_id,
            )

    @staticmethod
    async def _press_enter(client: CDPClient, session_id: str) -> None:
        key = {"key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13}
        await client.send_raw("Input.dispatchKeyEvent", {"type": "keyDown", "text": "\r", **key}, session_id=session_id)
        await client.send_raw("Input.dispatchKeyEvent", {"type": "keyUp", **key}, session_id=session_id)


def _clean_answer(raw: str) -> str:
    lines = [line for line in raw.split("\n") if line.strip().lower() not in _ICON_WORDS]
    return sanitize_output("\n".join(lines), restructure=False)


def _squash(text: str) -> str:
    return " ".join(text.split())
