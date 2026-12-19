"""Asynchronous, fail-safe Discord webhook notifier with structured, sanitized embeds.

Embeds: startup (blue-green), task start (orange), optional per-step progress (orange),
success (green), error (red) and the ``/update`` status report (gold). Every text is
sanitized (no code fences, HTML tags or JSON dumps), and long texts are split on natural
boundaries into "Part 1/n" embeds of at most 2,000 characters. Those are packed into
messages that respect Discord's limits: 10 embeds and 6,000 characters per message, 256
characters per title and 1,024 per field.

Delivery runs on a background task with rate-limit recovery (HTTP 429 and the
``X-RateLimit-*`` headers), so a slow or failing webhook never blocks the agent. A
rejected webhook (401/403/404) switches the notifier to terminal output for the rest of
the session; without a valid webhook every notification is printed to the terminal.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import platform
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final, Literal

import aiohttp

from core.sanitizer import chunk_text, clip, sanitize_output

logger = logging.getLogger("jarvis.notify")

COLOR_STARTUP: Final = 0x1ABC9C  # blue-green
COLOR_RUNNING: Final = 0xE67E22  # orange
COLOR_SUCCESS: Final = 0x2ECC71  # green
COLOR_FAILED: Final = 0xE74C3C  # red
COLOR_STATUS: Final = 0xF1C40F  # gold
COLOR_INFO: Final = 0x3498DB  # blue

Kind = Literal["awake", "running", "success", "failed", "status", "info"]
Field = tuple[str, str] | tuple[str, str, bool]

_LABELS: Final[dict[str, str]] = {
    "awake": "AWAKE",
    "running": "RUNNING",
    "success": "SUCCESS",
    "failed": "FAILED",
    "status": "STATUS",
    "info": "INFO",
}
_ANSI: Final[dict[str, str]] = {"awake": "36", "running": "33", "success": "32", "failed": "31", "status": "93", "info": "34"}
_KIND_BY_COLOR: Final[dict[int, str]] = {
    COLOR_STARTUP: "awake",
    COLOR_RUNNING: "running",
    COLOR_SUCCESS: "success",
    COLOR_FAILED: "failed",
    COLOR_STATUS: "status",
    COLOR_INFO: "info",
}

_DISABLED_WORDS: Final = frozenset({"off", "none", "disabled", "false", "no", "0"})
_WEBHOOK_URL_RE = re.compile(
    r"^https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api(?:/v\d+)?/webhooks/\d+/[\w-]+/?(?:\?\S*)?$"
)

# Discord limits: https://discord.com/developers/docs/resources/message#embed-object-embed-limits
_TITLE_LIMIT: Final = 256
_DESCRIPTION_LIMIT: Final = 4096
_FIELD_NAME_LIMIT: Final = 256
_FIELD_VALUE_LIMIT: Final = 1024
_MAX_FIELDS: Final = 25
_MAX_EMBEDS_PER_MESSAGE: Final = 10
_MAX_CHARS_PER_MESSAGE: Final = 6000
_PART_LIMIT: Final = 2000  # body characters per embed part
_MAX_PARTS: Final = 10  # longer texts are truncated (the terminal always shows them in full)
_TRUNCATION_NOTE: Final = "\n\n… (truncated; the full text is in the Jarvis terminal)"
_FOOTER_TEXT: Final = "Jarvis · local agent"
_MAX_RETRY_AFTER_S: Final = 30.0
_PREVIEW_LIMIT: Final = 140


class WebhookNotifier:
    """Posts status embeds to a Discord webhook, or prints them when no webhook is configured."""

    def __init__(
        self,
        webhook_url: str | None = None,
        *,
        username: str = "Jarvis",
        step_updates: bool = False,
        max_queue: int = 200,
        request_timeout_s: float = 10.0,
        max_attempts: int = 4,
    ) -> None:
        """
        Args:
            webhook_url: Discord webhook URL; empty or invalid means terminal output only.
            username: Name shown on the messages.
            step_updates: Also post every agent step to Discord (they are always printed
                locally when Discord is off). Off by default to keep the channel readable;
                ``/update`` reports the current step on demand.
        """
        url = (webhook_url or "").strip()
        if url.lower() in _DISABLED_WORDS:
            url = ""
        self._url: str | None = None
        if url:
            if _WEBHOOK_URL_RE.match(url):
                self._url = url
            else:
                logger.warning(
                    "DISCORD_WEBHOOK_URL does not look like a Discord webhook URL; notifications will be printed locally."
                )
        self._username = username
        self._step_updates = step_updates
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue)
        self._timeout = aiohttp.ClientTimeout(total=request_timeout_s)
        self._max_attempts = max_attempts
        self._session: aiohttp.ClientSession | None = None
        self._worker: asyncio.Task[None] | None = None
        self._dropped = 0
        self._color = bool(getattr(sys.stdout, "isatty", lambda: False)())

    @property
    def enabled(self) -> bool:
        """True while notifications go to Discord (False means they are printed locally)."""
        return self._url is not None

    async def start(self) -> None:
        """Start the delivery worker. Safe to call repeatedly; a no-op without a webhook."""
        if self._url is None or self._worker is not None:
            return
        self._session = aiohttp.ClientSession(timeout=self._timeout)
        self._worker = asyncio.create_task(self._deliver_forever(), name="jarvis-webhook")

    async def aclose(self, timeout_s: float = 8.0) -> None:
        """Flush pending notifications (up to ``timeout_s``) and release the HTTP session."""
        if self._worker is not None:
            try:
                await asyncio.wait_for(self._queue.join(), timeout_s)
            except TimeoutError:
                logger.warning("Shutting down with %d undelivered webhook message(s).", self._queue.qsize())
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        if self._session is not None:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------ structured notifications

    async def send_startup(
        self, model: str, *, port: int = 9222, browser: str | None = None, cdp_active: bool = True
    ) -> None:
        """Blue-green "Jarvis is Awake" embed with the model, the Chrome debug port and the system time."""
        now = datetime.now().astimezone()
        cdp = f"{'Active' if cdp_active else 'Not reachable'} on port {port}"
        if cdp_active and browser:
            cdp += f"\n{browser}"
        fields: list[Field] = [
            ("🧠 Model", model, True),
            ("🌐 Chrome CDP", cdp, True),
            ("💻 Host", platform.node() or "this PC", True),
            ("🕒 System time", now.strftime("%Y-%m-%d %H:%M:%S %Z").strip(), False),
        ]
        description = "Ready for tasks. Type a task, `/gemini <prompt>` or `/update` in the Jarvis terminal."
        embed = self._embed("🟢 Jarvis is Awake", description, COLOR_STARTUP, fields)
        state = "active" if cdp_active else "not reachable"
        await self._dispatch("awake", [embed], f"Jarvis is awake · {model} · Chrome CDP {state} on port {port}")

    async def send_status(self, status: Mapping[str, Any]) -> None:
        """The ``/update`` snapshot (gold); ``status`` is ``StatusSnapshot.as_dict()``."""
        current = status.get("current") or None
        if current:
            lines = [
                f"**Running:** {clip(sanitize_output(str(current.get('label', ''))), 300)}",
                f"**Elapsed:** {current.get('elapsed', '?')}",
            ]
            if current.get("step"):
                detail = clip(sanitize_output(str(current.get("step_detail") or "")), 300)
                lines.append(f"**Step {current['step']}:** {detail}" if detail else f"**Step:** {current['step']}")
            elif current.get("step_detail"):  # before the first agent step, e.g. "opening Outlook"
                lines.append(f"**Now:** {clip(sanitize_output(str(current['step_detail'])), 300)}")
            state_text = "\n".join(lines)
        else:
            state_text = "Idle"

        queue = list(status.get("queue") or [])
        count = int(status.get("queue_count", len(queue)))
        if count:
            preview = "\n".join(
                f"{item.get('position', index)}. {clip(sanitize_output(str(item.get('label', ''))), 120)}"
                for index, item in enumerate(queue[:8], start=1)
            )
            more = f"\n... and {count - 8} more" if count > 8 else ""
            queue_text = f"{count} queued\n{preview}{more}"
        else:
            queue_text = "Empty"

        cdp = status.get("cdp") or {}
        cdp_text = f"{'Active' if cdp.get('active') else 'Not reachable'} on port {cdp.get('port', '?')}"
        if cdp.get("active") and cdp.get("browser"):
            cdp_text += f"\n{cdp['browser']}"

        fields: list[Field] = [
            ("🟡 Current Status", state_text, False),
            ("📋 Queued Tasks", queue_text, False),
            ("🧠 Active Model", str(status.get("model", "?")), True),
            ("🌐 Chrome CDP", cdp_text, True),
        ]
        last = status.get("last_completed") or None
        if last:
            summary = clip(sanitize_output(str(last.get("summary", ""))), 500)
            label = clip(sanitize_output(str(last.get("label", ""))), 200)
            fields.append(("✅ Last Completed", f"**{last.get('status', '?')}** · {last.get('ago', '')}\n{label}\n{summary}", False))

        embed = self._embed("🟡 Jarvis Status", None, COLOR_STATUS, fields)
        state = "Running" if current else "Idle"
        plain = f"{state} · {count} queued · {status.get('model', '?')} · CDP {'active' if cdp.get('active') else 'down'}"
        await self._dispatch("status", [embed], plain)

    async def send_start(self, task: str) -> None:
        """Orange "Executing Task..." embed."""
        text = sanitize_output(task) or "(empty task)"
        embed = self._embed("⏳ Executing Task...", clip(text, _PART_LIMIT), COLOR_RUNNING)
        await self._dispatch("running", [embed], f"Executing task · {text}")

    async def send_progress(self, step: int, action: str, goal: str | None = None, url: str | None = None) -> None:
        """One agent step. Printed locally without Discord; posted only when step updates are on."""
        plain = f"Step {step} · {action}" + (f" · {goal}" if goal else "")
        if self._url is not None and not self._step_updates:
            return
        body = f"**Action:** `{clip(action.replace('`', chr(39)), 900)}`"
        if goal:
            body += f"\n**Goal:** {sanitize_output(goal)}"
        fields: list[Field] = [("🌐 Page", url, False)] if url and url.startswith(("http://", "https://")) else []
        await self._dispatch("running", [self._embed(f"👣 Step {step}", body, COLOR_RUNNING, fields)], plain)

    async def send_success(
        self,
        task: str,
        result: str,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        source: str = "task",
        model: str | None = None,
    ) -> None:
        """Green embed with the sanitized result, split into parts when long."""
        gemini = source == "gemini"
        title = "✨ Gemini Response" if gemini else "✅ Task Complete"
        body = sanitize_output(result, restructure=not gemini) or "(no result text)"
        fields: list[Field] = [("💬 Prompt" if gemini else "📝 Task", clip(sanitize_output(task), _FIELD_VALUE_LIMIT), False)]
        if duration_s is not None:
            fields.append(("⏱️ Duration", f"{duration_s:.1f} s", True))
        if steps and not gemini:
            fields.append(("👣 Steps", str(steps), True))
        if model and not gemini:
            fields.append(("🧠 Model", model, True))
        await self._dispatch("success", self._long_text_embeds(title, body, COLOR_SUCCESS, fields), f"{title} · {_preview(body)}")

    async def send_error(self, task: str, error: str | BaseException, *, title: str = "❌ Task Failed") -> None:
        """Red embed with clear error details."""
        text = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
        body = sanitize_output(text) or "(no details)"
        fields: list[Field] = [("📝 Task", clip(sanitize_output(task), _FIELD_VALUE_LIMIT), False)] if task.strip() else []
        await self._dispatch("failed", self._long_text_embeds(title, body, COLOR_FAILED, fields), f"{title} · {_preview(body)}")

    async def send_info(self, title: str, message: str) -> None:
        """Neutral blue notice (used for "Jarvis is offline")."""
        body = sanitize_output(message)
        await self._dispatch("info", [self._embed(title, clip(body, _PART_LIMIT), COLOR_INFO)], f"{title} · {body}")

    # ------------------------------------------------------------------ embed building

    def _embed(
        self,
        title: str,
        description: str | None,
        color: int,
        fields: Sequence[Field] = (),
        *,
        footer: bool = True,
    ) -> dict[str, Any]:
        embed: dict[str, Any] = {
            "title": clip(title, _TITLE_LIMIT),
            "color": color,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        if description:
            embed["description"] = clip(description, _DESCRIPTION_LIMIT)
        rendered: list[dict[str, Any]] = []
        for field in list(fields)[:_MAX_FIELDS]:
            name, value = field[0], field[1]
            inline = bool(field[2]) if len(field) > 2 else False
            rendered.append(
                {
                    "name": clip(str(name), _FIELD_NAME_LIMIT) or "​",
                    "value": clip(str(value), _FIELD_VALUE_LIMIT) or "​",
                    "inline": inline,
                }
            )
        if rendered:
            embed["fields"] = rendered
        if footer:
            embed["footer"] = {"text": _FOOTER_TEXT}
        return embed

    def _long_text_embeds(self, title: str, body: str, color: int, fields: Sequence[Field]) -> list[dict[str, Any]]:
        """Split ``body`` into "Part i/n" embeds; metadata fields go on the first part only."""
        parts = chunk_text(body, _PART_LIMIT) or ["(empty)"]
        if len(parts) > _MAX_PARTS:
            parts = parts[:_MAX_PARTS]
            parts[-1] = clip(parts[-1], _PART_LIMIT - len(_TRUNCATION_NOTE)) + _TRUNCATION_NOTE
        total = len(parts)
        embeds: list[dict[str, Any]] = []
        for index, part in enumerate(parts, start=1):
            last = index == total
            part_title = title if total == 1 else f"{title} (Part {index}/{total})"
            embed = self._embed(part_title, part, color, fields if index == 1 else (), footer=last)
            if not last:
                embed.pop("timestamp", None)
            embeds.append(embed)
        return embeds

    def _messages(self, embeds: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pack embeds into as few messages as Discord's per-message limits allow."""
        messages: list[dict[str, Any]] = []
        batch: list[dict[str, Any]] = []
        size = 0
        for embed in embeds:
            embed_size = _embed_size(embed)
            if batch and (len(batch) >= _MAX_EMBEDS_PER_MESSAGE or size + embed_size > _MAX_CHARS_PER_MESSAGE):
                messages.append(self._payload(batch))
                batch, size = [], 0
            batch.append(embed)
            size += embed_size
        if batch:
            messages.append(self._payload(batch))
        return messages

    def _payload(self, embeds: list[dict[str, Any]]) -> dict[str, Any]:
        # allowed_mentions stops page text such as "@everyone" from pinging the channel.
        return {"username": self._username, "embeds": embeds, "allowed_mentions": {"parse": []}}

    # ------------------------------------------------------------------ delivery

    async def _dispatch(self, kind: Kind, embeds: Sequence[dict[str, Any]], plain: str) -> None:
        try:
            if self._url is None:
                self._print_local(kind, plain)
                return
            if self._worker is None:
                await self.start()
            for message in self._messages(embeds):
                try:
                    self._queue.put_nowait(message)
                except asyncio.QueueFull:
                    self._dropped += 1
                    logger.warning("Webhook queue is full; dropped a %s message (%d so far).", kind, self._dropped)
        except Exception:  # reporting must never break the automation
            logger.exception("Could not queue a %s notification", kind)

    async def _deliver_forever(self) -> None:
        while True:
            payload = await self._queue.get()
            try:
                await self._deliver(payload)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error while delivering a webhook message")
            finally:
                self._queue.task_done()

    async def _deliver(self, payload: dict[str, Any]) -> None:
        for attempt in range(1, self._max_attempts + 1):
            if self._url is None or self._session is None:
                self._print_payload(payload)
                return
            try:
                async with self._session.post(self._url, json=payload) as response:
                    if response.status in (200, 204):
                        await _respect_bucket(response)
                        return
                    if response.status == 429:
                        delay = await _retry_after(response)
                        if delay > _MAX_RETRY_AFTER_S:
                            logger.warning("Discord asked for a %.0f s pause; dropping this message.", delay)
                            return
                        logger.info("Discord rate limit reached; retrying in %.1f s.", delay)
                        await asyncio.sleep(delay)
                        continue
                    if response.status in (401, 403, 404):
                        logger.warning(
                            "Discord rejected the webhook (HTTP %d); check DISCORD_WEBHOOK_URL. "
                            "Printing notifications locally from now on.",
                            response.status,
                        )
                        self._url = None
                        self._print_payload(payload)
                        return
                    if response.status < 500:
                        detail = clip(await response.text(), 300)
                        logger.warning("Discord refused a message (HTTP %d): %s", response.status, detail)
                        return
                    logger.debug("Discord returned HTTP %d (attempt %d).", response.status, attempt)
            except (aiohttp.ClientError, TimeoutError) as exc:
                logger.debug("Webhook delivery attempt %d failed: %s", attempt, exc)
            if attempt < self._max_attempts:
                await asyncio.sleep(min(2.0**attempt, 10.0))
        logger.warning("Could not reach Discord after %d attempts; continuing without that message.", self._max_attempts)

    # ------------------------------------------------------------------ terminal output

    def _print_payload(self, payload: dict[str, Any]) -> None:
        for embed in payload.get("embeds") or []:
            kind = _KIND_BY_COLOR.get(int(embed.get("color", COLOR_INFO)), "info")
            title = str(embed.get("title", ""))
            description = str(embed.get("description", "")).replace("**", "").replace("`", "")
            self._print_local(kind, f"{title} · {_preview(description)}" if description else title)  # type: ignore[arg-type]

    def _print_local(self, kind: Kind, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        label = f"{_LABELS[kind]:<7}"
        if self._color:
            label = f"\033[{_ANSI[kind]}m{label}\033[0m"
        line = " ".join(text.split())  # one clean line, even for multi-line results
        print(f"[{stamp}] {label} {line}", flush=True)


def _embed_size(embed: Mapping[str, Any]) -> int:
    """Characters Discord counts toward the 6,000-per-message limit."""
    size = len(str(embed.get("title", ""))) + len(str(embed.get("description", "")))
    size += sum(len(str(field.get("name", ""))) + len(str(field.get("value", ""))) for field in embed.get("fields", []))
    footer = embed.get("footer") or {}
    return size + len(str(footer.get("text", "")))


async def _respect_bucket(response: aiohttp.ClientResponse) -> None:
    """Pause proactively when the webhook's rate-limit bucket is exhausted."""
    if response.headers.get("X-RateLimit-Remaining") != "0":
        return
    with contextlib.suppress(TypeError, ValueError):
        reset_after = float(response.headers.get("X-RateLimit-Reset-After", "0"))
        await asyncio.sleep(min(max(reset_after, 0.0), _MAX_RETRY_AFTER_S))


async def _retry_after(response: aiohttp.ClientResponse) -> float:
    with contextlib.suppress(Exception):
        data = await response.json(content_type=None)
        if isinstance(data, dict) and "retry_after" in data:
            return max(0.0, float(data["retry_after"]))
    with contextlib.suppress(TypeError, ValueError):
        return max(0.0, float(response.headers.get("Retry-After", "1")))
    return 1.0


def _preview(text: str) -> str:
    return clip(" ".join(text.split()), _PREVIEW_LIMIT)
