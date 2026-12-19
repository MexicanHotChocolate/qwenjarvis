"""Two-way Discord bot: a mobile remote control for Jarvis.

With a bot token configured (``DISCORD_BOT_TOKEN``), Jarvis listens in one channel (and DMs)
and obeys only the authorized user (``DISCORD_AUTHORIZED_USER_ID``). From a phone the user can
queue browser tasks, ask Gemini, run a triage or briefing, drive scrolling, and approve or
cancel a staged email - the same commands as the CLI, routed through the same
:class:`~core.agent_runner.AgentRunner`, so the send-interlock and every safety rule still hold.

The bot never obeys anyone else: messages from other user IDs are ignored outright. It is
optional - with no token Jarvis runs CLI + webhook only (see ``main``).

The routing, authorization and command-mapping live in small pure methods
(:meth:`JarvisDiscordBot.authorized`, :func:`route`, :meth:`JarvisDiscordBot.handle`) so they
are unit-tested with fakes; the thin ``discord.py`` event/button wiring sits on top.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from config import CAPTURE_DIR, Settings
from interfaces.formatters import clean_and_chunk, clean_for_discord

if TYPE_CHECKING:
    from core.agent_runner import AgentRunner
    from core.task_manager import QueuedTask, TaskManager, TaskOutcome
    from interfaces.webhook_notifier import WebhookNotifier

logger = logging.getLogger("jarvis.discord")

try:
    import discord

    DISCORD_AVAILABLE = True
except ImportError:  # the package is optional; main falls back to CLI-only
    discord = None  # type: ignore[assignment]
    DISCORD_AVAILABLE = False

Action = Literal["enqueue", "run", "status", "help", "hint", "ignore", "stop"]
_CONNECT_MESSAGE = "🟢 Jarvis Connected & Listening"
_BRIEFING_MP3 = "briefing.mp3"
_STATUS_ICON = {"success": "✅", "failed": "❌", "incomplete": "⚠️", "cancelled": "⏹️", "error": "❌"}

HELP_TEXT = (
    "**Jarvis remote**\n"
    "`!jarvis <task>` - queue a browser task (plain text in a DM works too)\n"
    "`/gemini <prompt>` - ask Gemini\n"
    "`/mail triage` - sort the unread inbox\n"
    "`/mail compose <to> | <topic>` - draft + stage an email (never auto-sent)\n"
    "`approve send` / `cancel draft` - dispatch or drop the staged email\n"
    "`/audit` - system self-check · `/diagnostics` - chaos-mode subsystem test\n"
    "`/test` - Free Roam: silent exploration until `stop`\n"
    "`/briefing` - spoken morning brief\n"
    "`/scroll up|down|bottom` · `/deadlines` · `/update`\n"
    "Jarvis never sends an email on its own."
)

# Slash commands the bot forwards verbatim to AgentRunner.run_command.
_RUNNER_SLASH = (
    "/gemini", "/vision", "/mail", "/briefing", "/brief", "/scroll", "/deadlines", "/deadline", "/audit",
    "/diagnostics", "/diag",
)
# Open-ended commands go through the task queue so `stop` (or Ctrl+C in the terminal) can end them.
_QUEUED_SLASH = ("/test",)
_STOP_WORDS = ("stop", "/stop", "cancel", "/cancel")
_STATUS_WORDS = ("/update", "/status")
_APPROVE_WORDS = ("approve send", "confirm send", "send draft")
_CANCEL_WORDS = ("cancel draft", "discard draft")


@dataclass(frozen=True, slots=True)
class Route:
    """How an incoming message should be handled."""

    action: Action
    command: str = ""  # the AgentRunner command string (for 'run'/'enqueue')


def route(content: str, *, is_dm: bool) -> Route:
    """Map a raw Discord message to an :class:`Route` (pure; no side effects)."""
    text = content.strip()
    if not text:
        return Route("ignore")
    low = text.lower()
    if low in _APPROVE_WORDS:
        return Route("run", "/mail send")
    if low in _CANCEL_WORDS:
        return Route("run", "/mail discard")
    if low in _STOP_WORDS:
        return Route("stop")
    if low in ("/help", "help", "!help"):
        return Route("help")
    if low in _STATUS_WORDS or low in ("update", "status"):
        return Route("status")
    for prefix in ("!jarvis", "jarvis"):
        if low == prefix:
            return Route("hint")
        if low.startswith(prefix + " "):
            return Route("enqueue", text[len(prefix):].strip())
    head = low.split()[0]
    if head in _QUEUED_SLASH:
        return Route("enqueue", text)
    if head in _RUNNER_SLASH:
        return Route("run", text)
    if head.startswith("/"):
        return Route("hint")  # unknown slash command
    # Plain text: a task in a DM, a nudge in the channel.
    return Route("enqueue", text) if is_dm else Route("hint")


class Responder(Protocol):
    """What the router needs to reply; a real Discord channel in production, a fake in tests."""

    async def reply(self, text: str) -> None: ...
    async def reply_file(self, path: Path, caption: str) -> None: ...
    async def offer_approval(self, card: str) -> None: ...


class JarvisDiscordBot:
    """Listens in one channel for the authorized user and drives the shared AgentRunner."""

    def __init__(
        self,
        settings: Settings,
        runner: AgentRunner,
        tasks: TaskManager,
        notifier: WebhookNotifier | None = None,
    ) -> None:
        if not DISCORD_AVAILABLE:  # pragma: no cover - exercised only without the package
            raise RuntimeError("discord.py is not installed; cannot start the Discord bot.")
        self._settings = settings
        self._runner = runner
        self._tasks = tasks
        self._notifier = notifier
        self._loop: asyncio.AbstractEventLoop | None = None
        intents = discord.Intents.default()
        intents.message_content = True
        self._client = discord.Client(intents=intents)
        self._client.event(self.on_ready)
        self._client.event(self.on_message)

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        """Connect and run until closed. Returns cleanly if the token is rejected."""
        self._loop = asyncio.get_running_loop()
        try:
            await self._client.start(self._settings.discord_bot_token)
        except discord.LoginFailure:
            logger.error("Discord rejected the bot token; the bot is disabled for this session.")
        except Exception:  # never let the bot crash the whole app
            logger.exception("Discord bot stopped with an error")

    async def close(self) -> None:
        if not self._client.is_closed():
            await self._client.close()

    async def on_ready(self) -> None:
        logger.info("Discord bot connected as %s.", getattr(self._client.user, "name", "Jarvis"))
        channel = self._command_channel()
        if channel is not None:
            with _suppress("Could not post the connect message"):
                await channel.send(_CONNECT_MESSAGE)

    async def on_message(self, message: Any) -> None:
        if self._client.user is not None and message.author.id == self._client.user.id:
            return  # ignore our own messages
        is_dm = getattr(message, "guild", None) is None
        if not self.authorized(message.author.id, getattr(message.channel, "id", 0), is_dm=is_dm):
            return
        await self.handle(message.content, _ChannelResponder(message, self), is_dm=is_dm)

    # ------------------------------------------------------------------ security + routing (testable)

    def authorized(self, author_id: int, channel_id: int, *, is_dm: bool) -> bool:
        """True only for the configured user, in the command channel or a DM."""
        if not self._settings.discord_authorized_user_id or author_id != self._settings.discord_authorized_user_id:
            return False
        if is_dm:
            return True
        return bool(self._settings.discord_command_channel_id) and channel_id == self._settings.discord_command_channel_id

    async def handle(self, content: str, responder: Responder, *, is_dm: bool) -> Route:
        """Route one authorized message and act on it. Returns the chosen :class:`Route`."""
        decision = route(content, is_dm=is_dm)
        try:
            if decision.action == "help":
                await responder.reply(HELP_TEXT)
            elif decision.action == "hint":
                await responder.reply("Use `!jarvis <task>`, a `/command`, or `help`.")
            elif decision.action == "status":
                await self._reply_status(responder)
            elif decision.action == "stop":
                stopped = self._tasks.cancel_current()
                await responder.reply("⏹️ Stopping the current task." if stopped else "Nothing is running.")
            elif decision.action == "enqueue":
                await self._enqueue(decision.command, responder)
            elif decision.action == "run":
                await self._run(decision.command, responder)
        except Exception:  # a reply failure must not take the bot down
            logger.exception("Discord command handling failed")
            with _suppress("reply failed"):
                await responder.reply("Something went wrong handling that command.")
        return decision

    async def _enqueue(self, task_text: str, responder: Responder) -> None:
        try:
            task, position = self._tasks.submit(task_text, on_done=self._reply_when_done(responder))
        except ValueError as exc:
            await responder.reply(f"⚠️ {exc}")
            return
        where = "next up" if position == 1 and self._tasks.current is None else f"position {position}"
        await responder.reply(f"⏳ Queued ({where}): {task.label}")

    async def _run(self, command: str, responder: Responder) -> None:
        outcome = await self._runner.run_command(command, None)
        await responder.reply(f"{_STATUS_ICON.get(outcome.status, '•')} {clean_for_discord(outcome.result) or '(no output)'}")
        if command.lower().startswith("/mail compose") and self._runner.email.pending_draft is not None:
            await responder.offer_approval(self._runner.email.pending_draft.card())
        if command.lower().startswith(("/briefing", "/brief")):
            mp3 = CAPTURE_DIR / _BRIEFING_MP3
            if mp3.is_file():
                with _suppress("Could not attach the briefing audio"):
                    await responder.reply_file(mp3, "🔊 Spoken briefing")

    async def _reply_status(self, responder: Responder) -> None:
        snapshot = await self._runner.status_snapshot()
        await responder.reply(f"```\n{clean_for_discord(snapshot.render())}\n```")

    def _reply_when_done(self, responder: Responder):  # type: ignore[no-untyped-def]
        """A thread-safe completion callback that posts a finished task's result to Discord."""
        loop = self._loop

        def done(task: QueuedTask, outcome: TaskOutcome | None, error: BaseException | None) -> None:
            if loop is None:
                return
            if outcome is not None:
                text = f"{_STATUS_ICON.get(outcome.status, '•')} {task.label}\n{clean_for_discord(outcome.result)}"
            elif isinstance(error, asyncio.CancelledError):
                text = f"⏹️ {task.label} - cancelled"
            else:
                text = f"❌ {task.label} - {type(error).__name__}: {error}"
            asyncio.run_coroutine_threadsafe(responder.reply(text), loop)

        return done

    # ------------------------------------------------------------------ helpers

    def _command_channel(self) -> Any:
        channel_id = self._settings.discord_command_channel_id
        return self._client.get_channel(channel_id) if channel_id else None

    async def run_command_authorized(self, command: str, user_id: int) -> str:
        """Run a command on behalf of a button click, re-checking authorization. Returns reply text."""
        if user_id != self._settings.discord_authorized_user_id:
            return "Not authorized."
        outcome = await self._runner.run_command(command, None)
        return f"{_STATUS_ICON.get(outcome.status, '•')} {clean_for_discord(outcome.result) or '(done)'}"


class _ChannelResponder:
    """Production responder that posts to the message's channel and builds the approval view."""

    def __init__(self, message: Any, bot: JarvisDiscordBot) -> None:
        self._message = message
        self._bot = bot

    async def reply(self, text: str) -> None:
        for chunk in clean_and_chunk(text) or ["(no output)"]:
            await self._message.channel.send(chunk)

    async def reply_file(self, path: Path, caption: str) -> None:
        await self._message.channel.send(caption, file=discord.File(str(path)))

    async def offer_approval(self, card: str) -> None:
        view = _ApprovalView(self._bot)
        for chunk in clean_and_chunk(card) or [card]:
            await self._message.channel.send(chunk)
        await self._message.channel.send("Approve this email?", view=view)


if DISCORD_AVAILABLE:

    class _ApprovalView(discord.ui.View):
        """Two buttons for email approval; each re-checks the authorized user on click."""

        def __init__(self, bot: JarvisDiscordBot, *, timeout: float | None = None) -> None:
            super().__init__(timeout=timeout)
            self._bot = bot

        @discord.ui.button(label="Send Email", style=discord.ButtonStyle.success, emoji="✅")
        async def send(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
            await self._act(interaction, "/mail send")

        @discord.ui.button(label="Cancel Draft", style=discord.ButtonStyle.danger, emoji="❌")
        async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
            await self._act(interaction, "/mail discard")

        async def _act(self, interaction: discord.Interaction, command: str) -> None:
            reply = await self._bot.run_command_authorized(command, interaction.user.id)
            for item in self.children:
                item.disabled = True
            with _suppress("button response failed"):
                await interaction.response.edit_message(view=self)
            with _suppress("button follow-up failed"):
                await interaction.followup.send(reply)
else:  # pragma: no cover - only without the package
    class _ApprovalView:  # type: ignore[no-redef]
        def __init__(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("discord.py is not installed.")


class _suppress:
    """Context manager that logs and swallows exceptions (Discord calls that must not crash the bot)."""

    def __init__(self, what: str) -> None:
        self._what = what

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc is not None:
            logger.debug("%s: %s", self._what, exc)
        return True
