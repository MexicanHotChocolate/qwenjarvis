"""Jarvis entry point: python main.py [--model qwen2.5:7b|qwen2.5:14b]

1. Point browser-use's config folder into the project (before anything imports it).
2. Load and validate the configuration (.env, JARVIS_MODEL or --model).
3. Make sure Chrome is running with remote debugging, launching it if needed.
4. Verify that Ollama is up and the selected model is pulled and loaded into memory.
5. Post "Jarvis is Awake" to Discord and run the interactive CLI.

Exit codes: 0 normal exit, 1 startup checks failed, 2 invalid configuration,
130 interrupted during startup.
"""

import os
from pathlib import Path

# Must run before browser_use is imported anywhere: it creates its config folder on import,
# and the default (~/.config/browseruse) fails with PermissionError on some setups.
LOCAL_CONFIG_DIR = Path(__file__).resolve().parent / ".browseruse_config"
LOCAL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["BROWSER_USE_CONFIG_DIR"] = str(LOCAL_CONFIG_DIR)

import argparse  # noqa: E402
import asyncio  # noqa: E402
import contextlib  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from typing import Any  # noqa: E402

from config import ACCURATE_MODEL, MODEL_OVERRIDE_VAR, ConfigError, Settings, get_settings  # noqa: E402

logger = logging.getLogger("jarvis.main")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="main.py", description="Jarvis: local autonomous browser agent.")
    parser.add_argument(
        "--model",
        help=f"Ollama model for this session, e.g. {ACCURATE_MODEL} or qwen2.5:7b (overrides JARVIS_MODEL and OLLAMA_MODEL).",
    )
    return parser.parse_args(argv)


def _configure_console() -> None:
    """Never crash on characters the console encoding cannot represent (emoji in page titles, etc.)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            reconfigure(encoding="utf-8", errors="replace")


def _configure_logging(level: str) -> None:
    """Give Jarvis's loggers their own handler; browser-use configures its own on import."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)-8s [%(name)s] %(message)s"))
    jarvis_logger = logging.getLogger("jarvis")
    jarvis_logger.handlers[:] = [handler]
    jarvis_logger.setLevel(level)
    jarvis_logger.propagate = False


async def _run(settings: Settings) -> int:
    # Imported here so that config has already set browser-use's environment switches.
    from core.agent_runner import AgentRunner, set_default_runner
    from core.browser_manager import BrowserLaunchError, BrowserManager
    from core.deadlines import DeadlineTracker
    from core.llm_engine import LLMEngine, OllamaHealthError
    from core.memory import MemoryStore
    from core.session_state import SessionStore
    from core.task_manager import TaskManager
    from interfaces.cli import JarvisCLI, enable_ansi_colors
    from interfaces.voice_synthesizer import VoiceSynthesizer
    from interfaces.webhook_notifier import WebhookNotifier

    color = enable_ansi_colors()
    notifier = WebhookNotifier(settings.discord_webhook_url, step_updates=settings.discord_step_updates)
    await notifier.start()
    try:
        browser_manager = BrowserManager(settings)
        llm_engine = LLMEngine(settings)
        try:
            endpoint = await browser_manager.ensure_running()
            logger.info(
                "Attached to %s at %s (%s).",
                endpoint.browser,
                browser_manager.cdp_url,
                "launched by Jarvis" if endpoint.launched_by_jarvis else "already running",
            )
            status = await llm_engine.check_health()
        except (BrowserLaunchError, OllamaHealthError) as exc:
            logger.error("%s", exc)
            await notifier.send_error("Jarvis startup", str(exc), title="❌ Jarvis Failed to Start")
            return 1

        tasks = TaskManager()
        voice = VoiceSynthesizer(enabled=settings.voice_enabled, autoplay=settings.voice_autoplay)
        deadlines = DeadlineTracker()
        memory = MemoryStore()
        session = SessionStore()
        runner = AgentRunner(settings, browser_manager, llm_engine, tasks, voice=voice, deadlines=deadlines, memory=memory)
        set_default_runner(runner)
        await notifier.send_startup(status.model, port=settings.chrome_debug_port, browser=endpoint.browser)
        await _recover_session(session, tasks, notifier)

        bot, bot_task = _start_discord_bot(settings, runner, tasks, notifier)
        try:
            # The CLI loop and the Discord bot run concurrently in this one event loop; the
            # CLI returning (the user exited) ends the session and the bot is closed below.
            await JarvisCLI(runner, tasks, notifier, color=color, session=session).run()
        finally:
            if bot is not None:
                await bot.close()
            if bot_task is not None:
                bot_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bot_task
        await notifier.send_info("🔴 Jarvis is Offline", "Session ended by the user.")
        return 0
    finally:
        await notifier.aclose()


def _start_discord_bot(settings: Settings, runner: Any, tasks: Any, notifier: Any) -> tuple[Any, Any]:
    """Start the two-way Discord bot if configured; otherwise log why and run CLI + webhook only."""
    from interfaces.discord_bot import DISCORD_AVAILABLE, JarvisDiscordBot

    if not settings.discord_bot_enabled:
        logger.info("[Notice] No Discord Bot token found; running in CLI + Webhook mode only.")
        return None, None
    if not settings.discord_authorized_user_id:
        logger.warning("[Notice] DISCORD_BOT_TOKEN is set but DISCORD_AUTHORIZED_USER_ID is 0; the bot is disabled (it would obey no one).")
        return None, None
    if not DISCORD_AVAILABLE:
        logger.warning("[Notice] DISCORD_BOT_TOKEN is set but discord.py is not installed; running CLI + webhook only.")
        return None, None
    bot = JarvisDiscordBot(settings, runner, tasks, notifier)
    task = asyncio.create_task(bot.start(), name="jarvis-discord-bot")
    logger.info("Discord bot starting; listening for commands from user %d.", settings.discord_authorized_user_id)
    return bot, task


async def _recover_session(session: Any, tasks: Any, notifier: Any) -> None:
    """Re-queue commands left unfinished by an abnormal previous exit, and tell the user."""
    recovered = session.recover()
    if recovered is None:
        return
    logger.warning("%s", recovered.describe())
    requeued = 0
    for command in recovered.commands():
        try:
            tasks.submit(command)
            requeued += 1
        except ValueError:
            continue
    session.save(None, [task.text for task in tasks.pending()])
    if requeued:
        await notifier.send_info(
            "♻️ Recovered Session",
            f"{recovered.describe()}\n\nRe-queued {requeued} command(s). Type 'clear' to drop them.",
        )


def main(argv: list[str] | None = None) -> int:
    """Synchronous entry point used by ``python main.py`` and ``run_jarvis.bat``."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    _configure_console()
    _configure_logging("INFO")
    if args.model and args.model.strip():
        os.environ[MODEL_OVERRIDE_VAR] = args.model.strip()
        get_settings.cache_clear()
    try:
        settings = get_settings()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    logging.getLogger("jarvis").setLevel(settings.log_level)
    logger.info("Model for this session: %s", settings.ollama_model)
    try:
        return asyncio.run(_run(settings))
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
