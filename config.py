"""Jarvis configuration.

Settings come from environment variables, optionally populated from a ``.env``
file next to this module (copy ``.env.example`` to ``.env``). Every setting has a
typed default, so Jarvis also runs with no ``.env`` at all.

The model for a session is chosen in ``run_jarvis.bat``'s menu, which passes it on as
``JARVIS_MODEL`` (and ``main.py --model``). That choice wins over ``OLLAMA_MODEL``.

The portal addresses (``PORTAL_URLS``) and the sign-in buttons Jarvis may click
for the user (``SSO_CLICK_SELECTORS``) are plain constants below; ``core.portals`` uses them.

All paths are handled as ``pathlib.Path`` objects derived from this file's location,
so the project works from any folder, including ones with spaces such as
``C:\\My Projects\\Jarvis``.

Importing this module also points browser-use's config folder into the project and
turns off its anonymous telemetry, cloud sync and PyPI version check (unless the user
explicitly opts back in), because Jarvis is meant to be fully local apart from the
websites it visits. This module must therefore be imported before anything imports
``browser_use``.
"""

from __future__ import annotations

import os
from pathlib import Path

# browser-use creates its config folder at import time (default ~/.config/browseruse), which
# fails with "PermissionError: [WinError 5]" on some setups. Keep it inside the project instead.
LOCAL_CONFIG_DIR = Path(__file__).resolve().parent / ".browseruse_config"
LOCAL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["BROWSER_USE_CONFIG_DIR"] = str(LOCAL_CONFIG_DIR)

import logging  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from functools import lru_cache  # noqa: E402

from dotenv import load_dotenv  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Every screenshot, vision snapshot, TTS clip, briefing and debug dump is written here and
# nowhere else (never the user's Desktop, Pictures or Documents). Created on import, so any
# submodule can rely on it existing. core.artifacts enforces the rotation policy below.
CAPTURE_DIR: Path = PROJECT_ROOT / ".debug_captures"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
MAX_CAPTURE_FILES = 10  # per category (e.g. 10 newest TTS clips); older files are purged automatically

# Durable state that must survive restarts (the deadline tracker, crash-recovery snapshots).
# Unlike CAPTURE_DIR this is never auto-purged. Both stay inside the project.
STATE_DIR: Path = PROJECT_ROOT / ".jarvis_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env", override=False, encoding="utf-8")

_PRIVACY_DEFAULTS: dict[str, str] = {
    "ANONYMIZED_TELEMETRY": "false",
    "BROWSER_USE_CLOUD_SYNC": "false",
    "BROWSER_USE_VERSION_CHECK": "false",
}
for _name, _value in _PRIVACY_DEFAULTS.items():
    os.environ.setdefault(_name, _value)

logger = logging.getLogger("jarvis.config")

# 16K context holds a pruned portal DOM plus the agent history without CPU offload on a 12 GB+
# GPU (num_gpu below keeps all layers on it). The reply budget is clamped hard in core.llm_engine
# (MAX_OUTPUT_TOKENS=512) so Ollama does not reserve thousands of tokens for output and starve
# the DOM input - the bug that silently dropped context at a 4096-token reply reservation.
MIN_CTX_SIZE = 8_192
DEFAULT_CTX_SIZE = 16_384
# Offload this many model layers to the GPU. 99 = "all of them" (qwen2.5 has far fewer), which
# keeps the model fully in VRAM instead of spilling to the CPU. Lower it in .env for a small GPU.
DEFAULT_NUM_GPU = 99

ACCURATE_MODEL = "qwen2.5:14b"  # recommended primary: ~9 GB at Q4, fits a 12 GB+ GPU at num_ctx=8192
FAST_MODEL = "qwen2.5:7b"  # lighter/faster fallback: lower VRAM, used if the 14B errors out

# --------------------------------------------------------------------------- neural voice (edge-tts)
# Microsoft Edge's online neural voices: free, no API key, no GPU. The voice engine streams
# the audio to an .mp3 in CAPTURE_DIR. Falls back to VOICE_FALLBACK if the chosen voice fails.
VOICE_DEFAULT = "en-US-ChristopherNeural"  # deep, natural, Jarvis-like
VOICE_FALLBACK = "en-US-GuyNeural"
# edge-tts prosody controls; percentages/Hz as edge-tts expects (e.g. "+10%", "-2Hz").
VOICE_RATE = "+0%"
VOICE_VOLUME = "+0%"
VOICE_PITCH = "+0Hz"

# Off by default: put your own webhook in .env. Anyone who has the URL can post to the channel.
DEFAULT_DISCORD_WEBHOOK_URL = ""

# --------------------------------------------------------------------------- portals
# Sites Jarvis opens directly and gets signed in to. A task that names one of them starts on
# this exact page, so the model never guesses an address. Gemini is used by /gemini and is
# never routed. Add your own sites here, with a name and keywords below.
PORTAL_URLS: dict[str, str] = {
    "outlook": "https://outlook.office.com/mail/",
    "gemini": "https://gemini.google.com/app",
}

# Buttons Jarvis may click on a portal's own landing page to start its sign-in, before any SSO
# host is reached, for example {"myportal": ("#sign-in",)}. Nothing is ever typed.
PORTAL_ENTRY_SELECTORS: dict[str, tuple[str, ...]] = {}
PORTAL_NAMES: dict[str, str] = {
    "outlook": "Outlook",
    "gemini": "Gemini",
}

# Whole words (any case) that route a task to a portal. Add your own, e.g. "calendar".
PORTAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "outlook": ("outlook",),
}

# Sign-in pages on which Jarvis itself may click a confirmation button. It clicks only
# "Next" when the email is already filled in, "Sign in" when Chrome's password manager has
# filled in the password, "Yes" on "Stay signed in?" and the single account offered by
# "Pick an account". It never types, reads or stores a password and never accepts
# permission requests.
SSO_HOSTS: tuple[str, ...] = (
    "login.microsoftonline.com",
    "login.microsoft.com",
    "login.live.com",
    "login.windows.net",
    "accounts.google.com",
)

# Candidate confirmation buttons, tried in order. Plain CSS selectors, plus Playwright-style
# :has-text("...") filters, which Jarvis evaluates itself (browser-use has no Playwright).
SSO_CLICK_SELECTORS: list[str] = [
    'input[type="submit"][value="Sign in"]',
    'button[type="submit"]:has-text("Sign in")',
    "input#idSIButton9",  # Microsoft standard "Next" / "Sign in" button
    "button#idSIButton9",
    'input[value="Yes"]',  # Microsoft "Stay signed in?" prompt
    'button:has-text("Yes")',
    'button:has-text("Sign In")',
    'input[type="submit"][value="Next"]',
    'button:has-text("Next")',  # Google "Next"
]

# Account tiles on "Pick an account" (Microsoft) and "Choose an account" (Google). Jarvis
# clicks one only when exactly one account is offered, or exactly one matches JARVIS_SSO_ACCOUNT.
# Microsoft's real picker renders each account as a clickable div.table[role="button"] (or a
# native <button>, or a tile carrying data-test-id) inside #tilesHolder, so the list is broad;
# the "use another account" tile is filtered out by label and the email text drives matching.
SSO_ACCOUNT_TILE_SELECTORS: list[str] = [
    "#tilesHolder div.table[role=\"button\"]",
    "#tilesHolder [role=\"button\"]",
    "#tilesHolder button",
    "#tilesHolder div.table",
    "#tilesHolder [data-test-id]",
    'div.tile[role="button"]',
    '[role="button"]:has-text("@")',  # any account tile showing an email address
    "[data-identifier]",  # Google "Choose an account"
]

# Where Jarvis saves a screenshot of the page when the agent seems stuck (in the capture sandbox).
STUCK_SNAPSHOT_PATH: Path = CAPTURE_DIR / "stall_snapshot.png"

# Local memory store (identity vault + uncapped error memory). Lives in the package so it ships
# with the project; created on first use by core.memory.
MEMORY_DIR: Path = PROJECT_ROOT / "core" / "data"

DEFAULT_CHROME_BINARY = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
CHROME_FALLBACK_BINARIES: tuple[Path, ...] = (
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    / "Google"
    / "Chrome"
    / "Application"
    / "chrome.exe",
)

# Settings field -> environment variable.
ENV_VARS: dict[str, str] = {
    "ollama_endpoint": "OLLAMA_ENDPOINT",
    "ollama_model": "OLLAMA_MODEL",
    "ollama_fallback_model": "OLLAMA_FALLBACK_MODEL",
    "ollama_ctx_size": "OLLAMA_CTX_SIZE",
    "ollama_num_gpu": "OLLAMA_NUM_GPU",
    "ollama_keep_alive": "OLLAMA_KEEP_ALIVE",
    "chrome_debug_port": "CHROME_DEBUG_PORT",
    "chrome_profile_dir": "CHROME_PROFILE_DIR",
    "chrome_binary_path": "CHROME_BINARY_PATH",
    "discord_webhook_url": "DISCORD_WEBHOOK_URL",
    "discord_step_updates": "JARVIS_DISCORD_STEP_UPDATES",
    "discord_bot_token": "DISCORD_BOT_TOKEN",
    "discord_authorized_user_id": "DISCORD_AUTHORIZED_USER_ID",
    "discord_command_channel_id": "DISCORD_COMMAND_CHANNEL_ID",
    "email_staging_timeout": "EMAIL_STAGING_TIMEOUT",
    "max_steps": "JARVIS_MAX_STEPS",
    "llm_timeout": "JARVIS_LLM_TIMEOUT",
    "gemini_timeout": "JARVIS_GEMINI_TIMEOUT",
    "portal_timeout": "JARVIS_PORTAL_TIMEOUT",
    "sso_approval_timeout": "JARVIS_SSO_APPROVAL_TIMEOUT",
    "sso_autoclick": "JARVIS_SSO_AUTOCLICK",
    "sso_account": "JARVIS_SSO_ACCOUNT",
    "voice_enabled": "JARVIS_VOICE_ENABLED",
    "voice_name": "JARVIS_VOICE",
    "voice_rate": "JARVIS_VOICE_RATE",
    "voice_autoplay": "JARVIS_VOICE_AUTOPLAY",
    "allow_js_eval": "JARVIS_ALLOW_JS_EVAL",
    "downloads_dir": "JARVIS_DOWNLOADS_DIR",
    "start_url": "JARVIS_START_URL",
    "log_level": "JARVIS_LOG_LEVEL",
}

# The session model picked in run_jarvis.bat (or via main.py --model) beats OLLAMA_MODEL.
MODEL_OVERRIDE_VAR = "JARVIS_MODEL"

# For these settings an explicitly empty value means "disabled" rather than "use the default".
_BLANK_MEANS_DISABLED = frozenset({"ollama_fallback_model", "discord_webhook_url"})
_DISABLED_WORDS = frozenset({"off", "none", "disabled", "false", "no", "0"})

_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ConfigError(ValueError):
    """Raised when an environment variable holds a value Jarvis cannot use."""


class Settings(BaseModel):
    """Validated, immutable runtime configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ollama_endpoint: str = "http://127.0.0.1:11434"
    ollama_model: str = ACCURATE_MODEL  # primary, higher-reasoning model (recommended)
    ollama_fallback_model: str = FAST_MODEL  # lighter model browser-use escalates to on a 502
    ollama_ctx_size: int = DEFAULT_CTX_SIZE
    ollama_num_gpu: int = Field(default=DEFAULT_NUM_GPU, ge=0, le=999)  # model layers kept on the GPU
    ollama_keep_alive: str = "30m"
    chrome_debug_port: int = Field(default=9222, ge=1024, le=65535)
    chrome_profile_dir: Path = Path(r"C:\JarvisChromeProfile")
    chrome_binary_path: Path = DEFAULT_CHROME_BINARY
    discord_webhook_url: str = DEFAULT_DISCORD_WEBHOOK_URL
    discord_step_updates: bool = False  # post every agent step to Discord, not just start/result
    # Optional two-way Discord bot (interfaces/discord_bot.py). Empty token -> CLI/webhook-only mode.
    discord_bot_token: str = ""
    discord_authorized_user_id: int = Field(default=0, ge=0)  # only this Discord user may drive Jarvis
    discord_command_channel_id: int = Field(default=0, ge=0)  # the channel the bot listens in (0 = DMs only)
    email_staging_timeout: int = Field(default=600, ge=30, le=86_400)  # seconds a staged draft awaits approval
    max_steps: int = Field(default=25, ge=1, le=100)
    llm_timeout: int = Field(default=180, ge=30, le=1800)
    gemini_timeout: int = Field(default=240, ge=30, le=1800)
    portal_timeout: int = Field(default=60, ge=15, le=600)  # opening a portal, automatic sign-in included
    sso_approval_timeout: int = Field(default=120, ge=0, le=900)  # extra wait while you approve the sign-in on your phone
    sso_autoclick: bool = True  # let Jarvis click Next / Sign in / Yes on sign-in pages Chrome has filled in
    # Which account to pick on Microsoft's "Pick an account" screen (substring match on the
    # tile's email). Set JARVIS_SSO_ACCOUNT in .env if you have more than one account.
    sso_account: str = ""
    voice_enabled: bool = True  # synthesize spoken summaries with edge-tts
    voice_name: str = VOICE_DEFAULT
    voice_rate: str = VOICE_RATE  # edge-tts speaking rate, e.g. "+0%", "-10%"
    voice_autoplay: bool = False  # play the .mp3 on this PC as soon as it is produced
    allow_js_eval: bool = False
    downloads_dir: Path = Field(default_factory=lambda: Path.home() / "Downloads" / "Jarvis")
    start_url: str = "https://html.duckduckgo.com/html/"  # no-JS, no-popup neutral start page
    log_level: str = "INFO"

    @field_validator(
        "ollama_endpoint",
        "ollama_model",
        "ollama_fallback_model",
        "ollama_keep_alive",
        "discord_webhook_url",
        "start_url",
        "sso_account",
        "voice_name",
        "voice_rate",
        "discord_bot_token",
    )
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip().strip('"').strip("'").strip()

    @field_validator("ollama_endpoint")
    @classmethod
    def _check_endpoint(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    @field_validator("ollama_model")
    @classmethod
    def _require_model(cls, value: str) -> str:
        if not value:
            raise ValueError("must name an Ollama model, e.g. qwen2.5:7b")
        return value

    @field_validator("ollama_fallback_model", "discord_webhook_url")
    @classmethod
    def _allow_disabling(cls, value: str) -> str:
        return "" if value.lower() in _DISABLED_WORDS else value

    @field_validator("ollama_keep_alive")
    @classmethod
    def _default_keep_alive(cls, value: str) -> str:
        return value or "30m"

    @field_validator("voice_name")
    @classmethod
    def _default_voice(cls, value: str) -> str:
        return value or VOICE_DEFAULT

    @field_validator("voice_rate")
    @classmethod
    def _default_rate(cls, value: str) -> str:
        return value or VOICE_RATE

    @field_validator("start_url")
    @classmethod
    def _check_start_url(cls, value: str) -> str:
        if value != "about:blank" and not value.startswith(("http://", "https://")):
            raise ValueError("must be an http(s) URL or about:blank")
        return value

    @field_validator("ollama_ctx_size")
    @classmethod
    def _enforce_min_ctx(cls, value: int) -> int:
        if value < MIN_CTX_SIZE:
            logger.warning(
                "OLLAMA_CTX_SIZE=%d is below the %d-token minimum Jarvis uses for page reasoning; using %d.",
                value,
                MIN_CTX_SIZE,
                MIN_CTX_SIZE,
            )
            return MIN_CTX_SIZE
        return value

    @field_validator("chrome_profile_dir", "chrome_binary_path", "downloads_dir", mode="before")
    @classmethod
    def _expand_path(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip().strip('"').strip("'")
            return Path(os.path.expandvars(cleaned)).expanduser()
        return value

    @field_validator("log_level")
    @classmethod
    def _check_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in _LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(sorted(_LOG_LEVELS))}")
        return level

    @property
    def cdp_url(self) -> str:
        """HTTP base URL of Chrome's DevTools endpoint."""
        return f"http://127.0.0.1:{self.chrome_debug_port}"

    @property
    def discord_bot_enabled(self) -> bool:
        """True when a bot token is configured (otherwise Jarvis runs CLI + webhook only)."""
        return bool(self.discord_bot_token)


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Build :class:`Settings` from ``environ`` (defaults to ``os.environ``).

    Raises:
        ConfigError: if any variable fails validation; the message names the variable.
    """
    env = os.environ if environ is None else environ
    values: dict[str, str] = {}
    sources = dict(ENV_VARS)
    for field_name, env_name in ENV_VARS.items():
        raw = env.get(env_name)
        if raw is None:
            continue
        if not raw.strip() and field_name not in _BLANK_MEANS_DISABLED:
            continue
        values[field_name] = raw
    selected_model = env.get(MODEL_OVERRIDE_VAR, "").strip()
    if selected_model:
        values["ollama_model"] = selected_model
        sources["ollama_model"] = MODEL_OVERRIDE_VAR
    try:
        return Settings(**values)
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            location = error.get("loc") or ("?",)
            field_name = str(location[0])
            problems.append(f"{sources.get(field_name, field_name)}: {error.get('msg', 'invalid value')}")
        raise ConfigError("Invalid configuration:\n  " + "\n  ".join(problems)) from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, loading them on first use."""
    return load_settings()


def resolve_chrome_binary(preferred: Path) -> Path | None:
    """Return the first existing Chrome executable: ``preferred``, then the standard install locations."""
    seen: set[str] = set()
    for candidate in (preferred, DEFAULT_CHROME_BINARY, *CHROME_FALLBACK_BINARIES):
        key = os.path.normcase(str(candidate))
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate
    return None
