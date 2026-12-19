"""Morning briefing: one spoken + written digest of the day.

Compiles a short brief from whatever sources are wired in - the weather, an Outlook triage
summary, and upcoming assignment deadlines - then (optionally) speaks it with the neural voice
engine and returns the text for the CLI and Discord. Each source is independent and best-effort:
if the weather lookup is offline or Outlook is signed out, that section is simply left out and
the rest of the brief still goes through.

Sources are injected as async callables (:class:`BriefingSources`), so the briefing logic is
testable without a browser and the real wiring lives in ``main``/the CLI. The only built-in
provider is the weather, from the free, key-less wttr.in service (skipped when unreachable).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import quote

import aiohttp

from core.sanitizer import sanitize_output

logger = logging.getLogger("jarvis.briefing")

Provider = Callable[[], Awaitable[str | None]]
_WEATHER_FORMAT = "?format=%C,+%t+(feels+%f)"
_WEATHER_URL = "https://wttr.in/" + _WEATHER_FORMAT  # bare = location by IP
_WEATHER_TIMEOUT_S = 8.0
_SECTION_TIMEOUT_S = 90.0  # a single source (e.g. an Outlook triage) may take a while


@dataclass(frozen=True, slots=True)
class BriefingResult:
    """A compiled briefing."""

    text: str
    audio_path: object | None  # pathlib.Path when speech was produced, else None
    sections: dict[str, str]
    spoken: bool

    def summary(self) -> str:
        return self.text


@dataclass
class BriefingSources:
    """Async providers for each briefing section; any may be ``None`` to skip that section."""

    weather: Provider | None = None
    email: Provider | None = None
    deadlines: Provider | None = None
    extras: dict[str, Provider] = field(default_factory=dict)


class Briefing:
    """Assembles (and optionally speaks) a morning briefing from its sources."""

    def __init__(self, voice: object | None, sources: BriefingSources, *, owner_name: str = "") -> None:
        self._voice = voice
        self._sources = sources
        self._owner = owner_name.strip()

    async def compile(self, *, speak: bool = True, now: datetime | None = None) -> BriefingResult:
        """Gather every available section, build the brief, and speak it when a voice is set."""
        now = now or datetime.now()
        sections: dict[str, str] = {}
        ordered: list[tuple[str, Provider | None]] = [
            ("weather", self._sources.weather),
            ("email", self._sources.email),
            ("deadlines", self._sources.deadlines),
            *self._sources.extras.items(),
        ]
        labels, providers = zip(*ordered, strict=True) if ordered else ((), ())
        gathered = await asyncio.gather(*(self._run(provider) for provider in providers), return_exceptions=True)
        for label, value in zip(labels, gathered, strict=True):
            if isinstance(value, Exception):
                logger.info("Briefing section %r failed: %s", label, value)
                continue
            if value:
                sections[label] = sanitize_output(value, restructure=False).strip()

        text = self._assemble(now, sections)
        audio_path = None
        spoken = False
        if speak and self._voice is not None:
            audio_path = await self._voice.speak(text, "briefing.mp3")  # type: ignore[attr-defined]
            spoken = audio_path is not None
        logger.info("Briefing compiled: %d section(s)%s.", len(sections), " + audio" if spoken else "")
        return BriefingResult(text, audio_path, sections, spoken)

    async def _run(self, provider: Provider | None) -> str | None:
        if provider is None:
            return None
        return await asyncio.wait_for(provider(), timeout=_SECTION_TIMEOUT_S)

    def _assemble(self, now: datetime, sections: dict[str, str]) -> str:
        who = f", {self._owner}" if self._owner else ""
        lines = [f"Good {_part_of_day(now)}{who}. It's {now:%A, %B %d}."]
        if weather := sections.get("weather"):
            lines.append(f"Weather: {weather}.")
        if email := sections.get("email"):
            lines.append(f"Inbox: {email}")
        if work := sections.get("deadlines"):
            lines.append(f"Deadlines: {work}")
        for label, value in sections.items():
            if label not in ("weather", "email", "deadlines"):
                lines.append(f"{label.capitalize()}: {value}")
        if len(lines) == 1:
            lines.append("I couldn't reach any of your sources right now, so there's nothing to report.")
        else:
            lines.append("Have a productive day.")
        return "\n".join(lines)


async def default_weather(location: str = "") -> str | None:
    """Current conditions from the free, key-less wttr.in. ``None`` if unreachable.

    ``location`` (e.g. ``"Denver, CO"``) pins the city so the brief never reports the
    weather of wherever the IP happens to resolve; empty falls back to wttr.in's IP geolocation.
    """
    place = quote(location.strip(), safe=", ").replace(" ", "+") if location.strip() else ""
    url = f"https://wttr.in/{place}{_WEATHER_FORMAT}" if place else _WEATHER_URL
    timeout = aiohttp.ClientTimeout(total=_WEATHER_TIMEOUT_S)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session, session.get(url) as response:
            if response.status != 200:
                return None
            text = (await response.text()).strip()
    except (aiohttp.ClientError, TimeoutError):
        return None
    # wttr.in returns the plain-text format, or an HTML error page we should ignore.
    if not text or "<" in text[:1] or len(text) > 120:
        return None
    return text


def _part_of_day(now: datetime) -> str:
    hour = now.hour
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    return "evening"
