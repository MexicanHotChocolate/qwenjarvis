"""Neural text-to-speech for Jarvis using Microsoft Edge's online voices (``edge-tts``).

edge-tts streams natural neural voices from Microsoft's public endpoint: free, no API key,
no GPU, no local model. Jarvis uses it to turn task summaries and briefings into ``.mp3``
clips inside ``config.CAPTURE_DIR`` (via :mod:`core.artifacts`, so the rotation and
sandbox rules apply), ready to play locally or send to a Discord voice channel.

The default voice is ``en-US-ChristopherNeural`` (deep and natural); if a voice fails
mid-synthesis the engine retries once with ``en-US-GuyNeural`` before giving up. Speech is
optional everywhere: :meth:`speak` never raises, so Jarvis keeps working (and stays fully
usable in text) when the machine is offline or Microsoft's endpoint is unavailable.

Local playback uses the Windows Multimedia (``winmm``) MCI interface through ``ctypes`` -
no extra dependency and no player window. ``python -m interfaces.voice_synthesizer "text"``
synthesizes a clip and plays it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sys
from pathlib import Path

import edge_tts

from config import CAPTURE_DIR, VOICE_FALLBACK, VOICE_PITCH, VOICE_RATE, VOICE_VOLUME, get_settings
from core import artifacts

logger = logging.getLogger("jarvis.voice")

_MAX_SPEAK_CHARS = 5000  # edge-tts streams long text fine, but a spoken summary past this is runaway
_URL_RE = re.compile(r"https?://\S+")
_MARKDOWN_NOISE = re.compile(r"[*_`#>|]")
_BULLET_RE = re.compile(r"^\s*[-•]\s+", re.MULTILINE)
_EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff\u2190-\u21ff\u2300-\u23ff]",
    flags=re.UNICODE,
)


class VoiceError(RuntimeError):
    """Speech could not be synthesized (offline, endpoint error, or a bad voice name)."""


class VoiceSynthesizer:
    """Turns text into spoken ``.mp3`` clips in the capture sandbox, with a fallback voice."""

    def __init__(
        self,
        *,
        voice: str | None = None,
        rate: str | None = None,
        volume: str = VOICE_VOLUME,
        pitch: str = VOICE_PITCH,
        fallback_voice: str = VOICE_FALLBACK,
        enabled: bool = True,
        autoplay: bool = False,
    ) -> None:
        settings = _settings_or_none()
        self._voice = voice or (settings.voice_name if settings else "en-US-ChristopherNeural")
        self._rate = rate or (settings.voice_rate if settings else VOICE_RATE)
        self._volume = volume
        self._pitch = pitch
        self._fallback_voice = fallback_voice
        self._enabled = enabled if settings is None else (enabled and settings.voice_enabled)
        self._autoplay = autoplay if settings is None else (autoplay or settings.voice_autoplay)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def voice(self) -> str:
        return self._voice

    async def synthesize(self, text: str, output_path: Path | str | None = None, *, voice: str | None = None) -> Path:
        """Synthesize ``text`` to an ``.mp3`` in the sandbox and return its path.

        Args:
            output_path: A file name (kept inside the sandbox) or a ``Path`` already inside
                it. When omitted, a rotated ``speech_<timestamp>.mp3`` name is used.
            voice: Override the configured voice for this one call.

        Raises:
            VoiceError: the text was empty, or both the chosen and the fallback voice failed.
        """
        spoken = _speakable(text)
        if not spoken:
            raise VoiceError("Nothing to speak (the text was empty once cleaned up).")
        destination = self._resolve_output(output_path)
        voices = [voice or self._voice]
        if self._fallback_voice and self._fallback_voice not in voices:
            voices.append(self._fallback_voice)

        last_error: Exception | None = None
        for index, candidate in enumerate(voices):
            try:
                await self._stream_to(spoken, candidate, destination)
            except Exception as exc:  # edge-tts raises various aiohttp/runtime errors
                last_error = exc
                logger.warning("edge-tts voice %s failed (%s: %s)", candidate, type(exc).__name__, _clip(str(exc), 120))
                if index + 1 < len(voices):
                    logger.info("Retrying with the fallback voice %s.", voices[index + 1])
                continue
            artifacts.prune(artifacts.category_of(destination.name))
            logger.info("Spoke %d character(s) with %s -> %s", len(spoken), candidate, destination.name)
            return destination
        raise VoiceError(f"Text-to-speech failed for every voice ({voices}): {last_error}")

    async def speak(self, text: str, output_path: Path | str | None = None) -> Path | None:
        """Best-effort :meth:`synthesize` that also auto-plays when configured.

        Returns the clip path, or ``None`` if speech was disabled or failed. Never raises, so
        a notifier or CLI can call it without guarding every path.
        """
        if not self._enabled:
            return None
        try:
            path = await self.synthesize(text, output_path)
        except VoiceError as exc:
            logger.info("Speech unavailable: %s", exc)
            return None
        if self._autoplay:
            await self.play(path)
        return path

    async def play(self, path: Path) -> bool:
        """Play an ``.mp3`` on this machine (Windows MCI). Returns False if playback failed."""
        try:
            return await asyncio.to_thread(_play_audio, path)
        except Exception:  # playback is a convenience; never let it break the caller
            logger.debug("Local audio playback failed", exc_info=True)
            return False

    async def _stream_to(self, text: str, voice: str, destination: Path) -> None:
        communicate = edge_tts.Communicate(text, voice, rate=self._rate, volume=self._volume, pitch=self._pitch)
        temporary = destination.with_name(destination.name + ".part")
        wrote_audio = False
        try:
            with temporary.open("wb") as handle:
                async for chunk in communicate.stream():
                    if chunk.get("type") == "audio" and chunk.get("data"):
                        handle.write(chunk["data"])
                        wrote_audio = True
            if not wrote_audio:
                raise VoiceError("the endpoint returned no audio")
            temporary.replace(destination)
        finally:
            with contextlib.suppress(OSError):
                if temporary.exists():
                    temporary.unlink()

    def _resolve_output(self, output_path: Path | str | None) -> Path:
        if output_path is None:
            return artifacts.new_path("speech", ".mp3")
        if isinstance(output_path, str):
            return artifacts.capture_path(output_path)
        resolved = output_path.resolve()
        if resolved.parent != CAPTURE_DIR.resolve():
            raise VoiceError(f"Voice output must stay inside {CAPTURE_DIR}; got {output_path}.")
        return resolved


def _speakable(text: str) -> str:
    """Strip markdown, URLs and emoji so a summary reads naturally aloud."""
    cleaned = _URL_RE.sub("link", text)
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _MARKDOWN_NOISE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    return cleaned[:_MAX_SPEAK_CHARS]


def _play_audio(path: Path) -> bool:
    """Blocking MP3 playback via Windows winmm MCI (no extra package, no visible window)."""
    if sys.platform != "win32":
        logger.debug("Local playback is only wired up for Windows.")
        return False
    import ctypes

    winmm = ctypes.windll.winmm  # type: ignore[attr-defined]
    alias = "jarvisClip"

    def command(text: str) -> int:
        return winmm.mciSendStringW(ctypes.c_wchar_p(text), None, 0, None)

    # Quote the path for MCI, which otherwise breaks on spaces (as in "C:\My Projects\Jarvis").
    if command(f'open "{path}" type mpegvideo alias {alias}') != 0:
        return False
    try:
        command(f"play {alias} wait")
    finally:
        command(f"close {alias}")
    return True


def _settings_or_none():  # type: ignore[no-untyped-def]
    try:
        return get_settings()
    except Exception:  # bad .env: fall back to constants, voice is not worth blocking startup
        return None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s [%(name)s] %(message)s")
    text = " ".join(argv) or "Jarvis online. All systems nominal."
    engine = VoiceSynthesizer(autoplay=True)
    try:
        path = await engine.synthesize(text)
    except VoiceError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("Wrote %s", path)
    await engine.play(path)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
