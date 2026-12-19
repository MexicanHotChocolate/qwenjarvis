"""The single writer for Jarvis's capture sandbox (``config.CAPTURE_DIR``).

Every screenshot, vision snapshot, TTS clip, briefing and debug dump goes through here, so
three rules hold everywhere at once:

* **Isolation** - nothing is ever written outside ``CAPTURE_DIR`` (which lives inside the
  project). A name containing a path separator or ``..`` is rejected, so a caller cannot
  escape the sandbox by accident.
* **Rotation** - files are grouped by a ``category`` (their name up to the first ``_`` or
  ``.``). Each category keeps only the newest ``config.MAX_CAPTURE_FILES``; older ones are
  deleted as new ones are written. Fixed-name files such as ``vision_snapshot.png`` are a
  category of their own and simply get overwritten.
* **Atomicity** - a file is written to a temporary name and then moved into place, so a
  reader (or a viewer holding the previous version open) never sees a half-written file.

``python -m core.artifacts`` prints what is currently in the sandbox.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from config import CAPTURE_DIR, MAX_CAPTURE_FILES

logger = logging.getLogger("jarvis.artifacts")

_CATEGORY_RE = re.compile(r"^[^_.]+")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class CaptureError(RuntimeError):
    """A capture could not be written, or a name tried to escape the sandbox."""


def capture_dir() -> Path:
    """The sandbox directory, guaranteed to exist."""
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    return CAPTURE_DIR


def capture_path(name: str) -> Path:
    """Resolve ``name`` to a path inside the sandbox, rejecting anything that escapes it."""
    if not _SAFE_NAME_RE.match(name) or name in {".", ".."}:
        raise CaptureError(f"Unsafe capture name: {name!r} (use a plain file name, no folders).")
    path = (capture_dir() / name).resolve()
    if path.parent != CAPTURE_DIR.resolve():
        raise CaptureError(f"Capture name {name!r} escapes {CAPTURE_DIR}.")
    return path


def timestamped_name(prefix: str, suffix: str) -> str:
    """A unique, sortable name such as ``briefing_20261003_160312_418.txt``.

    The millisecond field keeps two artifacts made in the same second apart, so rotation by
    name order matches creation order.
    """
    prefix = _slug(prefix)
    if not suffix.startswith("."):
        suffix = "." + suffix
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_") + f"{int(time.monotonic() * 1000) % 1000:03d}"
    return f"{prefix}_{stamp}{suffix}"


def category_of(name: str) -> str:
    """The rotation group a file belongs to: its name up to the first ``_`` or ``.``."""
    match = _CATEGORY_RE.match(name)
    return match.group(0) if match else name


def prune(category: str, keep: int = MAX_CAPTURE_FILES) -> int:
    """Delete all but the ``keep`` newest files in ``category``. Returns how many were removed."""
    files = sorted(
        (path for path in capture_dir().glob(f"{category}*") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    removed = 0
    for path in files[keep:]:
        try:
            path.unlink()
            removed += 1
        except OSError as exc:  # a viewer may hold it open; try again next time
            logger.debug("Could not purge old capture %s: %s", path.name, exc)
    return removed


_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


def prune_images(keep: int = MAX_CAPTURE_FILES) -> int:
    """Strict FIFO over *all* image files in the sandbox: keep the ``keep`` newest, delete the rest.

    This caps screenshots (``stall_snapshot.png``, ``vision_snapshot.png`` and any others) at a
    fixed total regardless of their names, so the capture folder can never grow without bound.
    """
    images = sorted(
        (path for path in capture_dir().glob("*") if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    removed = 0
    for path in images[keep:]:
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            logger.debug("Could not purge old image %s: %s", path.name, exc)
    return removed


def write_bytes(name: str, data: bytes, *, keep: int = MAX_CAPTURE_FILES) -> Path:
    """Atomically write ``data`` to ``name`` in the sandbox, rotate its category, and cap images."""
    path = capture_path(name)
    _atomic_write(path, data)
    prune(category_of(name), keep)
    if path.suffix.lower() in _IMAGE_SUFFIXES:
        prune_images(keep)  # folder-wide 10-image FIFO, so distinct-named screenshots do not pile up
    return path


def write_text(name: str, text: str, *, keep: int = MAX_CAPTURE_FILES) -> Path:
    return write_bytes(name, text.encode("utf-8"), keep=keep)


def new_path(prefix: str, suffix: str, *, keep: int = MAX_CAPTURE_FILES) -> Path:
    """Reserve a fresh timestamped path for a caller that writes the file itself (e.g. edge-tts).

    Rotation runs immediately so the new file is already counted; the caller then writes to
    the returned path.
    """
    path = capture_path(timestamped_name(prefix, suffix))
    prune(category_of(path.name), keep - 1 if keep > 0 else 0)
    return path


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".part")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise CaptureError(f"Could not write {path.name} to the capture sandbox: {exc}") from exc


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]+", "-", text.strip()).strip("-").lower()
    return cleaned or "capture"


def _main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    directory = capture_dir()
    files = sorted(directory.glob("*"), key=lambda path: path.stat().st_mtime, reverse=True)
    files = [path for path in files if path.is_file()]
    if not files:
        logger.info("Capture sandbox %s is empty.", directory)
        return 0
    logger.info("Capture sandbox %s (%d file(s)):", directory, len(files))
    for path in files:
        stat = path.stat()
        when = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        logger.info("  %-40s %8.1f KiB  %s  [%s]", path.name, stat.st_size / 1024, when, category_of(path.name))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
