"""Headless weather - thin shim kept for backwards compatibility.

The implementation moved to :mod:`core.skills.api_library` (the Fast API library the intent router
consults before launching a browser). This module re-exports it so existing imports keep working.
"""

from __future__ import annotations

from core.skills.api_library import WeatherReport, get_weather
from core.skills.api_library import _format_weather as _format  # noqa: F401  (tests reference wx._format)

__all__ = ["WeatherReport", "get_weather"]
