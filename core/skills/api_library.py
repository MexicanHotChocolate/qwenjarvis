"""Fast, headless fact APIs - answer without launching Chrome or spending DOM tokens.

The intent router checks this library before ever opening a browser. Each function fetches a
small JSON payload over ``aiohttp`` and returns a clean, user-facing dataclass; any network or
parse failure comes back as ``ok=False`` with a reason, never an exception.

* :func:`get_weather` - current conditions + a short forecast from wttr.in (``?format=j1``).
* :func:`wikipedia_summary` - the lead extract of a Wikipedia article (the MediaWiki query API).

``python -m core.skills.api_library weather "Denver, CO"`` / ``... wiki "Denver"``.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from dataclasses import dataclass
from urllib.parse import quote, urlencode

import aiohttp

logger = logging.getLogger("jarvis.api")

_TIMEOUT_S = 10.0
# Wikimedia 403s default/anonymous agents, so send an app name + contact (their UA policy requires it).
_WIKI_HEADERS = {
    "User-Agent": "JarvisAssistant/1.0 (https://github.com/local-jarvis; jarvis@localhost.local) aiohttp/3.x"
}

# --------------------------------------------------------------------------- weather (wttr.in)
_WEATHER_API = "https://wttr.in/{place}?format=j1"
_WEATHER_HEADERS = {"User-Agent": "curl/8.0"}  # wttr.in serves JSON to curl-like clients, HTML otherwise
_FORECAST_DAYS = 3


@dataclass(frozen=True, slots=True)
class WeatherReport:
    """Parsed current conditions + a short forecast (or a failure reason)."""

    ok: bool
    location: str
    text: str  # formatted, user-facing ("" on failure)
    detail: str  # why it failed ("" on success)

    def render(self) -> str:
        return self.text if self.ok else self.detail


async def get_weather(location: str = "", *, timeout_s: float = _TIMEOUT_S) -> WeatherReport:
    """Fetch and format current conditions + a ~3-day forecast for ``location`` from wttr.in."""
    url = weather_api_url(location)
    label = location.strip() or "your area"
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=_WEATHER_HEADERS) as session, session.get(url) as response:
            if response.status != 200:
                return WeatherReport(False, label, "", f"Weather service returned HTTP {response.status} for {label}.")
            data = await response.json(content_type=None)
    except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
        return WeatherReport(False, label, "", f"Could not reach the weather service for {label} ({exc}).")
    except (ValueError, TypeError) as exc:
        return WeatherReport(False, label, "", f"Weather service sent data Jarvis could not read for {label} ({exc}).")
    return _format_weather(data, location.strip())


def weather_api_url(location: str) -> str:
    """The wttr.in JSON endpoint for ``location`` ("" -> wttr.in geolocates by IP)."""
    place = quote(location.strip(), safe=", ").replace(" ", "+") if location.strip() else ""
    return _WEATHER_API.format(place=place)


def _format_weather(data: dict, requested: str) -> WeatherReport:
    if not isinstance(data, dict) or not data.get("current_condition"):
        return WeatherReport(False, requested or "your area", "", f"No weather found for {requested or 'your area'}.")
    place = _area_name(data) or requested or "your area"
    current = data["current_condition"][0] if isinstance(data.get("current_condition"), list) else {}
    now = (
        f"{place}: {_desc(current)}, {_num(current, 'temp_F')}°F (feels {_num(current, 'FeelsLikeF')}°F)"
        f", humidity {_num(current, 'humidity')}%, wind {_num(current, 'windspeedMiles')} mph {current.get('winddir16Point', '')}".rstrip()
    )
    lines = [now]
    days = data.get("weather") if isinstance(data.get("weather"), list) else []
    for index, day in enumerate(days[:_FORECAST_DAYS]):
        if isinstance(day, dict):
            lines.append(f"{_day_label(index, day.get('date', ''))}: {_num(day, 'mintempF')}–{_num(day, 'maxtempF')}°F, {_day_desc(day)}")
    return WeatherReport(True, place, "\n".join(lines), "")


def _area_name(data: dict) -> str:
    area = data.get("nearest_area")
    if isinstance(area, list) and area and isinstance(area[0], dict):
        name = _first_value(area[0].get("areaName"))
        region = _first_value(area[0].get("region"))
        return ", ".join(part for part in (name, region) if part)
    return ""


def _desc(current: dict) -> str:
    return _first_value(current.get("weatherDesc")) or "Current conditions"


def _day_desc(day: dict) -> str:
    hourly = day.get("hourly")
    if isinstance(hourly, list) and hourly:
        midday = hourly[len(hourly) // 2] if isinstance(hourly[len(hourly) // 2], dict) else hourly[0]
        return _first_value(midday.get("weatherDesc")) or "see forecast"
    return "see forecast"


def _day_label(index: int, date: str) -> str:
    return {0: "Today", 1: "Tomorrow"}.get(index, date or f"Day {index + 1}")


def _first_value(items: object) -> str:
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return str(items[0].get("value", "")).strip()
    return ""


def _num(source: dict, key: str) -> str:
    value = source.get(key, "")
    return str(value).strip() if value not in (None, "") else "?"


# --------------------------------------------------------------------------- Wikipedia (REST summary API)
# The REST v1 summary endpoint is lighter than the action API and returns a clean lead extract.
_WIKI_SEARCH = "https://en.wikipedia.org/w/api.php"  # action=query&list=search -> resolves a real title
_WIKI_REST = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
_WIKI_MAX_CHARS = 1200


@dataclass(frozen=True, slots=True)
class WikiReport:
    """The lead extract of a Wikipedia article (or a failure reason)."""

    ok: bool
    title: str
    text: str  # the plain-text intro ("" on failure)
    detail: str  # why it failed ("" on success)

    def render(self) -> str:
        return f"{self.title}\n\n{self.text}" if self.ok else self.detail


async def wikipedia_summary(query: str, *, exact: bool = False, timeout_s: float = _TIMEOUT_S) -> WikiReport:
    """Return the intro paragraph for ``query`` using a 2-step search -> fetch (fixes strict-title 404s).

    Step 1 asks the MediaWiki search API for the best-matching article title (so ``"Apollo 11 mission"``
    resolves to the real page ``"Apollo 11"``); step 2 fetches that exact title from the REST summary
    endpoint. ``exact=True`` (a Golden Path replay of an already-resolved title) skips step 1 and only
    falls back to the search when that title 404s. Returns ``ok=False`` with the literal error
    (e.g. ``Wikipedia returned 404 for 'X'``) on failure.
    """
    topic = (query or "").strip()
    if not topic:
        return WikiReport(False, "", "", "No topic to look up on Wikipedia.")
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=_WIKI_HEADERS) as session:
            if exact:
                status, data = await _wiki_fetch(session, topic)
                if status == 200:
                    return _format_wiki(data, topic)
                logger.info("Golden Path title %r returned HTTP %s; resolving it again.", topic, status)
            title = await _wiki_best_title(session, topic)  # step 1: resolve to a real, exact title
            if not title:
                return WikiReport(False, topic, "", f"Wikipedia had no article matching {topic!r}.")
            status, data = await _wiki_fetch(session, title)  # step 2: fetch that exact title
            if status == 404:
                return WikiReport(False, title, "", f"Wikipedia returned 404 for {title!r}.")
            if status != 200:
                return WikiReport(False, title, "", f"Wikipedia returned HTTP {status} for {title!r}.")
    except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError) as exc:
        return WikiReport(False, topic, "", f"Could not reach Wikipedia ({exc}).")
    except (ValueError, TypeError) as exc:
        return WikiReport(False, topic, "", f"Wikipedia sent data Jarvis could not read ({exc}).")
    return _format_wiki(data, title)


def wiki_rest_url(title: str) -> str:
    """The REST summary endpoint for an exact article title (also stored in Golden Path routes)."""
    return _WIKI_REST.format(title=quote(title.strip().replace(" ", "_"), safe=""))


async def _wiki_fetch(session: aiohttp.ClientSession, title: str) -> tuple[int, object]:
    """GET the REST summary for ``title``: ``(status, json)`` (``json`` is ``None`` unless status is 200)."""
    async with session.get(wiki_rest_url(title)) as response:
        if response.status != 200:
            return response.status, None
        return 200, await response.json(content_type=None)


async def _wiki_best_title(session: aiohttp.ClientSession, query: str) -> str:
    """The title of the #1 MediaWiki search result for ``query`` (``""`` if none / on error)."""
    params = {"action": "query", "list": "search", "srsearch": query, "srlimit": "1", "utf8": "", "format": "json"}
    try:
        async with session.get(f"{_WIKI_SEARCH}?{urlencode(params)}") as response:
            if response.status != 200:
                return ""
            data = await response.json(content_type=None)
    except (aiohttp.ClientError, TimeoutError, asyncio.TimeoutError, ValueError, TypeError):
        return ""
    return _search_title(data)


def _search_title(data: object) -> str:
    """Pull the top search-result title out of a MediaWiki ``list=search`` payload."""
    hits = (((data or {}).get("query") or {}).get("search")) if isinstance(data, dict) else None
    if isinstance(hits, list) and hits and isinstance(hits[0], dict):
        return str(hits[0].get("title", "")).strip()
    return ""


def _format_wiki(data: dict, topic: str) -> WikiReport:
    """Parse a REST summary payload (``{"title", "extract", "type"}``) into a :class:`WikiReport`."""
    if not isinstance(data, dict):
        return WikiReport(False, topic, "", f"No Wikipedia article found for {topic!r}.")
    extract = str(data.get("extract") or "").strip()
    title = str(data.get("title") or topic)
    if not extract:
        return WikiReport(False, title, "", f"No Wikipedia article found for {topic!r}.")
    clipped = extract if len(extract) <= _WIKI_MAX_CHARS else extract[: _WIKI_MAX_CHARS - 1].rstrip() + "…"
    return WikiReport(True, title, clipped, "")


async def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    kind = (argv[0].lower() if argv else "weather")
    query = " ".join(argv[1:])
    report = await (wikipedia_summary(query) if kind.startswith("wi") else get_weather(query))
    print(report.render())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
