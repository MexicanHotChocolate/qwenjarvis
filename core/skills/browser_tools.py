"""Direct URL routing for common web intents, to dodge DOM-index collisions and popups.

Small local models misclick on cluttered search homepages - Google's search container clusters
the text box, the microphone (voice search) and the Lens (image search) icons at adjacent DOM
indexes, so a 7B model regularly clicks the mic or camera instead of the field and opens a modal
that breaks the task. Heavy homepages also bury the agent under cookie/consent banners and ads.

For the three intents where the destination is predictable, Jarvis therefore skips the guessing
entirely and opens the *answer* page directly over a clean, lightweight URL:

* General search / facts / news -> DuckDuckGo's no-JS HTML endpoint (zero ads, zero JS popups).
* Video -> YouTube's results page.
* Weather -> the local Weather.com page, reached via a DuckDuckGo ``site:weather.com`` search
  (Weather.com's own homepage search bar is ad-bloated), clicking the first result.

:func:`route` is pure and returns ``None`` whenever the instruction is *not* one of these intents -
an app action ("open my cart"), a page it was handed a URL for, or anything else - so portal
routing and ordinary browser tasks are left completely untouched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote_plus

# Parameterized, popup-free destinations. {q} is the URL-encoded query.
WEB_SEARCH_URL = "https://html.duckduckgo.com/html/?q={q}"
VIDEO_SEARCH_URL = "https://www.youtube.com/results?search_query={q}"
WEATHER_SEARCH_URL = "https://html.duckduckgo.com/html/?q={q}"  # q = "site:weather.com <location>"

_HAS_URL_RE = re.compile(r"https?://", re.IGNORECASE)

# A leading verb that means "operate this site/app for me", not "search the web". These are left
# to the normal agent (or an explicit URL) rather than being turned into a DuckDuckGo search.
_APP_ACTION_VERBS = frozenset(
    {"open", "go", "navigate", "login", "log", "sign", "post", "tweet", "reply", "email", "compose",
     "send", "buy", "order", "add", "checkout", "download", "upload", "fill", "book", "schedule",
     "delete", "cancel", "pay", "apply", "submit", "message", "dm", "call", "join", "install"}
)

# Whole words that signal a web-search / fact / news intent.
_SEARCH_TRIGGERS = frozenset(
    {"search", "google", "find", "look", "lookup", "research", "define", "definition", "news",
     "headlines", "latest", "what", "whats", "who", "whos", "when", "where", "why", "how", "which",
     "is", "are", "does", "do", "can", "meaning", "explain"}
)
# Verbs that mean "navigate to this app/page", so a bare "youtube" is not turned into a search.
_NAV_VERBS = frozenset({"open", "go", "goto", "navigate", "login", "log", "sign"})
# The user's own YouTube pages (navigation, not a video search).
_OWN_YOUTUBE_RE = re.compile(
    r"\bmy (?:youtube )?(?:subscriptions|channel|history|playlists?|notifications|account|library|feed)\b"
)
_VIDEO_WORDS = frozenset({"video", "videos", "trailer", "trailers", "clip", "clips"})
# Unambiguous weather words only. Bare "rain"/"snow"/"hot"/"cold" are left out (they hijack
# "find Purple Rain", "hot sauce recipe", ...); those read as weather only via the phrases below.
_WEATHER_WORDS = frozenset({"weather", "forecast", "temperature", "raining", "snowing"})
_WEATHER_PHRASES = (
    "how hot", "how cold", "how warm", "is it raining", "is it snowing", "is it going to rain",
    "will it rain", "will it snow", "going to rain", "going to snow", "chance of rain",
    "chance of snow", "need an umbrella", "need a jacket",
)
_GENERIC_PLACES = frozenset({"my area", "my city", "my town", "here", "my location", "outside", "my region"})

_SEARCH_NOTE = (
    "I have already opened the DuckDuckGo search results for '{q}' in the current tab. Read the result "
    "titles and snippets, open the single most relevant result only if you need more detail, then answer. "
    "Do not navigate to Google."
)
_VIDEO_NOTE = (
    "I have already opened the YouTube search results for '{q}' in the current tab. Identify the most "
    "relevant video(s) and report their titles (and channel/links). Open or play one only if the task asks you to."
)
_WEATHER_NOTE = (
    "I have already opened a DuckDuckGo search for the Weather.com page for {loc} in the current tab. "
    "Click the first weather.com result, then read and report the current conditions and the day's forecast."
)


@dataclass(frozen=True, slots=True)
class DirectRoute:
    """A predictable destination for a web intent, opened instead of guessing on a homepage."""

    url: str
    kind: str  # "search" | "video" | "weather"
    query: str
    note: str  # appended to the task so the model knows the page is already open


def route(instruction: str, *, default_location: str = "") -> DirectRoute | None:
    """Return a :class:`DirectRoute` for a search/video/weather intent, else ``None``.

    ``default_location`` (e.g. the profile's ``"Denver, CO"``) is used for weather and
    local queries when the user says "my city"/"here" or names no place.
    """
    text = (instruction or "").strip()
    if not text or _HAS_URL_RE.search(text):
        return None  # an explicit URL is opened directly by the caller; don't second-guess it
    low = text.lower()
    words = set(re.findall(r"[a-z']+", low))

    # Video: an explicit video word, a leading "watch", or a YouTube mention that is a search/play
    # (not navigation to the user's own YouTube pages like "my subscriptions").
    youtube = "youtube" in words and not _OWN_YOUTUBE_RE.search(low)
    if words & _VIDEO_WORDS or _leading_word(low) == "watch" or (youtube and _leading_word(low) not in _NAV_VERBS):
        return search_route(_video_query(text), "video")

    if words & _WEATHER_WORDS or any(phrase in low for phrase in _WEATHER_PHRASES):
        location = extract_location(text, default_location)  # "" => wttr.in geolocates by IP
        shown = location or "your area"
        # Weather is answered headlessly by core.skills.weather (no browser); url is a fallback only.
        return DirectRoute(
            WEATHER_SEARCH_URL.format(q=quote_plus(f"site:weather.com {location}".strip())),
            "weather", location, _WEATHER_NOTE.format(loc=shown),
        )

    if _search_intent(low, words):
        return search_route(extract_search_entity(text), "search")
    return None


def search_route(query: str, kind: str = "search") -> DirectRoute | None:
    """The results page for an already-clean ``query``: DuckDuckGo (``"search"``) or YouTube (``"video"``)."""
    query = _squash(query or "")
    if not query:
        return None
    if kind == "video":
        return DirectRoute(VIDEO_SEARCH_URL.format(q=quote_plus(query)), "video", query, _VIDEO_NOTE.format(q=query))
    return DirectRoute(WEB_SEARCH_URL.format(q=quote_plus(query)), "search", query, _SEARCH_NOTE.format(q=query))


def _leading_word(low: str) -> str:
    parts = low.split()
    return parts[0] if parts else ""


def is_weather(instruction: str) -> bool:
    """True when the instruction is a weather query (used by the intent router's API tier)."""
    low = (instruction or "").lower()
    words = set(re.findall(r"[a-z']+", low))
    return bool(words & _WEATHER_WORDS) or any(phrase in low for phrase in _WEATHER_PHRASES)


def is_video(instruction: str) -> bool:
    """True when the instruction is a video search (YouTube) - used by the intent router."""
    low = (instruction or "").lower()
    words = set(re.findall(r"[a-z']+", low))
    youtube = "youtube" in words and not _OWN_YOUTUBE_RE.search(low)
    return bool(words & _VIDEO_WORDS) or _leading_word(low) == "watch" or (youtube and _leading_word(low) not in _NAV_VERBS)


def video_query(instruction: str) -> str:
    """Public wrapper for the cleaned YouTube query."""
    return _video_query(instruction)


# --------------------------------------------------------------------------- entity extraction
# Conversational prompts ("hey jarvis, going on a hike... whats the weather in mueller state park")
# must be stripped to the bare entity before it goes in a URL, or the whole sentence lands in the
# query string. These are deliberately regex/heuristic: fast, deterministic, no model round-trip.

_WAKE_RE = re.compile(r"^\s*(?:hey |ok |okay |yo |hi |hello )?jarvis[\s,:;.!-]*", re.IGNORECASE)
_LEAD_FILLER_RE = re.compile(
    r"^\s*(?:please|can you|could you|would you|will you|i want to(?: know)?|i'?d like to|i would like to|"
    r"i need to|i wanna|let'?s|lets|help me|go ahead and|just|quickly|pls|hey|so|um|uh)\b[\s,:;.!-]*",
    re.IGNORECASE,
)
_SEARCH_LEAD_RE = re.compile(
    r"^\s*(?:search for|search|google|look up|look for|find out|find me|find|research|"
    r"tell me about|tell me|show me|give me|what is|what are|what'?s|whats|who is|who'?s|whos|"
    r"when is|when'?s|where is|where'?s|how do i|how do you|how to|define|definition of|explain)\b[:,]?\s*",
    re.IGNORECASE,
)
_LOC_PREP_RE = re.compile(r"\b(?:in|at|near|around|for)\s+(.+)$", re.IGNORECASE)
_LOC_STOP_RE = re.compile(
    r"\b(?:today|tomorrow|tonight|right now|now|this (?:week|weekend|morning|afternoon|evening)|"
    r"please|what'?s|what|how|is|are|will|would|looking|look|going|gonna|like|should|do|does|"
    r"this|weather|forecast|temp|temperature)\b",
    re.IGNORECASE,
)
# Looks like a place after "for/the/my" but is not one (so fall back to the default location).
# Bare nouns left after stripping "my" ("my city" -> "city") are never a real destination.
_NON_PLACE = _GENERIC_PLACES | {
    "week", "weekend", "the week", "the weekend", "day", "days", "the day", "the next few days",
    "work", "school", "me", "us", "a bit", "later", "the rest of the day", "the hour", "a hike",
    "city", "town", "area", "region", "location", "place", "spot", "neighborhood", "home",
}


def strip_fluff(text: str) -> str:
    """Drop a leading wake-word ("hey jarvis") and polite/filler lead-ins ("can you", "i want to")."""
    cleaned = _WAKE_RE.sub("", text.strip())
    for _ in range(4):  # several fillers can stack: "jarvis can you please ..."
        reduced = _LEAD_FILLER_RE.sub("", cleaned)
        if reduced == cleaned:
            break
        cleaned = reduced
    return cleaned.strip()


def extract_search_entity(text: str) -> str:
    """Strip conversational framing and lead verbs down to the core search phrase."""
    cleaned = _SEARCH_LEAD_RE.sub("", strip_fluff(text))
    cleaned = re.sub(r"\bfor me\b", " ", cleaned, flags=re.IGNORECASE)
    return _squash(cleaned.strip(" ?.!"))


def extract_location(text: str, default: str = "") -> str:
    """Pull just the place name from a weather request, falling back to ``default``.

    ``"...going to be in mueller state park, whats the weather looking like"`` -> ``"Mueller State Park"``;
    ``"weather in Austin, TX tomorrow"`` -> ``"Austin, TX"``; ``"weather in my city"`` / no place -> ``default``.
    """
    match = _LOC_PREP_RE.search(strip_fluff(text))
    if match:
        candidate = re.split(r"[.;:!?]", match.group(1), maxsplit=1)[0]  # hard sentence stops (keep commas)
        stop = _LOC_STOP_RE.search(candidate)
        if stop:
            candidate = candidate[: stop.start()]
        place = _finish_location(candidate)
        if place and place.lower() not in _NON_PLACE and len(place) <= 60:
            return place
    return (default or "").strip()


def _finish_location(candidate: str) -> str:
    """Clean a raw location: drop a leading article, keep a trailing ", ST"/", State", title-case."""
    candidate = re.sub(r"^\s*(?:the|a|my)\s+", "", _squash(candidate), flags=re.IGNORECASE).strip()
    segments = [segment.strip() for segment in candidate.split(",") if segment.strip()]
    if not segments:
        return ""
    place = segments[0]
    if len(segments) > 1 and _is_region(segments[1]):  # "Austin, TX" / "Paris, France"
        place = f"{place}, {segments[1].split()[0]}"
    return _title_place(place)


def _is_region(segment: str) -> bool:
    """True when the text after a comma looks like a state/region (e.g. ``"TX"``, ``"Texas"``)."""
    first = segment.split()[0] if segment.split() else ""
    return bool(re.fullmatch(r"[A-Za-z]{2,}", first)) and (len(first) <= 3 or first[:1].isupper())


def _search_intent(low: str, words: set[str]) -> bool:
    """True when the instruction is a web search (trigger word or a question), not an app action."""
    if _leading_word(low) in _APP_ACTION_VERBS:
        return False
    return bool(words & _SEARCH_TRIGGERS) or low.endswith("?")


def _video_query(text: str) -> str:
    query = strip_fluff(text)
    query = re.sub(r"^\s*(?:go to|goto|open)\s+youtube\s+(?:and\s+)?", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"^\s*(?:watch|find me|find|search for|search|show me|look up|look for|get me|play)\b\s*", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(?:on|from|over|in|to)\s+youtube\b", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\bfor me\b", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(?:a|some|the|any)\s+(?=(?:video|videos|clip|clips|trailer|trailers)\b)", " ", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(?:video|videos|clip|clips|trailer|trailers)\b", " ", query, flags=re.IGNORECASE)
    return _squash(query) or strip_fluff(text) or text.strip()


def _title_place(place: str) -> str:
    """Title-case a place name while keeping short all-caps tokens (state codes like CO, NYC)."""
    out: list[str] = []
    for word in place.split():
        if word.isupper() and len(word) <= 3:
            out.append(word)
        elif any(char.isupper() for char in word[1:]):  # already mixed-case, e.g. McKinney
            out.append(word)
        else:
            out.append(word.capitalize())
    return " ".join(out)


def _squash(text: str) -> str:
    return re.sub(r"\s{2,}", " ", text).strip(" .,-")
