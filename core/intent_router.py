"""The intent router: decide how to handle a free-text command, cheapest/safest tier first.

The old router treated every unrecognized command as a DuckDuckGo search, so "why did you do
that?" or "draft an email" were literally searched on the web. This router enforces a strict,
cascading hierarchy instead:

    Native LLM  >  Fast API  >  Outlook  >  Web Search (last resort)

* **native**    - conversational questions, coding/writing, and meta/self-reflection ("why did
                  you do that?"). Answered by a local ``qwen2.5`` chat completion, no browser.
* **weather / wikipedia** - the Fast API tier (``core.skills.api_library``): answered from a small
                  JSON endpoint before Chrome is ever launched.
* **email**     - the absolute Outlook rule: anything mentioning email/mail/inbox/outlook goes to
                  Outlook (triage or a staged draft), NEVER to a web search.
* **web**       - DuckDuckGo / YouTube, only when the user explicitly asks to search the web or
                  find a video (or the task clearly needs to drive a live site -> ``browser``).
* **browser**   - a general browser task (a URL, or "go to / open / buy ..." style actions).
* **roam**      - ``/test`` or a bare "take a break" / "free roam": silent, open-ended Free Roam.

Two stateful pre-checks run in the caller before ``classify``: a pending-draft follow-up
(:func:`is_draft_revision`, "make it longer") and a recorded Golden Path route, which may replay
only when :func:`golden_replay_allowed` says regex agrees (regex still wins absolutely).

``classify`` is pure (regex + ``core.skills.browser_tools`` helpers); recipient/contact/family
resolution for the email tier is done by the caller, which has the profile.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from core.skills import browser_tools

logger = logging.getLogger("jarvis.router")

_HAS_URL_RE = re.compile(r"https?://", re.IGNORECASE)

# The absolute Outlook rule: these words mean "email", and email NEVER becomes a web search.
_EMAIL_RE = re.compile(r"\be-?mails?\b|\binbox\b|\boutlook\b|\bmail\b", re.IGNORECASE)
_EMAIL_DRAFT_RE = re.compile(r"\b(draft|compose|write|reply|respond|send)\b", re.IGNORECASE)
_EMAIL_OPEN_RE = re.compile(r"\b(open|go to|launch|pull up)\b", re.IGNORECASE)

# Self-reflection / meta questions about the agent's own recent behaviour -> native + action trace.
# Covers "why did/didn't/won't/wouldn't/haven't you ..." (the regex blind spot the LLM classifier fixes).
_META_RE = re.compile(
    r"\b(why\s+(?:did|didn'?t|do|don'?t|would|wouldn'?t|won'?t|haven'?t|couldn'?t|can'?t)\s*(?:n'?t)?\s+you|"
    r"why'd you|what did you (?:do|just)|what steps did you|what went wrong|what happened (?:just|there)|"
    r"explain your|your (?:last|recent|previous) (?:action|step|move|task)|that mistake|how did you|"
    r"walk me through what you|were you (?:able|supposed))\b",
    re.IGNORECASE,
)


def _is_meta(text: str) -> bool:
    """True for a self-reflection question about the agent's own recent actions."""
    return bool(_META_RE.search(text or ""))
_WIKI_RE = re.compile(r"\b(wikipedia|wiki)\b", re.IGNORECASE)

# Native conversational / coding / writing / family leads (a direct question or a "do-this-in-text" task).
_NATIVE_LEAD_RE = re.compile(
    r"^\s*(write|compose a|draft a(?! email| message)|rewrite|summari[sz]e|translate|explain|describe|define|"
    r"how do i|how do you|how to|how can i|what is|what's|whats|what are|what does|who is|who's|who are|"
    r"when (?:is|was|did|does)|where (?:is|was|can|do)|why (?:is|are|do|does|did|should)|which|should i|is it|are there|"
    r"can you (?:explain|write|help|tell|give|code)|tell me|give me|help me (?:write|understand|code|with)|"
    r"code|debug|fix this code|my (?:father|mother|mom|dad|sister|brother|parent|family))\b",
    re.IGNORECASE,
)
# Explicit web-search / news markers (last resort - only these open DuckDuckGo).
_WEB_SEARCH_RE = re.compile(
    r"\b(search the web|search online|search for|google it|google |look (?:it )?up|"
    r"find (?:a |some |me a )?(?:video|news|article|link|website)|latest news|news about|headlines|on the web)\b",
    re.IGNORECASE,
)
# Verbs that mean "drive a live website" -> browser-use (the real last resort).
_BROWSE_VERB_RE = re.compile(
    r"^\s*(go to|open|navigate|visit|browse|log ?in|sign ?in|post|tweet|buy|order|add .* to (?:cart|list|basket)|"
    r"checkout|download|upload|book|schedule|apply|fill out|play|watch)\b",
    re.IGNORECASE,
)

# /test - autonomous Free Roam. The EXACT trigger only ("/testing", "test my code" are not it).
TEST_TRIGGER = "/test"
# "take a break" / "free roam" said AS the whole command (optionally to Jarvis) - never mid-sentence, so
# "I need to take a break from studying" stays a normal conversation.
_FREE_ROAM_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|yo)\s+)?(?:jarvis[\s,:;.!-]*)?(?:please\s+)?(?:(?:go|you can|why don'?t you|time to)\s+)?"
    r"(?:take a break|free[\s-]?roam(?:\s+mode)?|roam free|go explore|explore on your own)\s*[.!]*\s*$",
    re.IGNORECASE,
)


def is_test_command(text: str) -> bool:
    """True only for the exact ``/test`` trigger (any trailing words are ignored)."""
    head = (text or "").strip().split(maxsplit=1)
    return bool(head) and head[0].lower() == TEST_TRIGGER


def is_free_roam(text: str) -> bool:
    """``/test``, or a bare "take a break" / "free roam" command -> the Free Roam workflow."""
    return is_test_command(text) or bool(_FREE_ROAM_RE.match(text or ""))


# A follow-up that edits the email draft staged in Outlook ("make it longer", "make the email more
# formal", "add that I'll be late"). Only consulted while a draft is pending (the caller checks).
_REVISION_VERB_RE = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|now|also|and|actually|hmm|jarvis|great|good|nice)[\s,.!]+)*"
    r"(?:(?:can|could|would|will) you\s+|please\s+|pls\s+)?"
    r"(?:make|rewrite|redo|revise|edit|change|tweak|reword|rephrase|shorten|lengthen|expand|polish|soften|"
    r"add|include|mention|remove|drop|cut|fix|say|sign)\b",
    re.IGNORECASE,
)
_REVISION_REF_RE = re.compile(
    r"\b(?:it|that|this|the (?:e-?mail|draft|message|note|body|subject|greeting|tone|ending|opening|closing|"
    r"sign-?off|last (?:line|sentence|paragraph)|first (?:line|sentence|paragraph))|longer|shorter|"
    r"more \w+|less \w+|formal|casual|friendlier|nicer|politer|professional|sentence|paragraph)\b",
    re.IGNORECASE,
)


def is_draft_revision(text: str) -> bool:
    """True for a request to rewrite the staged draft ("make it longer"); never a send/approve command."""
    text = (text or "").strip()
    if not text or text.startswith("/") or re.search(r"\b(?:approve|confirm)\s+send\b|\bsend it\b", text, re.IGNORECASE):
        return False
    return bool(_REVISION_VERB_RE.search(text) and _REVISION_REF_RE.search(text))


def golden_replay_allowed(route_tier: str, regex_tier: str) -> bool:
    """May a recorded Golden Path route replay ahead of routing? REGEX STILL WINS ABSOLUTELY.

    The route replays when regex is ambiguous (``unknown`` - the replay then also skips the LLM
    classifier) or agrees with the route's tier (web/browser count as one). A route that disagrees
    with a confident regex tier is stale (recorded before a routing fix) and must not override it.
    """
    browserish = {"web", "browser", "portal"}
    route_tier, regex_tier = (route_tier or "").strip(), (regex_tier or "").strip()
    if not route_tier:
        return False
    if regex_tier == "unknown" or regex_tier == route_tier:
        return True
    return route_tier in browserish and regex_tier in browserish
# Conversational greetings / chit-chat -> confidently native (regex wins, no LLM, no web search).
_GREETING_RE = re.compile(
    r"^\s*(hi|hey|hello|yo|sup|howdy|good (?:morning|afternoon|evening|night)|thanks|thank you|"
    r"how are you|how'?s it going|what'?s up|whats up|nice|cool|lol|ok(?:ay)?\b|got it)\b",
    re.IGNORECASE,
)

_RECIP = r"(my\s+\w+|(?:mr\.?|mrs\.?|ms\.?|dr\.?)\s+[A-Za-z][\w'-]+|[A-Za-z0-9._%+\-]+@[^\s<>]+|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
_SEP = r"(?:about|regarding|re:|saying|that|asking(?:\s+about)?)"
# "...to <recipient> about <topic>" and the verb form "email/message <recipient> about <topic>".
_RECIPIENT_TOPIC_RE = re.compile(rf"\bto\s+(.+?)\s+{_SEP}\s+(.+)$", re.IGNORECASE)
_VERB_TOPIC_RE = re.compile(rf"\b(?:e-?mail|message)\s+(.+?)\s+{_SEP}\s+(.+)$", re.IGNORECASE)
_RECIPIENT_EMAIL_RE = re.compile(r"\b(?:to|e-?mail|message)\s+<?([A-Za-z0-9._%+\-]+@[^\s<>]+)>?", re.IGNORECASE)
_RECIPIENT_NAME_RE = re.compile(rf"\bto\s+{_RECIP}", re.IGNORECASE)
_VERB_RECIPIENT_RE = re.compile(rf"\b(?:e-?mail|message)\s+{_RECIP}", re.IGNORECASE)
_EMAIL_VERB_RECIPIENT_RE = re.compile(r"\b(?:e-?mail|message)\s+(?!me\b|the\b|my (?:e-?mail|inbox|mail)\b)\S", re.IGNORECASE)


@dataclass(slots=True)
class Intent:
    """A routing decision. ``tier`` selects the handler; the other fields carry parsed hints."""

    tier: str  # native | weather | wikipedia | email | web | browser | roam | unknown
    query: str = ""  # cleaned entity/location/search query, or the raw prompt for native
    action: str = ""  # email: draft|triage|open ; web: search|video
    to: str = ""  # email recipient (raw; the caller resolves names/family to an address)
    topic: str = ""  # email topic
    reflect: bool = False  # a self-reflection meta question (inject the recent action trace)


def classify(instruction: str, *, default_location: str = "") -> Intent:
    """Classify a free-text command into a handling tier (see the module docstring)."""
    text = (instruction or "").strip()
    if not text:
        return Intent("native", query="")
    low = text.lower()

    if is_free_roam(text):  # 0. /test, "take a break", "free roam" -> autonomous Free Roam
        return Intent("roam", query=text)
    if _EMAIL_RE.search(low):  # 1. absolute Outlook rule
        return _email_intent(text, low)
    if _META_RE.search(low):  # 2. self-reflection / meta -> native with the action trace
        return Intent("native", query=text, reflect=True)
    if browser_tools.is_weather(text):  # 4. Fast API: weather
        return Intent("weather", query=browser_tools.extract_location(text, default_location))
    if _WIKI_RE.search(low):  # 5. Fast API: Wikipedia (explicit)
        return Intent("wikipedia", query=_wiki_topic(text))
    if browser_tools.is_video(text):  # 6a. explicit video -> YouTube
        return Intent("web", action="video", query=browser_tools.video_query(text))
    if _WEB_SEARCH_RE.search(low):  # 6b. explicit web search -> DuckDuckGo
        return Intent("web", action="search", query=browser_tools.extract_search_entity(text))
    if _NATIVE_LEAD_RE.search(text) or _GREETING_RE.search(low) or low.endswith("?"):  # 7. conversational / coding / question
        return Intent("native", query=text)
    if _HAS_URL_RE.search(text) or _BROWSE_VERB_RE.search(low):  # 8a. a real browsing task
        return Intent("browser")
    return Intent("unknown", query=text)  # 8b. genuinely ambiguous -> the LLM classifier decides (fallback only)


def _email_intent(text: str, low: str) -> Intent:
    """Sub-route an email prompt: draft (with recipient/topic), open, or triage (the default)."""
    reading = bool(re.search(r"\b(check|read|triage|unread|important|catch me up|what('?s| is) in)\b", low))
    to, topic = _parse_recipient_topic(text)
    # A draft when there is a drafting verb, or the "email/message <recipient>" verb form, and the
    # prompt is not a "check my inbox" read request.
    drafting = bool(_EMAIL_DRAFT_RE.search(low)) or bool(_EMAIL_VERB_RECIPIENT_RE.search(low))
    if drafting and not reading and (to or "@" in text):
        return Intent("email", action="draft", to=to, topic=topic)
    if _EMAIL_OPEN_RE.search(low) and not reading:
        return Intent("email", action="open")
    return Intent("email", action="triage")


def _parse_recipient_topic(text: str) -> tuple[str, str]:
    """Pull ``(recipient, topic)`` from "to/email <recipient> about <topic>" (recipient left raw)."""
    for pattern in (_RECIPIENT_TOPIC_RE, _VERB_TOPIC_RE):
        match = pattern.search(text)
        if match:
            return _clean_recipient(match.group(1)), match.group(2).strip(" .")
    email = _RECIPIENT_EMAIL_RE.search(text)
    if email:
        return _clean_recipient(email.group(1)), ""
    for pattern in (_RECIPIENT_NAME_RE, _VERB_RECIPIENT_RE):
        match = pattern.search(text)
        if match:
            return _clean_recipient(match.group(1)), ""
    return "", ""


def _clean_recipient(value: str) -> str:
    return value.strip().strip("<>.,").strip()


def _wiki_topic(text: str) -> str:
    """Isolate the subject noun from a wiki/API request: strip greetings, commands, 'wikipedia',
    and trailing politeness. ``"hey jarvis grab the wikipedia summary for Apollo 11 please"`` -> ``"Apollo 11"``."""
    topic = browser_tools.strip_fluff(text)
    topic = re.sub(r"\b(?:on|from|in)?\s*wikipedia\b", " ", topic, flags=re.IGNORECASE)
    topic = browser_tools._squash(topic)
    # Each leading phrase must be a whole word (trailing space required) so "a" never eats the
    # "A" in "Apollo". Repeat so stacked leads ("grab the summary for") are all removed.
    topic = re.sub(
        r"^\s*(?:(?:look up|search for|search|grab|get|give me|pull up|fetch|show me|tell me about)\s+)?"
        r"(?:(?:the|a|an)\s+)?(?:(?:summary|article|page|entry|info|information)\s+)?(?:(?:for|of|on|about)\s+)?",
        "", topic, flags=re.IGNORECASE,
    )
    topic = re.sub(r"^\s*(?:what is|what's|whats|who is|who's|summari[sz]e)\s+", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"\b(?:please|thanks|thank you|thx)\b[.!?]*\s*$", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"^\s*(?:the|a|an)\s+", "", topic, flags=re.IGNORECASE)
    return browser_tools._squash(topic).strip(" ?.!")


# --------------------------------------------------------------------------- LLM classifier (fast, zero-shot)
# Pure regex is brittle for conversational routing/entity extraction, so a fast local-model classifier
# leads the pipeline (fixing blind spots like "why didn't you..." and stripping fluff to a clean entity),
# with the regex classify() above as the fallback when the model is slow or unavailable.
_CLASSIFIER_TIMEOUT_S = 25.0
_CATEGORY_TIER: dict[str, str] = {
    "NATIVE": "native",
    "NATIVE_CONVERSATION": "native",
    "API_WIKIPEDIA": "wikipedia",
    "API_WEATHER": "weather",
    "OUTLOOK": "email",
    "WEB_SEARCH": "web",
}
_CLASSIFIER_SYSTEM = "You are a fast intent classifier. Reply with ONE minified JSON object and nothing else."
_CLASSIFIER_PROMPT = (
    "Classify this request into: [NATIVE, API_WIKIPEDIA, API_WEATHER, OUTLOOK, WEB_SEARCH].\n"
    "- NATIVE: chit-chat, opinions, coding/writing help, or a meta question about what you did or did NOT do.\n"
    "- API_WIKIPEDIA: a factual lookup about a person, place, thing or event.\n"
    "- API_WEATHER: weather, forecast or temperature.\n"
    "- OUTLOOK: the user's email / inbox / mail (reading, triage or drafting).\n"
    "- WEB_SEARCH: an explicit request to search the web / news, or to find a video or website.\n"
    "CRITICAL: If the intent is an API, extract ONLY the core subject noun. Strip ALL conversational filler, "
    "greetings, and commands.\n"
    'Example: "hey jarvis grab the wikipedia summary for Apollo 11 please" -> {"intent": "API_WIKIPEDIA", '
    '"entity": "Apollo 11"}. Example: "what\'s the weather in Boulder tomorrow" -> {"intent": "API_WEATHER", '
    '"entity": "Boulder"}.\n'
    "Output ONLY valid JSON: {\"intent\": \"CATEGORY\", \"entity\": \"clean subject\"}\n\nRequest: "
)


async def classify_llm(instruction: str, *, engine: Any, default_location: str = "") -> Intent:
    """Deterministic-regex-first routing; the LLM classifier is consulted ONLY when regex is ambiguous.

    REGEX WINS ABSOLUTELY: if :func:`classify` returns any confident tier (native/self-reflection,
    email, weather, wikipedia, explicit web, browser), that result is returned as-is and the
    local model is never asked (this is what stops the 7B from hijacking a self-reflection question to
    Wikipedia). Only the genuinely ambiguous ``unknown`` bucket falls through to the LLM; if the model
    is unavailable or unclear, Jarvis defaults to a native reply (never a surprise web search).
    """
    text = (instruction or "").strip()
    base = classify(text, default_location=default_location)
    if base.tier != "unknown":
        return base
    if not text:
        return Intent("native", query="")
    result = await _llm_classify(text, engine)
    if result is None:
        return Intent("native", query=text)
    category, entity = result
    tier = _CATEGORY_TIER.get(category)
    if tier is None:
        return Intent("native", query=text)
    logger.info("Ambiguous request routed to %s by the LLM classifier.", tier)
    return _intent_for_tier(tier, text, entity, base, default_location)


# --------------------------------------------------------------------------- email: LLM roster resolution
# The model maps slang, typos and descriptions ("mrs linquist", "my accountant", "my dad") onto the
# roster itself - no Python fuzzy matching. Code then only ACCEPTS an address that is in the roster or that
# the user typed, so a model-invented address can never be staged.
_ROSTER_PROMPT = (
    "[ROSTER DATA]: {roster}\n"
    "[TASK]: Extract the intended recipient and topic from the user's email request. Use the ROSTER DATA to map the "
    'user\'s request (e.g., "mrs linquist" or "my accountant") to the exact email address provided in the roster.\n'
    "Family members are listed with their relationship (dad = Father, mom = Mother). If the user typed an email "
    'address, use it exactly. If nobody in the roster matches, set "resolved_email" to "". "topic" is the user\'s '
    "full instructions for the email with EVERY detail kept (times, dates, names, reasons) - do not shorten it.\n"
    'Output JSON: {{"resolved_email": "exact@email.com", "resolved_name": "Contact Name", '
    '"resolved_role": "Role", "topic": "instructions"}}\n\n'
    "Request: {request}"
)
_TYPED_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True, slots=True)
class EmailTarget:
    """Who an email request is for, as resolved against the roster."""

    email: str  # "" when nobody could be resolved
    name: str
    role: str  # "Contact (<role>)" | "Father" | "Mother" | "Contact"
    topic: str
    source: str  # "roster" | "typed" | "" (unresolved)
    hint: str = ""  # who the model thought it was, for the "who do you mean?" message


def build_roster(contacts: list[dict[str, Any]], family: dict[str, Any]) -> list[dict[str, str]]:
    """The ``[ROSTER DATA]``: every contact (name/email/role) plus family members with their relationship."""
    roster = [
        {"name": str(t.get("name", "")), "email": str(t.get("email", "")), "role": str(t.get("role", ""))}
        for t in contacts
        if isinstance(t, dict) and t.get("email")
    ]
    for relation, member in (family or {}).items():
        if isinstance(member, dict) and member.get("email"):
            roster.append({"name": str(member.get("name", "")), "email": str(member["email"]), "relationship": str(relation).title()})
    return roster


def match_roster(roster: list[dict[str, str]], *, email: str = "", name: str = "") -> dict[str, str] | None:
    """The roster entry with exactly this email (or, failing that, exactly this name) - case-insensitive.

    Deliberately exact: the fuzzy part (typos, aliases, "my accountant") is the model's job; this is
    only the gate that an answer must pass to be used.
    """
    email = (email or "").strip().lower()
    name = " ".join((name or "").split()).lower()
    for entry in roster:
        if email and entry.get("email", "").strip().lower() == email:
            return entry
    for entry in roster:
        if name and " ".join(entry.get("name", "").split()).lower() == name:
            return entry
    return None


def roster_role(entry: dict[str, str] | None) -> str:
    """Drafting role for a roster entry: ``Father``/``Mother`` or ``Contact (<role>)``."""
    if not entry:
        return "Contact"
    if entry.get("relationship"):
        return entry["relationship"]
    return f"Contact ({entry['role']})" if entry.get("role") else "Contact"


async def resolve_email_request(instruction: str, engine: Any, roster: list[dict[str, str]]) -> EmailTarget:
    """Resolve "email mrs linquist about my invoice" to a roster address + topic with ONE LLM JSON call.

    A typed address always wins. Otherwise the model's ``resolved_email`` (or its exact ``resolved_name``)
    must match a roster entry, and name/role come from that entry, never from the model. Anything else -
    including an address the model made up - is unresolved (``email == ""``).
    """
    typed_match = _TYPED_EMAIL_RE.search(instruction or "")
    typed = typed_match.group(0).rstrip(".,;:!?)]}").lower() if typed_match else ""
    prompt = _ROSTER_PROMPT.format(roster=json.dumps(roster, ensure_ascii=False), request=instruction)
    try:
        raw = await engine.chat(prompt, system=_CLASSIFIER_SYSTEM, num_predict=200, temperature=0.0, timeout_s=_CLASSIFIER_TIMEOUT_S)
        data = _extract_json(raw)
    except Exception as exc:
        logger.debug("Roster resolution via LLM failed (%s).", exc)
        data = None
    data = data if isinstance(data, dict) else {}
    regex_to, regex_topic = _parse_recipient_topic(instruction)
    topic = str(data.get("topic") or "").strip() or regex_topic or instruction.strip()
    if typed:
        entry = match_roster(roster, email=typed)
        return EmailTarget(typed, entry.get("name", "") if entry else "", roster_role(entry), topic, "typed")
    entry = match_roster(roster, email=str(data.get("resolved_email") or ""), name=str(data.get("resolved_name") or ""))
    if entry is None:
        # Small models sometimes write the resolved address into the wrong field (e.g. "topic": "email
        # maria.rivera@example.org about dinner"): accept it only if exactly ONE roster address appears anywhere.
        found = {e.lower() for value in data.values() if isinstance(value, str) for e in _TYPED_EMAIL_RE.findall(value)}
        hits = {hit["email"]: hit for e in found if (hit := match_roster(roster, email=e)) is not None}
        entry = next(iter(hits.values())) if len(hits) == 1 else None
    if entry is not None:
        return EmailTarget(entry["email"], entry.get("name", ""), roster_role(entry), topic, "roster")
    if data.get("resolved_email"):
        logger.info("Rejected the model's recipient %r: it is not in the roster and was not typed.", data.get("resolved_email"))
    hint = str(data.get("resolved_name") or "").strip() or regex_to
    return EmailTarget("", "", "", topic, "", hint)


_SEARCH_EXTRACT_PROMPT = (
    "Extract the core search query from this prompt. Strip all conversational commands.\n"
    'Example 1: "im looking to book a table at blue fig cafe. are they still open" -> "Blue Fig Cafe Denver hours"\n'
    'Example 2: "browse youtube shorts dont output anything" -> "shorts"\n'
    'Output ONLY valid JSON: {"search_query": "extracted text"}'
)
_MAX_QUERY_WORDS = 15


async def extract_search_query(instruction: str, engine: Any, *, kind: str = "search", default_location: str = "") -> str:
    """The core query to put in a DuckDuckGo (``kind="search"``) or YouTube (``"video"``) URL.

    A zero-shot Native-LLM JSON call (like the email tier's extractor) turns "im looking to book a
    table at blue fig cafe. are they still open" into "Blue Fig Cafe Denver hours" instead
    of searching the literal sentence. Falls back to the regex entity strip if the model is
    unavailable or returns something unusable (empty, or a whole paragraph).
    """
    context = ""
    if kind == "video":
        context = "\nThis is a YouTube search: return only what to search for on YouTube (no 'youtube', no 'video')."
    elif default_location:
        context = (
            f"\nThe user lives in {default_location}. Add the city ONLY when the prompt is about a local restaurant, store, "
            "business or place to visit - never for products, reviews, people, topics, sports or news."
        )
    try:
        raw = await engine.chat(
            f"{_SEARCH_EXTRACT_PROMPT}{context}\n\nPrompt: {instruction}", system=_CLASSIFIER_SYSTEM,
            num_predict=60, temperature=0.0, timeout_s=_CLASSIFIER_TIMEOUT_S,
        )
        data = _extract_json(raw)
    except Exception as exc:
        logger.debug("Search-query extraction via LLM failed (%s); using the regex fallback.", exc)
        data = None
    query = _clean_query(data.get("search_query")) if isinstance(data, dict) else ""
    if query:
        return query
    return browser_tools.video_query(instruction) if kind == "video" else browser_tools.extract_search_entity(instruction)


def _clean_query(value: Any) -> str:
    """A usable one-line query, or ``""`` (empty, multi-line or paragraph-length output is rejected)."""
    text = str(value or "").strip().strip("\"'`").strip()
    if not text or "\n" in text:
        return ""
    words = text.split()
    return " ".join(words) if len(words) <= _MAX_QUERY_WORDS else ""


async def _llm_classify(instruction: str, engine: Any) -> tuple[str, str] | None:
    """Ask the local model to classify; returns ``(CATEGORY, entity)`` or ``None`` on any failure."""
    try:
        raw = await engine.chat(
            _CLASSIFIER_PROMPT + instruction, system=_CLASSIFIER_SYSTEM,
            num_predict=80, temperature=0.0, timeout_s=_CLASSIFIER_TIMEOUT_S,
        )
    except Exception as exc:  # model down/slow/unavailable -> fall back to regex
        logger.debug("LLM classifier unavailable (%s); using regex routing.", exc)
        return None
    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None
    category = str(data.get("intent", "")).strip().upper().replace(" ", "_")
    entity = str(data.get("entity", "")).strip()
    return (category, entity) if category in _CATEGORY_TIER else None


def _intent_for_tier(tier: str, text: str, entity: str, base: Intent, default_location: str) -> Intent:
    """Build a tier-specific Intent when the LLM overrides the regex tier (re-deriving rich fields)."""
    low = text.lower()
    if tier == "native":
        return Intent("native", query=text, reflect=_is_meta(text) or base.reflect)
    if tier == "wikipedia":  # clean the LLM entity (or the raw text) down to the subject noun
        return Intent("wikipedia", query=_wiki_topic(entity) if entity else _wiki_topic(text))
    if tier == "weather":
        return Intent("weather", query=browser_tools.extract_location(text, default_location) or entity)
    if tier == "email":
        return _email_intent(text, low)
    if tier == "web":
        if browser_tools.is_video(text):
            return Intent("web", action="video", query=browser_tools.video_query(text))
        return Intent("web", action="search", query=(browser_tools.extract_search_entity(entity) if entity else browser_tools.extract_search_entity(text)))
    return base


def _extract_json(raw: str) -> Any:
    """Parse the first balanced ``{...}`` object out of a model reply (tolerates prose around it)."""
    text = (raw or "").strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : index + 1])
                except json.JSONDecodeError:
                    return None
    return None
