"""Jarvis's local memory: an identity vault and an uncapped, sanitized error memory.

Two small JSON stores under ``config.MEMORY_DIR`` (``core/data``), both local to the project:

* **Identity vault** (``profile.json``) - who the user is, where they live, their family and
  contacts, and standing rules. It is created blank on first run and never leaves this machine:
  copy ``profile.example.json`` over it to get started. A concise summary is injected into the
  local model's system instructions before each task.

* **Error memory** (``error_memory.json``) - resolved UI obstacles, so the agent never repeats a
  known mistake. Uncapped (a permanent history), but every entry passes a sanitization gate:
  HTML blobs and conversational chatter are stripped and duplicates are dropped before writing.
  Each entry is ``{url_pattern, error_signature, working_selector, action, gemini_context}``.

* **Golden Paths** (``task_memory.json``) - the pruned, direct-line route of past successes for
  any tool (API parameters or a browser destination), replayed before routing (:class:`TaskMemory`).

* **Site map** (``site_map.json``) - the Golden Path learned in Free Roam: pruned, direct-line URLs
  of pages per site, offered to later browser tasks on that site (:class:`SiteMap`).

* **Habits** (``habits.json``) - counts of what the user asks for and when, summarized into the
  "frequent habits" line of the Native tier's profile buffer (:class:`HabitTracker`).

Everything here is plain local data; nothing is sent anywhere. ``python -m core.memory`` prints
the current vault and the most recent fixes.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from config import MEMORY_DIR
from core.sanitizer import clip, sanitize_output

logger = logging.getLogger("jarvis.memory")

_PROFILE_FILE = "profile.json"
_ERROR_FILE = "error_memory.json"
_TASK_FILE = "task_memory.json"
_HABITS_FILE = "habits.json"
_SITE_MAP_FILE = "site_map.json"
_VALID_ACTIONS = frozenset({"click", "input", "navigate", "scroll", "select", "wait", ""})

# The blank identity vault, written on first run. See ``profile.example.json`` for a filled-in one.
DEFAULT_PROFILE: dict[str, Any] = {
    "name": "",
    # Home location: the default for weather, news and any "my city"/local query.
    "location": {"city": "", "state": "", "country": "", "default_weather_query": ""},
    "email": "",
    "family": {},  # {"father": {"name": "...", "email": "..."}, ...}
    "contacts": [],  # [{"name": "...", "email": "...", "role": "..."}, ...]
    "trusted_domains": [],  # mail from these domains always counts as important, e.g. ["example.com"]
    "rules": {},
}


class ProfileVault:
    """The identity vault (``profile.json``): the context the model is told up front."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (MEMORY_DIR / _PROFILE_FILE)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._load()

    @property
    def data(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))  # a defensive copy

    @property
    def location(self) -> dict[str, Any]:
        """The home-location block (``{}`` if none)."""
        with self._lock:
            loc = self._data.get("location")
        return dict(loc) if isinstance(loc, dict) else {}

    @property
    def family(self) -> dict[str, Any]:
        """The family block (father/mother with name + email), ``{}`` if none."""
        with self._lock:
            fam = self._data.get("family")
        return dict(fam) if isinstance(fam, dict) else {}

    @property
    def contacts(self) -> list[dict[str, Any]]:
        """The saved contacts (name/email/role)."""
        with self._lock:
            contacts = self._data.get("contacts")
        return [dict(c) for c in contacts if isinstance(c, dict)] if isinstance(contacts, list) else []

    @property
    def first_name(self) -> str:
        """The user's first name (``""`` until the profile is filled in)."""
        with self._lock:
            return (str(self._data.get("name") or "").split() or [""])[0]

    @property
    def trusted_domains(self) -> tuple[str, ...]:
        """Domains whose mail always counts as important."""
        with self._lock:
            domains = self._data.get("trusted_domains")
        return tuple(str(d).strip().lower().lstrip("@") for d in domains if str(d).strip()) if isinstance(domains, list) else ()

    def priority_senders(self) -> set[str]:
        """Lower-cased email addresses that always matter: family + every saved contact."""
        emails: set[str] = set()
        for member in self.family.values():
            if isinstance(member, dict) and member.get("email"):
                emails.add(str(member["email"]).strip().lower())
        for contact in self.contacts:
            if contact.get("email"):
                emails.add(str(contact["email"]).strip().lower())
        return {email for email in emails if "@" in email}

    def priority_names(self) -> set[str]:
        """Lower-cased display names that always matter (family + contacts), for sender matching."""
        names: set[str] = set()
        for member in self.family.values():
            if isinstance(member, dict) and member.get("name"):
                names.add(str(member["name"]).strip().lower())
        for contact in self.contacts:
            if contact.get("name"):
                names.add(str(contact["name"]).strip().lower())
        return {name for name in names if len(name) > 2}

    def update_contact(self, name: str, *, email: str = "", role: str = "") -> bool:
        """Add or merge a contact (fills blank email/role only). Returns True if anything changed."""
        name = " ".join(str(name).split()).strip()
        if not name:
            return False
        fields = {"email": email.strip().lower(), "role": " ".join(str(role).split()).strip()}
        with self._lock:
            contacts = self._data.setdefault("contacts", [])
            if not isinstance(contacts, list):
                contacts = self._data["contacts"] = []
            entry = next((c for c in contacts if isinstance(c, dict) and str(c.get("name", "")).lower() == name.lower()), None)
            if entry is None:
                contacts.append({"name": name, **fields})
                self._save()
                return True
            changed = False
            for key, value in fields.items():
                if value and not entry.get(key):
                    entry[key] = value
                    changed = True
            if changed:
                self._save()
            return changed

    @property
    def weather_query(self) -> str:
        """The place to use for weather/local queries, e.g. ``"Denver, CO"`` ("" if unset)."""
        loc = self.location
        return (loc.get("default_weather_query") or _location_label(loc)).strip()

    def context(self) -> str:
        """A concise identity summary for the model's system instructions."""
        with self._lock:
            data = self._data
            name = data.get("name") or "the user"
            email = data.get("email") or ""
            location = _location_label(data.get("location"))
            rules = [str(rule).strip() for rule in (data.get("rules") or {}).values() if str(rule).strip()]
            family = data.get("family") if isinstance(data.get("family"), dict) else {}
        lines = [f"<user_profile>\nYou are assisting {name}" + (f", {email}" if email else "") + "."]
        if location:
            lines.append(
                f"Home location: {location} - use this for weather, news and any 'my city'/local query."
            )
        family_line = "; ".join(
            f"{role} {member['name']} ({member['email']})"
            for role, member in family.items()
            if isinstance(member, dict) and member.get("name")
        )
        if family_line:
            lines.append(f"Family: {family_line}. Resolve 'my dad'/'my mom' to these when the task names a family member.")
        lines.extend(f"Rule: {rule}" for rule in rules)
        lines.append("</user_profile>")
        return "\n".join(lines)

    def _load(self) -> None:
        if not self._path.is_file():
            self._data = json.loads(json.dumps(DEFAULT_PROFILE))
            self._save()
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
            self._data = loaded if isinstance(loaded, dict) else json.loads(json.dumps(DEFAULT_PROFILE))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read profile.json (%s); using the built-in profile.", exc)
            self._data = json.loads(json.dumps(DEFAULT_PROFILE))

    def _save(self) -> None:
        _atomic_write_json(self._path, self._data)


class ErrorMemory:
    """Uncapped, sanitized store of resolved UI obstacles (``error_memory.json``)."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (MEMORY_DIR / _ERROR_FILE)
        self._lock = threading.RLock()
        self._entries: list[dict[str, str]] = []
        self._load()

    @property
    def entries(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._entries)

    def add(self, *, url_pattern: str, error_signature: str, working_selector: str = "",
            action: str = "", gemini_context: str = "") -> dict[str, str] | None:
        """Sanitize and store a fix. Deduplicated; returns the entry, or ``None`` if a duplicate."""
        entry = {
            "url_pattern": _clean(url_pattern, 200),
            "error_signature": _clean(error_signature, 200),
            "working_selector": _clean(working_selector, 200),
            "action": action if action in _VALID_ACTIONS else "",
            "gemini_context": _clean(gemini_context, 600),
        }
        if not entry["url_pattern"] and not entry["error_signature"]:
            return None
        with self._lock:
            for existing in self._entries:
                if (existing["url_pattern"], existing["error_signature"], existing["working_selector"]) == (
                    entry["url_pattern"], entry["error_signature"], entry["working_selector"]
                ):
                    return None  # already known
            self._entries.append(entry)  # uncapped on purpose
            self._save()
        logger.info("Recorded a fix for %s (%s).", entry["url_pattern"] or "?", entry["error_signature"][:60])
        return entry

    def matches(self, url: str) -> list[dict[str, str]]:
        """Entries whose ``url_pattern`` appears in ``url`` (or vice versa)."""
        url = (url or "").lower()
        hits = []
        with self._lock:
            for entry in self._entries:
                pattern = entry["url_pattern"].lower()
                if pattern and (pattern in url or url in pattern):
                    hits.append(entry)
        return hits

    def context(self, url: str | None = None, *, limit: int = 8) -> str:
        """A concise block of relevant known fixes for the model's system instructions."""
        with self._lock:
            relevant = self.matches(url) if url else list(self._entries)
        relevant = relevant[-limit:]
        if not relevant:
            return ""
        lines = ["<known_fixes>"]
        for entry in relevant:
            bits = [entry["error_signature"] or "obstacle"]
            if entry["working_selector"]:
                bits.append(f"{entry['action'] or 'use'} {entry['working_selector']}")
            if entry["gemini_context"]:
                bits.append(clip(entry["gemini_context"], 160))
            lines.append("- " + " -> ".join(bits))
        lines.append("</known_fixes>")
        return "\n".join(lines)

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read error_memory.json (%s); starting empty.", exc)
            return
        if isinstance(loaded, list):
            self._entries = [e for e in loaded if isinstance(e, dict) and "url_pattern" in e]

    def _save(self) -> None:
        _atomic_write_json(self._path, self._entries)


_TASK_WAKE_RE = re.compile(r"^\s*(?:hey |ok |okay |yo |hi |hello )?jarvis[\s,:;.!-]*", re.IGNORECASE)


def normalize_task(prompt: str) -> str:
    """A stable key for a task prompt: wake-word dropped, lower-cased, punctuation/space collapsed."""
    text = _TASK_WAKE_RE.sub("", (prompt or "").strip()).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class TaskMemory:
    """"Golden Path" cache: the verified, pruned route of a past success, keyed by the task.

    Two layers share ``core/data/task_memory.json`` (``{normalized_prompt: {prompt, actions, route?}}``):

    * ``actions`` - the action sequence that worked (``record``/``lookup``): injected into the browser
      agent's prompt as a hint so it replays the known-good path instead of rediscovering it.
    * ``route`` - the **Universal Golden Path** (``record_route``/``lookup_route``): the direct-line
      destination of ANY tool, not just the visual agent - an API call with its exact parameters
      (``{"tier": "wikipedia", "params": {"title": "Apollo 11"}}``), or the final page a browser task
      reached with every dead end pruned (``{"tier": "browser", "url": ...}``, see :func:`prune_path`).
      The runner checks it before routing and executes it directly. Entries written before routes
      existed have no ``route`` and stay hint-only.
    """

    def __init__(self, path: Path | None = None, *, max_entries: int = 200) -> None:
        self._path = path or (MEMORY_DIR / _TASK_FILE)
        self._lock = threading.RLock()
        self._paths: dict[str, dict[str, Any]] = {}
        self._max = max_entries
        self._load()

    @property
    def entries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._paths))

    def record(self, prompt: str, actions: list[str]) -> bool:
        """Store ``actions`` (the successful steps) under the normalized ``prompt``. Returns True if saved."""
        key = normalize_task(prompt)
        clean = [clip(str(a).strip(), 120) for a in (actions or []) if str(a).strip()][:40]
        if not key or not clean:
            return False
        with self._lock:
            self._paths.pop(key, None)  # re-insert so the freshest key is newest for cap-eviction
            self._paths[key] = {"prompt": clip(prompt.strip(), 300), "actions": clean}
            while len(self._paths) > self._max:
                self._paths.pop(next(iter(self._paths)))  # drop the oldest (insertion order)
            self._save()
        logger.info("Saved a Golden Path for %r (%d step(s)).", key, len(clean))
        return True

    def lookup(self, prompt: str) -> str:
        """The stored action sequence for ``prompt`` as ``"a -> b -> c"``, or ``""`` if none."""
        key = normalize_task(prompt)
        with self._lock:
            entry = self._paths.get(key)
        actions = entry.get("actions") if isinstance(entry, dict) else None
        return " -> ".join(actions) if actions else ""

    def record_route(
        self, prompt: str, route: dict[str, Any], actions: Sequence[str] = (), *, hops_before: int = 0, hops_after: int = 0
    ) -> bool:
        """Save a direct-line route (``{"tier", "tool", "params"|"url"}``) for ``prompt``. Returns True if saved.

        ``actions`` is the pruned, human-readable sequence (also served by :meth:`lookup` as the agent
        hint). The replay counter survives a re-record of the same prompt.
        """
        key = normalize_task(prompt)
        tier = str((route or {}).get("tier", "")).strip()
        if not key or not tier:
            return False
        clean_route = json.loads(json.dumps(route, default=str))  # plain JSON only
        clean_actions = [clip(str(a).strip(), 160) for a in actions if str(a).strip()][:40] or [_route_label(clean_route)]
        with self._lock:
            previous = self._paths.pop(key, None)
            uses = int(previous.get("uses", 0)) if isinstance(previous, dict) else 0
            self._paths[key] = {
                "prompt": clip(prompt.strip(), 300),
                "actions": clean_actions,
                "route": clean_route,
                "hops": {"before": max(hops_before, hops_after, 1), "after": max(hops_after, 1)},
                "uses": uses,
            }
            while len(self._paths) > self._max:
                self._paths.pop(next(iter(self._paths)))
            self._save()
        logger.info("Saved a Golden Path route for %r: %s.", key, _route_label(clean_route))
        return True

    def lookup_route(self, prompt: str) -> dict[str, Any] | None:
        """The direct-line route recorded for ``prompt`` (``None`` for unknown or legacy hint-only entries)."""
        key = normalize_task(prompt)
        with self._lock:
            entry = self._paths.get(key)
            route = entry.get("route") if isinstance(entry, dict) else None
            if not isinstance(route, dict) or not route.get("tier"):
                return None
            return json.loads(json.dumps(route))

    def mark_used(self, prompt: str) -> None:
        """Count one replay of the route for ``prompt`` (shown by ``/audit``)."""
        key = normalize_task(prompt)
        with self._lock:
            entry = self._paths.get(key)
            if isinstance(entry, dict):
                entry["uses"] = int(entry.get("uses", 0)) + 1
                self._save()

    def forget(self, prompt: str) -> bool:
        """Drop the entry for ``prompt`` (a stale route the router no longer agrees with)."""
        key = normalize_task(prompt)
        with self._lock:
            removed = self._paths.pop(key, None) is not None
            if removed:
                self._save()
        return removed

    def stats(self) -> dict[str, int]:
        """``{"paths": all entries, "routes": direct-line routes, "replays": total route replays}``."""
        with self._lock:
            entries = list(self._paths.values())
        routes = [e for e in entries if isinstance(e.get("route"), dict)]
        return {"paths": len(entries), "routes": len(routes), "replays": sum(int(e.get("uses", 0)) for e in routes)}

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read task_memory.json (%s); starting empty.", exc)
            return
        if isinstance(loaded, dict):
            self._paths = {
                str(key): value
                for key, value in loaded.items()
                if isinstance(value, dict) and isinstance(value.get("actions"), list)
            }

    def _save(self) -> None:
        _atomic_write_json(self._path, self._paths)


# --------------------------------------------------------------------------- dead-end pruning
# Browser-use action names, grouped by what they do to the agent's position.
_FILLER_ACTIONS = frozenset({"wait", "done", "screenshot"})
_BACK_ACTIONS = frozenset({"go_back"})
_NAV_ACTIONS = frozenset(
    {"navigate", "go_to_url", "search", "search_google", "open_tab", "switch", "switch_tab", "close_tab"} | _BACK_ACTIONS
)
_BLANK_PAGES = ("", "about:blank", "chrome://newtab/", "chrome://new-tab-page/")
# One-time credentials in a URL make it unusable as a stored shortcut (and must never be saved).
_ONE_TIME_URL_RE = re.compile(
    r"[?&#](?:code|token|access_token|id_token|session(?:id)?|sid|state|nonce|ticket|saml\w*|auth\w*|sig(?:nature)?|otp)=",
    re.IGNORECASE,
)
_SIGN_IN_HOSTS = ("login.microsoftonline.com", "login.live.com", "accounts.google.com", "login.microsoft.com")
# Requests whose answer moves over time: a saved final page would replay yesterday's answer.
_TIME_SENSITIVE_RE = re.compile(
    r"\b(?:latest|newest|today'?s?|tonight|tomorrow|right now|now|current(?:ly)?|this (?:week|weekend|morning|afternoon|"
    r"evening|month|year)|news|headlines?|scores?|prices?|stocks?|live|recent(?:ly)?|upcoming|trending)\b",
    re.IGNORECASE,
)


def is_time_sensitive(prompt: str) -> bool:
    """True when the answer changes over time ("latest news", "today's score"): never pin it to one page."""
    return bool(_TIME_SENSITIVE_RE.search(prompt or ""))


@dataclass(frozen=True, slots=True)
class PrunedPath:
    """The optimized, direct-line version of a successful run (see :func:`prune_path`)."""

    url: str  # the page to open directly ("" when the destination cannot be reused)
    actions: tuple[str, ...]  # rendered, e.g. ("navigate(url='https://…')", "scroll(down=True)")
    hops_before: int  # pages visited by the original run
    hops_after: int  # pages the pruned path visits
    dead_ends: int  # failed steps + pages backed out of

    @property
    def collapsed(self) -> bool:
        return bool(self.url)

    def describe(self) -> str:
        return f"{self.hops_before} hop(s) -> {self.hops_after} ({self.dead_ends} dead end(s) pruned)"


def render_action(name: str, params: Any) -> str:
    """Compact action text, e.g. ``navigate(url='https://x', new_tab=True)`` / ``click(index=24)``."""
    if isinstance(params, dict) and params:
        return f"{name}(" + ", ".join(f"{key}={clip(repr(value), 100)}" for key, value in params.items()) + ")"
    return f"{name}()"


def reusable_url(url: str) -> bool:
    """True when ``url`` can be opened directly next time (http(s), no sign-in page, no one-time tokens)."""
    url = (url or "").strip()
    host = (urlparse(url).hostname or "").lower()
    return url.lower().startswith(("http://", "https://")) and bool(host) and host not in _SIGN_IN_HOSTS and not _ONE_TIME_URL_RE.search(url)


def prune_path(steps: Sequence[dict[str, Any]], *, final_url: str = "") -> PrunedPath:
    """Strip the dead ends out of a successful run and keep only the direct line to the answer.

    ``steps`` are ``{"action", "params", "url", "ok"}`` dicts in order, where ``url`` is the page the
    step was taken on. Failed steps and filler (wait/done) are dropped; a ``go_back`` removes the page
    it backed out of together with the step that led there. If the run ended on a reusable page
    (``final_url``), every hop before it collapses into one ``navigate(final_url)`` followed only by
    the actions taken on that final page - so a run that took 4 URL hops or queries to find the right
    page is saved as 1. Otherwise the cleaned (dead-end-free) sequence is kept as-is.
    """
    final = (final_url or "").strip()
    pages = _distinct_pages([str(s.get("url", "")) for s in steps] + [final])
    kept: list[dict[str, Any]] = []
    dead_ends = 0
    for step in steps:
        name = str(step.get("action", ""))
        if not step.get("ok", True):
            dead_ends += 1
            continue
        if name in _FILLER_ACTIONS:
            continue
        if name in _BACK_ACTIONS:
            dead_ends += 1
            abandoned = _page_key(str(step.get("url", "")))
            while kept and _page_key(str(kept[-1].get("url", ""))) == abandoned:
                kept.pop()  # actions taken on the dead-end page
            if kept:
                kept.pop()  # the step that led into it
            continue
        kept.append(step)

    if final and reusable_url(final):
        target = _page_key(final)
        arrival = max((i for i, s in enumerate(kept) if _page_key(str(s.get("url", ""))) != target), default=-1)
        on_final = [
            s for s in kept[arrival + 1:]
            if str(s.get("action", "")) not in _NAV_ACTIONS and _page_key(str(s.get("url", ""))) == target
        ]
        actions = (render_action("navigate", {"url": final}), *(render_action(str(s["action"]), s.get("params")) for s in on_final))
        return PrunedPath(final, actions, max(len(pages), 1), 1, dead_ends)

    actions = tuple(render_action(str(s["action"]), s.get("params")) for s in kept)
    after = _distinct_pages([str(s.get("url", "")) for s in kept] + [final])
    return PrunedPath("", actions, max(len(pages), 1), max(len(after), 1), dead_ends)


def _page_key(url: str) -> str:
    """A URL without its fragment or trailing slash, for "same page" comparisons."""
    return (url or "").split("#", 1)[0].rstrip("/").lower()


def _distinct_pages(urls: Sequence[str]) -> list[str]:
    """Consecutive-deduplicated real pages (blank tabs skipped): the hops a run made."""
    out: list[str] = []
    for url in urls:
        key = _page_key(url)
        if key in _BLANK_PAGES or url.strip().lower() in _BLANK_PAGES:
            continue
        if not out or out[-1] != key:
            out.append(key)
    return out


@dataclass(frozen=True, slots=True)
class Place:
    """One page a Free Roam session really reached, reduced to its direct-line URL."""

    url: str
    title: str
    hops: int  # page hops the session took to first reach it (a direct open is 1)


def prune_session(steps: Sequence[dict[str, Any]], *, final_url: str = "", titles: dict[str, str] | None = None) -> tuple[list[Place], int]:
    """Reduce an open-ended browsing session (Free Roam) to its useful destinations.

    Dead ends are pruned: failed steps (wrong clicks) are ignored and every page the agent backed
    out of (``go_back``) is discarded. Each remaining reusable page (see :func:`reusable_url`) is
    kept once, as its direct URL plus how many hops it originally took to reach - so a page found
    four clicks deep is saved as a one-hop shortcut. Returns ``(places, dead_ends)``.
    """
    titles = {_page_key(url): title for url, title in (titles or {}).items()}
    dead_pages: set[str] = set()
    dead_ends = 0
    for step in steps:
        if not step.get("ok", True):
            dead_ends += 1
        elif str(step.get("action", "")) in _BACK_ACTIONS:
            dead_ends += 1
            dead_pages.add(_page_key(str(step.get("url", ""))))
    trail = _distinct_pages([str(s.get("url", "")) for s in steps] + [final_url])
    originals = {_page_key(str(s.get("url", ""))): str(s.get("url", "")) for s in steps}
    originals.setdefault(_page_key(final_url), final_url)
    places: list[Place] = []
    seen: set[str] = set()
    for hop, key in enumerate(trail, start=1):
        url = originals.get(key, key)
        if key in seen or key in dead_pages or not reusable_url(url):
            continue
        seen.add(key)
        places.append(Place(url, clip(titles.get(key, "").strip(), 120), hop))
    return places, dead_ends


# Words a user says for a site, so a task that names it gets that site's learned shortcuts.
_SITE_ALIASES = {"news.ycombinator.com": ("hacker news", "hackernews", "hn", "ycombinator")}


class SiteMap:
    """The Golden Path site map (``site_map.json``): direct-line URLs of pages learned while exploring.

    Free Roam has no single task to key a Golden Path on, so its pruned destinations are kept per
    site instead: ``{host: {page_key: {url, title, hops, visits}}}``. Any later browser task that
    names or starts on that site gets the shortcuts in its prompt (:meth:`context`), so the agent
    can open a known page directly instead of clicking through again.
    """

    def __init__(self, path: Path | None = None, *, per_host: int = 60) -> None:
        self._path = path or (MEMORY_DIR / _SITE_MAP_FILE)
        self._lock = threading.RLock()
        self._per_host = per_host
        self._sites: dict[str, dict[str, dict[str, Any]]] = {}
        self._load()

    def record(self, place: Place) -> bool:
        """Save (or refresh) one learned page. Returns True when the page is new to the map."""
        if not reusable_url(place.url):
            return False
        host = _site_host(place.url)
        key = _page_key(place.url)
        with self._lock:
            pages = self._sites.setdefault(host, {})
            entry = pages.pop(key, None)  # re-inserted below, so dict order = recency
            new = entry is None
            if entry is None:
                entry = {"url": place.url, "title": place.title, "hops": max(place.hops, 1), "visits": 0}
            pages[key] = entry
            entry["visits"] = int(entry.get("visits", 0)) + 1
            entry["hops"] = max(int(entry.get("hops", 1)), place.hops)  # how deep it was before the shortcut
            if place.title and not entry.get("title"):
                entry["title"] = place.title
            if len(pages) > self._per_host:  # keep the most visited pages; the most recent among equals
                ranked = sorted(enumerate(pages.items()), key=lambda item: (int(item[1][1].get("visits", 0)), item[0]), reverse=True)
                keep = {k for _, (k, _v) in ranked[: self._per_host]}
                self._sites[host] = {k: v for k, v in pages.items() if k in keep}
            _atomic_write_json(self._path, self._sites)
        return new

    def context(self, instruction: str = "", url: str = "", *, limit: int = 15) -> str:
        """Learned shortcuts for the sites a task names or starts on ("" when none apply)."""
        low = f" {(instruction or '').lower()} "
        start = _site_host(url) if url else ""
        with self._lock:
            hosts = [host for host in self._sites if host == start or any(
                re.search(rf"\b{re.escape(word)}\b", low) for word in (_site_label(host), host, *_SITE_ALIASES.get(host, ()))
            )]
            lines: list[str] = []
            for host in hosts:
                ranked = sorted(self._sites[host].values(), key=lambda e: (-int(e.get("visits", 0)), -int(e.get("hops", 1))))
                lines += [f"- {e.get('title') or e['url']} -> {e['url']}" for e in ranked]
        if not lines:
            return ""
        return (
            "[GOLDEN PATH SITE MAP]: Direct links learned while exploring "
            f"{', '.join(hosts)}. If one of these pages is what the task needs, navigate to its URL directly "
            "instead of clicking through:\n" + "\n".join(lines[:limit])
        )

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"sites": len(self._sites), "pages": sum(len(p) for p in self._sites.values())}

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read site_map.json (%s); starting empty.", exc)
            return
        if isinstance(loaded, dict):
            self._sites = {
                str(host): {str(k): v for k, v in pages.items() if isinstance(v, dict) and v.get("url")}
                for host, pages in loaded.items()
                if isinstance(pages, dict)
            }


def _site_host(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _site_label(host: str) -> str:
    """``github.com`` -> ``github``; ``news.ycombinator.com`` -> ``ycombinator``."""
    parts = host.split(".")
    return parts[-2] if len(parts) >= 2 else host


def _route_label(route: dict[str, Any]) -> str:
    """One-line description of a route, e.g. ``wikipedia(title='Apollo 11')`` or ``browser -> https://…``."""
    tier = str(route.get("tier", "?"))
    if route.get("url"):
        return f"{tier} -> {clip(str(route['url']), 120)}"
    return render_action(f"api:{route.get('tool') or tier}", route.get("params") or {})


# --------------------------------------------------------------------------- habits (Buffer A)
_HABIT_LABELS = {
    "native": "conversation",
    "weather": "weather checks",
    "wikipedia": "Wikipedia lookups",
    "email": "email (triage/drafts)",
    "mail": "email (triage/drafts)",
    "web": "web searches",
    "browser": "browser tasks",
    "gemini": "Gemini questions",
    "vision": "screen reads",
    "briefing": "morning briefings",
    "deadlines": "deadline checks",
    "test": "free roam sessions",
    "roam": "free roam sessions",
    "diagnostics": "system diagnostics",
    "audit": "self-audits",
}


def _day_part(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "late night"


class HabitTracker:
    """Counts what the user asks Jarvis for, and when (``habits.json``), for the 'frequent habits' line."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (MEMORY_DIR / _HABITS_FILE)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {"tiers": {}, "day_parts": {}}
        self._load()

    def note(self, tier: str, *, when: datetime | None = None) -> None:
        """Count one request of kind ``tier`` (an intent tier or a slash-command kind)."""
        label = _HABIT_LABELS.get((tier or "").strip().lower())
        if label is None:
            return
        moment = when or datetime.now()
        with self._lock:
            tiers = self._data.setdefault("tiers", {})
            tiers[label] = int(tiers.get(label, 0)) + 1
            parts = self._data.setdefault("day_parts", {})
            part = _day_part(moment.hour)
            parts[part] = int(parts.get(part, 0)) + 1
            self._data["last_seen"] = moment.isoformat(timespec="minutes")
            _atomic_write_json(self._path, self._data)

    def summary(self, top: int = 4) -> str:
        """``"Frequent habits: web searches x12, weather checks x8; usually active in the evening."`` (or "")."""
        with self._lock:
            tiers = dict(self._data.get("tiers") or {})
            parts = dict(self._data.get("day_parts") or {})
        if not tiers:
            return ""
        ranked = sorted(tiers.items(), key=lambda item: (-int(item[1]), item[0]))[:top]
        text = "Frequent habits: " + ", ".join(f"{label} x{count}" for label, count in ranked)
        if parts:
            text += f"; usually active in the {max(parts.items(), key=lambda item: int(item[1]))[0]}"
        return text + "."

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read habits.json (%s); starting fresh.", exc)
            return
        if isinstance(loaded, dict):
            self._data = {"tiers": dict(loaded.get("tiers") or {}), "day_parts": dict(loaded.get("day_parts") or {})}
            if loaded.get("last_seen"):
                self._data["last_seen"] = str(loaded["last_seen"])


class MemoryStore:
    """Facade over the identity vault and error memory, with the combined context hook."""

    def __init__(self, profile: ProfileVault | None = None, errors: ErrorMemory | None = None) -> None:
        self.profile = profile or ProfileVault()
        self.errors = errors or ErrorMemory()

    def system_context(self, url: str | None = None) -> str:
        """Profile summary plus any known fixes for ``url`` - injected into the model's prompt."""
        return "\n\n".join(section for section in (self.profile.context(), self.errors.context(url)) if section)


def _location_label(location: Any) -> str:
    """Render the home location as ``"City, State"``, from the new object or a legacy string."""
    if isinstance(location, dict):
        city, state = location.get("city"), location.get("state")
        if city and state:
            return f"{city}, {state}"
        return str(city or state or location.get("default_weather_query") or "")
    return str(location or "")


def _clean(text: str, limit: int) -> str:
    """Strip HTML/chatter/whitespace from a memory field before it is stored."""
    return clip(sanitize_output(str(text or ""), restructure=False).replace("\n", " ").strip(), limit)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        logger.warning("Could not write %s: %s", path.name, exc)


def _main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = MemoryStore()
    logger.info("%s", store.profile.context())
    fixes = store.errors.entries
    logger.info("\nError memory: %d fix(es).", len(fixes))
    for entry in fixes[-10:]:
        logger.info("  - %s | %s | %s", entry["url_pattern"], entry["error_signature"], entry["working_selector"])
    return 0


if __name__ == "__main__":
    sys.exit(_main())
