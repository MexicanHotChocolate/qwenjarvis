"""Direct routes to the user's portals, including their Microsoft or Google sign-in.

Small local models guess addresses: asked to "check my Outlook", qwen2.5 may type a made-up
URL or land on a public marketing page. Jarvis therefore routes tasks that name a portal
(Outlook, plus any you add to ``config.PORTAL_URLS``) itself. It opens the exact address in a
new tab over CDP, gets through the sign-in, and only hands the tab to the agent once the
portal itself has loaded.

With the persistent Jarvis Chrome profile the sign-in usually finishes on its own after a few
redirects. When Microsoft stops on a page, Jarvis clicks only these
confirmations, and only on the sign-in hosts in ``config.SSO_HOSTS``:

  Next          the email field is already filled in (by Chrome or by the portal)
  Sign in       Chrome's password manager has filled in the saved password (``:autofill``)
  Yes           "Stay signed in?"
  account tile  "Pick an account" offers exactly one account

It never types, reads or stores a password and never accepts permission requests. On
anything else (an empty password box, several accounts to choose from, a rejected
password, a code to enter) it stops and tells the user what to do. It waits a while for
a phone approval. ``PortalNavigator.capture`` saves a screenshot of a tab; the agent
runner uses it when the agent seems stuck.

Run ``python -m core.portals outlook`` to try a portal's route and sign-in in the Jarvis Chrome without the model.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from cdp_use.client import CDPClient

from config import (
    PORTAL_ENTRY_SELECTORS,
    PORTAL_KEYWORDS,
    PORTAL_NAMES,
    PORTAL_URLS,
    SSO_ACCOUNT_TILE_SELECTORS,
    SSO_CLICK_SELECTORS,
    SSO_HOSTS,
    STUCK_SNAPSHOT_PATH,
    ConfigError,
    get_settings,
)
from core.browser_manager import BrowserLaunchError, BrowserManager

logger = logging.getLogger("jarvis.portals")

SignInStatus = Literal["ready", "login_required", "timeout", "error"]
ProgressCallback = Callable[[str], None]
NoticeCallback = Callable[[str, str], Awaitable[None]]

_POLL_S = 0.5
_EVALUATE_TIMEOUT_S = 10.0
_SETTLED_POLLS = 2  # same URL with the document complete on two polls in a row
_NEEDS_USER_POLLS = 4  # about 2 s for Chrome's autofill (or a slow page) before asking the user
_CLICK_SETTLE_S = 2.5  # give the page time to react before clicking again
_ENTRY_HANDOFF_S = 12.0  # after clicking a portal entry button, how long to let it redirect (to SSO or an authed page)
_MAX_CLICKS_PER_KIND = 2
_MAX_CLICKS = 8
_SCREENSHOT_TIMEOUT_S = 15.0

# Other hosts that serve a portal, and paths on a portal's hosts that are still part of signing in.
_VENDOR_HOSTS: dict[str, tuple[str, ...]] = {
    "outlook": ("outlook.office.com", "outlook.office365.com", "outlook.cloud.microsoft"),
}
_LOGIN_PATHS: dict[str, tuple[str, ...]] = {}

# Sign-in page kinds (see _PAGE_STATE_JS) that only the user can get past.
_NEEDS_USER = frozenset({"password_needed", "identity_needed", "accounts", "confirm"})
_CLICK_NOTES: dict[str, str] = {
    "identity": "clicked Next (the email was already filled in)",
    "password": "clicked Sign in (Chrome filled in the saved password)",
    "kmsi": 'answered Yes to "Stay signed in?"',
    "account": "picked the only account offered",
    "entry": "clicked the portal's sign-in button",
}

# Classifies the current page. On a sign-in host it also finds the one safe button to click,
# if any. Called with {hosts, buttons, tiles, account}; returns a JSON string.
_PAGE_STATE_JS = r"""
(cfg) => {
  const visible = (el) => {
    // Microsoft keeps a tiny transparent password box beside the email field for password managers.
    if (!el || el.closest('.moveOffScreen')) return false;
    const box = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    return box.width >= 16 && box.height >= 8 && style.visibility !== 'hidden' && style.display !== 'none' &&
      parseFloat(style.opacity || '1') > 0.05 && box.right > 0 && box.bottom > 0 && box.left < window.innerWidth;
  };
  const label = (el) => (((el.tagName === 'INPUT' ? el.value : el.innerText) || el.getAttribute('aria-label') || '')
    .replace(/\s+/g, ' ').trim());
  const enabled = (el) => !el.disabled && el.getAttribute('aria-disabled') !== 'true';
  const autofilled = (el) => [':autofill', ':-webkit-autofill'].some((pseudo) => {
    try { return el.matches(pseudo); } catch (error) { return false; }
  });
  const query = (selector) => {  // CSS, plus Playwright-style :has-text("...")
    const match = selector.match(/^(.*?):has-text\((["'])(.*)\2\)\s*$/);
    let nodes;
    try {
      nodes = [...document.querySelectorAll(match ? (match[1].trim() || '*') : selector)];
    } catch (error) {
      return [];
    }
    if (!match) return nodes;
    const needle = match[3].toLowerCase();
    return nodes.filter((el) => label(el).toLowerCase().includes(needle));
  };
  const shown = (selector) => query(selector).filter(visible);
  const point = (el) => {
    el.scrollIntoView({block: 'center', inline: 'center'});
    const box = el.getBoundingClientRect();
    return {x: box.left + box.width / 2, y: box.top + box.height / 2};
  };
  const button = (labels) => {
    for (const selector of cfg.buttons) {
      const found = shown(selector).find((el) => enabled(el) && labels.includes(label(el).toLowerCase()));
      if (found) return found;
    }
    return null;
  };

  const host = location.hostname.toLowerCase();
  const state = {
    url: location.href,
    title: document.title,
    ready: document.readyState,
    password: shown('input[type="password"]').length > 0,
    signIn: cfg.hosts.some((known) => host === known || host.endsWith('.' + known)),
    kind: 'other',
    label: '',
    detail: '',
    click: null,
  };
  if (!state.signIn) {
    // Some portals have a landing page with a button that starts the sign-in.
    let chosen = null;
    for (const sel of (cfg.entry || [])) {
      const matches = shown(sel).filter(enabled);
      if (matches.length) { chosen = matches[0]; break; }
    }
    if (chosen) { state.kind = 'entry'; state.label = label(chosen); state.click = point(chosen); }
    return JSON.stringify(state);
  }

  const offer = (kind, el, name) => {
    state.kind = kind;
    if (el) {
      state.label = name || label(el);
      state.click = point(el);
    }
  };
  const text = document.body ? document.body.innerText : '';
  const error = text.match(/AADSTS\d+[^\n]*/) || text.match(/Sorry, but we['’]re having trouble signing you in[^\n]*/i);
  const rejected = shown('#passwordError, #usernameError, #idTD_Error').map((el) => el.innerText.trim()).find(Boolean) ||
    shown('[aria-live="assertive"], [role="alert"]').map((el) => el.innerText.trim())
      .find((message) => /wrong|incorrect|couldn['’]t find|doesn['’]t exist/i.test(message)) || '';
  const verify = shown('#idDiv_SAOTCAS_Title, #idDiv_SAOTCS_Title, #idDiv_SAOTCC_Title, #idTxtBx_SAOTCC_OTC, ' +
      '#idRichContext_DisplaySign').length > 0 ||
    /approve sign[ -]in request|verify your identity|enter code|enter the number|we (sent|texted)|authenticator app|more information required|help us protect your account|2-step verification|verify it['’]s you/i
      .test(text);
  const password = shown('input[type="password"]')[0] || null;
  const identity = shown('input[type="email"], input[name="loginfmt"], input#identifierId, input[name="identifier"]')[0] || null;
  let tiles = [];
  for (const selector of cfg.tiles) {
    tiles = shown(selector).filter((el) => !/use another account|add (another )?account|sign in with another/i.test(label(el)));
    if (tiles.length) break;
  }
  if (tiles.length > 1 && cfg.account) {
    const preferred = tiles.filter((el) => label(el).toLowerCase().includes(cfg.account));
    if (preferred.length === 1) tiles = preferred;
  }

  if (error) {
    state.kind = 'error';
    state.detail = error[0].trim().slice(0, 300);
  } else if (rejected && (password || identity)) {
    state.kind = 'rejected';
    state.detail = rejected.slice(0, 300);
  } else if (verify) {
    state.kind = 'verify';
  } else if (/stay signed in\?/i.test(text) || shown('#KmsiCheckboxField, #KmsiDescription').length) {
    offer('kmsi', button(['yes']));
  } else if (tiles.length === 1) {
    offer('account', tiles[0], 'the only account');
  } else if (tiles.length > 1) {
    state.kind = 'accounts';
  } else if (password) {
    if (autofilled(password)) offer('password', button(['sign in', 'next']));
    else state.kind = 'password_needed';
  } else if (identity) {
    if (autofilled(identity) || identity.value.trim()) offer('identity', button(['next']));
    else state.kind = 'identity_needed';
  } else {
    const primary = shown('#idSIButton9, button[type="submit"], input[type="submit"]').find(enabled);
    if (primary) {
      state.kind = 'confirm';  // e.g. "Permissions requested ... Accept": never clicked for the user
      state.label = label(primary);
    }
  }
  return JSON.stringify(state);
}
"""


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def _provider(url: str) -> str:
    return "Google" if _host(url).endswith("google.com") else "Microsoft"


def _short_url(url: str) -> str:
    """Host and path only: sign-in URLs carry long one-time tokens in their query."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    return f"{parsed.hostname or ''}{parsed.path or ''}" if parsed.hostname else ""


@lru_cache(maxsize=64)
def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in keyword.split()]
    return re.compile(r"\b" + r"\s*".join(words) + r"\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Portal:
    """One portal that tasks can be routed to."""

    key: str
    name: str
    url: str
    hosts: tuple[str, ...]  # where the portal itself is served; the first is the URL's own host
    login_paths: tuple[str, ...] = ()  # paths on those hosts that are still part of signing in
    keywords: tuple[str, ...] = ()
    entry_selectors: tuple[str, ...] = ()  # buttons to click on the portal's own landing page to begin sign-in

    def owns(self, url: str) -> bool:
        """True when ``url`` is served by this portal (any page, sign-in steps included)."""
        return _host(url) in self.hosts

    def is_home(self, url: str) -> bool:
        """True once ``url`` is the portal itself rather than a step of its sign-in."""
        if not self.owns(url):
            return False
        path = (urlparse(url).path or "/").lower()
        return not any(path.startswith(prefix) for prefix in self.login_paths)

    @property
    def domains(self) -> tuple[str, ...]:
        """Registrable domains of the portal's hosts, e.g. ``office.com``."""
        return tuple(dict.fromkeys(".".join(host.split(".")[-2:]) for host in self.hosts))


@dataclass(frozen=True, slots=True)
class SignInResult:
    """Where driving a tab through a sign-in ended up."""

    status: SignInStatus
    service: str  # what was being opened, e.g. "Outlook"
    url: str  # where the tab is now
    page_title: str
    detail: str  # what went wrong, written for the user ("" when ready)
    clicks: tuple[str, ...]  # sign-in page kinds Jarvis clicked through, in order
    elapsed_s: float

    @property
    def ok(self) -> bool:
        return self.status == "ready"

    @property
    def headline(self) -> str:
        """Title for the terminal and the Discord embed when it did not work."""
        if self.status == "login_required":
            return f"🔒 {self.service} Sign-in Required"
        return f"❌ {self.service} Did Not Load"


@dataclass(frozen=True, slots=True)
class PortalVisit:
    """A portal that :meth:`PortalNavigator.open` opened in a tab of its own."""

    portal: Portal
    target_id: str
    sign_in: SignInResult


class PortalError(RuntimeError):
    """A portal could not be opened or signed in to. The message is written for the user."""

    def __init__(self, message: str, *, headline: str = "❌ Portal Error") -> None:
        super().__init__(message)
        self.headline = headline


def build_portals() -> dict[str, Portal]:
    """The portals tasks are routed to, from ``config.PORTAL_URLS`` and ``config.PORTAL_KEYWORDS``."""
    portals: dict[str, Portal] = {}
    for key, keywords in PORTAL_KEYWORDS.items():
        url = PORTAL_URLS.get(key, "")
        host = _host(url)
        if not host:
            continue
        hosts = [host, *_VENDOR_HOSTS.get(key, ())]
        portals[key] = Portal(
            key=key,
            name=PORTAL_NAMES.get(key, key.title()),
            url=url,
            hosts=tuple(dict.fromkeys(hosts)),
            login_paths=_LOGIN_PATHS.get(key, ()),
            keywords=tuple(keywords),
            entry_selectors=PORTAL_ENTRY_SELECTORS.get(key, ()),
        )
    return portals


PORTALS: dict[str, Portal] = build_portals()


def match_portals(instruction: str, portals: Mapping[str, Portal] | None = None) -> list[Portal]:
    """Portals named in ``instruction`` (whole words, any case), in the order they are first mentioned."""
    mentions: list[tuple[int, Portal]] = []
    for portal in (PORTALS if portals is None else portals).values():
        positions = [
            match.start() for keyword in portal.keywords if (match := _keyword_pattern(keyword).search(instruction))
        ]
        if positions:
            mentions.append((min(positions), portal))
    return [portal for _, portal in sorted(mentions, key=lambda mention: mention[0])]


def is_sign_in_url(url: str, hosts: tuple[str, ...] = SSO_HOSTS) -> bool:
    """True when ``url`` is on one of the sign-in hosts."""
    host = _host(url)
    return bool(host) and any(host == known or host.endswith("." + known) for known in hosts)


class PortalNavigator:
    """Opens portals in the Jarvis Chrome and gets their sign-in pages out of the way, over CDP."""

    def __init__(
        self,
        browser_manager: BrowserManager,
        *,
        timeout_s: float = 60.0,
        approval_timeout_s: float = 120.0,
        auto_click: bool = True,
        account_hint: str = "",
        portals: Mapping[str, Portal] | None = None,
        sso_hosts: tuple[str, ...] = SSO_HOSTS,
    ) -> None:
        """
        Args:
            browser_manager: Provides the CDP endpoint.
            timeout_s: How long a portal may take to load, sign-in included.
            approval_timeout_s: Extra time while Microsoft waits for the user to approve the
                sign-in on their phone.
            auto_click: Whether Jarvis may click the safe sign-in confirmations at all.
            account_hint: Part of the account to pick when "Pick an account" lists several.
            portals: Portals to route to (default: :data:`PORTALS`).
            sso_hosts: Sign-in hosts on which clicking is allowed (default: ``config.SSO_HOSTS``).
        """
        self._browser = browser_manager
        self._timeout_s = timeout_s
        self._approval_timeout_s = approval_timeout_s
        self._auto_click = auto_click
        self._sso_hosts = tuple(host.lower() for host in sso_hosts)
        self.portals: dict[str, Portal] = dict(PORTALS if portals is None else portals)
        self._base_config: dict[str, Any] = {
            "hosts": self._sso_hosts,
            "buttons": SSO_CLICK_SELECTORS,
            "tiles": SSO_ACCOUNT_TILE_SELECTORS,
            "account": account_hint.strip().lower(),
        }

    def match(self, instruction: str) -> list[Portal]:
        """Portals named in ``instruction``, first mention first."""
        return match_portals(instruction, self.portals)

    def portal_for(self, url: str) -> Portal | None:
        """The portal that serves ``url``, if any."""
        return next((portal for portal in self.portals.values() if portal.owns(url)), None)

    def is_sign_in_page(self, url: str) -> bool:
        return is_sign_in_url(url, self._sso_hosts)

    def sign_in_target(self, url: str, *, came_from: Iterable[str] = ()) -> Portal | None:
        """The portal that a sign-in page at ``url`` returns to, or ``None``.

        The page's ``redirect_uri`` decides. Pages later in the flow ("Enter password",
        "Stay signed in?") no longer carry one; for those the portal the agent came from
        counts instead (``came_from``: its previous page and any address it navigated to).
        Jarvis only finishes sign-ins that one of the portals started, so a site that sends
        the agent to a Microsoft sign-in for itself never gets the user's account.
        """
        if not self.is_sign_in_page(url):
            return None
        try:
            query = parse_qs(urlparse(url).query)
        except ValueError:
            return None
        returns = [_host(value) for name in ("redirect_uri", "wreply") for value in query.get(name, [])]
        if returns:
            return next((portal for host in returns if (portal := self._portal_for_domain(host))), None)
        return next((portal for address in came_from if (portal := self.portal_for(address))), None)

    def _portal_for_domain(self, host: str) -> Portal | None:
        if not host:
            return None
        for portal in self.portals.values():
            if any(host == domain or host.endswith("." + domain) for domain in portal.domains):
                return portal
        return None

    async def open(
        self,
        portal: Portal,
        url: str | None = None,
        *,
        on_progress: ProgressCallback | None = None,
        on_notice: NoticeCallback | None = None,
    ) -> PortalVisit:
        """Open ``portal`` (or ``url`` on it) in a new tab and wait until it has loaded, signing in on the way.

        Args:
            on_progress: Receives short status lines ("opening Outlook", "Microsoft sign-in: ...").
            on_notice: Receives ``(title, message)`` when the user has to act, e.g. approve on the phone.

        Raises:
            PortalError: Chrome is not answering on the debug port.
        """
        address = url or portal.url
        _progress(on_progress, f"opening {portal.name}")
        async with self._client() as client:
            created = await client.send_raw("Target.createTarget", {"url": "about:blank"})
            target_id = str(created["targetId"])
            async with _attached(client, target_id) as session_id:
                await client.send_raw("Target.activateTarget", {"targetId": target_id})
                started = time.monotonic()
                navigation = await client.send_raw("Page.navigate", {"url": address}, session_id=session_id)
                if navigation.get("errorText"):
                    detail = f"Could not open {portal.name} at {address} ({navigation['errorText']}). Check the internet connection."
                    result = SignInResult("error", portal.name, address, "", detail, (), time.monotonic() - started)
                else:
                    result = await self._drive(
                        client,
                        session_id,
                        arrived=portal.is_home,
                        service=portal.name,
                        started=started,
                        on_progress=on_progress,
                        on_notice=on_notice,
                        entry_selectors=portal.entry_selectors,
                    )
        return PortalVisit(portal=portal, target_id=target_id, sign_in=result)

    async def resolve(
        self,
        target_id: str,
        *,
        service: str,
        on_progress: ProgressCallback | None = None,
        on_notice: NoticeCallback | None = None,
    ) -> SignInResult:
        """Get an existing tab past the sign-in pages it is on (used when the agent lands on one)."""
        async with self._client() as client, _attached(client, target_id) as session_id:
            return await self._drive(
                client,
                session_id,
                arrived=lambda url: not self.is_sign_in_page(url),
                service=service,
                started=time.monotonic(),
                on_progress=on_progress,
                on_notice=on_notice,
            )

    async def capture(self, target_id: str, path: Path = STUCK_SNAPSHOT_PATH) -> Path | None:
        """Save a PNG of the tab's visible area to ``path``. Returns ``None`` if that failed."""
        try:
            async with self._client() as client, _attached(client, target_id) as session_id:
                shot = await asyncio.wait_for(
                    client.send_raw("Page.captureScreenshot", {"format": "png"}, session_id=session_id),
                    timeout=_SCREENSHOT_TIMEOUT_S,
                )
            _write_file(path, base64.b64decode(shot["data"]))
        except Exception:  # a debugging aid must never break the task
            logger.debug("Viewport snapshot failed", exc_info=True)
            return None
        return path

    # ------------------------------------------------------------------ internals

    async def _drive(
        self,
        client: CDPClient,
        session_id: str,
        *,
        arrived: Callable[[str], bool],
        service: str,
        started: float,
        on_progress: ProgressCallback | None,
        on_notice: NoticeCallback | None,
        entry_selectors: Sequence[str] = (),
    ) -> SignInResult:
        """Poll the tab until ``arrived(url)`` holds on a settled page, clicking safe sign-in steps on the way."""
        deadline = started + self._timeout_s
        clicks: list[str] = []
        last_click = 0.0
        entry_deadline = 0.0  # set once the portal's entry button is clicked; bounds the handoff wait
        settled = blocked = 0
        last_url = ""
        approval_noted = False
        state: dict[str, Any] = {}

        def finish(status: SignInStatus, detail: str = "") -> SignInResult:
            return SignInResult(
                status=status,
                service=service,
                url=str(state.get("url", "")),
                page_title=str(state.get("title", "")),
                detail=detail,
                clicks=tuple(clicks),
                elapsed_s=time.monotonic() - started,
            )

        while True:
            await asyncio.sleep(_POLL_S)
            current = await self._state(client, session_id, entry_selectors)
            if current is not None:
                state = current
                url = str(state.get("url", ""))
                if arrived(url) and state.get("ready") == "complete" and not state.get("password"):
                    settled = settled + 1 if url == last_url else 1
                    if settled >= _SETTLED_POLLS:
                        return finish("ready")
                else:
                    settled = 0
                last_url = url

                # "entry" (a portal landing-page button) is valid off a sign-in host; the other
                # kinds are only set by the page script while actually on a sign-in host.
                kind = str(state.get("kind", "other")) if (state.get("signIn") or state.get("kind") == "entry") else "other"
                provider = _provider(url)
                if kind == "error":
                    return finish("error", f"{provider} reported a sign-in error for {service}: {state.get('detail')}")
                if kind == "rejected":
                    return finish(
                        "login_required",
                        f"{provider} rejected the saved sign-in for {service} ({state.get('detail')}). Sign in yourself "
                        "in the Jarvis Chrome window. Jarvis does not try again, so the account cannot get locked.",
                    )
                if kind == "verify":
                    blocked = 0
                    if not approval_noted:
                        approval_noted = True
                        deadline = max(deadline, time.monotonic() + self._approval_timeout_s)
                        _progress(on_progress, f"waiting for you to approve the {provider} sign-in")
                        await _notice(
                            on_notice,
                            "📱 Approve the Sign-in",
                            f"{provider} wants to verify the {service} sign-in. Approve it on your phone, or finish it in "
                            f"the Jarvis Chrome window, within {self._approval_timeout_s:.0f} s.",
                        )
                elif kind in _NEEDS_USER:
                    blocked += 1
                    if blocked >= _NEEDS_USER_POLLS:
                        return finish("login_required", _needs_user_message(kind, provider, service, str(state.get("label", ""))))
                elif state.get("click"):
                    blocked = 0
                    label = str(state.get("label") or kind)
                    if not self._auto_click:
                        return finish(
                            "login_required",
                            f"{service} is waiting for a click on {provider}'s sign-in page ({label}), but automatic "
                            "sign-in clicks are off (JARVIS_SSO_AUTOCLICK=false). Finish the sign-in in the Jarvis Chrome window.",
                        )
                    if kind == "entry":
                        # Click the portal's own entry button at most once, then
                        # wait for the handoff. It may go to Microsoft OR straight back to an already-
                        # authenticated portal page - that case settles as ready at the
                        # top of the loop, so only give up if it is STILL on the entry page after a grace
                        # window (prevents the SSO race that aborted mid-redirect).
                        if "entry" in clicks:
                            if time.monotonic() >= entry_deadline:
                                return finish(
                                    "login_required",
                                    f"{service} did not hand off after Jarvis clicked “{label}” (it stayed on "
                                    f"{service}'s own login page). Sign in once in the Jarvis Chrome window, then try again.",
                                )
                            continue  # redirect may still be in flight; keep polling without re-clicking
                        if time.monotonic() - last_click >= _CLICK_SETTLE_S:
                            await _click(client, session_id, state["click"])
                            last_click = time.monotonic()
                            clicks.append("entry")
                            entry_deadline = time.monotonic() + _ENTRY_HANDOFF_S
                            note = _CLICK_NOTES.get("entry", f"clicked {label}")
                            logger.info("%s: %s.", service, note)
                            _progress(on_progress, f"{service}: {note}")
                        continue
                    if clicks.count(kind) >= _MAX_CLICKS_PER_KIND or len(clicks) >= _MAX_CLICKS:
                        return finish(
                            "login_required",
                            f"The {provider} sign-in for {service} is not moving on (Jarvis already clicked {label}). "
                            "Finish it in the Jarvis Chrome window.",
                        )
                    if time.monotonic() - last_click >= _CLICK_SETTLE_S:
                        await _click(client, session_id, state["click"])
                        last_click = time.monotonic()
                        clicks.append(kind)
                        note = _CLICK_NOTES.get(kind, f"clicked {label}")
                        logger.info("%s sign-in for %s: %s.", provider, service, note)
                        _progress(on_progress, f"{provider} sign-in: {note}")
                else:
                    blocked = 0

            if time.monotonic() >= deadline:
                if state.get("kind") == "verify" and state.get("signIn"):
                    return finish(
                        "login_required",
                        f"{_provider(str(state.get('url', '')))} asked you to verify the {service} sign-in (a phone "
                        f"approval or a code), and it was not finished within {self._approval_timeout_s:.0f} s.",
                    )
                where = _short_url(str(state.get("url", ""))) or "a blank page"
                return finish("timeout", f"{service} did not finish loading within {self._timeout_s:.0f} s (still on {where}).")

    async def _state(self, client: CDPClient, session_id: str, entry: Sequence[str] = ()) -> dict[str, Any] | None:
        config = json.dumps({**self._base_config, "entry": list(entry)})
        expression = f"({_PAGE_STATE_JS})({config})"
        try:
            result = await asyncio.wait_for(
                client.send_raw("Runtime.evaluate", {"expression": expression, "returnByValue": True}, session_id=session_id),
                timeout=_EVALUATE_TIMEOUT_S,
            )
        except (RuntimeError, TimeoutError):  # between two documents there is no execution context
            return None
        if result.get("exceptionDetails"):
            return None
        raw = (result.get("result") or {}).get("value")
        if not isinstance(raw, str):
            return None
        try:
            state = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return state if isinstance(state, dict) else None

    @contextlib.asynccontextmanager
    async def _client(self) -> AsyncIterator[CDPClient]:
        version = await self._browser.probe()
        if version is None:
            raise PortalError(f"Chrome is not answering on {self._browser.cdp_url}.", headline="❌ Chrome Not Reachable")
        async with CDPClient(str(version["webSocketDebuggerUrl"])) as client:
            yield client


@contextlib.asynccontextmanager
async def _attached(client: CDPClient, target_id: str) -> AsyncIterator[str]:
    attached = await client.send_raw("Target.attachToTarget", {"targetId": target_id, "flatten": True})
    session_id = str(attached["sessionId"])
    try:
        yield session_id
    finally:
        with contextlib.suppress(Exception):
            await client.send_raw("Target.detachFromTarget", {"sessionId": session_id})


async def _click(client: CDPClient, session_id: str, point: Mapping[str, Any]) -> None:
    """A real (trusted) mouse click, which also counts as the user gesture Chrome's autofill waits for."""
    x, y = float(point["x"]), float(point["y"])
    await client.send_raw("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}, session_id=session_id)
    for event in ("mousePressed", "mouseReleased"):
        await client.send_raw(
            "Input.dispatchMouseEvent",
            {"type": event, "x": x, "y": y, "button": "left", "clickCount": 1},
            session_id=session_id,
        )


def _needs_user_message(kind: str, provider: str, service: str, label: str) -> str:
    if kind == "password_needed":
        return (
            f"{provider} is asking for the password to open {service}, and Chrome did not fill it in. Open the "
            'Jarvis Chrome window, sign in once (let Chrome save the password and answer Yes to "Stay signed in?"), '
            "then run the task again."
        )
    if kind == "identity_needed":
        return (
            f"{provider} is asking which email address to use for {service}. Open the Jarvis Chrome window and sign "
            "in once, then run the task again."
        )
    if kind == "accounts":
        return (
            f"{provider} is asking which account to use for {service}. Pick it in the Jarvis Chrome window, or put "
            "part of the right email address in JARVIS_SSO_ACCOUNT in .env, then run the task again."
        )
    return (
        f"{provider} wants a confirmation before {service} opens ({label or 'a button Jarvis does not click'}). "
        "Jarvis never accepts requests like that for you; check the Jarvis Chrome window."
    )


def _progress(callback: ProgressCallback | None, detail: str) -> None:
    if callback is None:
        return
    try:
        callback(detail)
    except Exception:  # status display only
        logger.debug("Progress callback failed", exc_info=True)


async def _notice(callback: NoticeCallback | None, title: str, message: str) -> None:
    if callback is None:
        logger.warning("%s", message)
        return
    try:
        await callback(title, message)
    except Exception:
        logger.debug("Notice callback failed", exc_info=True)


def _write_file(path: Path, data: bytes) -> None:
    """Replace ``path`` in one step, so a viewer never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    try:
        os.replace(temporary, path)
    except PermissionError:  # the old file is open in a viewer that locks it
        temporary.unlink(missing_ok=True)
        path.write_bytes(data)


# --------------------------------------------------------------------------- python -m core.portals


async def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s [%(name)s] %(message)s")
    logging.getLogger("cdp_use").setLevel(logging.WARNING)
    if len(argv) != 1 or argv[0].lower() not in PORTALS:
        print(f"Usage: python -m core.portals <{'|'.join(PORTALS)}>")
        return 2
    try:
        settings = get_settings()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    portal = PORTALS[argv[0].lower()]
    browser = BrowserManager(settings)
    navigator = PortalNavigator(
        browser,
        timeout_s=settings.portal_timeout,
        approval_timeout_s=settings.sso_approval_timeout,
        auto_click=settings.sso_autoclick,
        account_hint=settings.sso_account,
    )
    try:
        await browser.ensure_running()
        visit = await navigator.open(portal, on_progress=lambda detail: logger.info("%s", detail))
    except (BrowserLaunchError, PortalError) as exc:
        logger.error("%s", exc)
        return 1
    result = visit.sign_in
    if result.ok:
        clicks = f", after {len(result.clicks)} sign-in click(s)" if result.clicks else ""
        logger.info("%s is ready at %s (%.1f s%s).", portal.name, _short_url(result.url), result.elapsed_s, clicks)
        return 0
    logger.error("%s: %s", result.headline, result.detail)
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
