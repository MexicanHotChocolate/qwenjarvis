"""Professional email suite for Microsoft Outlook Web (outlook.office.com/mail).

Two workflows, both running in the signed-in Jarvis Chrome over CDP:

* **Smart triage** (:meth:`EmailSuite.triage`) - opens Outlook (through the portal sign-in),
  reads the unread messages, filters out newsletters and obvious bulk/spam, and distils the
  rest into a short high-priority digest for the CLI and Discord.

* **Safe composer** (:meth:`EmailSuite.compose`) - stages a reply or new message: it runs the
  draft past Gemini for a tone/clarity/etiquette check, pre-fills the recipient, subject and
  body into Outlook, and leaves it as a draft with a preview for the user.

**Send interlock (the core safety rule of this module).** ``compose`` never sends. The only
method that clicks Outlook's Send button is :meth:`EmailSuite.confirm_send`, and it refuses
unless a draft is staged. Nothing in the agent loop or the local model can reach it - sending
happens only when the user types ``approve send`` (CLI or Discord). ``confirm_send`` drives
Chrome deterministically - Outlook, New mail, type To/Subject/Body, read them back, Send - and
reports "Sent" only after Outlook closes the composer without an error. ``discard_draft`` throws
the staged message away.

The Outlook DOM is not a stable contract, so the scraping and field-filling selectors here are
best-effort and may need tuning against a specific tenant; every failure is reported, never
silently guessed around. The send interlock and the staging/preview flow do not depend on any
fragile selector.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from core.browser_controls import BrowserControlError, cdp_page
from core.gemini_bridge import GeminiError, GeminiLoginRequired
from core.sanitizer import chunk_text, clip, sanitize_output

if TYPE_CHECKING:
    from core.browser_controls import CDPPage
    from core.browser_manager import BrowserManager
    from core.gemini_bridge import GeminiBridge
    from core.portals import Portal, PortalNavigator

logger = logging.getLogger("jarvis.email")

OUTLOOK_MAIL_URL = "https://outlook.office.com/mail/"
# Outlook's compose deeplink pre-fills these query fields natively, which is far more robust
# than typing into the composer's contenteditable regions.
COMPOSE_URL = "https://outlook.office.com/mail/deeplink/compose"
MAX_UNREAD = 20
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

Category = str  # "important" | "newsletter" | "spam"

# Sender/subject signals of bulk mail. Deliberately conservative: anything not clearly bulk
# stays "important", so triage never hides a real message (it only de-prioritises noise).
_BULK_SENDER_HINTS = (
    "noreply", "no-reply", "no_reply", "donotreply", "do-not-reply", "newsletter", "mailer",
    "notifications", "notification", "updates", "marketing", "news@", "info@", "hello@",
    "team@", "support@", "automated", "auto-confirm", "bounce", "mailchimp", "substack",
    "sendgrid", "campaign",
)
_BULK_SUBJECT_HINTS = (
    "unsubscribe", "newsletter", "% off", "sale", "deal", "deals", "promo", "coupon",
    "digest", "weekly update", "new arrivals", "limited time", "flash sale", "webinar",
    "survey", "don't miss", "act now", "verify your email", "order confirmation", "receipt",
)
_SPAM_SUBJECT_HINTS = (
    "you won", "congratulations you", "claim your prize", "crypto", "bitcoin giveaway",
    "viagra", "hot singles", "wire transfer", "nigerian prince", "gift card winner",
)
# College / university recruitment marketing the user does not want surfaced (named in the spec).
_COLLEGE_SPAM_HINTS = (
    "university of", "college of", "admission", "admissions", "apply now", "common app",
    "scholarship", "enroll", "visit campus", "open house", "financial aid", "undergraduate",
    "request info", "your future starts", "discover ", "viewbook", "recruit",
)

# The strict triage protocol injected into the visual agent (and documenting the deterministic path).
# It enforces IT-warning stripping and a synthesized Sender - Subject - Summary format (the visual
# agent previously copy-pasted raw previews including IT "CAUTION:" banners).
OUTLOOK_TRIAGE_RULES = (
    "[OUTLOOK TRIAGE RULES]: Read the inbox. IGNORE all IT/security warning banners (e.g. \"CAUTION: This "
    "email originated from outside the organization...\") - never include them in your output. An email is "
    "ONLY \"Important\" if: (1) it is new mail received today; (2) the sender is a trusted domain or a "
    "saved contact; (3) the sender is family; or (4) the subject/body mentions the user by name. Ignore "
    "college/university recruitment marketing. For EVERY important email you MUST output exactly "
    "this format, and nothing else:\n"
    "• **Sender Name/Email** - [Subject]\n"
    "  Summary: [write a custom one-sentence summary of the content - DO NOT copy-paste the raw preview text]\n"
    "If there are no important emails, say clearly that there are no important emails today."
)

_SENDER_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# IT security banner that must never leak into a summary.
_IT_WARNING_RE = re.compile(
    r"\bcaution:?\s*this (?:e-?mail|message) (?:originated|was sent) from (?:outside|an external)[^.\n]*\.?",
    re.IGNORECASE,
)
# Webdings / private-use glyphs, variation selectors and the replacement char that OWA avatars emit.
_GARBAGE_RE = re.compile(r"[-︀-️￼�]")
# A leading avatar monogram OWA prepends to rows, e.g. "SR - DMV APT" / "LR – Lunch".
_AVATAR_RE = re.compile(r"^\s*[A-Z]{1,3}\s*[-–—]\s+")


def _sanitize_scrap(text: str) -> str:
    """Strip Webdings/avatar glyphs and a leading 2-3 letter avatar monogram from scraped OWA text."""
    cleaned = _GARBAGE_RE.sub("", text or "")
    cleaned = _AVATAR_RE.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()

# Outlook message list -> structured rows. OWA renders messages as role="option" items with a
# rich aria-label; the fallback reads visible text. Returns a JSON array.
_SCRAPE_INBOX_JS = r"""
(() => {
  const rows = [];
  const options = document.querySelectorAll('div[role="option"], div[role="listitem"][aria-label]');
  options.forEach((el) => {
    const aria = (el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
    // Keep line breaks: OWA renders sender / time / subject / preview as separate elements,
    // so innerText is newline-separated and _parse_fields can split it into fields.
    const text = (el.innerText || '').replace(/[ \t]+/g, ' ').replace(/\n{2,}/g, '\n').trim();
    if (!aria && !text) return;
    const unread = /unread/i.test(aria) ||
      !!el.querySelector('[aria-label*="Unread" i], [title*="Unread" i], .unread, [data-is-read="false"]');
    rows.push({aria: aria.slice(0, 400), text: text.slice(0, 400), unread});
  });
  return JSON.stringify(rows.slice(0, 80));
})()
"""

# Reads the compose fields back so compose() can confirm the deeplink pre-fill landed.
_READ_COMPOSE_JS = r"""
(() => {
  const val = (selectors) => {
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el) return ((el.value !== undefined ? el.value : el.innerText) || '').trim();
    }
    return null;
  };
  return JSON.stringify({
    to: val(['[aria-label*="To" i] input', 'input[aria-label*="To" i]', 'div[aria-label*="To" i][role="textbox"]',
      '[data-testid="ToRecipientWell"]']),
    subject: val(['input[aria-label*="Subject" i]', '[aria-label*="Subject" i] input', 'input[placeholder*="Subject" i]']),
    body: val(['div[aria-label*="Message body" i]', 'div[aria-label*="Message" i][role="textbox"]',
      'div[contenteditable="true"][role="textbox"]']),
  });
})()
"""

# Candidate Send controls, tried in order by safe_click_with_retry. The interlock, not these,
# is what keeps sending manual: this list is only ever used from confirm_send(). EXACT matches only:
# the old list ended in button:has-text("Send"), a substring match that also hits "Send feedback" or
# "Resend", and a dispatched click was reported as "Sent" without checking that anything was sent.
_SEND_SELECTORS = (
    'button[aria-label="Send" i]',
    'div[aria-label="Send" i][role="button"]',
    'button[title="Send" i]',
    'button[title^="Send (" i]',  # "Send (Ctrl+Enter)"
    '[data-testid="ComposeSendButton"]',
    'button:text-is("Send")',
)
# Outlook's "New mail" control (the label varies by build).
_NEW_MAIL_SELECTORS = (
    'button[aria-label="New mail" i]',
    'button[aria-label="New email" i]',
    'button[aria-label="New message" i]',
    'div[role="button"][aria-label="New mail" i]',
    'button:text-is("New mail")',
    'button:text-is("New email")',
    'button:text-is("New message")',
)
# Composer fields, most specific first. Exact/prefix labels only: a loose *="To" also matches the
# message body ("... press Alt+F10 to exit").
_TO_FIELD_SELECTORS = (
    'div[role="textbox"][aria-label="To" i]',
    'div[contenteditable="true"][aria-label="To" i]',
    'input[aria-label="To" i]',
    '[aria-label="To" i] input',
    'div[role="textbox"][aria-label^="To " i]',  # "To recipients"
    'input[aria-label^="To " i]',
)
_SUBJECT_FIELD_SELECTORS = (
    'input[aria-label="Add a subject" i]',
    'input[placeholder="Add a subject" i]',
    'input[aria-label^="Subject" i]',
    'input[placeholder*="subject" i]',
    'input[aria-label*="subject" i]',
)
_BODY_FIELD_SELECTORS = (
    'div[role="textbox"][aria-label^="Message body" i]',
    'div[contenteditable="true"][aria-label^="Message body" i]',
    'div[contenteditable="true"][aria-label*="message body" i]',
    'div[contenteditable="true"][aria-label*="body" i]',
)
_COMPOSER_FIELDS = {"to": list(_TO_FIELD_SELECTORS), "subject": list(_SUBJECT_FIELD_SELECTORS),
                    "body": list(_BODY_FIELD_SELECTORS), "send": list(_SEND_SELECTORS)}

# Focus the first visible field matching any selector and put the caret where typing should go:
# inputs are fully selected (typing replaces them), rich-text fields get the caret at the start.
_FOCUS_FIELD_JS = r"""
(selectors) => {
  const vis = (el) => { const b = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return b.width > 0 && b.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  for (const sel of selectors) {
    let nodes; try { nodes = [...document.querySelectorAll(sel)]; } catch (e) { continue; }
    const el = nodes.find(vis);
    if (!el) continue;
    el.scrollIntoView({block: 'center'});
    el.focus();
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') { el.select(); }
    else if (el.isContentEditable) {
      const range = document.createRange(); range.selectNodeContents(el); range.collapse(true);
      const sel2 = window.getSelection(); sel2.removeAllRanges(); sel2.addRange(range);
    }
    return sel;
  }
  return null;
}
"""

# What the composer currently shows: the To well (including resolved recipient pills, whose label or
# title holds the address), subject, body, whether Send is visible, and any visible send error.
_COMPOSER_STATE_JS = r"""
(sets) => {
  const vis = (el) => { const b = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return b.width > 0 && b.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const label = (el) => ((el.innerText || el.value || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim());
  const find = (sels) => {
    for (const sel of sels) {
      const m = sel.match(/^(.*?):(has-text|text-is)\((["'])(.*)\3\)\s*$/);
      let nodes; try { nodes = [...document.querySelectorAll(m ? (m[1].trim() || '*') : sel)]; } catch (e) { continue; }
      if (m) { const n = m[4].toLowerCase(); nodes = nodes.filter((el) => m[2] === 'text-is' ? label(el).toLowerCase() === n : label(el).toLowerCase().includes(n)); }
      const el = nodes.find(vis);
      if (el) return el;
    }
    return null;
  };
  const value = (el) => !el ? '' : ((el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') ? el.value : el.innerText) || '';
  const to = find(sets.to), subject = find(sets.subject), body = find(sets.body), send = find(sets.send);
  let toText = value(to);
  if (to) {
    const well = (to.parentElement && to.parentElement.parentElement) || to.parentElement || to;
    toText += ' ' + (well.innerText || '');
    well.querySelectorAll('[title], [aria-label]').forEach((el) => {
      toText += ' ' + (el.getAttribute('title') || '') + ' ' + (el.getAttribute('aria-label') || '');
    });
  }
  const errorRe = /must have at least one recipient|check the names|couldn'?t (?:be )?sen[dt]|could not (?:be )?sen[dt]|unable to send|wasn'?t sent|not sent|didn'?t send|invalid (?:recipient|address)|(?:recipient|address).{0,40}(?:not|couldn'?t) be (?:found|resolved)/i;
  let error = '';
  for (const el of document.querySelectorAll('[role="alertdialog"], [role="dialog"], [role="alert"], [class*="MessageBar" i], [class*="error" i]')) {
    const text = (el.innerText || '').replace(/\s+/g, ' ').trim();
    if (vis(el) && errorRe.test(text)) { error = text.slice(0, 200); break; }
  }
  return JSON.stringify({
    composer: !!(subject || body), to: toText.replace(/\s+/g, ' ').trim().slice(0, 600),
    subject: value(subject).trim(), body: value(body).trim().slice(0, 4000), send: !!send, error,
  });
}
"""
_COMPOSER_WAIT_S = 15.0  # for the composer to open after New mail (or the deeplink fallback)
_SEND_CONFIRM_S = 20.0  # for Outlook to close the composer after Send (= it accepted the message)
_POLL_S = 0.5


# Signals the inbox DOM never loaded (still on the Microsoft SSO page, or OWA did not mount the
# message list): the deterministic scrape cannot run, so the caller should fall back to the
# browser-use visual agent (which can finish the sign-in and read the mailbox).
_MAILBOX_READY_JS = r"""
(() => {
  const host = location.hostname.toLowerCase();
  const signin = /login\.microsoftonline\.com|login\.microsoft\.com|login\.live\.com|login\.windows\.net/.test(host);
  const ready = !!document.querySelector(
    'div[aria-label="Message list" i], #MainModule, [data-app-section*="MessageList" i], ' +
    'div[role="listbox"] div[role="option"], div[role="option"][aria-label], div[role="listitem"][aria-label]'
  );
  return JSON.stringify({ready, signin, host});
})()
"""
# Bounded, active sign-in: ~3 short checks for the mailbox DOM to mount, and a hard cap on the
# active SSO click-through. No passive "wait-and-log" loop (that spammed 30+ lines and never acted).
_MAILBOX_ATTEMPTS = 3
_MAILBOX_PAUSE_S = 3.0
_SSO_RESOLVE_S = 12.0  # strict cap (~10s) for the active account-tile / Next click-through to resolve


class EmailError(RuntimeError):
    """An email workflow could not run. The message is written for the user."""

    def __init__(self, message: str, *, headline: str = "❌ Email Error") -> None:
        super().__init__(message)
        self.headline = headline


class InboxUnavailable(EmailError):
    """The inbox DOM never loaded (unauthenticated SSO, or OWA did not mount). Fall back to visual."""

    def __init__(self, message: str, *, headline: str = "📧 Inbox Not Ready") -> None:
        super().__init__(message, headline=headline)


@dataclass(frozen=True, slots=True)
class MailItem:
    """One message read from the Outlook list."""

    sender: str
    subject: str
    preview: str
    unread: bool
    category: Category

    @property
    def is_bulk(self) -> bool:
        return self.category in ("newsletter", "spam")


@dataclass(frozen=True, slots=True)
class TriageReport:
    """Outcome of :meth:`EmailSuite.triage`."""

    total: int
    unread: int
    important: tuple[MailItem, ...]
    filtered: tuple[MailItem, ...]
    digest: str  # optional Gemini digest of the important mail ("" if not produced)
    elapsed_s: float

    def render(self) -> str:
        """Plain-text report for the terminal - the executive briefing leads when Gemini produced one."""
        if not self.important and not self.filtered:
            return "No important emails in your inbox right now."
        if self.digest:  # executive briefing is the headline; a terse priority list follows for reference
            lines = [self.digest]
            if self.important:
                lines += ["", "Priority senders:"]
                lines += [f"  - {clip(item.sender, 40)} - {clip(item.subject, 70)}" for item in self.important]
            return "\n".join(lines)
        # No Gemini digest available: fall back to a clean list (no robotic "Inbox triage:" header).
        lines = [f"You have {len(self.important)} email(s) worth attention ({len(self.filtered)} filtered)."]
        lines += [f"  - {clip(item.sender, 40)} - {clip(item.subject, 70)}" for item in self.important]
        return "\n".join(lines)

    def summary(self) -> str:
        """Compact text for the Discord success embed / spoken briefing (executive briefing first)."""
        if not self.unread:
            return "No important emails in your inbox right now."
        if self.digest:
            return self.digest
        parts = [f"You have {len(self.important)} priority email(s):"]
        parts += [f"- {clip(item.sender, 40)}: {clip(item.subject, 80)}" for item in self.important[:8]]
        return "\n".join(parts)


@dataclass(frozen=True, slots=True)
class StagedDraft:
    """A composed message staged in Outlook, awaiting the user's explicit ``approve send``."""

    to: str
    subject: str
    body: str
    tone_notes: str
    target_id: str
    staged_at: float = field(default_factory=time.monotonic)  # for expiry math (monotonic clock)
    created_at: float = field(default_factory=time.time)  # wall-clock time the draft was staged
    role: str = ""  # relationship ("Father", "Contact (Accountant)") so a revision keeps the right tone
    refined: bool = False  # Gemini asked for changes and the native model rewrote the draft to satisfy them

    # Aliases so callers can read the spec's field names.
    @property
    def recipient(self) -> str:
        return self.to

    def age_s(self) -> float:
        return time.monotonic() - self.staged_at

    def is_expired(self, timeout_s: float) -> bool:
        return self.age_s() > timeout_s

    def card(self) -> str:
        """The review card shown in the terminal and Discord (never implies auto-send)."""
        bar = "━" * 28
        lines = [
            "📬 EMAIL READY FOR REVIEW",
            bar,
            f"To:       {self.to}",
            f"Subject:  {self.subject}",
            bar,
            "Content Preview:",
            self.body,
        ]
        if self.refined:
            lines += [bar, "✨ Auto-refined for tone: the draft above was rewritten to satisfy Gemini's review.",
                      f"Gemini's notes on the first draft: {self.tone_notes}"]
        elif self.tone_notes:
            lines += [bar, f"Tone check (Gemini): {self.tone_notes}"]
        lines += [
            bar,
            "Status: STAGED IN OUTLOOK (NOT SENT)",
            'To dispatch, reply: "approve send" (or click [✅ Send Email]).',
            'To cancel, reply: "cancel draft".',
        ]
        return "\n".join(lines)

    # Kept for existing callers; the card is the canonical review text.
    def preview(self) -> str:
        return self.card()


# The spec's name for a staged draft.
PendingEmail = StagedDraft


@dataclass(frozen=True, slots=True)
class ComposeResult:
    staged: bool
    draft: StagedDraft | None
    detail: str  # why staging failed, when staged is False


@dataclass(frozen=True, slots=True)
class SendResult:
    ok: bool
    detail: str


class EmailSuite:
    """Outlook triage and a send-interlocked composer, over the signed-in Jarvis Chrome."""

    def __init__(
        self,
        browser_manager: BrowserManager,
        portals: PortalNavigator,
        gemini: GeminiBridge,
        *,
        max_unread: int = MAX_UNREAD,
        mail_url: str = OUTLOOK_MAIL_URL,
        compose_url: str = COMPOSE_URL,
        staging_timeout_s: float = 600.0,
    ) -> None:
        self._browser = browser_manager
        self._portals = portals
        self._gemini = gemini
        self._max_unread = max_unread
        self._mail_url = mail_url
        self._compose_url = compose_url
        self._staging_timeout_s = staging_timeout_s
        self._outlook_portal: Portal | None = portals.portals.get("outlook")
        self._draft: StagedDraft | None = None
        # Triage context shared from the profile (family + contacts + the user's name).
        self._priority_senders: frozenset[str] = frozenset()
        self._priority_names: frozenset[str] = frozenset()
        self._important_domains: tuple[str, ...] = ()
        self._user_first: str = ""

    def set_triage_context(
        self,
        *,
        priority_senders: set[str] | None = None,
        priority_names: set[str] | None = None,
        domains: tuple[str, ...] = (),
        user_name: str = "",
    ) -> None:
        """Share who always matters (family/contact emails + names) and the user's name with triage."""
        self._priority_senders = frozenset(s.lower() for s in (priority_senders or set()))
        self._priority_names = frozenset(n.lower() for n in (priority_names or set()) if len(n) > 2)
        self._important_domains = tuple(domains)
        self._user_first = (user_name or "").strip().split()[0].lower() if user_name.strip() else ""

    @property
    def pending_draft(self) -> StagedDraft | None:
        """The draft awaiting ``approve send`` (if any)."""
        return self._draft

    @property
    def staging_timeout_s(self) -> float:
        return self._staging_timeout_s

    def drop_if_expired(self) -> StagedDraft | None:
        """Discard the staged draft if its approval window has passed; return it if so."""
        draft = self._draft
        if draft is not None and draft.is_expired(self._staging_timeout_s):
            self._draft = None
            logger.info("Staged draft to %s expired after %.0fs; discarded.", draft.to, draft.age_s())
            return draft
        return None

    # ------------------------------------------------------------------ triage

    async def triage(self) -> TriageReport:
        """Read unread Outlook mail, filter bulk, and distil the rest. Raises :class:`EmailError`."""
        started = time.monotonic()
        if self._outlook_portal is None:
            raise EmailError("Outlook is not configured as a portal.", headline="❌ Email Not Configured")
        try:
            target_id = await self._open_outlook(self._mail_url)
        except InboxUnavailable:
            raise
        except EmailError as exc:
            # Deterministic sign-in could not complete -> hand off to the visual agent (which can finish
            # the sign-in and read the mailbox), instead of hard-failing.
            raise InboxUnavailable(f"Outlook sign-in did not complete deterministically ({exc}).") from exc
        await self._ensure_signed_in(target_id)  # actively click the account tile if parked on SSO (bounded)
        try:
            async with cdp_page(self._browser, target_id) as page:
                # Explicitly await the mailbox DOM; if it never mounts (still on SSO, or OWA stalled),
                # hand off to the visual agent instead of polling passively forever.
                if not await self._await_mailbox(page):
                    raise InboxUnavailable(
                        "The Outlook mailbox did not load after an active sign-in attempt. "
                        "Handing off to the visual agent."
                    )
                await self._settle_inbox(page)
                raw = await page.evaluate(_SCRAPE_INBOX_JS)
        except BrowserControlError as exc:
            raise EmailError(f"Could not read the Outlook inbox ({exc}).") from exc
        rows = _load_rows(raw)
        items = [item for row in rows if (item := _row_to_item(row)) is not None]
        unread = [item for item in items if item.unread] or items  # if OWA hid the unread flag, fall back to all
        unread = unread[: self._max_unread]
        # Apply the strict triage rules: priority senders (family/contacts/trusted domains) and name
        # mentions to the front; drop college-recruitment marketing and other bulk.
        important = tuple(sorted((i for i in unread if self._is_important(i)), key=self._priority_score, reverse=True))
        filtered = tuple(i for i in unread if not self._is_important(i))
        digest = await self._digest(important)
        report = TriageReport(len(items), len(unread), important, filtered, digest, time.monotonic() - started)
        logger.info("Triage: %d unread, %d priority, %d filtered.", report.unread, len(important), len(filtered))
        return report

    def _is_important(self, item: MailItem) -> bool:
        """Apply the [OUTLOOK TRIAGE RULES]: priority sender / trusted domain / name-mention / new non-bulk."""
        if self._priority_match(item):
            return True
        if item.category == "spam" or self._is_college_spam(item):
            return False
        if self._user_first and self._user_first in f"{item.subject} {item.preview}".lower():
            return True
        return item.category == "important"  # unread + not bulk/college (criterion 1: new today)

    def _priority_match(self, item: MailItem) -> bool:
        email = _sender_email(item.sender)
        if email and (email in self._priority_senders or any(email.endswith("@" + d) or email.endswith("." + d) for d in self._important_domains)):
            return True
        sender_l = item.sender.lower()
        return any(name in sender_l for name in self._priority_names)

    def _priority_score(self, item: MailItem) -> int:
        email = _sender_email(item.sender)
        if email and email in self._priority_senders:
            return 3
        if self._priority_match(item):
            return 2
        if self._user_first and self._user_first in f"{item.subject} {item.preview}".lower():
            return 1
        return 0

    def _is_college_spam(self, item: MailItem) -> bool:
        blob = f"{item.sender} {item.subject} {item.preview}".lower()
        return any(hint in blob for hint in _COLLEGE_SPAM_HINTS)

    async def _probe_mailbox(self, page: CDPPage) -> dict[str, Any]:
        """One read of the mailbox/sign-in state (``{ready, signin, host}``)."""
        try:
            raw = await page.evaluate(_MAILBOX_READY_JS)
            return json.loads(raw) if isinstance(raw, str) else {}
        except (BrowserControlError, json.JSONDecodeError):
            return {}

    async def _await_mailbox(self, page: CDPPage) -> bool:
        """A short, bounded wait for the OWA message list to mount (no passive forever-loop)."""
        for attempt in range(_MAILBOX_ATTEMPTS):
            if (await self._probe_mailbox(page)).get("ready"):
                return True
            if attempt < _MAILBOX_ATTEMPTS - 1:
                await asyncio.sleep(_MAILBOX_PAUSE_S)
        return False

    async def _ensure_signed_in(self, target_id: str) -> None:
        """If the Outlook tab is parked on the Microsoft sign-in / account picker, actively click
        through it (reusing the portal SSO driver: account tiles, Next, "Stay signed in? Yes"),
        capped at ~10s. If it cannot resolve, triage's mailbox wait fails and the caller falls back
        to the visual agent - we never sit passively polling the login page."""
        try:
            async with cdp_page(self._browser, target_id) as page:
                state = await self._probe_mailbox(page)
        except BrowserControlError:
            return
        if state.get("ready") or not state.get("signin"):
            return  # already in the mailbox, or not on a sign-in page at all
        logger.info("Outlook is on the Microsoft sign-in page; actively signing in (cap %.0fs).", _SSO_RESOLVE_S)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                self._portals.resolve(target_id, service="Outlook", on_notice=self._noop_notice),
                timeout=_SSO_RESOLVE_S,
            )

    async def _settle_inbox(self, page: CDPPage) -> None:
        """Let the virtualized message list mount so the scrape sees more than the first rows."""
        try:
            await page.unfreeze_virtual_dom(passes=1)
        except BrowserControlError:
            logger.debug("Inbox pre-scroll failed; scraping whatever is loaded", exc_info=True)

    async def _digest(self, important: Sequence[MailItem]) -> str:
        """Best-effort EXECUTIVE BRIEFING of the priority mail via Gemini. Never fails triage."""
        if not important:
            return ""
        # The scraped fields are already sanitized (avatar initials / Webdings / IT banners stripped).
        listing = "\n".join(f"- From {item.sender}: {item.subject} - {item.preview}" for item in important[:10])
        prompt = (
            "[EXECUTIVE BRIEFING RULES]: You are Jarvis. Analyze these emails and deliver a professional, "
            "conversational summary. DO NOT output a raw list of initials or a robotic \"Inbox triage: X unread\". "
            "Start directly with a briefing (e.g. \"Good afternoon, sir. You have 3 items needing your attention. "
            "The most time-sensitive is...\"). Group emails by urgency and summarize the core context in your own "
            "words - never copy-paste raw preview text. Plain text.\n\n" + listing
        )
        try:
            reply = await self._gemini.ask(prompt)
        except (GeminiLoginRequired, GeminiError) as exc:
            logger.info("Skipping the Gemini digest: %s", exc)
            return ""
        except Exception:
            logger.debug("Gemini digest failed", exc_info=True)
            return ""
        return clip(sanitize_output(reply.text, restructure=False), 600)

    # ------------------------------------------------------------------ compose (staged; never sends)

    async def compose(
        self, to: str, subject: str, body: str, *, tone_check: bool = True, role: str = "",
        tone_notes: str = "", refined: bool = False,
    ) -> ComposeResult:
        """Stage a message in Outlook: tone-check it, pre-fill it, and leave it as a draft.

        Never sends. On success a :class:`StagedDraft` is held for :meth:`confirm_send`. ``role`` (e.g.
        "Father", "Contact (Accountant)") steers the tone check so family mail is not told to be formal.
        A caller that already ran :meth:`review_tone` (and auto-refined the draft) passes
        ``tone_check=False`` with its ``tone_notes`` / ``refined`` so the card reports them.

        Raises:
            EmailError: the recipient was invalid, or Outlook could not be opened.
        """
        to = to.strip()
        subject = subject.strip()
        body = body.strip()
        if not _EMAIL_RE.match(to):
            raise EmailError(f"That does not look like an email address: {to!r}.", headline="❌ Invalid Recipient")
        if not body:
            raise EmailError("The message body is empty.", headline="❌ Empty Message")

        if tone_check and not tone_notes:
            tone_notes = await self.review_tone(to, subject, body, role)
        url = f"{self._compose_url}?to={quote(to)}&subject={quote(subject)}&body={quote(body)}"
        target_id = await self._open_outlook(url)
        try:
            async with cdp_page(self._browser, target_id) as page:
                filled = await self._confirm_compose_fields(page, to, subject, body)
        except BrowserControlError as exc:
            raise EmailError(f"Could not open the Outlook composer ({exc}).") from exc
        if not filled:
            logger.warning("Could not confirm the composer fields; staging the draft anyway.")
        self._draft = StagedDraft(to, subject, body, tone_notes, target_id, role=role, refined=refined)
        logger.info("Draft staged for %s (subject %r). Awaiting 'confirm send'.", to, clip(subject, 60))
        return ComposeResult(True, self._draft, "")

    async def review_tone(self, to: str, subject: str, body: str, role: str = "") -> str:
        """Ask Gemini to review tone/clarity/etiquette. Best-effort note ("" if Gemini is unavailable).

        The runner feeds a note that asks for changes (:func:`tone_needs_changes`) back into the native
        model and stages the rewritten draft instead of the first one.

        ``role`` tells Gemini the relationship so it judges the draft on the RIGHT register - a warm,
        casual note to a parent should not be "corrected" toward a formal "Dear Mr." greeting.
        """
        role_l = (role or "").lower()
        if "father" in role_l or "mother" in role_l or role_l in ("dad", "mom"):
            register = (
                f"This is a CASUAL email to the user's parent ({role}). Judge it on a warm, informal family "
                "register - a first-name or \"Dad\"/\"Mom\" greeting is CORRECT; do NOT suggest a formal "
                '"Dear Mr./Ms." greeting or stiff business wording.'
            )
        elif "contact (" in role_l:
            register = f"This is a polite, professional email to someone the user works with ({role}). Judge it on a respectful, professional register."
        else:
            register = "Judge it on a courteous, professional register."
        prompt = (
            "Review this email draft for tone, clarity and etiquette. " + register + " Reply in 1-3 short "
            "sentences: say whether it is appropriate to send and name any specific fix (greeting, sign-off, "
            "politeness, typos). Do not rewrite it, do not include the draft back.\n\n"
            f"To: {to}\nSubject: {subject}\n\n{body}"
        )
        try:
            reply = await self._gemini.ask(prompt)
        except (GeminiLoginRequired, GeminiError) as exc:
            logger.info("Tone check skipped: %s", exc)
            return ""
        except Exception:
            logger.debug("Tone check failed", exc_info=True)
            return ""
        return clip(sanitize_output(reply.text, restructure=False), 500)

    async def _confirm_compose_fields(self, page: CDPPage, to: str, subject: str, body: str) -> bool:
        """Verify the composer picked up the deeplink pre-fill; return True if To or body is present."""
        try:
            raw = await page.evaluate(_READ_COMPOSE_JS)
            fields = json.loads(raw) if isinstance(raw, str) else {}
        except (BrowserControlError, json.JSONDecodeError):
            return False
        got_to = (fields.get("to") or "").lower()
        got_body = fields.get("body") or ""
        return to.split("@")[0].lower() in got_to or body[:20] in got_body

    # ------------------------------------------------------------------ send (explicit only)

    async def confirm_send(self, *, on_progress: Callable[[str], Any] | None = None) -> SendResult:
        """Send the staged draft. The ONLY method that clicks Send, and only with a staged draft.

        Invoked solely by the ``approve send`` command (CLI or Discord) - never by the agent or the
        model. Refuses if the approval window has already expired. Drives Chrome deterministically
        (no model involved): opens Outlook at ``outlook.office.com/mail/`` (signing in if needed),
        clicks New mail, types the staged To / Subject / Body, reads the fields back, clicks Send, and
        reports "Sent" ONLY once Outlook has closed the composer without an error. Every failure before
        the Send click says nothing was sent; the draft stays staged so ``approve send`` can be retried.
        """
        draft = self._draft
        if draft is None:
            return SendResult(False, "There is no staged draft to send. Compose one first.")
        if draft.is_expired(self._staging_timeout_s):
            self._draft = None
            return SendResult(
                False,
                f"The staged draft expired (it waited more than {self._staging_timeout_s:.0f}s for approval) and was "
                "discarded. Compose it again if you still want to send it.",
            )
        _report(on_progress, "opening Outlook")
        try:
            target_id = await self._open_outlook(self._mail_url)
            await self._ensure_signed_in(target_id)
            async with cdp_page(self._browser, target_id) as page:
                result = await self._send_in_outlook(page, draft, on_progress)
        except EmailError as exc:
            return SendResult(False, f"{exc} Nothing was sent; the draft is still staged - try 'approve send' again.")
        except BrowserControlError as exc:
            return SendResult(False, f"Lost control of the Outlook tab ({exc}). Check Outlook's Sent Items before retrying.")
        if not result.ok:
            return result
        self._draft = None
        if draft.target_id and draft.target_id != target_id:
            with contextlib.suppress(Exception):  # the staging tab's copy is superseded by the sent message
                await self._browser.close_tab(draft.target_id)
        logger.info("Sent the staged email to %s (Outlook confirmed it).", draft.to)
        return result

    async def _send_in_outlook(self, page: CDPPage, draft: StagedDraft, on_progress: Callable[[str], Any] | None) -> SendResult:
        """New mail -> fill -> verify -> Send -> confirm, on an Outlook tab that is already open."""
        if not await self._await_mailbox(page):
            return SendResult(False, "Outlook's mailbox did not load (still signing in?), so nothing was sent. The draft is still staged.")
        _report(on_progress, "clicking New mail")
        new_mail = await page.safe_click_with_retry(list(_NEW_MAIL_SELECTORS))
        state = await self._await_composer(page) if new_mail.clicked else None
        if state is None:
            # Fallback: Outlook's own compose deeplink pre-fills the fields (the same address the staging uses).
            _report(on_progress, "opening Outlook's composer directly")
            url = f"{self._compose_url}?to={quote(draft.to)}&subject={quote(draft.subject)}&body={quote(draft.body)}"
            await page.evaluate("(u) => { window.location.assign(u); }", arg=url)
            state = await self._await_composer(page)
        if state is None:
            return SendResult(False, "Could not open Outlook's New mail composer, so nothing was sent. The draft is still staged.")
        _report(on_progress, "filling To, Subject and Body")
        problems = await self._fill_composer(page, draft, state)
        if problems:
            return SendResult(
                False,
                f"Outlook's composer did not take the {', '.join(problems)}, so Jarvis did NOT click Send. Nothing was "
                "sent; the draft is still staged.",
            )
        _report(on_progress, "clicking Send")
        clicked = await page.safe_click_with_retry(list(_SEND_SELECTORS), attempts_per_selector=2)
        if not clicked.clicked:
            return SendResult(False, "Could not find Outlook's Send button, so nothing was sent. The draft is still staged.")
        _report(on_progress, "waiting for Outlook to confirm the send")
        verdict, detail = await self._await_sent(page, draft.subject)
        if verdict == "sent":
            return SendResult(True, f"Sent to {draft.to}: {clip(draft.subject, 80)} (confirmed: Outlook closed the composer with no error).")
        if verdict == "error":
            return SendResult(False, f"Outlook refused to send it: {detail}. The draft is still staged.")
        return SendResult(
            False,
            "Clicked Send, but Outlook did not confirm it (the composer is still open). Check Outlook's Sent Items "
            "before retrying, so it is not sent twice.",
        )

    async def _composer_state(self, page: CDPPage) -> dict[str, Any]:
        try:
            raw = await page.evaluate(_COMPOSER_STATE_JS, arg=_COMPOSER_FIELDS)
            data = json.loads(raw) if isinstance(raw, str) else {}
        except (BrowserControlError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    async def _await_composer(self, page: CDPPage) -> dict[str, Any] | None:
        """Poll until the composer shows its fields and a Send button (``None`` on timeout)."""
        deadline = time.monotonic() + _COMPOSER_WAIT_S
        while time.monotonic() < deadline:
            state = await self._composer_state(page)
            if state.get("composer") and state.get("send"):
                return state
            await asyncio.sleep(_POLL_S)
        return None

    async def _fill_composer(self, page: CDPPage, draft: StagedDraft, state: dict[str, Any]) -> list[str]:
        """Type whichever staged fields the composer does not already show, then read them all back.

        Returns the fields that still do not match (``[]`` = safe to click Send).
        """
        # Each field is typed only if the composer does not already show it, and only once focused.
        if not _to_matches(state.get("to", ""), draft.to) and await page.evaluate(_FOCUS_FIELD_JS, arg=list(_TO_FIELD_SELECTORS)):
            await page.insert_text(draft.to)
            await page.press_key(";")  # commits the typed address as a recipient
            await asyncio.sleep(0.6)
        subject_differs = draft.subject.strip() and (state.get("subject") or "").strip() != draft.subject.strip()
        if subject_differs and await page.evaluate(_FOCUS_FIELD_JS, arg=list(_SUBJECT_FIELD_SELECTORS)):
            await page.insert_text(draft.subject)
        if not _body_matches(state.get("body", ""), draft.body) and await page.evaluate(_FOCUS_FIELD_JS, arg=list(_BODY_FIELD_SELECTORS)):
            lines = draft.body.split("\n")
            for index, line in enumerate(lines):
                await page.insert_text(line)
                if index < len(lines) - 1:
                    await page.press_key("Enter")
        await asyncio.sleep(0.4)
        return _composer_problems(await self._composer_state(page), draft)

    async def _await_sent(self, page: CDPPage, subject: str) -> tuple[str, str]:
        """``("sent" | "error" | "pending", detail)`` after clicking Send (see :func:`_send_verdict`)."""
        deadline = time.monotonic() + _SEND_CONFIRM_S
        verdict, detail = "pending", ""
        while time.monotonic() < deadline:
            await asyncio.sleep(_POLL_S)
            verdict, detail = _send_verdict(await self._composer_state(page), subject)
            if verdict != "pending":
                break
        return verdict, detail

    def discard_draft(self) -> bool:
        """Forget the staged draft (it remains saved in Outlook's Drafts). Returns True if there was one."""
        had = self._draft is not None
        self._draft = None
        return had

    # ------------------------------------------------------------------ internals

    async def _open_outlook(self, url: str) -> str:
        """Open ``url`` in Outlook through the portal sign-in and return the tab's target id."""
        if self._outlook_portal is None:
            raise EmailError("Outlook is not configured as a portal.", headline="❌ Email Not Configured")
        visit = await self._portals.open(self._outlook_portal, url, on_notice=self._noop_notice)
        if not visit.sign_in.ok:
            raise EmailError(visit.sign_in.detail, headline=visit.sign_in.headline)
        return visit.target_id

    @staticmethod
    async def _noop_notice(title: str, message: str) -> None:
        logger.warning("%s", message)


# Gemini's review: approval phrases are removed first (so "no changes needed" is not read as a change),
# then any remaining correction word means the draft must be rewritten before it is staged.
_TONE_OK_RE = re.compile(
    r"\b(?:appropriate|fine|good|ready|okay|ok|suitable|safe)\s+(?:to|for)\s+(?:send|sending)\b|\blooks good\b|"
    r"\bno (?:changes?|fixes|issues|edits|problems|corrections)(?: (?:are |is )?(?:needed|necessary|required))?\b|"
    r"\bnothing to (?:fix|change)\b|\bready to go\b|\bas[- ]is\b",
    re.IGNORECASE,
)
_TONE_FIX_RE = re.compile(
    r"\b(?:but|however|although|though|consider|should|could|recommend|suggest|add|adding|include|change|replace|"
    r"remove|rephrase|reword|revise|soften|too|missing|lacks?|instead|fix|typos?|abrupt|blunt|curt|harsh|rude|"
    r"demanding|unclear|vague|awkward|improve)\b",
    re.IGNORECASE,
)


def tone_needs_changes(feedback: str) -> bool:
    """True when Gemini's tone review asks for a change ("too blunt for a manager", "add a greeting").

    An empty review (Gemini unavailable) or a plain approval ("Appropriate to send; no changes needed")
    means the first draft is staged as-is.
    """
    text = (feedback or "").strip()
    if not text:
        return False
    return bool(_TONE_FIX_RE.search(_TONE_OK_RE.sub(" ", text)))


def _report(callback: Callable[[str], Any] | None, detail: str) -> None:
    if callback is None:
        return
    try:
        callback(detail)
    except Exception:
        logger.debug("progress callback failed", exc_info=True)


def _to_matches(to_text: str, address: str) -> bool:
    """True when the To well shows ``address`` (typed, or resolved into a pill whose label/title holds it).

    A pill that shows only the mailbox part (``daniel.rivera``) also counts; anything less fails safe
    (Jarvis then refuses to click Send rather than guess).
    """
    text, address = (to_text or "").lower(), (address or "").strip().lower()
    local = address.split("@", 1)[0]
    return bool(address) and (address in text or (len(local) >= 3 and local in text))


def _body_matches(body_text: str, body: str) -> bool:
    """True when the composer body contains the staged body's opening (whitespace-insensitive)."""
    have = " ".join((body_text or "").split()).lower()
    want = " ".join((body or "").split()).lower()[:60]
    return bool(want) and want in have


def _composer_problems(state: dict[str, Any], draft: StagedDraft) -> list[str]:
    """Which staged fields the composer does NOT show (``[]`` means it is safe to click Send)."""
    if not state.get("composer"):
        return ["composer (it closed)"]
    problems = []
    if not _to_matches(state.get("to", ""), draft.to):
        problems.append(f"recipient {draft.to}")
    if draft.subject.strip() and (state.get("subject") or "").strip() != draft.subject.strip():
        problems.append("subject")
    if not _body_matches(state.get("body", ""), draft.body):
        problems.append("message body")
    if not state.get("send"):
        problems.append("Send button")
    return problems


def _send_verdict(state: dict[str, Any], subject: str) -> tuple[str, str]:
    """Judge one post-Send composer read: ``("sent" | "error" | "pending", detail)``.

    Outlook closes the composer once it has accepted a message, so "sent" means: the page answered,
    shows no send error, and our composer (a subject field holding this subject) is gone. An unreadable
    page is "pending", never "sent" - an unknown outcome must not be reported as delivered.
    """
    if not state:
        return "pending", ""
    if state.get("error"):
        return "error", str(state["error"])
    if state.get("composer") and (state.get("subject") or "").strip() == (subject or "").strip():
        return "pending", ""
    return "sent", ""


def _sender_email(sender: str) -> str:
    """Pull an email address out of a scraped sender string ("Name <a@b.org>" / "a@b.org")."""
    match = _SENDER_EMAIL_RE.search(sender or "")
    return match.group(0).lower() if match else ""


def _load_rows(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, str):
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def _row_to_item(row: dict[str, Any]) -> MailItem | None:
    """Turn a scraped Outlook row into a :class:`MailItem`, parsing sender/subject/preview."""
    aria = str(row.get("aria") or "").strip()
    text = str(row.get("text") or "").strip()
    sender, subject, preview = _parse_fields(aria, text)
    # Strip UI garbage before anything downstream: avatar monograms, Webdings, and the IT banner.
    sender, subject = _sanitize_scrap(sender), _sanitize_scrap(subject)
    preview = _sanitize_scrap(_IT_WARNING_RE.sub("", preview)).strip(" -|·•")
    if not sender and not subject:
        return None
    category = classify(sender, subject, preview)
    return MailItem(sender or "(unknown sender)", subject or "(no subject)", preview, bool(row.get("unread")), category)


def _parse_fields(aria: str, text: str) -> tuple[str, str, str]:
    """Pull sender/subject/preview out of OWA's aria-label, falling back to visible text lines.

    OWA aria-labels read roughly "<sender> <subject> <preview> <time> ...". The visible text is
    newline-separated (sender, time, subject, preview). We prefer the text lines when present.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()] if "\n" in text else []
    if len(lines) >= 3:
        return lines[0], lines[2] if len(lines) > 2 else "", " ".join(lines[3:])[:200]
    source = aria or text
    parts = [part.strip() for part in re.split(r"\s{2,}|•|\||,", source) if part.strip()]
    if len(parts) >= 2:
        return parts[0], parts[1], " ".join(parts[2:])[:200]
    return (source[:60], "", "") if source else ("", "", "")


def classify(sender: str, subject: str, preview: str) -> Category:
    """Classify a message as ``"important"``, ``"newsletter"`` or ``"spam"`` by sender/subject.

    Conservative on purpose: only clear bulk/spam is de-prioritised; everything else is important.
    """
    sender_l = sender.lower()
    subject_l = subject.lower()
    blob = f"{subject_l} {preview.lower()}"
    if any(hint in blob for hint in _SPAM_SUBJECT_HINTS):
        return "spam"
    if any(hint in sender_l for hint in _BULK_SENDER_HINTS) or any(hint in subject_l for hint in _BULK_SUBJECT_HINTS):
        return "newsletter"
    return "important"


def discord_summary_chunks(report: TriageReport, limit: int = 1000) -> list[str]:
    """Split a triage summary into field-sized chunks for the Discord embed."""
    return chunk_text(report.summary(), limit) or ["No unread mail."]
