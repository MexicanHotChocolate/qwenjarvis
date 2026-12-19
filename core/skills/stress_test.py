"""``/diagnostics`` (formerly ``/test``) - chaos mode: chain real subsystem probes, then let J.A.R.V.I.S. report.

The command runs a fixed, deterministic gauntlet (no model decides what to do) that exercises the
infrastructure the rest of Jarvis depends on, one probe after another:

1. **Weather API**     - a live wttr.in JSON call for the home location.
2. **Wikipedia API**   - the 2-step MediaWiki search -> REST summary fetch.
3. **Web navigation**  - drives the Jarvis Chrome over raw CDP (no model): a DuckDuckGo search,
   then the first result, then a scrape of the landing page. The hops are pruned into a Golden Path
   (:func:`core.memory.prune_path`) and saved, so the NEXT ``/diagnostics`` opens the page directly - the
   run reports the hop count it saved.
4. **Local model**     - a tiny round-trip to the Ollama model, timed.

Every probe has its own timeout and its failure is captured, never raised, so one dead subsystem
cannot stop the rest of the diagnostic. The combined :class:`StressReport` is then handed to the
Native LLM synthesis tier, which writes the witty "system diagnostics complete" reply; if the model
itself is down, :meth:`StressReport.headline` gives a deterministic in-character fallback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote_plus

from cdp_use.client import CDPClient

from core.browser_controls import BrowserControlError, cdp_page
from core.memory import prune_path
from core.sanitizer import clip
from core.skills.api_library import get_weather, wikipedia_summary
from core.skills.browser_tools import WEB_SEARCH_URL

if TYPE_CHECKING:
    from core.browser_controls import CDPPage
    from core.browser_manager import BrowserManager
    from core.llm_engine import LLMEngine
    from core.memory import TaskMemory

logger = logging.getLogger("jarvis.test")

PROBE_TIMEOUT_S = 60.0
NAV_GOLDEN_KEY = "tool:test:navigation"  # Golden Path key for the navigation probe's pruned route
_NAV_QUERY = "J.A.R.V.I.S. Iron Man wikipedia"
_NAV_FALLBACK = "https://en.wikipedia.org/wiki/J.A.R.V.I.S."
_WIKI_TOPIC = "J.A.R.V.I.S."
_PAGE_TIMEOUT_S = 20.0
_MAX_RESULTS = 3

# The directive appended to the synthesis call for /diagnostics (persona + buffers come from the master prompt).
DIAGNOSTIC_DIRECTIVE = (
    "This was the /diagnostics chaos-mode stress test. Open with a 'System diagnostics complete' style line, then in one or "
    "two sentences of prose say which subsystems failed (and why) and mention any Golden Path hop savings, and end "
    "with a dry, witty one-line verdict in the voice of J.A.R.V.I.S. from Iron Man. The diagnostic table itself is "
    "a structured report: per the [FORMATTING RULE], do not rewrite it."
)


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """One subsystem probe: pass/fail, a one-line detail, timing and a raw data excerpt."""

    name: str
    ok: bool
    detail: str
    elapsed_s: float
    data: str = ""

    def line(self) -> str:
        return f"[{'PASS' if self.ok else 'FAIL'}] {self.name} ({self.elapsed_s:.1f}s): {self.detail}"


@dataclass(frozen=True, slots=True)
class StressReport:
    results: tuple[ProbeResult, ...]
    elapsed_s: float

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.ok)

    @property
    def failed(self) -> tuple[ProbeResult, ...]:
        return tuple(r for r in self.results if not r.ok)

    @property
    def ok(self) -> bool:
        return bool(self.results) and not self.failed

    @property
    def status(self) -> str:
        """The TaskOutcome status: success (all pass), incomplete (some), failed (none)."""
        if self.ok:
            return "success"
        return "incomplete" if self.passed else "failed"

    def render(self) -> str:
        lines = ["SYSTEM DIAGNOSTICS - /diagnostics chaos run", "-" * 44]
        for result in self.results:
            lines.append(result.line())
            if result.data:
                lines.append(f"    data: {clip(' '.join(result.data.split()), 220)}")
        lines += ["-" * 44, f"Result: {self.passed}/{len(self.results)} subsystems nominal in {self.elapsed_s:.1f}s."]
        return "\n".join(lines)

    def headline(self) -> str:
        """A deterministic in-character summary, used when the model cannot synthesize one."""
        total = len(self.results)
        if self.ok:
            return f"System diagnostics complete, sir. All {total} subsystems nominal - I could not have staged it better myself."
        down = ", ".join(r.name for r in self.failed)
        return (
            f"System diagnostics complete, sir. {self.passed} of {total} subsystems nominal; {down} did not cooperate. "
            "The details are below."
        )


ProbeFn = Callable[[], Awaitable[ProbeResult]]


async def run_stress_test(
    probes: Sequence[tuple[str, ProbeFn]],
    *,
    timeout_s: float = PROBE_TIMEOUT_S,
    on_progress: Callable[[str], Any] | None = None,
) -> StressReport:
    """Run ``probes`` in order (a chain, not a race); each one is timed out and contained.

    Only ``asyncio.CancelledError`` (the user cancelled /diagnostics) propagates.
    """
    started = time.monotonic()
    results: list[ProbeResult] = []
    for index, (name, probe) in enumerate(probes, start=1):
        _progress(on_progress, f"diagnostic {index}/{len(probes)}: {name}")
        began = time.monotonic()
        try:
            result = await asyncio.wait_for(probe(), timeout=timeout_s)
        except asyncio.CancelledError:
            raise
        except TimeoutError:  # asyncio.wait_for raises the builtin TimeoutError on 3.11+
            result = ProbeResult(name, False, f"timed out after {timeout_s:.0f}s", time.monotonic() - began)
        except Exception as exc:  # a broken subsystem is a FAIL line, never a crash
            result = ProbeResult(name, False, f"{type(exc).__name__}: {clip(str(exc), 160)}", time.monotonic() - began)
        logger.info("Diagnostic %s: %s", "PASS" if result.ok else "FAIL", result.line())
        results.append(result)
    return StressReport(tuple(results), time.monotonic() - started)


def default_probes(
    *,
    location: str,
    browser_manager: BrowserManager,
    engine: LLMEngine,
    golden: TaskMemory | None = None,
) -> list[tuple[str, ProbeFn]]:
    """The standard /diagnostics gauntlet (see the module docstring)."""
    return [
        ("Weather API", lambda: weather_probe(location)),
        ("Wikipedia API", lambda: wikipedia_probe(_WIKI_TOPIC)),
        ("Web navigation", lambda: navigation_probe(browser_manager, golden)),
        ("Local model", lambda: model_probe(engine)),
    ]


# --------------------------------------------------------------------------- probes
async def weather_probe(location: str) -> ProbeResult:
    began = time.monotonic()
    report = await get_weather(location)
    elapsed = time.monotonic() - began
    if not report.ok:
        return ProbeResult("Weather API", False, report.detail, elapsed)
    first = report.text.splitlines()[0] if report.text else ""
    return ProbeResult("Weather API", True, f"wttr.in answered for {report.location}", elapsed, first)


async def wikipedia_probe(topic: str) -> ProbeResult:
    began = time.monotonic()
    report = await wikipedia_summary(topic)
    elapsed = time.monotonic() - began
    if not report.ok:
        return ProbeResult("Wikipedia API", False, report.detail, elapsed)
    return ProbeResult("Wikipedia API", True, f"search -> REST fetch resolved '{report.title}'", elapsed, clip(report.text, 200))


async def model_probe(engine: LLMEngine) -> ProbeResult:
    began = time.monotonic()
    reply = await engine.chat("Reply with exactly one word: ONLINE", num_predict=8, temperature=0.0, timeout_s=45.0)
    elapsed = time.monotonic() - began
    model = getattr(engine, "model", None) or "the local model"
    if "online" in (reply or "").lower():
        return ProbeResult("Local model", True, f"{model} answered in {elapsed:.1f}s", elapsed)
    return ProbeResult("Local model", False, f"{model} replied {clip(reply or '(nothing)', 60)!r} instead of ONLINE", elapsed)


async def navigation_probe(browser_manager: BrowserManager, golden: TaskMemory | None = None) -> ProbeResult:
    """Search -> follow a result -> scrape, over raw CDP; prune the hops into a Golden Path and save it.

    With a saved route, the page is opened directly (1 hop); if that stale route no longer loads, the
    full search path runs again and the route is re-learned.
    """
    began = time.monotonic()
    await browser_manager.ensure_running()
    route = golden.lookup_route(NAV_GOLDEN_KEY) if golden is not None else None
    steps: list[dict[str, Any]] = []
    scraped: dict[str, Any] = {}
    replayed = False
    target_id = await _open_scratch_tab(browser_manager)
    try:
        async with cdp_page(browser_manager, target_id) as page:
            if route and route.get("url"):
                url = str(route["url"])
                loaded = await _goto(page, url)
                scraped = await _scrape(page) if loaded else {}
                replayed = bool(scraped.get("title"))
                steps.append(_step("navigate", {"url": url}, "about:blank", replayed))
            if not replayed:
                scraped = await _search_and_follow(page, steps)
            final_url = await _current_url(page)
    finally:
        await browser_manager.close_tab(target_id)
    elapsed = time.monotonic() - began
    if not scraped.get("title"):
        return ProbeResult("Web navigation", False, "no page could be loaded and scraped", elapsed)

    pruned = prune_path(steps, final_url=final_url)
    if golden is not None and pruned.collapsed:
        golden.record_route(
            NAV_GOLDEN_KEY, {"tier": "browser", "tool": "navigation", "url": pruned.url}, pruned.actions,
            hops_before=pruned.hops_before, hops_after=pruned.hops_after,
        )
    words, links = int(scraped.get("words", 0)), int(scraped.get("links", 0))
    if replayed:
        path = "Golden Path replay: opened the saved page directly (1 hop, search skipped)"
    else:
        path = f"learned a Golden Path: {pruned.describe()}"
    detail = f"{path}; scraped '{clip(str(scraped['title']), 60)}' ({words} words, {links} links)"
    return ProbeResult("Web navigation", True, detail, elapsed, clip(str(scraped.get("heading", "")), 120))


async def _search_and_follow(page: CDPPage, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """The un-optimized path: DuckDuckGo results, then each result until one loads (others are dead ends)."""
    search_url = WEB_SEARCH_URL.format(q=quote_plus(_NAV_QUERY))
    searched = await _goto(page, search_url)
    steps.append(_step("navigate", {"url": search_url}, "about:blank", searched))
    results: list[str] = []
    if searched:
        try:
            raw = await page.evaluate(_DDG_RESULTS_JS)
            results = [str(u) for u in (json.loads(raw) if isinstance(raw, str) else []) if str(u).startswith("http")]
        except (BrowserControlError, json.JSONDecodeError):
            results = []
    for href in [*results[:_MAX_RESULTS], _NAV_FALLBACK]:
        here = await _current_url(page)
        loaded = await _goto(page, href)
        scraped = await _scrape(page) if loaded else {}
        ok = bool(scraped.get("title"))
        steps.append(_step("click_result", {"url": href}, here, ok))  # ok=False marks a dead end for pruning
        if ok:
            return scraped
    return {}


def _step(action: str, params: dict[str, Any], url: str, ok: bool) -> dict[str, Any]:
    return {"action": action, "params": params, "url": url, "ok": ok}


async def _open_scratch_tab(browser_manager: BrowserManager) -> str:
    """A fresh tab for the probe (the user's tabs are never navigated)."""
    version = await browser_manager.probe()
    if version is None:
        raise BrowserControlError(f"Chrome is not answering on {browser_manager.cdp_url}.")
    async with CDPClient(str(version["webSocketDebuggerUrl"])) as client:
        created = await client.send_raw("Target.createTarget", {"url": "about:blank"})
    return str(created["targetId"])


async def _goto(page: CDPPage, url: str) -> bool:
    """Navigate the tab and wait for a complete, non-blank document."""
    try:
        await page.evaluate("(u) => { window.location.assign(u); }", arg=url)
    except BrowserControlError:
        return False
    deadline = time.monotonic() + _PAGE_TIMEOUT_S
    while time.monotonic() < deadline:
        await asyncio.sleep(0.4)
        try:
            state = await page.evaluate("(() => [document.readyState, location.href])()")
        except BrowserControlError:
            continue  # the execution context is swapping during navigation
        if isinstance(state, list) and state[0] == "complete" and not str(state[1]).startswith("about:"):
            await asyncio.sleep(0.3)
            return True
    return False


async def _current_url(page: CDPPage) -> str:
    try:
        return await page.current_url()
    except BrowserControlError:
        return ""


async def _scrape(page: CDPPage) -> dict[str, Any]:
    try:
        raw = await page.evaluate(_SCRAPE_JS)
        data = json.loads(raw) if isinstance(raw, str) else {}
    except (BrowserControlError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _progress(callback: Callable[[str], Any] | None, detail: str) -> None:
    if callback is None:
        return
    try:
        callback(detail)
    except Exception:
        logger.debug("progress callback failed", exc_info=True)


# DuckDuckGo's no-JS results wrap each link in a //duckduckgo.com/l/?uddg=<real url> redirect.
_DDG_RESULTS_JS = r"""
(() => JSON.stringify([...document.querySelectorAll('a.result__a, a.result-link, .result a[href]')].map((a) => {
  try {
    const u = new URL(a.getAttribute('href') || '', location.href);
    return u.searchParams.get('uddg') || u.href;
  } catch (e) { return ''; }
}).filter((h) => /^https?:/.test(h) && !/duckduckgo\.com/.test(h)).slice(0, 5)))()
"""

_SCRAPE_JS = r"""
(() => {
  const text = (document.body && document.body.innerText) || '';
  const h1 = document.querySelector('h1');
  return JSON.stringify({
    title: (document.title || '').trim(),
    heading: h1 ? h1.innerText.trim() : '',
    words: text.split(/\s+/).filter(Boolean).length,
    links: document.querySelectorAll('a[href]').length,
  });
})()
"""
