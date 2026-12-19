"""Offline unit suite for Jarvis: pure logic only (no Chrome, Ollama, network or bot token).

Run: ``.venv\\Scripts\\python -m tests.test_offline``  (exit code 0 = all passed).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import tempfile
import types
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

import config  # noqa: E402
from core import agent_runner as ar  # noqa: E402
from core import artifacts  # noqa: E402
from core import llm_engine as le  # noqa: E402
from core import memory as mem  # noqa: E402
from core import persona  # noqa: E402
from core import sanitizer  # noqa: E402
from core import intent_router as ir  # noqa: E402
from core.skills import api_library as api  # noqa: E402
from core.skills import browser_tools as bt  # noqa: E402
from core.skills import email_suite as es  # noqa: E402
from core.skills import weather as wx  # noqa: E402
from core.browser_controls import ClickResult  # noqa: E402
from core.deadlines import DeadlineTracker, parse_deadline_line, parse_when  # noqa: E402
from core.session_state import SessionStore  # noqa: E402
from core.skills import stress_test as st  # noqa: E402
from core.task_manager import QueuedTask, parse_command  # noqa: E402
from core.vision_relay import VisionReport  # noqa: E402
from interfaces import formatters  # noqa: E402

_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, bool(ok), detail))
    if not ok:
        print(f"FAIL {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def section(title: str) -> None:
    print(f"-- {title}", flush=True)


def _rejects(module, name: str) -> bool:
    try:
        module.capture_path(name)
        return False
    except module.CaptureError:
        return True


def _vault(path: Path) -> "mem.ProfileVault":
    """A profile vault filled from the shipped ``profile.example.json`` (a made-up user)."""
    path.write_text((_PROJECT / "profile.example.json").read_text(encoding="utf-8"), encoding="utf-8")
    return mem.ProfileVault(path)


# --------------------------------------------------------------------------- config
section("config")
_defaults = config.load_settings({})
check("the browser agent is told to leave captchas to the user", "captcha" in ar.JARVIS_RULES and "success=false" in ar.JARVIS_RULES)
check("outlook is the only portal out of the box", set(config.PORTAL_KEYWORDS) == {"outlook"} and config.PORTAL_ENTRY_SELECTORS == {})
check("no account, webhook or bot token ships with the code",
      _defaults.sso_account == "" and not _defaults.discord_webhook_url and not _defaults.discord_bot_enabled)
check("broad tile selectors", any("div.table" in s for s in config.SSO_ACCOUNT_TILE_SELECTORS))
check("capture + state + memory dirs under project", config.CAPTURE_DIR.parent == _PROJECT and config.STATE_DIR.parent == _PROJECT
      and _PROJECT in config.MEMORY_DIR.parents)
check("stall snapshot in capture sandbox", config.STUCK_SNAPSHOT_PATH == config.CAPTURE_DIR / "stall_snapshot.png")
check("14b is primary, 7b is fallback", _defaults.ollama_model == "qwen2.5:14b" and _defaults.ollama_fallback_model == "qwen2.5:7b")
check("context is 16384 with a clamped 512 reply budget",
      config.DEFAULT_CTX_SIZE == 16384 and _defaults.ollama_ctx_size == 16384 and le.MAX_OUTPUT_TOKENS == 512)
check("ctx floor is 8192", config.MIN_CTX_SIZE == 8192 and config.load_settings({"OLLAMA_CTX_SIZE": "4096"}).ollama_ctx_size == 8192)
check("num_gpu defaults to full offload", _defaults.ollama_num_gpu == 99)
check("start url is popup-free (not google)", "duckduckgo.com" in _defaults.start_url and "google" not in _defaults.start_url)

# --------------------------------------------------------------------------- sanitizer / formatters
section("sanitizer + formatters")
check("sanitize strips html/entities", sanitizer.sanitize_output("a&nbsp;b <b>c</b>", restructure=False) == "a b c")
check("clean_for_discord drops tool dump", formatters.clean_for_discord('ok\n{"action":[{"click":{"index":2}}],"next_goal":"x"}\ndone') == "ok\ndone")
check("clean_for_discord closes fence", formatters.clean_for_discord("t\n```py\nx=1").endswith("```"))
check("clean_for_discord unwraps markdown", formatters.clean_for_discord("```markdown\n# H\n- a\n```") == "# H\n- a")
check("chunk_text default under discord limit", formatters._DEFAULT_CHUNK < formatters.DISCORD_MESSAGE_LIMIT)
check("chunk_text splits", len(formatters.chunk_text("A" * 30 + "\n\n" + "B" * 30, 40)) == 2)

# --------------------------------------------------------------------------- memory engine
section("memory")
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    blank = mem.ProfileVault(tmp / "blank.json")
    check("a first run starts with a blank profile (no personal data ships with the code)",
          blank.data["name"] == "" and not blank.contacts and not blank.family and not blank.priority_senders()
          and blank.first_name == "" and blank.trusted_domains == () and blank.weather_query == "")
    check("a blank profile still gives the model a valid context", blank.context().splitlines() == ["<user_profile>", "You are assisting the user.", "</user_profile>"])
    vault = _vault(tmp / "profile.json")
    check("the example profile loads", vault.data["name"] == "Alex Rivera" and vault.first_name == "Alex" and len(vault.contacts) >= 3)
    check("profile.json not bloated", (tmp / "profile.json").stat().st_size < 4096)
    check("profile context concise", len(vault.context()) < 900 and "Alex Rivera" in vault.context())
    check("profile has a home location", vault.data["location"]["city"] == "Denver" and vault.weather_query == "Denver, CO")
    _ctx = vault.context()
    check("context states home location + standing rules", "Denver, Colorado" in _ctx and "Rule: " in _ctx and "weather" in _ctx.lower())
    check("location labels handle legacy + object",
          mem._location_label("Denver") == "Denver" and mem._location_label({"city": "Denver", "state": "CO"}) == "Denver, CO")
    em = mem.ErrorMemory(tmp / "err.json")
    first = em.add(url_pattern="app.example.com", error_signature="modal blocks", working_selector="button.close",
                   action="click", gemini_context="Close the <div>modal</div>.")
    check("error add + html sanitized", first and "<div>" not in em.entries[0]["gemini_context"])
    check("error dedupe", em.add(url_pattern="app.example.com", error_signature="modal blocks", working_selector="button.close") is None)
    for i in range(30):
        em.add(url_pattern=f"s{i}.com", error_signature=f"e{i}", working_selector=f"#x{i}")
    check("error memory uncapped", len(em.entries) >= 30)
    check("error matches by url", any(e["url_pattern"] == "app.example.com" for e in em.matches("https://app.example.com/x")))
    store = mem.MemoryStore(vault, em)
    ctx = store.system_context("https://app.example.com/home")
    check("system_context merges profile + fixes", "Alex Rivera" in ctx and "button.close" in ctx)

# --------------------------------------------------------------------------- artifacts rotation + image FIFO
section("artifacts")
check("capture_path rejects escapes", _rejects(artifacts, "../x.png") and _rejects(artifacts, "a/b.png"))
check("timestamped name + category", artifacts.category_of(artifacts.timestamped_name("speech", ".mp3")) == "speech")
png = b"\x89PNG\r\n\x1a\n" + b"0" * 64
made = [artifacts.write_bytes(f"offlinefifo_{i:02d}.png", png) for i in range(15)]
images = sorted(config.CAPTURE_DIR.glob("offlinefifo_*.png"))
check("image FIFO keeps <=10", len(images) <= 10, f"{len(images)}")
check("image FIFO keeps the newest, drops the oldest", made[-1].exists() and not made[0].exists())
txt = artifacts.write_text("offlinefifo_note.txt", "hi")  # non-image: not pruned by the image FIFO
check("non-image survives image FIFO", txt.exists())
for leftover in list(config.CAPTURE_DIR.glob("offlinefifo_*")):
    leftover.unlink(missing_ok=True)

# --------------------------------------------------------------------------- deadlines
section("deadlines")
now = datetime(2026, 10, 3, 9, 0)
check("parse ISO / weekday / relative", parse_when("2026-10-10", now=now) == datetime(2026, 10, 10, 23, 59)
      and parse_when("tomorrow", now=now).date() == datetime(2026, 10, 4).date()
      and parse_when("in 3 days", now=now).date() == datetime(2026, 10, 6).date())
title_due = parse_deadline_line("Essay - due Friday", now=now)
check("parse_deadline_line", title_due and title_due[0] == "Essay" and title_due[1].date() == datetime(2026, 10, 9).date())
with tempfile.TemporaryDirectory() as tmp:
    tracker = DeadlineTracker(Path(tmp) / "d.json")
    tracker.add("Essay", datetime(2026, 10, 5, 23, 59))
    tracker.add("Quiz", datetime(2026, 10, 1, 23, 59))
    check("upcoming/overdue", [d.title for d in tracker.upcoming(7, now=now)] == ["Essay"]
          and [d.title for d in tracker.overdue(now=now)] == ["Quiz"])

# --------------------------------------------------------------------------- routing
section("routing")
check("routes", [parse_command(t)[0] for t in ("/gemini x", "/mail triage", "/deadlines", "/audit", "/briefing", "do a task")]
      == ["gemini", "mail", "deadlines", "audit", "briefing", "task"])
check("labels", QueuedTask(1, "/audit", "audit", "", datetime.now()).label == "Self-audit"
      and QueuedTask(2, "/gemini x", "gemini", "x", datetime.now()).label == "Gemini: x")

# --------------------------------------------------------------------------- direct URL routing
section("direct routing")
_search = bt.route("what is the capital of France")
check("search -> duckduckgo html", _search is not None and _search.kind == "search"
      and _search.url.startswith("https://html.duckduckgo.com/html/?q=") and "google" not in _search.url.lower())
check("search strips the lead verb", bt.route("search for python decorators").query == "python decorators")
check("news phrase routes to search", (bt.route("latest AI news") or bt.route("x")).kind == "search")
_vid = bt.route("find cat videos")
check("video -> youtube results", _vid is not None and _vid.kind == "video" and _vid.url.startswith("https://www.youtube.com/results?search_query="))
check("watch routes to video", (bt.route("watch the SpaceX launch") or bt.route("x")).kind == "video")
_wx = bt.route("what's the weather in Denver")
check("weather -> site:weather.com via ddg", _wx is not None and _wx.kind == "weather"
      and "weather.com" in _wx.url and "Denver" in _wx.query)
check("weather 'my city' uses the default location",
      bt.route("weather in my city", default_location="Denver, CO").query == "Denver, CO")
check("explicit URL is not hijacked", bt.route("go to https://example.com and read it") is None)
check("app action is not a web search", bt.route("open my amazon cart") is None and bt.route("reply to that email") is None)
check("route note mentions the page is open", "already opened" in _search.note.lower())

# --------------------------------------------------------------------------- wait breaker
section("wait breaker")
check("wait signature detected", le._is_wait('[{"wait": {}}]') and not le._is_wait('[{"click": {"index": 1}}]'))
check("no-wait prompt forbids a second wait", "do not wait again" in le._NO_WAIT_PROMPT.lower())
check("wait limit is 2", le._WAIT_LIMIT == 2)

# --------------------------------------------------------------------------- entity extraction
section("entity extraction")
check("strip_fluff drops wake word + filler", bt.strip_fluff("Hey Jarvis, can you look up the ISS") == "look up the ISS")
check("search entity from chatter", bt.extract_search_entity("hey jarvis can you look up the boiling point of water") == "the boiling point of water")
check("location from conversational prompt",
      bt.extract_location("going on a hike, we'll be in mueller state park, whats the weather looking like", "Denver, CO") == "Mueller State Park")
check("location falls back on 'my city'", bt.extract_location("whats the weather in my city", "Denver, CO") == "Denver, CO")
check("location keeps a state code", bt.extract_location("weather in Austin, TX tomorrow") == "Austin, TX")
check("weather route carries the clean place", bt.route("hey jarvis whats the weather in mueller state park").query == "Mueller State Park")

# --------------------------------------------------------------------------- headless weather
section("weather skill")
_wdata = {
    "nearest_area": [{"areaName": [{"value": "Divide"}], "region": [{"value": "Colorado"}]}],
    "current_condition": [{"temp_F": "54", "FeelsLikeF": "51", "humidity": "40", "windspeedMiles": "8",
                           "winddir16Point": "NW", "weatherDesc": [{"value": "Partly cloudy"}]}],
    "weather": [{"date": "2026-10-04", "maxtempF": "58", "mintempF": "34", "hourly": [{"weatherDesc": [{"value": "Sunny"}]}]}],
}
_wrep = wx._format(_wdata, "Mueller State Park")
check("weather parses current + forecast", _wrep.ok and "54°F" in _wrep.text and "Partly cloudy" in _wrep.text
      and "Today" in _wrep.text and "34–58°F" in _wrep.text)
check("weather empty payload fails cleanly", not wx._format({}, "Nowhere").ok)

# --------------------------------------------------------------------------- golden path task memory
section("golden path")
check("normalize_task strips wake word + punctuation", mem.normalize_task("Hey Jarvis, Check the Lunch Menu!!") == "check the lunch menu")
with tempfile.TemporaryDirectory() as tmp:
    tm = mem.TaskMemory(Path(tmp) / "task.json")
    check("record + normalized lookup", tm.record("Hey Jarvis, check the lunch menu", ["navigate(url=x)", "click(index=24)"])
          and tm.lookup("check the lunch menu!") == "navigate(url=x) -> click(index=24)")
    check("lookup misses unrelated prompt", tm.lookup("something else entirely") == "")
    check("record rejects an empty path", not tm.record("do nothing", []))


class _GAct:
    def __init__(self, dump):
        self._d = dump

    def model_dump(self, **k):
        return self._d


class _GRes:
    def __init__(self, error=None):
        self.error = error


def _gitem(actions, error=None):
    out = type("O", (), {"action": [_GAct(a) for a in actions]})()
    return type("H", (), {"model_output": out, "result": [_GRes(error)]})()


_hist = type("HL", (), {"history": [
    _gitem([{"navigate": {"url": "https://x", "new_tab": True}}]),
    _gitem([{"wait": {"seconds": 3}}]),                  # filler: dropped
    _gitem([{"click": {"index": 9}}], error="stale"),    # failed step: dropped
    _gitem([{"click": {"index": 24}}]),
    _gitem([{"done": {"text": "the answer"}}]),          # final answer: dropped
]})()
check("golden path keeps only successful non-filler steps",
      list(mem.prune_path(ar._golden_steps_from_history(_hist)).actions) == ["navigate(url='https://x', new_tab=True)", "click(index=24)"])

# --------------------------------------------------------------------------- vision + stall decision
section("vision + stall")
check("gave_up detection", VisionReport("g", True, "I cannot help here.", "", None, 1.0).gave_up
      and not VisionReport("g", True, "Click button.close top-right.", "", None, 1.0).gave_up)
check("helpful", VisionReport("g", True, "Click X.", "", None, 1.0).helpful and not VisionReport("g", False, "", "x", None, 1.0).helpful)
check("radar prefix", VisionReport("g", True, "do X", "", None, 1.0).radar_line.startswith("[VISION RADAR]"))
check("concise_action extracts the ACTION line",
      VisionReport("g", True, "ACTION click | TARGET #btn-enter-sign-in | VALUE", "", None, 1.0).concise_action
      == "ACTION click | TARGET #btn-enter-sign-in | VALUE")
check("ACTION none is a give-up", VisionReport("g", True, "ACTION none | TARGET none | VALUE none", "", None, 1.0).gave_up)
check("an action line overrides hedging and stays helpful",
      VisionReport("g", True, "I cannot determine the exact blocker. ACTION navigate | TARGET https://x | VALUE", "", None, 1.0).helpful)
check("first selector", ar._first_selector("use button.close then #next") in ("button.close", "#next"))
check("StallAbort headline", ar.StallAbort("m").headline == "⏹️ Task Aborted")
_w = ar._StuckWatch()


class _Act:
    def __init__(self):
        self.click = {"index": 7}

    def model_dump(self, **k):
        return {"click": {"index": 7}}


def _item():
    out = type("O", (), {"action": [_Act()]})()
    return type("H", (), {"model_output": out, "state": type("S", (), {"url": "u"})(), "result": [type("R", (), {"error": None})()]})()


_seen = [_w.observe(_item()) for _ in range(4)]
check("stall trips on the 4th identical action", _seen[:3] == [None, None, None] and _seen[3] is not None)

# --------------------------------------------------------------------------- crash recovery
section("session recovery")
with tempfile.TemporaryDirectory() as tmp:
    store = SessionStore(Path(tmp) / "s.json")
    check("no snapshot -> none", store.recover() is None)
    store.save("task A", ["/gemini x"])
    rec = SessionStore(Path(tmp) / "s.json").recover()
    check("recovers abnormal exit", rec and rec.current == "task A" and rec.commands()[0] == "task A")
    store.mark_clean_exit()
    check("clean exit suppresses recovery", SessionStore(Path(tmp) / "s.json").recover() is None)


# --------------------------------------------------------------------------- intent router
section("intent router")


def _tier(text):
    return ir.classify(text, default_location="Denver, CO")


check("meta question -> native + reflection trace", _tier("why did you do that?").tier == "native" and _tier("what went wrong on your last task?").reflect)
check("email never becomes a web search", _tier("check my email, anything important?").tier == "email"
      and _tier("google for recipes").tier != "email")
check("draft email parses recipient + topic", (lambda i: i.tier == "email" and i.action == "draft" and i.to == "my dad" and i.topic == "the field trip")(_tier("draft an email to my dad about the field trip")))
check("email verb form is a draft", (lambda i: i.action == "draft" and i.to == "tom")(_tier("email tom asking about my lease")))
check("plain 'check email' is triage", _tier("check my outlook").action == "triage")
check("weather -> API tier with clean place", (lambda i: i.tier == "weather" and i.query == "Boulder")(_tier("what's the weather in Boulder tomorrow")))
check("wikipedia -> API tier", (lambda i: i.tier == "wikipedia" and i.query == "Mount Everest")(_tier("look up Mount Everest on wikipedia")))
check("explicit web search / video only", _tier("search the web for the best laptops").tier == "web"
      and _tier("find cat videos").action == "video")
check("a bare question stays native (not a web search)", _tier("what is the capital of France?").tier == "native")
check("coding / writing -> native", _tier("write a haiku about autumn").tier == "native" and _tier("how do I sort a list in python").tier == "native")
check("no school or grade tier exists", _tier("fetch my grades").tier in ("native", "web", "browser", "unknown"))
check("a URL / browse verb -> browser-use", _tier("go to reddit.com and read the top post").tier == "browser")

# --------------------------------------------------------------------------- fast API library (Wikipedia)
section("api library")
_wiki = api._format_wiki({"title": "Mount Everest", "extract": "Mount Everest is Earth's highest mountain above sea level."}, "everest")
check("wikipedia REST parse", _wiki.ok and _wiki.title == "Mount Everest" and "highest mountain" in _wiki.text)
check("wikipedia no-extract fails cleanly", not api._format_wiki({"title": "Zxqw", "extract": ""}, "zxqw").ok)
check("wikipedia uses the REST summary endpoint", "rest_v1/page/summary" in api._WIKI_REST)
check("weather shim still re-exports api_library", wx.get_weather is api.get_weather and wx.WeatherReport is api.WeatherReport)

# --------------------------------------------------------------------------- profile: family + contacts
section("family + contacts")
with tempfile.TemporaryDirectory() as tmp:
    pv = _vault(Path(tmp) / "p.json")
    check("family + contacts load", pv.family.get("father", {}).get("email") == "daniel.rivera@example.com" and len(pv.contacts) >= 3)
    psenders = pv.priority_senders()
    check("priority senders = family + contacts", {"daniel.rivera@example.com", "maria.rivera@example.org", "grace.okafor@example.com"} <= psenders)
    check("priority names include a contact's surname", any("okafor" in n for n in pv.priority_names()))
    check("update_contact adds, fills blanks only and dedupes", pv.update_contact("Jordan Example", role="Plumber")
          and not pv.update_contact("Jordan Example") and pv.update_contact("jordan example", email="Jordan@Example.com")
          and not pv.update_contact("Jordan Example", email="other@example.com")
          and [c["email"] for c in pv.contacts if c["name"] == "Jordan Example"] == ["jordan@example.com"])
    check("context surfaces family for 'my dad' resolution", "Daniel Rivera" in pv.context() and "daniel.rivera@example.com" in pv.context())
    check("trusted domains are normalised", pv.trusted_domains == ("example.com",))

# --------------------------------------------------------------------------- outlook triage rules
section("outlook triage")


class _FakePortals:
    portals: dict = {}


_suite = es.EmailSuite(None, _FakePortals(), None)
_suite.set_triage_context(priority_senders={"daniel.rivera@example.com"}, priority_names={"tom becker"}, domains=("example.com",), user_name="Alex Rivera")
_M = es.MailItem
check("family + a trusted domain are important (top priority)",
      _suite._is_important(_M("Daniel Rivera <daniel.rivera@example.com>", "Pickup", "be ready", True, "important"))
      and _suite._is_important(_M("Tom Becker <tom.becker@example.com>", "Lease", "renewal fri", True, "important"))
      and _suite._priority_score(_M("x <daniel.rivera@example.com>", "s", "p", True, "important")) >= 2)
check("college recruitment is filtered out",
      not _suite._is_important(_M("Lakeside University Admissions <admissions@lakeside.example>", "Apply now to Lakeside", "your future starts", True, "important")))
check("a name mention is important",
      _suite._is_important(_M("Coach <coach@club.com>", "Great job Alex", "see you", True, "important")))
check("bulk newsletter filtered", not _suite._is_important(_M("newsletter@store.com", "50% off sale", "deal", True, "newsletter")))
check("sender email extraction", es._sender_email("Daniel Rivera <daniel.rivera@example.com>") == "daniel.rivera@example.com")
check("triage rules constant present", "OUTLOOK TRIAGE RULES" in es.OUTLOOK_TRIAGE_RULES and "trusted domain" in es.OUTLOOK_TRIAGE_RULES)
check("no trusted domains -> an unknown sender gets no domain boost",
      not (lambda s: (s.set_triage_context(), s._priority_match(_M("x <someone@example.com>", "s", "p", True, "important")))[1])(es.EmailSuite(None, _FakePortals(), None)))

# --------------------------------------------------------------------------- phase-2 stabilization
section("stabilization: llm classifier / wiki UA / outlook DOM")
check("broadened meta catches 'why didn't you'", _tier("why didn't you check that?").tier == "native" and _tier("why didn't you check that?").reflect)
check("meta also catches 'why won't you'", _tier("why won't you do it?").reflect)
check("extract_json tolerates surrounding prose",
      ir._extract_json('sure thing: {"intent": "API_WIKIPEDIA", "entity": "Apollo 11"} done')["entity"] == "Apollo 11")
check("wikipedia REST UA has app + contact (fixes 403)",
      "JarvisAssistant" in api._WIKI_HEADERS.get("User-Agent", "") and "@" in api._WIKI_HEADERS.get("User-Agent", ""))
check("wiki topic strips 'grab the summary for'", ir._wiki_topic("grab the summary for the Apollo 11 mission").lower().startswith("apollo 11"))
check("InboxUnavailable + mailbox probe exist", issubclass(es.InboxUnavailable, es.EmailError) and hasattr(es, "_MAILBOX_READY_JS"))


class _FakeEngine:
    def __init__(self, reply):
        self._reply = reply

    async def chat(self, prompt, **kwargs):
        return self._reply


class _BadEngine:
    async def chat(self, *a, **k):
        raise RuntimeError("ollama down")


def _cl(text, reply):
    return asyncio.run(ir.classify_llm(text, engine=_FakeEngine(reply), default_location="Denver, CO"))


# Hierarchy: deterministic regex WINS; the LLM is consulted ONLY for the ambiguous 'unknown' bucket.
check("regex ambiguous input returns 'unknown'", ir.classify("handle the thing we discussed").tier == "unknown")
check("regex confident tier short-circuits the LLM (weather)", ir.classify("what's the weather in Denver").tier == "weather")
_apollo = _cl("grab the summary for the apollo 11 mission", '{"intent":"API_WIKIPEDIA","entity":"Apollo 11"}')
check("ambiguous -> LLM -> wikipedia with clean entity", _apollo.tier == "wikipedia" and _apollo.query == "Apollo 11")
# REGEX WINS ABSOLUTELY: a self-reflection question is native even if the LLM would say WEB_SEARCH/wikipedia.
_inv = _cl("why didn't you search the web for that?", '{"intent":"WEB_SEARCH","entity":"that"}')
check("regex NATIVE overrides a wrong LLM (inversion fix)", _inv.tier == "native" and _inv.reflect)
_reflect = _cl("why didn't you open my calendar", '{"intent":"API_WIKIPEDIA","entity":"calendar"}')
check("self-reflection stays native (LLM not allowed to hijack)", _reflect.tier == "native" and _reflect.reflect)
_fallback = asyncio.run(ir.classify_llm("handle the thing we discussed", engine=_BadEngine(), default_location="Denver, CO"))
check("ambiguous + model error -> safe native (never a surprise web search)", _fallback.tier == "native")
_email_llm = _cl("can you handle my inbox", '{"intent":"WEB_SEARCH","entity":"inbox"}')
check("email keyword wins over the LLM -> triage", _email_llm.tier == "email" and _email_llm.action == "triage")

# --------------------------------------------------------------------------- output sanitization / entity / reflection
section("sanitization / entity / reflection")
# Fix 1: strict Outlook rules + IT-warning stripping.
check("outlook rules strip IT warnings + enforce Sender/Summary format",
      "CAUTION" in es.OUTLOOK_TRIAGE_RULES and "Summary:" in es.OUTLOOK_TRIAGE_RULES and "Sender" in es.OUTLOOK_TRIAGE_RULES)
check("IT caution banner removed from a preview",
      es._IT_WARNING_RE.sub("", "CAUTION: This email originated from outside the organization. Hi Alex, see attached.").strip().startswith("Hi Alex"))
# Fix 2: entity isolation + strict-JSON classifier prompt.
check("wiki entity isolates the subject noun (fluff stripped)",
      ir._wiki_topic("hey jarvis grab the wikipedia summary for Apollo 11 please") == "Apollo 11")
check("classifier accepts bare NATIVE + demands core noun",
      ir._CATEGORY_TIER.get("NATIVE") == "native" and "core subject noun" in ir._CLASSIFIER_PROMPT and "valid JSON" in ir._CLASSIFIER_PROMPT)
_llm_apollo = _cl("grab me info on the apollo 11 mission", '{"intent":"API_WIKIPEDIA","entity":"Apollo 11"}')
check("clean LLM entity reaches the wikipedia tier", _llm_apollo.tier == "wikipedia" and _llm_apollo.query == "Apollo 11")
# Fix 3: self-reflection cites the literal trace (no generic apology).
_fake_runner = SimpleNamespace(
    _action_trace=deque(["[task] 'check outlook' -> failed: sign-in needed",
                         "step 1: click(index=3) @ outlook.office.com"]),
    last_outcome=None,
    _memory=SimpleNamespace(errors=SimpleNamespace(entries=[])),
)
_refl = ar.AgentRunner._reflection_context(_fake_runner)
check("reflection injects the literal trace and forbids a generic apology",
      "literal execution trace" in _refl and "Do NOT give a generic AI apology" in _refl and "check outlook" in _refl)

# --------------------------------------------------------------------------- phase 3&4: JSON email + resolver + 2-step wiki
section("email JSON extraction / resolver / wiki search")
# D1/D2 (Phase 9): the LLM maps the request onto the injected roster; code only gates the answer.
with tempfile.TemporaryDirectory() as _tmp:
    _pv = _vault(Path(_tmp) / "p.json")
    _roster = ir.build_roster(_pv.contacts, _pv.family)
check("roster = every contact (name/email/role) + family with relationship",
      any(e["email"] == "hannah.lindqvist@example.com" and e["role"] for e in _roster)
      and {"name": "Daniel Rivera", "email": "daniel.rivera@example.com", "relationship": "Father"} in _roster)


class _RecEngine:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    async def chat(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return self.reply


def _resolve_with(reply, text):
    engine = _RecEngine(reply)
    return asyncio.run(ir.resolve_email_request(text, engine, _roster)), engine


_t, _te = _resolve_with('{"resolved_email": "hannah.lindqvist@example.com", "resolved_name": "Hannah Lindqvist", '
                        '"resolved_role": "Project Manager", "topic": "ask for an extension on my report"}',
                        "email mrs linquist and ask for an extension on my report")
check("prompt injects [ROSTER DATA] as JSON + the spec task and output contract",
      _te.calls[-1]["prompt"].startswith("[ROSTER DATA]: " + json.dumps(_roster))
      and 'map the user\'s request (e.g., "mrs linquist" or "my accountant") to the exact email address' in _te.calls[-1]["prompt"]
      and '{"resolved_email": "exact@email.com", "resolved_name": "Contact Name", "resolved_role": "Role", "topic": "instructions"}'
      in _te.calls[-1]["prompt"] and _te.calls[-1]["prompt"].endswith("Request: email mrs linquist and ask for an extension on my report"))
check("typo 'mrs linquist' -> roster contact, name/role from the roster (not the model)",
      (_t.email, _t.name, _t.role, _t.source) == ("hannah.lindqvist@example.com", "Hannah Lindqvist", "Contact (Project Manager)", "roster")
      and _t.topic == "ask for an extension on my report")
_t, _ = _resolve_with('{"resolved_email": "Daniel.Rivera@Example.com", "resolved_name": "Daniel Rivera", "topic": "the car"}',
                      "email my dad about the car")
check("family via the roster -> Father (case-insensitive email match)", (_t.email, _t.role) == ("daniel.rivera@example.com", "Father"))
_t, _ = _resolve_with('{"resolved_email": "mr.smith@example.com", "resolved_name": "Mr Smith", "topic": "hi"}', "email mr smith about the game")
check("a model-invented address is REJECTED (never staged)", _t.email == "" and _t.source == "" and _t.hint == "Mr Smith")
_t, _ = _resolve_with('{"resolved_email": "grace.okafor@exmaple.com", "resolved_name": "Grace Okafor", "topic": "my invoice"}',
                      "email my accountant about my invoice")
check("a garbled address with an exact roster name resolves by name", _t.email == "grace.okafor@example.com" and _t.name == "Grace Okafor")
_t, _ = _resolve_with('{"resolved_email": "", "resolved_name": "", "topic": "email maria.rivera@example.org about dinner"}',
                      "email my mom about dinner")
check("a roster address the model put in the wrong field is still found (live 7B quirk)",
      (_t.email, _t.role, _t.source) == ("maria.rivera@example.org", "Mother", "roster"))
_t, _ = _resolve_with('{"resolved_email": "", "topic": "tell daniel.rivera@example.com and maria.rivera@example.org"}', "email my parents")
check("...but two different roster addresses is ambiguous -> unresolved", _t.email == "")
_t, _ = _resolve_with('{"resolved_email": "tom.becker@example.com", "topic": "ducks"}', "email daniel.rivera@example.com. send a note about ducks")
check("a typed address always wins (trailing period trimmed, role from the roster)",
      (_t.email, _t.source, _t.role, _t.name) == ("daniel.rivera@example.com", "typed", "Father", "Daniel Rivera"))
_t = asyncio.run(ir.resolve_email_request("email someone@example.com about lunch", _BadEngine(), _roster))
check("model down: a typed address still works (Contact), a name does not guess",
      (_t.email, _t.role) == ("someone@example.com", "Contact")
      and asyncio.run(ir.resolve_email_request("email mrs linquist about lunch", _BadEngine(), _roster)).email == "")
check("the Python fuzzy matcher is gone", not hasattr(ar.AgentRunner, "_match_contact") and not hasattr(ar.AgentRunner, "_resolve_recipient")
      and not hasattr(ir, "extract_email_fields"))
# D3: SUBJECT:/BODY: parser for the native drafter.
_sb = ar._parse_subject_body("SUBJECT: Quick question\nBODY: Hi Grace,\nCan we talk? - Alex")
check("subject/body parser splits the block", _sb[0] == "Quick question" and _sb[1].startswith("Hi Grace"))
check("subject/body parser tolerates no markers", ar._parse_subject_body("just the body text")[1] == "just the body text")
# D4: executive briefing render + UI-garbage stripping.
_tr = es.TriageReport(
    total=5, unread=3,
    important=(es.MailItem("Daniel Rivera <daniel.rivera@example.com>", "Dinner", "be home by 6", True, "important"),),
    filtered=(), digest="Good afternoon, sir. You have 1 item needing your attention: your dad wants you home by 6.",
    elapsed_s=1.0,
)
check("triage render leads with the executive briefing (no robotic header)",
      _tr.render().startswith("Good afternoon") and "Inbox triage:" not in _tr.render())
check("avatar monogram + Webdings stripped from scraped text",
      es._sanitize_scrap("SR - DMV APT") == "DMV APT" and es._sanitize_scrap(" Meeting notes") == "Meeting notes")
# D5: 2-step Wikipedia search -> fetch.
check("wiki search picks the #1 result title",
      api._search_title({"query": {"search": [{"title": "Apollo 11"}, {"title": "Apollo"}]}}) == "Apollo 11")
check("wiki search handles no results", api._search_title({"query": {"search": []}}) == "")

# --------------------------------------------------------------------------- phase 5-7: persona + memory buffers
section("phase 5-7: J.A.R.V.I.S. persona / buffers / history")
check("persona text is the spec's identity, tone and skills",
      persona.IDENTITY.startswith("[IDENTITY]: You are J.A.R.V.I.S., a highly advanced, local autonomous AI assistant")
      and 'Address the user as "sir" or by their first name' in persona.TONE and "Never use generic AI apologies" in persona.TONE
      and "triage Outlook emails" in persona.SKILLS and "you have the agency to do them yourself" in persona.SKILLS)
check("ground rules keep the send-interlock and forbid invented facts",
      "approve send" in persona.GROUND_RULES and "never invent" in persona.GROUND_RULES)
_tool = persona.ToolOutput("weather", "Denver: Sunny, 61°F", "whats the weather", True, at=1000.0)
_mp = persona.build_master_prompt(
    profile=persona.profile_buffer("<user_profile>You are assisting Alex Rivera.</user_profile>",
                                   [{"name": "Grace Okafor", "role": "Accountant", "email": "grace.okafor@example.com"}],
                                   "Frequent habits: web searches x3."),
    tool_state=_tool, draft="To: daniel.rivera@example.com\nSubject: Car", health=persona.health_buffer(["10:00 INFO [jarvis.api] ok"]),
    now=1060.0,
)
check("master prompt carries all four buffers in order",
      all(tag in _mp for tag in ("[IDENTITY]", "[TONE]", "[YOUR SKILLS]", "[PROFILE & HABITS]", "[LATEST SYSTEM DATA]",
                                 "[STAGED EMAIL DRAFT]", "[SYSTEM HEALTH]"))
      and _mp.index("\n[PROFILE & HABITS]:") < _mp.index("\n[LATEST SYSTEM DATA]:") < _mp.index("\n[STAGED EMAIL DRAFT]:")
      < _mp.index("\n[SYSTEM HEALTH]:"))
check("buffer A: profile + contacts + habits", "Alex Rivera" in _mp and "Grace Okafor (Accountant, grace.okafor@example.com)" in _mp
      and "web searches x3" in _mp)
check("buffer B: latest tool output with tool name + age", "(weather for \"whats the weather\", 1 min ago)" in _mp and "61°F" in _mp)
check("buffer D: the literal health trace wording + log line",
      "Here is your literal recent execution trace. Use this to know exactly what you just did or why something failed" in _mp
      and "[jarvis.api] ok" in _mp)
check("synthesis call omits buffer B (data rides in the message)",
      "(provided in the user's message below)" in persona.build_master_prompt(profile="p", tool_state=_tool, include_tool_state=False)
      and "61°F" not in persona.build_master_prompt(profile="p", tool_state=_tool, include_tool_state=False))
check("empty buffers say none (no hallucination bait)",
      "[LATEST SYSTEM DATA]: none" in persona.build_master_prompt(profile="p") and "[STAGED EMAIL DRAFT]: none" in persona.build_master_prompt(profile="p"))
_sd = es.StagedDraft("daniel.rivera@example.com", "Car", "Hey Dad, can I borrow the car?", "", "t1", role="Father")
check("buffer C renders a staged draft (and 'none' / expired)",
      "To: daniel.rivera@example.com (Father)" in persona.draft_buffer(_sd) and "NOT SENT" in persona.draft_buffer(_sd)
      and persona.draft_buffer(None) == "none" and persona.draft_buffer(_sd, expired=True).startswith("none"))
check("staged draft role defaults empty (old call sites unchanged)", es.StagedDraft("a@b.co", "s", "b", "", "t").role == "")
check("health buffer falls back to the action trace", "[task] x" in persona.health_buffer([], fallback=["[task] x"]))
_sp = persona.synthesis_prompt("whats the weather and do i need a jacket", "Sunny, 41°F")
check("synthesis prompt is the spec's instruction verbatim",
      _sp.startswith('The user asked: "whats the weather and do i need a jacket". You silently executed a tool and retrieved this data: Sunny, 41°F')
      and "Synthesize a natural, J.A.R.V.I.S.-style response that answers ALL parts of the user's prompt using this data. "
          "Do not announce that you used a tool." in _sp)
persona.clear_tool_output()
persona.record_tool_output("email triage", "<b>Invoice</b> 1042", prompt="mail?")
check("global _last_tool_output records sanitized raw output",
      persona.last_tool_output() is not None and persona.last_tool_output().tool == "email triage"
      and persona.last_tool_output().output == "Invoice 1042" and persona._last_tool_output is persona.last_tool_output())
persona.clear_tool_output()
_ring = persona.install_log_ring()
check("log ring install is idempotent", persona.install_log_ring() is _ring
      and logging.getLogger("jarvis").handlers.count(_ring) == 1)
_jlog = logging.getLogger("jarvis")
_old_level = _jlog.level
_jlog.setLevel(logging.INFO)
logging.getLogger("jarvis.offline").info("probe line\nsecond line %s", "x" * 400)
_jlog.setLevel(_old_level)
_tail = persona.recent_logs(1)
check("log ring keeps one clipped line per record", _tail and "[jarvis.offline] probe line second line" in _tail[0]
      and len(_tail[0]) <= 220 and "\n" not in _tail[0])
_win = persona.ConversationWindow(max_turns=3)
for _i in range(5):
    _win.add(f"q{_i}", f"a{_i}")
_msgs = _win.messages()
check("conversation window keeps the last N turns as user/assistant pairs",
      len(_win) == 3 and [m["content"] for m in _msgs] == ["q2", "a2", "q3", "a3", "q4", "a4"]
      and [m["role"] for m in _msgs[:2]] == ["user", "assistant"])
_win.add("", "ignored")
check("empty turns are not recorded", len(_win) == 3)
_cm = le.chat_messages("now?", system="SYS", history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                                                      {"role": "tool", "content": "x"}, "junk"])
check("chat messages = system, history (malformed skipped), then the user turn",
      [m["role"] for m in _cm] == ["system", "user", "assistant", "user"] and _cm[-1]["content"] == "now?")

# Runner-level wiring with fakes (no Ollama, no Chrome).


class _CapEngine:
    model = "qwen2.5:14b"

    def __init__(self, reply="Very good, sir."):
        self.reply = reply
        self.calls = []

    async def chat(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class _FakeEmail:
    staging_timeout_s = 600.0

    def __init__(self, draft=None, review=""):
        self._draft = draft
        self.composed = []
        self.compose_kwargs = []
        self.reviews = []
        self.review = review  # what "Gemini" says about every draft ("" = unavailable)
        self.sent = False

    @property
    def pending_draft(self):
        return self._draft

    async def review_tone(self, to, subject, body, role=""):
        self.reviews.append((to, subject, body, role))
        return self.review

    async def compose(self, to, subject, body, *, tone_check=True, role="", tone_notes="", refined=False):
        self.composed.append((to, subject, body, role))
        self.compose_kwargs.append({"tone_check": tone_check, "tone_notes": tone_notes, "refined": refined})
        self._draft = es.StagedDraft(to, subject, body, tone_notes, f"tab{len(self.composed) + 1}", role=role, refined=refined)
        return es.ComposeResult(True, self._draft, "")

    async def confirm_send(self):
        self.sent = True


class _FakeBrowser:
    def __init__(self):
        self.closed = []

    async def close_tab(self, target_id):
        self.closed.append(target_id)
        return True


_RUNNER_METHODS = ("_master_prompt", "_synthesize", "_deliver_tool_result", "_reflection_context", "_revise_draft",
                   "_run_native", "_note_habit", "_replay_golden", "_run_diagnostics", "_run_agent",
                   "_run_free_roam", "_record_roam", "_roam_step_start", "_roam_step_end", "_tone_refine", "_stop_at_human_check", "_block",
                   "_compose_and_stage", "_draft_email", "_run_email_intent", "_resolve_email_request",
                   "_unresolved_recipient", "_mail_compose")


def _fake_runner(tmp, engine, email=None):
    runner = SimpleNamespace(
        _llm_engine=engine, _email=email or _FakeEmail(), _conversation=persona.ConversationWindow(),
        _memory=SimpleNamespace(profile=_vault(Path(tmp) / "p.json"), errors=SimpleNamespace(entries=[])),
        _habits=mem.HabitTracker(Path(tmp) / "h.json"), _golden=mem.TaskMemory(Path(tmp) / "t.json"),
        _action_trace=deque(maxlen=20), _tasks=SimpleNamespace(record_step=lambda *a, **k: None),
        _browser_manager=_FakeBrowser(), _portals=SimpleNamespace(match=lambda text: []), last_outcome=None,
        _site_map=mem.SiteMap(Path(tmp) / "s.json"), _stuck=ar._StuckWatch(), _jarvis_tab_id=None,
        _tabs_before_task=frozenset(), _roam_return_url="", _primary_llm=None,
    )
    for name in _RUNNER_METHODS:
        setattr(runner, name, types.MethodType(getattr(ar.AgentRunner, name), runner))
    return runner


with tempfile.TemporaryDirectory() as _tmp:
    _eng = _CapEngine("Ah, sir - 41°F and sunny. A jacket would be prudent.")
    _r = _fake_runner(_tmp, _eng, _FakeEmail(_sd))
    _r._conversation.add("hello", "Good evening, sir.")
    _reply, _text = asyncio.run(_r._deliver_tool_result("weather and do i need a jacket?", "weather", "Sunny, 41°F"))
    _call = _eng.calls[-1]
    check("tool output is intercepted and synthesized natively",
          _reply.startswith("Ah, sir") and _text == _reply and 'The user asked: "weather and do i need a jacket?"' in _call["prompt"]
          and "Sunny, 41°F" in _call["prompt"])
    check("synthesis gets the master prompt, the staged draft and the history",
          "[IDENTITY]" in _call["system"] and "Hey Dad, can I borrow the car?" in _call["system"]
          and _call["history"][:2] == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Good evening, sir."}])
    check("the tool run lands in buffer B and the conversation window",
          persona.last_tool_output().tool == "weather" and _r._conversation.messages()[-1]["content"].startswith("Ah, sir"))
    _r._llm_engine = _CapEngine(RuntimeError("ollama down"))
    _reply2, _text2 = asyncio.run(_r._deliver_tool_result("report", "report", "AUDIT", structured="AUDIT"))
    check("synthesis failure falls back to the raw data (no regression)", _reply2 == "" and _text2 == "AUDIT")
    _r._llm_engine = _CapEngine("REPLY")
    _reply3, _text3 = asyncio.run(_r._deliver_tool_result("report", "report", "AUDIT", structured="AUDIT"))
    check("a report is kept verbatim under the J.A.R.V.I.S. reply", _reply3 == "REPLY" and _text3 == "REPLY\n\nAUDIT")

    # Native chat: master prompt + history on every call; the turn is remembered.
    _r._llm_engine = _CapEngine("Indeed, sir.")
    _out = asyncio.run(_r._run_native("tell me a joke", ir.Intent("native", query="tell me a joke"), None))
    _nc = _r._llm_engine.calls[-1]
    check("native chat uses the master prompt + rolling history",
          _out.status == "success" and "[YOUR SKILLS]" in _nc["system"] and len(_nc["history"]) >= 2
          and _r._conversation.messages()[-2]["content"] == "tell me a joke")
    _r._action_trace.append("[task] 'check outlook' -> failed: sign-in needed")
    asyncio.run(_r._run_native("why did you fail?", ir.Intent("native", query="why did you fail?", reflect=True), None))
    _rc = _r._llm_engine.calls[-1]["system"]
    check("self-reflection = master prompt + the literal action trace",
          "[IDENTITY]" in _rc and "literal execution trace" in _rc and "check outlook" in _rc)

    # "make it longer": rewrite from history + buffer C, RE-STAGE (same recipient), never send.
    _email = _FakeEmail(_sd)
    _r2 = _fake_runner(_tmp, _CapEngine("SUBJECT: Borrowing the car\nBODY: Hey Dad, could I borrow the car Saturday? "
                                        "I'd use it for the robotics meet and have it back by 6. Thanks! - Alex"), _email)
    _r2._conversation.add("email my dad about the car", _sd.card())
    _rev = asyncio.run(_r2._revise_draft("make it longer", None))
    _rcall = _r2._llm_engine.calls[-1]
    check("revision reads history + buffer C and re-stages the SAME recipient",
          _rev.status == "success" and _email.composed[-1][0] == "daniel.rivera@example.com" and _email.composed[-1][3] == "Father"
          and "robotics meet" in _email.composed[-1][2] and "Hey Dad, can I borrow the car?" in _rcall["system"]
          and any("EMAIL READY FOR REVIEW" in m["content"] for m in _rcall["history"]))
    check("revision never sends; the superseded compose tab is closed",
          not _email.sent and _r2._browser_manager.closed == ["t1"] and "NOT SENT" in _rev.result)
    _r3 = _fake_runner(_tmp, _CapEngine(""), _FakeEmail(_sd))
    _bad = asyncio.run(_r3._revise_draft("make it longer", None))
    check("an empty rewrite keeps the original draft staged", _bad.status == "failed" and not _r3._email.composed)
    check("drafter is told to ghost-write as the user (no butler voice in the email)",
          "writing AS the user" in persona.GHOSTWRITER_NOTE and "no 'sir'" in persona.GHOSTWRITER_NOTE)

# --------------------------------------------------------------------------- draft revision routing
section("phase 5-7: draft revision routing")
check("revision phrases are detected",
      all(ir.is_draft_revision(t) for t in ("make it longer", "can you make the email more formal", "add that I'll be late",
                                             "rewrite it", "okay now make it shorter", "change the subject to Field Trip")))
check("non-revisions and send commands are never revisions",
      not any(ir.is_draft_revision(t) for t in ("write a haiku about autumn", "what's the weather", "approve send", "send it",
                                                 "make a list of my clients", "/mail compose dad | car")))

# --------------------------------------------------------------------------- habits
section("phase 5-7: habits")
with tempfile.TemporaryDirectory() as _tmp:
    _ht = mem.HabitTracker(Path(_tmp) / "h.json")
    for _ in range(3):
        _ht.note("web", when=datetime(2026, 10, 4, 19, 0))
    _ht.note("weather", when=datetime(2026, 10, 4, 8, 0))
    _ht.note("not-a-tier")
    check("habit summary ranks requests + the usual time of day",
          _ht.summary() == "Frequent habits: web searches x3, weather checks x1; usually active in the evening.")
    check("habits persist", mem.HabitTracker(Path(_tmp) / "h.json").summary() == _ht.summary())
check("no habits -> empty line", mem.HabitTracker(Path(tempfile.gettempdir()) / "jarvis_no_such_habits.json").summary() == "")

# --------------------------------------------------------------------------- captchas are left to the user
section("captcha guard")


def _human_check_run(*answers):
    """Run the guard against a page that gives these answers; returns (stopped, message, page reads)."""
    from contextlib import asynccontextmanager
    reads, left, real, wait = [], list(answers), ar.cdp_page, ar._HUMAN_CHECK_RECHECK_S

    class _Page:
        async def evaluate(self, expression, *, arg=None):
            reads.append(expression)
            return left.pop(0)

    @asynccontextmanager
    async def _open(_manager, _target=None):
        yield _Page()

    agent = SimpleNamespace(stopped=False)
    agent.stop = lambda: setattr(agent, "stopped", True)
    with tempfile.TemporaryDirectory() as folder:
        runner = _fake_runner(folder, _CapEngine())
        runner._blocked = None
        ar.cdp_page, ar._HUMAN_CHECK_RECHECK_S = _open, 0
        try:
            asyncio.run(runner._stop_at_human_check(agent, "tab1"))
        finally:
            ar.cdp_page, ar._HUMAN_CHECK_RECHECK_S = real, wait
    return agent.stopped, str(runner._blocked or ""), len(reads)


_hc = _human_check_run(True, True)
check("a captcha page stops the agent and asks the user to solve it", _hc[0] and "solve it in the Jarvis Chrome" in _hc[1])
check("a normal page is left alone", _human_check_run(False) == (False, "", 1))
check("a check that clears by itself does not stop the task", _human_check_run(True, False) == (False, "", 2))

# --------------------------------------------------------------------------- chaos-mode diagnostics (now /diagnostics)
section("phase 5-7: chaos-mode diagnostics (/diagnostics)")
check("the chaos check moved to /diagnostics (and /diag)", parse_command("/diagnostics") == ("diagnostics", "")
      and parse_command("/diag")[0] == "diagnostics"
      and QueuedTask(9, "/diagnostics", "diagnostics", "", datetime.now()).label == "System diagnostics")
check("/test exact trigger in the router (now Free Roam)", ir.classify("/test").tier == "roam" and ir.is_test_command("/TEST")
      and not ir.is_test_command("/testing") and ir.classify("test my python code").tier != "roam")
from interfaces import discord_bot  # noqa: E402

check("discord runs /diagnostics directly", discord_bot.route("/diagnostics", is_dm=False).action == "run")


def _probe(name, ok, delay=0.0, boom=False):
    async def run():
        await asyncio.sleep(delay)
        if boom:
            raise ConnectionError("wttr.in unreachable")
        return st.ProbeResult(name, ok, "fine" if ok else "bad", delay)
    return name, run


_steps_seen = []
_rep = asyncio.run(st.run_stress_test([_probe("Weather API", True), _probe("Wikipedia API", False, boom=True),
                                       _probe("Web navigation", True, delay=0.5), _probe("Local model", True)],
                                      timeout_s=0.2, on_progress=_steps_seen.append))
check("probes chain in order; a crash and a timeout are contained as FAILs",
      [r.name for r in _rep.results] == ["Weather API", "Wikipedia API", "Web navigation", "Local model"]
      and [r.ok for r in _rep.results] == [True, False, False, True] and "ConnectionError" in _rep.results[1].detail
      and "timed out" in _rep.results[2].detail and len(_steps_seen) == 4)
check("partial pass -> incomplete with an in-character headline",
      _rep.status == "incomplete" and _rep.passed == 2 and "System diagnostics complete, sir" in _rep.headline()
      and "Wikipedia API" in _rep.headline())
_ok_rep = asyncio.run(st.run_stress_test([_probe("A", True), _probe("B", True)]))
check("all pass -> success", _ok_rep.status == "success" and _ok_rep.ok and "All 2 subsystems nominal" in _ok_rep.headline())
check("render lists PASS/FAIL lines + a result total", "[PASS] Weather API" in _rep.render() and "[FAIL] Wikipedia API" in _rep.render()
      and "Result: 2/4 subsystems nominal" in _rep.render())
check("default gauntlet = weather, wikipedia, web navigation, local model",
      [n for n, _ in st.default_probes(location="x", browser_manager=None, engine=None)]
      == ["Weather API", "Wikipedia API", "Web navigation", "Local model"])
check("diagnostic directive asks for the witty 'diagnostics complete' report",
      "System diagnostics complete" in st.DIAGNOSTIC_DIRECTIVE and "witty" in st.DIAGNOSTIC_DIRECTIVE)
with tempfile.TemporaryDirectory() as _tmp:
    _te = _CapEngine("System diagnostics complete, sir. Three of four subsystems purring.")
    _tr2 = _fake_runner(_tmp, _te)
    _real_probes = st.default_probes
    st.default_probes = lambda **kw: [_probe("Weather API", True), _probe("Local model", False)]
    try:
        _tout = asyncio.run(_tr2._run_diagnostics(None))
    finally:
        st.default_probes = _real_probes
    check("/test routes the combined output through native synthesis",
          _tout.result.startswith("System diagnostics complete, sir.") and "[FAIL] Local model" in _tout.result
          and _tout.status == "incomplete" and st.DIAGNOSTIC_DIRECTIVE in _te.calls[-1]["prompt"]
          and "[PASS] Weather API" in _te.calls[-1]["prompt"])

# --------------------------------------------------------------------------- universal golden path
section("phase 5-7: universal golden path + pruning")
_DDG, _WRONG, _RIGHT = "https://html.duckduckgo.com/html/?q=x", "https://spam.example/x", "https://en.wikipedia.org/wiki/J.A.R.V.I.S."
_run_steps = [
    {"action": "navigate", "params": {"url": _DDG}, "url": "about:blank", "ok": True},
    {"action": "click", "params": {"index": 3}, "url": _DDG, "ok": True},       # -> wrong page
    {"action": "scroll", "params": {"down": True}, "url": _WRONG, "ok": True},   # reading the dead end
    {"action": "go_back", "params": {}, "url": _WRONG, "ok": True},              # backs out of it
    {"action": "click", "params": {"index": 7}, "url": _DDG, "ok": False},      # failed click
    {"action": "wait", "params": {"seconds": 2}, "url": _DDG, "ok": True},       # filler
    {"action": "click", "params": {"index": 9}, "url": _DDG, "ok": True},       # -> right page
    {"action": "scroll", "params": {"down": True}, "url": _RIGHT, "ok": True},   # read the answer
    {"action": "done", "params": {"text": "x"}, "url": _RIGHT, "ok": True},
]
_pp = mem.prune_path(_run_steps, final_url=_RIGHT)
check("4 URL hops collapse to the direct line (dead ends stripped)",
      _pp.collapsed and _pp.url == _RIGHT and _pp.hops_before == 4 and _pp.hops_after == 1 and _pp.dead_ends == 2
      and list(_pp.actions) == [f"navigate(url={_RIGHT!r})", "scroll(down=True)"] and "4 hop(s) -> 1" in _pp.describe())
_tok = mem.prune_path(_run_steps, final_url="https://x.com/cb?code=abc123")
check("a one-time-token destination is never saved; dead ends still pruned",
      not _tok.collapsed and "code=abc123" not in " ".join(_tok.actions)
      and _tok.actions == (f"navigate(url={_DDG!r})", "click(index=9)", "scroll(down=True)"))
check("reusable_url rejects sign-in pages, blanks and tokens",
      mem.reusable_url(_RIGHT) and not mem.reusable_url("https://login.microsoftonline.com/x")
      and not mem.reusable_url("about:blank") and not mem.reusable_url("https://a.com/?access_token=1"))
with tempfile.TemporaryDirectory() as _tmp:
    _gm = mem.TaskMemory(Path(_tmp) / "t.json")
    _gm.record("okay thanks", ["navigate(url='https://html.duckduckgo.com/html/')"])  # a legacy, hint-only entry
    check("legacy entries stay hint-only (never replayed directly)", _gm.lookup_route("okay thanks") is None and _gm.lookup("okay thanks"))
    _gm.record_route("Hey Jarvis, grab the Apollo 11 summary", {"tier": "wikipedia", "tool": "wikipedia", "params": {"title": "Apollo 11"}},
                     hops_before=2, hops_after=1)
    _gm.mark_used("grab the apollo 11 summary")
    _gm.record_route("grab the apollo 11 summary", {"tier": "wikipedia", "tool": "wikipedia", "params": {"title": "Apollo 11"}})
    check("route record/lookup by normalized prompt; replay count survives a re-record",
          _gm.lookup_route("grab the Apollo 11 summary!")["params"]["title"] == "Apollo 11"
          and _gm.lookup("grab the apollo 11 summary") == "api:wikipedia(title='Apollo 11')"
          and _gm.stats() == {"paths": 2, "routes": 1, "replays": 1})
    check("forget drops a stale route", _gm.forget("grab the apollo 11 summary") and _gm.lookup_route("grab the apollo 11 summary") is None)
    check("a route without a tier is rejected", not _gm.record_route("x", {"url": "https://a.com"}))
check("golden replay obeys 'regex wins absolutely'",
      ir.golden_replay_allowed("wikipedia", "unknown") and ir.golden_replay_allowed("weather", "weather")
      and ir.golden_replay_allowed("browser", "web") and not ir.golden_replay_allowed("browser", "native")
      and not ir.golden_replay_allowed("web", "email") and not ir.golden_replay_allowed("", "unknown"))
with tempfile.TemporaryDirectory() as _tmp:
    _gr_runner = _fake_runner(_tmp, _CapEngine())
    _called = []

    async def _fake_tool(*args, **kwargs):
        _called.append((args, kwargs))
        return SimpleNamespace(status="success", result="ok")

    _gr_runner._run_weather = _fake_tool
    _gr_runner._run_wikipedia = _fake_tool
    _gr_runner._run_browser_task = _fake_tool
    _gr_runner._golden.record_route("handle the thing we discussed", {"tier": "wikipedia", "params": {"title": "Apollo 11"}})
    asyncio.run(_gr_runner._replay_golden("handle the thing we discussed", None))
    check("an ambiguous request replays its route directly (search hop + classifier skipped)",
          _called and _called[-1][0][0] == "Apollo 11" and _called[-1][1].get("exact") is True)
    _gr_runner._golden.record_route("okay thanks", {"tier": "browser", "url": "https://html.duckduckgo.com/html/?q=okay+thanks"})
    _stale = asyncio.run(_gr_runner._replay_golden("okay thanks", None))
    check("a stale route that contradicts confident regex is pruned, not replayed",
          _stale is None and _gr_runner._golden.lookup_route("okay thanks") is None and len(_called) == 1)
    _gr_runner._golden.record_route("find cat videos", {"tier": "web", "url": "https://www.youtube.com/results?search_query=cat"})
    asyncio.run(_gr_runner._replay_golden("find cat videos", None))
    _direct = _called[-1][1].get("direct")
    check("a browser route opens the pruned destination directly",
          _direct is not None and _direct.kind == "golden" and _direct.url.startswith("https://www.youtube.com/results")
          and "already opened" in _direct.note)
check("time-sensitive asks are detected (never pinned to one page)",
      mem.is_time_sensitive("latest AI news") and mem.is_time_sensitive("what's the score of the broncos game today")
      and not mem.is_time_sensitive("find the jarvis wikipedia page") and not mem.is_time_sensitive("Apollo 11"))


def _hitem(actions, url, error=None):
    out = type("O", (), {"action": [_GAct(a) for a in actions]})()
    return type("H", (), {"model_output": out, "result": [_GRes(error)], "state": SimpleNamespace(url=url)})()


_bh = SimpleNamespace(history=[
    _hitem([{"navigate": {"url": _DDG}}], "about:blank"),
    _hitem([{"click": {"index": 3}}], _DDG),
    _hitem([{"go_back": {}}], _WRONG),
    _hitem([{"click": {"index": 9}}], _DDG),
    _hitem([{"done": {"text": "x"}}], _RIGHT),
])
with tempfile.TemporaryDirectory() as _tmp:
    _rb = _fake_runner(_tmp, _CapEngine())
    _rb._record_browser_golden = types.MethodType(ar.AgentRunner._record_browser_golden, _rb)
    _rb._record_browser_golden("find the jarvis wiki page", _bh, "web")
    _saved = _rb._golden.entries["find the jarvis wiki page"]
    check("a successful browser run is saved as its pruned direct-line route",
          _rb._golden.lookup_route("find the jarvis wiki page") == {"tier": "web", "tool": "browser", "url": _RIGHT}
          and _saved["hops"] == {"before": 4, "after": 1} and _saved["actions"] == [f"navigate(url={_RIGHT!r})"])
    _rb._record_browser_golden("latest AI news", _bh, "web")
    check("a time-sensitive run keeps pruned steps as a hint only (no stale replay)",
          _rb._golden.lookup_route("latest AI news") is None and "click(index=9)" in _rb._golden.lookup("latest AI news")
          and "click(index=3)" not in _rb._golden.lookup("latest AI news"))
check("API endpoints for routes", api.wiki_rest_url("Apollo 11").endswith("/page/summary/Apollo_11")
      and api.weather_api_url("Denver, CO") == "https://wttr.in/Denver,+CO?format=j1")
persona.clear_tool_output()

# --------------------------------------------------------------------------- phase 7: real email dispatch
section("phase 7: approve send drives Outlook (no phantom send)")
check("send selectors are exact (no substring 'Send' match like 'Send feedback')",
      not any(":has-text(" in s for s in es._SEND_SELECTORS) and 'button:text-is("Send")' in es._SEND_SELECTORS)
check("recipient check: address or its mailbox part in the To well",
      es._to_matches("Daniel Rivera daniel.rivera@example.com", "daniel.rivera@example.com") and es._to_matches("daniel.rivera", "daniel.rivera@example.com")
      and not es._to_matches("Somebody Else", "daniel.rivera@example.com") and not es._to_matches("", ""))
check("body check is whitespace-insensitive on the opening",
      es._body_matches("Hey Dad,\n\nCould I borrow  the car?\n-- Sent from Outlook", "Hey Dad,\nCould I borrow the car?")
      and not es._body_matches("-- Sent from Outlook", "Hey Dad"))
_d7 = es.StagedDraft("daniel.rivera@example.com", "Car", "Hey Dad", "", "t1")
check("composer problems name every field that did not take",
      es._composer_problems({"composer": True, "to": "", "subject": "", "body": "", "send": False}, _d7)
      == ["recipient daniel.rivera@example.com", "subject", "message body", "Send button"]
      and es._composer_problems({"composer": True, "to": "daniel.rivera@example.com", "subject": "Car", "body": "Hey Dad", "send": True}, _d7) == [])
check("send verdict: unreadable page is never 'sent'; error wins; open composer = pending; closed = sent",
      es._send_verdict({}, "Car") == ("pending", "")
      and es._send_verdict({"composer": True, "subject": "Car", "error": "Check the names"}, "Car") == ("error", "Check the names")
      and es._send_verdict({"composer": True, "subject": "Car", "error": ""}, "Car")[0] == "pending"
      and es._send_verdict({"composer": False, "subject": "", "error": ""}, "Car")[0] == "sent")


class _FakeOutlookPage:
    """A tiny Outlook: New mail opens a composer, typing fills the focused field, Send closes it (or not)."""

    def __init__(self, mode=""):
        self.mode, self.composer, self.focus = mode, False, None
        self.fields = {"to": "", "subject": "", "body": ""}
        self.error, self.sent, self.send_clicks = "", None, 0

    async def evaluate(self, js, *, arg=None):
        if js is es._MAILBOX_READY_JS:
            return json.dumps({"ready": True, "signin": False, "host": "outlook.office.com"})
        if js is es._COMPOSER_STATE_JS:
            return json.dumps({"composer": self.composer, "send": self.composer, "error": self.error, **self.fields})
        if js is es._FOCUS_FIELD_JS:
            self.focus = {es._TO_FIELD_SELECTORS[0]: "to", es._SUBJECT_FIELD_SELECTORS[0]: "subject",
                          es._BODY_FIELD_SELECTORS[0]: "body"}[arg[0]]
            return arg[0]
        return None

    async def safe_click_with_retry(self, selectors, **kwargs):
        if list(selectors) == list(es._NEW_MAIL_SELECTORS):
            self.composer = True
        elif list(selectors) == list(es._SEND_SELECTORS):
            self.send_clicks += 1
            if self.mode == "error":
                self.error = "This message must have at least one recipient."
            elif self.mode != "stuck":
                self.sent, self.composer = dict(self.fields), False
        return ClickResult(True, selectors[0], "", 1)

    async def insert_text(self, text):
        if not (self.focus == "to" and self.mode == "noto"):
            self.fields[self.focus] += text

    async def press_key(self, key):
        if key == "Enter" and self.focus == "body":
            self.fields["body"] += "\n"


def _send_with(page):
    @contextlib.asynccontextmanager
    async def fake_cdp_page(browser, target_id=None):
        yield page

    portals = SimpleNamespace(
        portals={"outlook": object()},
        open=lambda *a, **k: asyncio.sleep(0, SimpleNamespace(target_id="send-tab", sign_in=SimpleNamespace(ok=True, detail="", headline=""))),
    )
    suite = es.EmailSuite(_FakeBrowser(), portals, None)
    suite._draft = es.StagedDraft("daniel.rivera@example.com", "Borrowing the car", "Hey Dad,\nCan I borrow it?\n- Alex", "", "staging-tab")
    real_cdp, real_wait = es.cdp_page, es._SEND_CONFIRM_S
    es.cdp_page, es._SEND_CONFIRM_S = fake_cdp_page, 1.0
    try:
        steps = []
        result = asyncio.run(suite.confirm_send(on_progress=steps.append))
    finally:
        es.cdp_page, es._SEND_CONFIRM_S = real_cdp, real_wait
    return result, suite, steps


_ok_page = _FakeOutlookPage()
_res, _suite, _steps = _send_with(_ok_page)
check("approve send: Outlook -> New mail -> typed fields -> Send -> confirmed",
      _res.ok and "confirmed" in _res.detail and _ok_page.sent == {"to": "daniel.rivera@example.com", "subject": "Borrowing the car",
                                                                     "body": "Hey Dad,\nCan I borrow it?\n- Alex"}
      and _steps[:2] == ["opening Outlook", "clicking New mail"] and "waiting for Outlook to confirm the send" in _steps)
check("a confirmed send clears the draft and closes the old staging tab",
      _suite.pending_draft is None and _suite._browser.closed == ["staging-tab"])
_stuck = _FakeOutlookPage("stuck")
_res, _suite, _ = _send_with(_stuck)
check("a click Outlook never confirms is NOT reported as sent (the old phantom)",
      not _res.ok and "did not confirm" in _res.detail and "Sent Items" in _res.detail and _suite.pending_draft is not None)
_res, _suite, _ = _send_with(_FakeOutlookPage("error"))
check("an Outlook send error is surfaced, draft kept", not _res.ok and "must have at least one recipient" in _res.detail
      and _suite.pending_draft is not None)
_noto = _FakeOutlookPage("noto")
_res, _suite, _ = _send_with(_noto)
check("if the recipient never lands, Send is never clicked",
      not _res.ok and "did NOT click Send" in _res.detail and _noto.send_clicks == 0 and _noto.sent is None)

# --------------------------------------------------------------------------- phase 7: spacing + table protection
section("phase 7: report spacing + table protection")
_spaced = (
    "PRIORITY REPORT\n" + "=" * 60 + "\n\n🔴 ACTION REQUIRED\n" + "─" * 60 + "\n\n"
    "• Invoice 1042 — overdue 3 days\n  [From]: Grace Okafor\n\n"
    "• Lease renewal — due Friday\n  [From]: Tom Becker\n\n"
    "🟢 NOTHING TO DO\n" + "─" * 60 + "\n\n• Project kickoff notes: read\n\n• Team lunch photos: read"
)
check("synthesis prompt carries the [FORMATTING RULE] verbatim",
      persona.FORMATTING_RULE in persona.synthesis_prompt("report", "x")
      and persona.FORMATTING_RULE.startswith("[FORMATTING RULE]: If the tool output contains a structured ASCII table, report, or list")
      and "append the EXACT raw table below it" in persona.FORMATTING_RULE)
_mangled = ("Here is the report, sir.\n\n"
            "PRIORITY REPORT\n=====\n"
            "- Invoice 1042 — overdue 3 days, Grace Okafor\n- Lease renewal — due Friday\n"
            "Project kickoff notes: read\n\nShall I draft a note to Mr. Becker, sir?")
_cp = persona.conversational_part(_mangled, _spaced)
check("a model's copy of the table is cut; its intro and closing remark are kept",
      _cp == "Here is the report, sir.\n\nShall I draft a note to Mr. Becker, sir?")
check("prose that merely mentions an item is not mistaken for the table",
      persona.conversational_part("That invoice of yours probably needs attention first, sir.", _spaced)
      == "That invoice of yours probably needs attention first, sir.")
with tempfile.TemporaryDirectory() as _tmp:
    _rt = _fake_runner(_tmp, _CapEngine(_mangled))
    _, _shown = asyncio.run(_rt._deliver_tool_result("anything urgent?", "report", _spaced, structured=_spaced,
                                                      fallback_intro="Here is the report, sir."))
    check("the exact audit is shown once, untouched, under the intro",
          _shown.startswith("Here is the report, sir.\n\nShall I draft") and _shown.endswith(_spaced)
          and _shown.count("PRIORITY REPORT") == 1)
    _rt._llm_engine = _CapEngine(RuntimeError("down"))
    _, _shown2 = asyncio.run(_rt._deliver_tool_result("anything urgent?", "report", _spaced, structured=_spaced,
                                                       fallback_intro="Here is the report, sir."))
    check("model down -> deterministic intro + the exact audit", _shown2 == "Here is the report, sir.\n\n" + _spaced)
check("space_out: blank line around top-level list items, sub-items attached",
      persona.space_out("Sir, three items:\n- One\n  - detail\n- Two\nThat is all.")
      == "Sir, three items:\n\n- One\n  - detail\n\n- Two\n\nThat is all.")
check("space_out leaves fenced code alone",
      persona.space_out("Code:\n```\n- a\n- b\n```") == "Code:\n```\n- a\n- b\n```")
check("/test directive defers to the formatting rule", "[FORMATTING RULE]" in st.DIAGNOSTIC_DIRECTIVE
      and "do not rewrite it" in st.DIAGNOSTIC_DIRECTIVE)

# --------------------------------------------------------------------------- phase 8: smart search extraction
section("phase 8: smart search extraction (web + YouTube)")


class _RouteEngine:
    """Answers the intent classifier and the search-query extractor differently."""

    def __init__(self, query_reply):
        self.query_reply = query_reply
        self.calls = []

    async def chat(self, prompt, **kwargs):
        self.calls.append(prompt)
        if prompt.startswith(ir._SEARCH_EXTRACT_PROMPT):
            if isinstance(self.query_reply, Exception):
                raise self.query_reply
            return self.query_reply
        if "Classify this request" in prompt:
            return '{"intent": "WEB_SEARCH", "entity": "x"}'
        return ""


_CAFE = "im looking to book a table at blue fig cafe. are they still open"
check("extractor prompt carries the spec's examples + JSON contract",
      ir._SEARCH_EXTRACT_PROMPT.startswith("Extract the core search query from this prompt. Strip all conversational commands.")
      and '"im looking to book a table at blue fig cafe. are they still open" -> "Blue Fig Cafe Denver hours"' in ir._SEARCH_EXTRACT_PROMPT
      and '"browse youtube shorts dont output anything" -> "shorts"' in ir._SEARCH_EXTRACT_PROMPT
      and 'Output ONLY valid JSON: {"search_query": "extracted text"}' in ir._SEARCH_EXTRACT_PROMPT)
_qe = _RouteEngine('{"search_query": "Blue Fig Cafe Denver hours"}')
check("LLM JSON extraction isolates the core query (with the home city for local places)",
      asyncio.run(ir.extract_search_query(_CAFE, _qe, default_location="Denver, CO")) == "Blue Fig Cafe Denver hours"
      and "Denver, CO" in _qe.calls[-1] and _qe.calls[-1].endswith(f"Prompt: {_CAFE}"))
_ve = _RouteEngine('{"search_query": "shorts"}')
check("YouTube extraction", asyncio.run(ir.extract_search_query("browse youtube shorts dont output anything just browse", _ve, kind="video"))
      == "shorts" and "YouTube search" in _ve.calls[-1])
check("model down -> regex fallback (never crashes)",
      asyncio.run(ir.extract_search_query("search for python decorators", _RouteEngine(RuntimeError("down"))))
      == bt.extract_search_entity("search for python decorators"))
check("a paragraph or empty reply is rejected -> fallback",
      asyncio.run(ir.extract_search_query("search for python decorators", _RouteEngine('{"search_query": "' + "word " * 20 + '"}')))
      == "python decorators" and ir._clean_query("") == "" and ir._clean_query('"quoted query"') == "quoted query")
check("search_route builds the URL from the clean query",
      bt.search_route("Blue Fig Cafe Denver hours").url == "https://html.duckduckgo.com/html/?q=Blue+Fig+Cafe+Denver+hours"
      and bt.search_route("shorts", "video").url == "https://www.youtube.com/results?search_query=shorts"
      and bt.search_route("  ") is None)
with tempfile.TemporaryDirectory() as _tmp:
    _r8 = _fake_runner(_tmp, _RouteEngine('{"search_query": "Blue Fig Cafe Denver hours"}'))
    _launched = []

    async def _capture_browser(instruction, notifier, **kwargs):
        _launched.append(kwargs)
        return SimpleNamespace(status="success", result="ok")

    _r8._run_browser_task = _capture_browser
    asyncio.run(_r8._run_agent(_CAFE, None))
    _d8 = _launched[-1].get("direct")
    check("a web request opens the extracted query, never the literal sentence",
          _d8 is not None and _d8.url == "https://html.duckduckgo.com/html/?q=Blue+Fig+Cafe+Denver+hours"
          and "looking" not in _d8.url and _launched[-1].get("tier") == "web")
    _r8._llm_engine = _RouteEngine('{"search_query": "shorts"}')
    asyncio.run(_r8._run_agent("browse youtube shorts dont output anything just browse", None))
    check("a YouTube request opens the extracted query",
          _launched[-1]["direct"].url == "https://www.youtube.com/results?search_query=shorts" and _launched[-1]["direct"].kind == "video")

# --------------------------------------------------------------------------- phase 8: free roam
section("phase 8: /test free roam")
check("/test, 'take a break', 'free roam' -> Free Roam",
      all(ir.classify(t).tier == "roam" for t in ("/test", "take a break", "Jarvis, take a break.", "free roam", "go free roam",
                                                  "free roam mode", "go explore")))
check("only a bare command triggers it (not mid-sentence)",
      not any(ir.classify(t).tier == "roam" for t in ("I need to take a break from studying", "what is free roam in gta?",
                                                      "test my python code")))
check("/test is the Free Roam command", parse_command("/test") == ("test", "")
      and QueuedTask(9, "/test", "test", "", datetime.now()).label == "Free Roam (/test)")
check("discord queues /test (so it can be stopped) and 'stop' cancels the running task",
      discord_bot.route("/test", is_dm=False).action == "enqueue" and discord_bot.route("stop", is_dm=False).action == "stop"
      and discord_bot.route("cancel", is_dm=True).action == "stop" and discord_bot.route("cancel draft", is_dm=True).command == "/mail discard")
check("the Free Roam prompt is the spec's text, 100 steps per leg",
      ar.FREE_ROAM_TASK.startswith("[TASK]: You are in Free Roam mode. Browse github.com, news.ycombinator.com, or youtube.com.")
      and "DO NOT use the 'done' tool until you reach your step limit. Run until manually terminated." in ar.FREE_ROAM_TASK
      and ar.FREE_ROAM_MAX_STEPS == 100)
check("read-only guard-rails (no likes/subscribes/stars/votes/comments, no sign-in, stay on 3 sites)",
      all(word in ar.FREE_ROAM_RULES for word in ("Subscribe", "Star", "upvote", "comment", "never sign in", "off-limits")))
check("domain fence covers the three sites and their subdomains only",
      ar._roam_allowed("https://github.com/trending") and ar._roam_allowed("https://news.ycombinator.com/item?id=1")
      and ar._roam_allowed("https://m.youtube.com/watch?v=x") and not ar._roam_allowed("https://evilgithub.com/")
      and not ar._roam_allowed("https://accounts.google.com/signin"))
_GH, _GHT, _GHX = "https://github.com/explore", "https://github.com/trending", "https://github.com/topics/oops"
_roam_steps = [
    {"action": "navigate", "params": {"url": _GH}, "url": "about:blank", "ok": True},
    {"action": "click", "params": {"index": 4}, "url": _GH, "ok": True},           # -> wrong page
    {"action": "go_back", "params": {}, "url": _GHX, "ok": True},                 # backs out: dead end
    {"action": "click", "params": {"index": 9}, "url": _GH, "ok": False},         # wrong click
    {"action": "click", "params": {"index": 12}, "url": _GH, "ok": True},         # -> trending
    {"action": "scroll", "params": {"down": True}, "url": _GHT, "ok": True},
    {"action": "click", "params": {"index": 3}, "url": _GHT, "ok": True},         # -> sign-in wall
]
_places, _dead = mem.prune_session(_roam_steps, final_url="https://login.microsoftonline.com/x",
                                   titles={_GHT: "Trending repositories on GitHub today"})
check("roam pruning keeps direct URLs, drops backed-out pages, wrong clicks and sign-in walls",
      [p.url for p in _places] == [_GH, _GHT] and _dead == 2 and _places[1].title == "Trending repositories on GitHub today"
      and _places[1].hops == 4)
with tempfile.TemporaryDirectory() as _tmp:
    _sm = mem.SiteMap(Path(_tmp) / "site.json", per_host=3)
    check("site map records new pages once", _sm.record(_places[1]) and not _sm.record(_places[1])
          and _sm.record(mem.Place("https://news.ycombinator.com/ask", "Ask HN", 3)))
    check("site map rejects non-reusable URLs", not _sm.record(mem.Place("https://github.com/x?token=abc", "x", 2)))
    check("shortcuts reach tasks that name the site (or its alias) or start on it",
          _GHT in _sm.context("find the trending python repos on github")
          and "news.ycombinator.com/ask" in _sm.context("what's on hacker news today")
          and _GHT in _sm.context("read this", url="https://github.com/torvalds")
          and _sm.context("what's the weather") == "")
    for _i in range(5):
        _sm.record(mem.Place(f"https://github.com/p{_i}", f"P{_i}", 2))
    check("site map is capped per site and persists", mem.SiteMap(Path(_tmp) / "site.json").stats()["pages"] <= 4
          and mem.SiteMap(Path(_tmp) / "site.json").stats()["sites"] == 2)
    check("a full site still takes new pages (most visited kept, then the most recent)",
          "github.com/p4" in _sm.context("github") and _GHT in _sm.context("github") and "github.com/p0" not in _sm.context("github"))


def _ritem(url, title, actions, error=None):
    out = type("O", (), {"action": [_GAct(a) for a in actions]})()
    return type("H", (), {"model_output": out, "result": [_GRes(error)], "state": SimpleNamespace(url=url, title=title)})()


_roam_hist = SimpleNamespace(history=[
    _ritem("about:blank", "", [{"navigate": {"url": "https://news.ycombinator.com/"}}]),
    _ritem("https://news.ycombinator.com/", "Hacker News", [{"click": {"index": 5}}]),
    _ritem("https://news.ycombinator.com/item?id=7", "Some thread", [{"go_back": {}}]),
    _ritem("https://news.ycombinator.com/", "Hacker News", [{"click": {"index": 30}}]),
    _ritem("https://news.ycombinator.com/show", "Show HN", [{"scroll": {"down": True}}]),
])
with tempfile.TemporaryDirectory() as _tmp:
    _rr = _fake_runner(_tmp, _CapEngine())
    check("a finished (or interrupted) leg is pruned into the site map",
          _rr._record_roam(_roam_hist) == 2 and "news.ycombinator.com/show" in _rr._site_map.context("hacker news")
          and "item?id=7" not in _rr._site_map.context("hacker news") and _rr._record_roam(None) == 0)

    _legs_seen = []

    async def _legs(site, leg):  # mimics a real leg: tallies in `finally`, so the interrupted one counts too
        _legs_seen.append(site)
        try:
            if leg == 3:
                raise asyncio.CancelledError
            return ({1: 100, 2: 40}[leg], 0)
        finally:
            _rr._roam_stats["steps"] += {1: 100, 2: 40, 3: 7}[leg]
            _rr._roam_stats["learned"] += {1: 3, 2: 2, 3: 1}[leg]

    _rr._free_roam_leg = _legs
    try:
        asyncio.run(_rr._run_free_roam())
        _cancelled = False
    except asyncio.CancelledError:
        _cancelled = True
    _roam_mem = persona.last_tool_output()
    check("Free Roam runs leg after leg (rotating sites) until Ctrl+C cancels it; the interrupted leg still counts",
          _cancelled and _legs_seen == list(ar.FREE_ROAM_SITES) and _roam_mem is not None and _roam_mem.tool == "free roam"
          and "147 step(s)" in _roam_mem.output and "6 new page(s)" in _roam_mem.output)

    async def _dead_legs(site, leg):
        return (0, 0)

    _rr._free_roam_leg = _dead_legs
    _stopped = asyncio.run(_rr._run_free_roam())
    check("legs that cannot run at all end Free Roam instead of spinning",
          _stopped.status == "failed" and "no progress" in _stopped.result and _stopped.source == "test")

    _nav = []

    @contextlib.asynccontextmanager
    async def _fake_tab(browser, target_id=None):
        async def evaluate(js, *, arg=None):
            if "location.assign" in js:  # only real moves count; the captcha check just reads the page
                _nav.append(arg)
        yield SimpleNamespace(evaluate=evaluate)

    _fed = []
    _rr._primary_llm = SimpleNamespace(feedback=SimpleNamespace(put=_fed.append))
    _rr._roam_return_url = "https://news.ycombinator.com/show"

    def _roam_agent(url):
        async def current_url():
            return url
        session = SimpleNamespace(agent_focus_target_id="t9", get_current_page_url=current_url)
        return SimpleNamespace(state=SimpleNamespace(n_steps=4), browser_session=session)

    _real_cdp = ar.cdp_page
    ar.cdp_page = _fake_tab
    try:
        asyncio.run(_rr._roam_step_start(_roam_agent("https://news.ycombinator.com/newest")))
        _fence_ok = not _nav and _rr._roam_return_url == "https://news.ycombinator.com/newest"
        asyncio.run(_rr._roam_step_start(_roam_agent("https://some-blog.example/post")))
    finally:
        ar.cdp_page = _real_cdp
    check("the domain fence returns ONLY the agent's tab to the last allowed page",
          _fence_ok and _nav == ["https://news.ycombinator.com/newest"] and _fed and "off-limits" in _fed[-1])

    _stops = []
    _stall_agent = SimpleNamespace(history=SimpleNamespace(history=[]), stop=lambda: _stops.append(True))
    for _ in range(4):
        _stall_agent.history.history.append(_item())
        asyncio.run(_rr._roam_step_end(_stall_agent))
    check("a repeat-stall ends the leg (a fresh one starts) instead of calling Gemini", _stops == [True])
persona.clear_tool_output()

# --------------------------------------------------------------------------- phase 9-10: roster email + tone auto-refine
section("phase 9-10: roster resolution end-to-end + Gemini tone auto-refine")
check("tone review: change requests trigger a rewrite",
      all(es.tone_needs_changes(t) for t in (
          "This is too blunt for a manager.", "It is appropriate to send, but add a polite greeting first.",
          "Consider softening the second sentence.", "There is a typo in the subject line.")))
check("tone review: approvals (or no review) stage the draft as-is",
      not any(es.tone_needs_changes(t) for t in (
          "", "Appropriate to send; no changes needed.", "Looks good - polite, clear and ready to send.",
          "This warm, casual note is fine to send as-is.")))
_card_r = es.StagedDraft("a@b.co", "S", "Better body", "Too blunt.", "t", refined=True).card()
check("the card shows the final draft and says it was auto-refined for tone",
      "Better body" in _card_r and "Auto-refined for tone" in _card_r and "Too blunt." in _card_r
      and "Auto-refined" not in es.StagedDraft("a@b.co", "S", "B", "Fine.", "t").card())

_DRAFT1 = "SUBJECT: Report\nBODY: My report is late.\n- Alex"
_DRAFT2 = ("SUBJECT: Late Report\nBODY: Hi Hannah,\n\nI hope you're well. I wanted to let you know that my "
           "report will be a day late - I'm sorry for the trouble. Would that be okay?\n\nThank you,\nAlex")
_BLUNT = "This is too blunt for a manager; open with a polite greeting and ask rather than tell."


class _MailEngine:
    """Roster resolver, first-draft writer and tone reviser, told apart by their prompts."""

    def __init__(self, roster_reply):
        self.roster_reply, self.calls = roster_reply, []

    async def chat(self, prompt, **kwargs):
        self.calls.append(prompt)
        if prompt.startswith("[ROSTER DATA]"):
            return self.roster_reply
        if prompt.startswith("[REVISION REQUIRED]"):
            return _DRAFT2
        return _DRAFT1


_LINDQVIST = '{"resolved_email": "hannah.lindqvist@example.com", "resolved_name": "Hannah Lindqvist", "topic": "tell her my report is late"}'
with tempfile.TemporaryDirectory() as _tmp:
    _me, _mail = _MailEngine(_LINDQVIST), _FakeEmail(review=_BLUNT)
    _rm = _fake_runner(_tmp, _me, _mail)
    _out = asyncio.run(_rm._run_email_intent(ir.Intent("email", action="draft", to="mrs linquist"),
                                             "email mrs linquist and tell her my report is late", None))
    _rev = next(p for p in _me.calls if p.startswith("[REVISION REQUIRED]"))
    check("Gemini reviews draft 1; its notes go back to the native model with the spec's revision prompt",
          _mail.reviews[0][2] == "My report is late.\n- Alex"
          and _rev.startswith("[REVISION REQUIRED]: You drafted an email to Hannah Lindqvist, Contact (Project Manager). "
                              f"The tone checker provided this feedback: {_BLUNT}. Rewrite the email to completely satisfy this "
                              "feedback. Output ONLY the new SUBJECT: and BODY:.")
          and "My report is late." in _rev)
    check("the REFINED draft 2 is what gets staged (draft 1 never reaches Outlook)",
          len(_mail.composed) == 1 and _mail.composed[0][0] == "hannah.lindqvist@example.com"
          and _mail.composed[0][1] == "Late Report" and _mail.composed[0][2].startswith("Hi Hannah,")
          and _mail.compose_kwargs[0] == {"tone_check": False, "tone_notes": _BLUNT, "refined": True})
    check("the user sees the final draft marked 'Auto-refined for tone'",
          _out.status == "success" and "Auto-refined for tone" in _out.result and "Hi Hannah," in _out.result
          and "My report is late." not in _out.result)

    _me2, _mail2 = _MailEngine(_LINDQVIST), _FakeEmail(review="Appropriate to send; no changes needed.")
    _rm2 = _fake_runner(_tmp, _me2, _mail2)
    asyncio.run(_rm2._run_email_intent(ir.Intent("email", action="draft"), "email mrs linquist and tell her my report is late", None))
    check("an approving review stages draft 1 unchanged (no extra model call)",
          _mail2.composed[0][2] == "My report is late.\n- Alex" and not _mail2.compose_kwargs[0]["refined"]
          and not any(p.startswith("[REVISION REQUIRED]") for p in _me2.calls))

    _me3, _mail3 = _MailEngine('{"resolved_email": "coach.k@example.com", "resolved_name": "Coach K", "topic": "practice"}'), _FakeEmail()
    _rm3 = _fake_runner(_tmp, _me3, _mail3)
    _bad = asyncio.run(_rm3._run_email_intent(ir.Intent("email", action="draft"), "email coach k about practice", None))
    check("an unknown recipient drafts nothing and says who was not found",
          _bad.status == "failed" and not _mail3.composed and "'Coach K' is not in your roster" in _bad.result
          and not any(p.startswith("SUBJECT") for p in _me3.calls))

    _me4, _mail4 = _MailEngine(_LINDQVIST), _FakeEmail()
    _rm4 = _fake_runner(_tmp, _me4, _mail4)
    asyncio.run(_rm4._mail_compose("mrs linquist | my report is late", None))
    check("/mail compose resolves through the roster too, drafting from the user's own topic",
          _mail4.composed and _mail4.composed[0][0] == "hannah.lindqvist@example.com"
          and _me4.calls[0].endswith("Request: email mrs linquist about my report is late")
          and "The email should: my report is late" in _me4.calls[1])

failed = [n for n, ok, _ in _results if not ok]
print(f"\n{len(_results) - len(failed)}/{len(_results)} offline checks passed" + (f"; FAILED: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
