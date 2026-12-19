"""Opt-in live check: EmailSuite.confirm_send against a mock Outlook in a throwaway headless Chrome.

Run: ``.venv\\Scripts\\python -m tests.e2e_outlook_send`` (needs Chrome installed; no login, no network).
Proves ``approve send`` really drives the browser: New mail -> typed To/Subject/Body -> Send -> confirmed,
and that errors / unverifiable recipients are never reported as sent.

Unique port + temp profile per run; Chrome is always killed in `finally` (see the Chrome-leak gotcha).
"""

import asyncio
import contextlib
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))
import main  # noqa: E402,F401  (BROWSER_USE_CONFIG_DIR before browser_use)
import config  # noqa: E402
from cdp_use.client import CDPClient  # noqa: E402

from core.browser_controls import cdp_page  # noqa: E402
from core.browser_manager import BrowserManager  # noqa: E402
from core.skills import email_suite as es  # noqa: E402

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Mail - Outlook</title></head><body>
<div><button id="feedback">Send feedback</button></div>
<div id="nav"></div>
<div aria-label="Message list" role="listbox"><div role="option" aria-label="Unread Daniel Rivera Dinner">Daniel Rivera - Dinner</div></div>
<div id="compose-host"></div>
<script>
const q = new URLSearchParams(location.search);
const mode = q.get('mode') || '';
window.__sent = null; window.__feedback = 0;
document.getElementById('feedback').onclick = () => { window.__feedback++; };
function pill(addr) {
  const p = document.createElement('span');
  p.className = 'pill'; p.setAttribute('role', 'button'); p.contentEditable = 'false';
  if (mode === 'nameonly') { p.textContent = 'Somebody Else'; } else { p.textContent = addr; p.title = addr; }
  return p;
}
function openCompose(pre) {
  document.getElementById('compose-host').innerHTML = `
    <div id="compose">
      <div class="well"><div id="to" role="textbox" contenteditable="true" aria-label="To" style="min-height:20px;border:1px solid #000"></div></div>
      <input id="subject" aria-label="Add a subject" style="width:300px">
      <div id="body" role="textbox" contenteditable="true" aria-label="Message body, press Alt+F10 to exit"
           style="min-height:80px;border:1px solid #000"><div><br></div><div>-- Sent from Outlook</div></div>
      <button id="send" aria-label="Send" title="Send (Ctrl+Enter)">Send</button>
      <div id="alerts"></div>
    </div>`;
  const to = document.getElementById('to');
  to.addEventListener('keydown', (e) => {
    if (e.key !== ';') return;
    e.preventDefault();
    const typed = [...to.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join('').trim();
    [...to.childNodes].filter((n) => n.nodeType === 3).forEach((n) => n.remove());
    if (typed) to.appendChild(pill(typed));
  });
  if (pre) {
    if (pre.to) to.appendChild(pill(pre.to));
    document.getElementById('subject').value = pre.subject || '';
    document.getElementById('body').innerText = pre.body || '';
  }
  document.getElementById('send').onclick = () => {
    const pills = [...document.querySelectorAll('#to .pill')];
    if (mode === 'reject' || !pills.length) {
      document.getElementById('alerts').innerHTML = '<div role="alert">This message must have at least one recipient.</div>';
      return;
    }
    window.__sent = {to: pills.map((p) => p.title || p.textContent), subject: document.getElementById('subject').value,
                     body: document.getElementById('body').innerText};
    document.getElementById('compose-host').innerHTML = '';
  };
}
if (location.pathname.includes('/deeplink/compose')) {
  openCompose({to: q.get('to'), subject: q.get('subject'), body: q.get('body')});
} else if (mode !== 'nonew') {
  const b = document.createElement('button'); b.setAttribute('aria-label', 'New mail'); b.textContent = 'New mail';
  b.onclick = () => setTimeout(() => openCompose(null), 300);
  document.getElementById('nav').appendChild(b);
}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAGE.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):  # Chrome resets its sockets when it is killed
        pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakePortals:
    def __init__(self, bm):
        self.bm = bm
        self.portals = {"outlook": SimpleNamespace(name="Outlook")}

    async def open(self, portal, url, *, on_notice=None, on_progress=None):
        version = await self.bm.probe()
        async with CDPClient(str(version["webSocketDebuggerUrl"])) as client:
            created = await client.send_raw("Target.createTarget", {"url": url})
        await asyncio.sleep(1.0)
        return SimpleNamespace(target_id=str(created["targetId"]), sign_in=SimpleNamespace(ok=True, detail="", headline=""))

    async def resolve(self, *args, **kwargs):
        return SimpleNamespace(ok=True)


async def new_tab(bm, url="about:blank") -> str:
    version = await bm.probe()
    async with CDPClient(str(version["webSocketDebuggerUrl"])) as client:
        created = await client.send_raw("Target.createTarget", {"url": url})
    return str(created["targetId"])


async def sent_record(bm):
    for tab in await bm.list_tabs():
        if "/mail/" in str(tab.get("url", "")):
            async with cdp_page(bm, str(tab["id"])) as page:
                raw = await page.evaluate("JSON.stringify({sent: window.__sent, feedback: window.__feedback})")
                return json.loads(raw)
    return None


async def close_mail_tabs(bm):
    for tab in await bm.list_tabs():
        if "/mail/" in str(tab.get("url", "")):
            await bm.close_tab(str(tab["id"]))


async def scenario(bm, base, mode, body, steps):
    await close_mail_tabs(bm)
    staging = await new_tab(bm)
    query = f"?mode={mode}" if mode else ""
    suite = es.EmailSuite(bm, FakePortals(bm), None, mail_url=f"{base}/mail/{query}",
                          compose_url=f"{base}/mail/deeplink/compose")
    suite._draft = es.StagedDraft("daniel.rivera@example.com", "Borrowing the car", body, "", staging, role="Father")
    started = time.monotonic()
    result = await suite.confirm_send(on_progress=steps.append)
    elapsed = time.monotonic() - started
    record = await sent_record(bm)
    staging_open = any(str(t.get("id")) == staging for t in await bm.list_tabs())
    return result, record, suite.pending_draft, staging_open, elapsed


async def run(port, base):
    settings = config.load_settings({"CHROME_DEBUG_PORT": str(port)})
    bm = BrowserManager(settings)
    body = "Hey Dad,\nCould I borrow the car Saturday for the robotics meet?\nBack by 6.\n- Alex"
    checks = []

    steps = []
    res, rec, pending, staging_open, secs = await scenario(bm, base, "", body, steps)
    sent = (rec or {}).get("sent") or {}
    checks.append(("New mail flow: verified send", res.ok and "confirmed" in res.detail, res.detail))
    checks.append(("exact To/Subject/Body reached Outlook",
                   sent.get("to") == ["daniel.rivera@example.com"] and sent.get("subject") == "Borrowing the car"
                   and sent.get("body", "").startswith(body) and "Sent from Outlook" in sent.get("body", ""), json.dumps(sent)))
    checks.append(("decoy 'Send feedback' never clicked", (rec or {}).get("feedback") == 0, str(rec)))
    checks.append(("draft cleared + staging tab closed on success", pending is None and not staging_open, f"{pending} {staging_open}"))
    checks.append(("progress steps reported", steps[:2] == ["opening Outlook", "clicking New mail"] and "clicking Send" in steps, str(steps)))
    checks.append(("took real browser time (not a 0.2s phantom)", secs > 1.0, f"{secs:.1f}s"))

    res, rec, pending, staging_open, _ = await scenario(bm, base, "nonew", body, [])
    sent = (rec or {}).get("sent") or {}
    checks.append(("no New mail button -> compose deeplink fallback still verified", res.ok and sent.get("to") == ["daniel.rivera@example.com"], res.detail))

    res, rec, pending, staging_open, _ = await scenario(bm, base, "reject", body, [])
    checks.append(("Outlook error -> NOT reported sent, draft kept",
                   not res.ok and "refused" in res.detail and pending is not None and staging_open and not (rec or {}).get("sent"), res.detail))

    res, rec, pending, staging_open, _ = await scenario(bm, base, "nameonly", body, [])
    checks.append(("unverifiable recipient -> Send never clicked",
                   not res.ok and "did NOT click Send" in res.detail and not (rec or {}).get("sent") and pending is not None, res.detail))
    return checks


def main_() -> int:
    server = QuietServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    port = free_port()
    profile = tempfile.mkdtemp(prefix="jarvis_send_e2e_")
    chrome = subprocess.Popen([str(config.DEFAULT_CHROME_BINARY), "--headless=new", f"--remote-debugging-port={port}",
                               f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.25)
        time.sleep(1.0)
        checks = asyncio.run(asyncio.wait_for(run(port, base), 120))
    finally:
        chrome.kill()
        server.shutdown()
        with contextlib.suppress(Exception):
            chrome.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)
    failed = 0
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{detail}]"))
        failed += not ok
    print(f"{len(checks) - failed}/{len(checks)} e2e send checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main_())
