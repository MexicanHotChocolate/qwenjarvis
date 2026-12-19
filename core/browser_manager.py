"""Chrome lifecycle management over the Chrome DevTools Protocol (CDP).

Jarvis drives a real, persistent Chrome profile (``CHROME_PROFILE_DIR``) that the user
has already signed in to. This module makes sure Chrome is running with remote
debugging enabled, launches it as a detached process when needed, and hands out
``browser_use.Browser`` sessions that attach to it over CDP.

Run ``python -m core.browser_manager`` to start or verify the debug browser on its own;
``run_jarvis.bat`` does this before starting the agent.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import aiohttp
import psutil

from config import ConfigError, Settings, get_settings, resolve_chrome_binary

if TYPE_CHECKING:
    from browser_use import Browser

logger = logging.getLogger("jarvis.browser")

# Keep background tabs and hidden windows running at full speed. The agent usually works
# while the user looks at another window; browser-use's own launcher uses the same flags.
_ANTI_THROTTLING_FLAGS: tuple[str, ...] = (
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
)


class BrowserLaunchError(RuntimeError):
    """Raised when no debuggable Chrome session can be established."""


@dataclass(frozen=True, slots=True)
class ChromeEndpoint:
    """What Chrome's ``/json/version`` endpoint reports about the attached browser."""

    browser: str
    protocol_version: str
    websocket_url: str
    launched_by_jarvis: bool


@dataclass(frozen=True, slots=True)
class CdpStatus:
    """Snapshot of the DevTools endpoint for status reports."""

    port: int
    active: bool
    browser: str | None = None


class BrowserManager:
    """Keeps a CDP-enabled Chrome running and creates browser-use sessions attached to it."""

    probe_timeout_s: float = 2.0
    startup_timeout_s: float = 45.0
    busy_port_grace_s: float = 10.0
    initial_backoff_s: float = 0.25
    max_backoff_s: float = 4.0

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = asyncio.Lock()

    @property
    def cdp_url(self) -> str:
        """HTTP base URL of the DevTools endpoint; browser-use resolves the WebSocket URL itself."""
        return self._settings.cdp_url

    async def probe(self) -> dict[str, Any] | None:
        """Return Chrome's ``/json/version`` payload, or ``None`` if no debuggable browser answers."""
        url = f"{self.cdp_url}/json/version"
        timeout = aiohttp.ClientTimeout(total=self.probe_timeout_s)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session, session.get(url) as response:
                if response.status != 200:
                    return None
                payload = await response.json(content_type=None)
        except (aiohttp.ClientError, TimeoutError, ValueError):
            return None
        if isinstance(payload, dict) and payload.get("webSocketDebuggerUrl"):
            return payload
        return None

    async def status(self) -> CdpStatus:
        """Whether Chrome currently answers on the debug port (never launches anything)."""
        info = await self.probe()
        browser = str(info.get("Browser")) if info and info.get("Browser") else None
        return CdpStatus(port=self._settings.chrome_debug_port, active=info is not None, browser=browser)

    async def ensure_running(self) -> ChromeEndpoint:
        """Attach to the debug browser, launching Chrome with the Jarvis profile if necessary.

        Raises:
            BrowserLaunchError: with an actionable message when Chrome cannot be reached.
        """
        async with self._lock:
            info = await self.probe()
            if info is not None:
                return _endpoint(info, launched=False)

            if await asyncio.to_thread(self._port_is_listening):
                # Something holds the port. It may be a Chrome that is still starting up.
                info = await self._wait_for_endpoint(self.busy_port_grace_s)
                if info is not None:
                    return _endpoint(info, launched=False)
                raise BrowserLaunchError(
                    f"Port {self._settings.chrome_debug_port} is in use by a program that is not a Chrome "
                    "DevTools endpoint. Close that program or set CHROME_DEBUG_PORT in .env to a free port."
                )

            pids = await asyncio.to_thread(self._find_profile_processes)
            if pids:
                raise BrowserLaunchError(
                    f"Chrome is already running with the profile {self._settings.chrome_profile_dir} "
                    f"(PID {', '.join(map(str, pids))}) but without remote debugging on port "
                    f"{self._settings.chrome_debug_port}. Close every Jarvis Chrome window and start Jarvis again."
                )

            process = self._launch_chrome()
            info = await self._wait_for_endpoint(self.startup_timeout_s, process)
            if info is None:
                raise BrowserLaunchError(
                    f"Chrome did not open its DevTools endpoint at {self.cdp_url} within "
                    f"{self.startup_timeout_s:.0f} s. Close all Chrome windows that use "
                    f"{self._settings.chrome_profile_dir} and try again."
                )
            logger.info("Chrome is up: %s (DevTools at %s)", info.get("Browser", "unknown"), self.cdp_url)
            return _endpoint(info, launched=True)

    async def list_tabs(self) -> list[dict[str, Any]]:
        """Open page targets as reported by ``/json/list`` (empty if Chrome is unreachable)."""
        timeout = aiohttp.ClientTimeout(total=self.probe_timeout_s)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session, session.get(f"{self.cdp_url}/json/list") as response:
                if response.status != 200:
                    return []
                payload = await response.json(content_type=None)
        except (aiohttp.ClientError, TimeoutError, ValueError):
            return []
        if not isinstance(payload, list):
            return []
        return [target for target in payload if isinstance(target, dict) and target.get("type") == "page"]

    async def close_tab(self, target_id: str) -> bool:
        """Close one tab by its DevTools target id. Returns False if it was already gone."""
        timeout = aiohttp.ClientTimeout(total=self.probe_timeout_s)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session, session.put(
                f"{self.cdp_url}/json/close/{target_id}"
            ) as response:
                return response.status == 200
        except (aiohttp.ClientError, TimeoutError):
            return False

    def create_browser(self) -> Browser:
        """Return a new ``browser_use.Browser`` session that attaches to the debug browser over CDP.

        ``keep_alive=False`` means that when the agent closes the session it only drops
        the CDP connection. browser-use never terminates a browser it did not launch
        itself, so the user's Chrome window and tabs stay open.
        """
        from browser_use import Browser  # deferred: importing browser-use is slow and probing does not need it

        downloads = self._settings.downloads_dir
        try:
            downloads.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Cannot use downloads folder %s (%s); browser-use will pick a temp folder.", downloads, exc)
            downloads = None

        return Browser(
            cdp_url=self.cdp_url,
            keep_alive=False,
            downloads_path=downloads,
            minimum_wait_page_load_time=0.5,
            wait_for_network_idle_page_load_time=1.0,
        )

    async def _wait_for_endpoint(
        self, timeout_s: float, process: subprocess.Popen[bytes] | None = None
    ) -> dict[str, Any] | None:
        """Poll ``/json/version`` with exponential backoff until it answers or ``timeout_s`` elapses."""
        deadline = time.monotonic() + timeout_s
        delay = self.initial_backoff_s
        while True:
            info = await self.probe()
            if info is not None:
                return info
            if process is not None and process.poll() not in (None, 0):
                raise BrowserLaunchError(f"Chrome exited immediately with code {process.returncode}.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, self.max_backoff_s)

    def _launch_chrome(self) -> subprocess.Popen[bytes]:
        """Start Chrome detached from this console so it outlives Jarvis."""
        binary = resolve_chrome_binary(self._settings.chrome_binary_path)
        if binary is None:
            raise BrowserLaunchError(
                f"Google Chrome was not found (checked {self._settings.chrome_binary_path} and the standard "
                "install folders). Install Chrome or set CHROME_BINARY_PATH in .env."
            )
        profile = self._settings.chrome_profile_dir
        try:
            profile.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise BrowserLaunchError(f"Cannot create the Chrome profile folder {profile}: {exc}") from exc

        # Each list item is one argv entry; subprocess adds quotes for paths with spaces,
        # so the arguments must not contain quotes of their own.
        args = [
            str(binary),
            f"--remote-debugging-port={self._settings.chrome_debug_port}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            *_ANTI_THROTTLING_FLAGS,
        ]
        logger.info("Launching Chrome: %s", subprocess.list2cmdline(args))

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        try:
            if sys.platform == "win32":
                flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                try:
                    # Break out of the console's job object so closing the terminal does not kill Chrome.
                    return subprocess.Popen(args, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **popen_kwargs)
                except PermissionError:
                    # The job does not allow breakaway (some terminals); Chrome still runs detached.
                    return subprocess.Popen(args, creationflags=flags, **popen_kwargs)
            return subprocess.Popen(args, start_new_session=True, **popen_kwargs)
        except OSError as exc:
            raise BrowserLaunchError(f"Could not start Chrome ({binary}): {exc}") from exc

    def _port_is_listening(self) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", self._settings.chrome_debug_port), timeout=0.5):
                return True
        except OSError:
            return False

    def _find_profile_processes(self) -> list[int]:
        """PIDs of browser processes (not renderer or GPU helpers) that use the Jarvis profile folder."""
        profile = os.path.normcase(os.path.abspath(self._settings.chrome_profile_dir))
        names = {"chrome.exe", "chrome", self._settings.chrome_binary_path.name.lower()}
        pids: list[int] = []
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                if (proc.info.get("name") or "").lower() not in names:
                    continue
                cmdline: list[str] = proc.info.get("cmdline") or []
                if any(arg.startswith("--type=") for arg in cmdline):
                    continue
                for arg in cmdline:
                    if arg.lower().startswith("--user-data-dir="):
                        value = arg.split("=", 1)[1].strip().strip('"')
                        if os.path.normcase(os.path.abspath(value)) == profile:
                            pids.append(proc.pid)
                        break
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return pids


def _endpoint(info: dict[str, Any], *, launched: bool) -> ChromeEndpoint:
    return ChromeEndpoint(
        browser=str(info.get("Browser", "Chrome")),
        protocol_version=str(info.get("Protocol-Version", "")),
        websocket_url=str(info.get("webSocketDebuggerUrl", "")),
        launched_by_jarvis=launched,
    )


async def _main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s [%(name)s] %(message)s")
    try:
        settings = get_settings()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    manager = BrowserManager(settings)
    try:
        endpoint = await manager.ensure_running()
    except BrowserLaunchError as exc:
        logger.error("%s", exc)
        return 1
    state = "launched" if endpoint.launched_by_jarvis else "already running"
    logger.info("%s %s, DevTools at %s, profile %s", endpoint.browser, state, manager.cdp_url, settings.chrome_profile_dir)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
