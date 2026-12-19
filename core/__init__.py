"""Core runtime services: Chrome/CDP management, the local LLM engine, the agent runner,
the Gemini bridge and vision relay, portal routing and sign-in, CDP page controls,
the capture sandbox, skills (email), the deadline tracker, crash recovery, the morning
briefing, the task queue and output sanitizing.

Import submodules explicitly (``from core.browser_manager import BrowserManager``). The
package itself stays import-free so lightweight entry points such as
``python -m core.browser_manager`` never pay for loading browser-use.
"""

__all__ = [
    "agent_runner",
    "artifacts",
    "briefing",
    "browser_controls",
    "browser_manager",
    "deadlines",
    "gemini_bridge",
    "llm_engine",
    "memory",
    "portals",
    "sanitizer",
    "session_state",
    "task_manager",
    "vision_relay",
]
