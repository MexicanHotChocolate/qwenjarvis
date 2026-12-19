"""Jarvis test suites.

``tests/test_offline.py`` is a dependency-free suite (no Chrome, Ollama or network) covering
the pure logic: config, sanitizer/formatters, the memory engine, the capture-sandbox rotation
and image FIFO, email triage and drafting, command routing,
deadlines, crash recovery and the stall-decision logic.

Run it with::

    .venv\\Scripts\\python -m tests.test_offline

The browser-, model- and Discord-dependent checks are run manually (see the operator
checklist) because they need a signed-in Chrome on port 9222, a running Ollama, and a bot
token respectively.
"""
