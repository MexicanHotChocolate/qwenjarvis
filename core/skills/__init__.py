"""Higher-level Jarvis skills built on the core runtime (browser, CDP, Gemini, local model).

A skill is a specialized workflow with its own safety rules, as opposed to the generic agent
loop. The main one is :mod:`core.skills.email_suite` (Outlook triage and a send-interlocked
composer).
Import skills explicitly, e.g. ``from core.skills.email_suite import EmailSuite``.
"""

__all__ = ["email_suite"]
