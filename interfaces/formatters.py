"""Prepare text for Discord (webhook embeds and bot messages).

Raw output reaching Discord comes from three messy sources: the local model (stray code
fences, dumps of its own JSON tool-call schema), scraped web pages (HTML tags and entities),
and Gemini (real markdown, including code blocks that must be preserved). :func:`clean_for_discord`
tidies all three without destroying legitimate formatting, and :func:`chunk_text` splits long
briefings/essays at natural boundaries so each piece fits Discord's 2000-character limit.

This builds on :func:`core.sanitizer.sanitize_output` (ANSI, HTML, entities, bullet and
whitespace normalisation, which keeps fenced code) and adds the Discord-only finishing:
dropping tool-call dumps, unwrapping an answer the model wrapped in ```markdown/```json,
closing an unbalanced code fence, and clearing dangling ``**`` / orphaned bullets.
"""

from __future__ import annotations

import json
import re

from core.sanitizer import chunk_text as _chunk_text
from core.sanitizer import sanitize_output

__all__ = ["chunk_text", "clean_and_chunk", "clean_for_discord"]

DISCORD_MESSAGE_LIMIT = 2000
_DEFAULT_CHUNK = 1900  # a little under the hard limit, leaving room for an emb/label wrapper

_FENCE = "```"
# An answer the model wrapped entirely in ```markdown / ```json / ```text (an artifact, not real code).
_WRAPPING_FENCE_RE = re.compile(r"^```(?:markdown|md|json|jsonc|text|plaintext|txt)?[ \t]*\n(.*)\n```$", re.DOTALL | re.IGNORECASE)
# A fenced ```json ...``` block that is really a tool-call dump (has schema-ish keys).
_FENCED_TOOL_DUMP_RE = re.compile(
    r"```(?:json|tool_call|tool)?[ \t]*\n\s*\{.*?\"(?:action|tool|tool_call|arguments|next_goal|memory)\".*?\}\s*\n```",
    re.DOTALL | re.IGNORECASE,
)
# Keys that mark a JSON object as the model's own tool-call dump rather than real content.
_TOOL_DUMP_KEYS = frozenset(
    {"action", "tool", "tool_call", "arguments", "next_goal", "evaluation_previous_goal", "memory", "current_state"}
)
_ORPHAN_BULLET_RE = re.compile(r"^[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]*$", re.MULTILINE)
_TRAILING_STAR_RE = re.compile(r"(?<![*\w])\*(?=\s*$)", re.MULTILINE)


def clean_for_discord(text: str) -> str:
    """Return ``text`` cleaned and safe to drop into a Discord message or embed."""
    if not text:
        return ""
    cleaned = sanitize_output(text, restructure=False)  # ANSI, <br>, entities, <li>→-, whitespace; keeps fences
    cleaned = _FENCED_TOOL_DUMP_RE.sub("", cleaned)
    cleaned = _drop_bare_tool_dumps(cleaned)
    cleaned = _unwrap(cleaned)
    cleaned = _ORPHAN_BULLET_RE.sub("", cleaned)
    cleaned = _TRAILING_STAR_RE.sub("", cleaned)
    cleaned = _fix_emphasis(cleaned)
    cleaned = _close_fences(cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(text: str, max_length: int = _DEFAULT_CHUNK) -> list[str]:
    """Split ``text`` into Discord-sized pieces at paragraph/line/sentence/word boundaries."""
    return _chunk_text(text, max_length)


def clean_and_chunk(text: str, max_length: int = _DEFAULT_CHUNK) -> list[str]:
    """Clean ``text`` for Discord and split it; returns ``[]`` when empty."""
    return chunk_text(clean_for_discord(text), max_length)


def _drop_bare_tool_dumps(text: str) -> str:
    """Drop standalone lines that are a JSON object carrying the model's tool-call schema keys."""
    kept: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if len(stripped) > 2 and stripped[0] == "{" and stripped[-1] == "}":
            try:
                parsed = json.loads(stripped)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and _TOOL_DUMP_KEYS & parsed.keys():
                continue
        kept.append(line)
    return "\n".join(kept)


def _unwrap(text: str) -> str:
    """Unwrap an answer fully wrapped in a ```markdown/```json fence, but keep real code blocks."""
    stripped = text.strip()
    match = _WRAPPING_FENCE_RE.match(stripped)
    if match and _FENCE not in match.group(1):  # only when there is no genuine inner fence
        return match.group(1).strip()
    return text


def _close_fences(text: str) -> str:
    """Append a closing fence if the number of ``` markers is odd (an unterminated code block)."""
    if text.count(_FENCE) % 2 == 1:
        text = text.rstrip() + f"\n{_FENCE}"
    return text


def _fix_emphasis(text: str) -> str:
    """Drop a dangling ``**`` left over when the model's bold marker was cut off."""
    # Count only outside code fences would be ideal; a simple odd-count guard is enough here.
    if text.count("**") % 2 == 1:
        head, _, tail = text.rpartition("**")
        text = head + tail
    return text
