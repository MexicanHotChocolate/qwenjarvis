"""Clean raw agent, scraper and Gemini output before it reaches the terminal or Discord.

Small local models and scraped pages produce artifacts: markdown code fences, raw HTML
tags, literal ``\\n`` escape sequences, ANSI colour codes and dumps of the agent's own
JSON tool-call schema. :func:`sanitize_output` removes those and tidies lists into clean
markdown bullet points; :func:`chunk_text` splits long text on natural boundaries so each
piece fits a Discord embed.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CONTROL_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​﻿]")
_FENCE_LINE_RE = re.compile(r"^[ \t]*(?:```|~~~)[\w+#.-]*[ \t]*$", re.MULTILINE)
_INLINE_FENCE_RE = re.compile(r"```[\w+#.-]*")

_HTML_ELEMENTS = (
    "a|abbr|article|aside|b|blockquote|body|br|button|caption|code|dd|div|dl|dt|em|footer|form|"
    "h[1-6]|head|header|hr|html|i|img|input|label|li|link|main|meta|nav|ol|option|p|pre|script|"
    "section|select|small|span|strong|style|sub|sup|svg|table|tbody|td|textarea|tfoot|th|thead|"
    "title|tr|u|ul"
)
_HTML_TAG_RE = re.compile(rf"</?(?:{_HTML_ELEMENTS})\b[^<>]*>", re.IGNORECASE)
_DROPPED_BLOCKS_RE = re.compile(
    r"<(script|style|noscript|template|svg|head)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_LINE_BREAK_TAGS_RE = re.compile(
    r"<(?:br|hr)\b[^>]*>|</(?:p|div|h[1-6]|tr|table|ul|ol|section|article|blockquote|pre)\s*>", re.IGNORECASE
)
_LIST_ITEM_TAG_RE = re.compile(r"<li\b[^>]*>", re.IGNORECASE)
_ENTITY_RE = re.compile(r"&(?:[a-zA-Z]{2,8}|#\d{2,6}|#x[0-9a-fA-F]{2,6});")

_BULLET_RE = re.compile(r"^([ \t]*)[•●▪◦·∙‣⁃*–—][ \t]+", re.MULTILINE)
_ENUM_ITEM_RE = re.compile(r"(?:^|(?<=\s))(\d{1,2})[.)]\s+(?=\S)")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")

# Keys of browser-use's AgentOutput schema; a JSON object with them is a tool-call dump.
_AGENT_SCHEMA_KEYS = frozenset(
    {"action", "memory", "evaluation_previous_goal", "next_goal", "thinking", "current_state", "current_plan_item", "plan_update"}
)
# Keys whose string value is the human-readable part of a JSON payload.
_TEXT_KEYS = ("text", "summary", "result", "answer", "final_answer", "response", "output", "content", "message")
_NOT_JSON = object()


def sanitize_output(value: Any, *, restructure: bool = True) -> str:
    """Return ``value`` as clean, readable text (markdown bullets allowed).

    Args:
        value: Raw text (anything else is converted with ``str``).
        restructure: Treat the text as raw model output: strip stray code fences, turn
            JSON dumps into bullet lists and split inline numbered lists ("1. a 2. b")
            onto separate lines. Use ``False`` for prose that is already well formatted,
            such as Gemini answers, whose fenced code blocks are real content.
    """
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = _ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _unescape_literals(text)
    text = _strip_html(text)
    if restructure:
        text = _FENCE_LINE_RE.sub("", text)
        text = _INLINE_FENCE_RE.sub("", text)
        text = _replace_json(text)
    text = _CONTROL_RE.sub("", text)
    text = _BULLET_RE.sub(lambda match: f"{match.group(1)}- ", text)
    if restructure:
        text = "\n".join(_split_inline_enumeration(line) for line in text.split("\n"))
    return _normalize_whitespace(text, collapse_spaces=restructure)


def chunk_text(text: str, limit: int) -> list[str]:
    """Split ``text`` into pieces of at most ``limit`` characters.

    Paragraph breaks are preferred, then line breaks, sentence ends and spaces; a single
    word longer than ``limit`` is cut hard.
    """
    text = text.strip()
    if not text:
        return []
    return _split_units(text, limit, 0)


def clip(text: str, limit: int) -> str:
    """Shorten ``text`` to ``limit`` characters, ending with an ellipsis when cut."""
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


# --------------------------------------------------------------------------- cleaning steps


def _unescape_literals(text: str) -> str:
    """Turn literal ``\\n`` / ``\\t`` sequences (JSON-escaped output) into real whitespace.

    A single ``\\n`` is left alone because it is more likely part of a Windows path.
    """
    if text.count("\\n") >= 2:
        text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
    return text


def _strip_html(text: str) -> str:
    if _HTML_TAG_RE.search(text):
        text = _DROPPED_BLOCKS_RE.sub("", text)
        text = _LINE_BREAK_TAGS_RE.sub("\n", text)
        text = _LIST_ITEM_TAG_RE.sub("\n- ", text)
        text = _HTML_TAG_RE.sub("", text)
        return html.unescape(text)
    if _ENTITY_RE.search(text):
        return html.unescape(text)
    return text


def _replace_json(text: str) -> str:
    """Replace JSON objects (whole text or embedded) with their readable content."""
    stripped = text.strip()
    if stripped[:1] in ("{", "["):
        data = _loads(stripped)
        if data is not _NOT_JSON:
            return _render_json(data)

    pieces: list[str] = []
    cursor = 0
    for start, end in _json_spans(text):
        data = _loads(text[start:end])
        if not isinstance(data, dict):
            continue
        rendered = _render_json(data)
        pieces.append(text[cursor:start])
        pieces.append(f"\n{rendered}\n" if rendered else "")
        cursor = end
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _json_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every balanced top-level ``{...}`` block that looks like JSON."""
    spans: list[tuple[int, int]] = []
    index = text.find("{")
    while index != -1:
        end = _balanced_end(text, index)
        if end is None:
            break
        if '":' in text[index:end]:
            spans.append((index, end))
            index = text.find("{", end)
        else:
            index = text.find("{", index + 1)
    return spans


def _balanced_end(text: str, start: int) -> int | None:
    depth = 0
    in_string = False
    escaped = False
    for position in range(start, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return position + 1
    return None


def _loads(candidate: str) -> Any:
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return _NOT_JSON


def _render_json(data: Any, depth: int = 0) -> str:
    """Render decoded JSON as readable text: prose for text payloads, bullets for data."""
    if depth > 8 or data is None:
        return ""
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, bool):
        return "yes" if data else "no"
    if isinstance(data, (int, float)):
        return str(data)
    if isinstance(data, list):
        items = [item for item in (_render_json(element, depth + 1) for element in data) if item]
        return "\n".join(f"- {_indent_continuation(item)}" for item in items)
    if isinstance(data, dict):
        if _AGENT_SCHEMA_KEYS & data.keys():
            # A dump of the agent's own decision: keep only user-facing text (e.g. done.text).
            return (_deep_text(data.get("action")) or "").strip()
        text = _top_level_text(data)
        if text is not None and len(data) <= 3:
            return text.strip()
        if len(data) == 1:
            (only_value,) = data.values()
            if isinstance(only_value, (dict, list)):
                return _render_json(only_value, depth + 1)
        lines: list[str] = []
        for key, value in data.items():
            rendered = _render_json(value, depth + 1)
            if not rendered:
                continue
            label = _label(str(key))
            if "\n" in rendered:
                lines.append(f"- **{label}**:\n{_indent(rendered)}")
            else:
                lines.append(f"- **{label}**: {rendered}")
        return "\n".join(lines)
    return str(data)


def _top_level_text(data: dict[str, Any]) -> str | None:
    for key in _TEXT_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _deep_text(data: Any, depth: int = 0) -> str | None:
    if depth > 8:
        return None
    if isinstance(data, dict):
        found = _top_level_text(data)
        if found:
            return found
        values: list[Any] = list(data.values())
    elif isinstance(data, list):
        values = data
    else:
        return None
    for value in values:
        found = _deep_text(value, depth + 1)
        if found:
            return found
    return None


def _label(key: str) -> str:
    words = key.replace("_", " ").replace("-", " ").strip()
    return words[:1].upper() + words[1:] if words else key


def _indent(text: str, prefix: str = "  ") -> str:
    return "\n".join(prefix + line if line else line for line in text.split("\n"))


def _indent_continuation(text: str) -> str:
    first, _, rest = text.partition("\n")
    return first if not rest else f"{first}\n{_indent(rest)}"


def _split_inline_enumeration(line: str) -> str:
    """'Top results: 1. Foo 2. Bar 3. Baz' becomes an intro line plus one item per line."""
    matches = list(_ENUM_ITEM_RE.finditer(line))
    numbers = [int(match.group(1)) for match in matches]
    if len(numbers) < 2 or numbers != list(range(1, len(numbers) + 1)):
        return line
    pieces: list[str] = []
    previous = 0
    for match in matches:
        if match.start() > previous:
            pieces.append(line[previous : match.start()].strip())
        previous = match.start()
    pieces.append(line[previous:].strip())
    return "\n".join(piece for piece in pieces if piece)


def _normalize_whitespace(text: str, *, collapse_spaces: bool) -> str:
    text = text.replace("\xa0", " ").replace("\t", "    ")
    lines = [line.rstrip() for line in text.split("\n")]
    if collapse_spaces:
        lines = [re.sub(r"(?<=\S) {2,}", " ", line) for line in lines]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --------------------------------------------------------------------------- chunking


def _split_units(text: str, limit: int, level: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    if level == 0:
        parts, separator = text.split("\n\n"), "\n\n"
    elif level == 1:
        parts, separator = text.split("\n"), "\n"
    elif level == 2:
        parts, separator = _SENTENCE_BREAK_RE.split(text), " "
    elif level == 3:
        parts, separator = text.split(" "), " "
    else:
        return [text[index : index + limit] for index in range(0, len(text), limit)]

    chunks: list[str] = []
    current = ""
    for part in parts:
        units = _split_units(part, limit, level + 1) if len(part) > limit else [part]
        for unit in units:
            candidate = f"{current}{separator}{unit}" if current else unit
            if len(candidate) <= limit:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = unit
    if current:
        chunks.append(current)
    return [chunk.strip() for chunk in chunks if chunk.strip()]
