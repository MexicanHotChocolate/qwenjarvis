"""Local LLM engine: Ollama health checks and a hardened browser-use chat model.

browser-use ships a native Ollama client (``browser_use.ChatOllama``) that asks Ollama
for schema-constrained JSON. Small local models still sometimes return output that
does not validate: truncated JSON, prose around the JSON, the old nested
``current_state`` format, or made-up actions such as ``bash`` or ``run_command``.
``JarvisChatOllama`` adds a repair layer on top. It salvages what it can locally,
re-prompts the model with the exact validation error, and, if the model still fails,
leaves a corrective note for the next step instead of crashing the agent.

It also closes a gap specific to Ollama. Ollama enforces the JSON schema while decoding
but never shows it to the model, and browser-use's prompt does not list the available
actions, so a local model would only know the actions mentioned in examples. The wrapper
appends a plain-text catalogue of the actions (with parameters and a worked ``done``
example) to the system prompt, and ends every decision with a one-line reminder to call
``done`` once the answer is known.

The system prompt also gets ``PORTAL_PROMPT``: the browser is already signed in to the user's
accounts, and the exact portal addresses (from ``config.PORTAL_URLS``). Without it the model
guesses addresses.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import aiohttp
import httpx
from browser_use.llm.exceptions import ModelProviderError
from browser_use.llm.messages import AssistantMessage, BaseMessage, SystemMessage, UserMessage
from browser_use.llm.ollama.chat import ChatOllama
from browser_use.llm.ollama.serializer import OllamaMessageSerializer
from browser_use.llm.views import ChatInvokeCompletion, ChatInvokeUsage
from ollama import AsyncClient as OllamaAsyncClient
from ollama import ChatResponse, ResponseError
from pydantic import BaseModel, ValidationError

from config import DEFAULT_CTX_SIZE, PORTAL_NAMES, PORTAL_URLS, Settings

logger = logging.getLogger("jarvis.llm")

T = TypeVar("T", bound=BaseModel)

# Hard cap per reply (Ollama num_predict). Kept small on purpose: an agent decision is a short
# JSON object, and a large value makes Ollama reserve that many tokens for output and drop DOM
# input from the context window. 512 leaves almost the whole num_ctx for the page + history.
MAX_OUTPUT_TOKENS = 512
DEFAULT_REPAIR_ATTEMPTS = 2  # corrective re-prompts per step before the step is handed back as failed
_CHARS_PER_TOKEN = 3.5  # conservative estimate for English mixed with serialized DOM
_REJECTED_ECHO_LIMIT = 1500  # characters of a rejected reply shown back to the model
_ACTION_ALIASES = ("actions", "next_action", "next_actions", "tool_calls", "commands")
_PARAM_KEYS = ("params", "parameters", "arguments", "args", "input")
_SHELL_WORDS = frozenset(
    {"bash", "sh", "zsh", "shell", "cmd", "command", "commands", "powershell", "pwsh", "terminal", "console",
     "exec", "execute", "subprocess", "system", "python", "script", "run"}
)
_KEY_TOKEN_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")

# Appended as the last message of every agent decision. Small models weigh the most recent
# message heavily; without this, 7B models note the answer in memory yet keep browsing instead
# of calling `done`.
_DECISION_REMINDER = (
    "Decide your next move. If everything the user asked for (every part of a multi-part request) is already in "
    "your memory, the agent history or the current page, respond with the done action and put the complete answer "
    "in its text field. Otherwise choose the next browser action that makes progress. Do not navigate to the page "
    "you are already on, and do not repeat an action that failed or changed nothing."
)


def _portal_prompt() -> str:
    addresses = "; ".join(f"{PORTAL_NAMES.get(key, key.title())}: {url}" for key, url in PORTAL_URLS.items())
    return (
        "<portals>\n"
        "You are controlling a browser that is signed in to the user's accounts.\n"
        "Always rely on the active tab: for portal tasks Jarvis opens the right page and finishes the sign-in "
        "before you start.\n"
        f"The portal addresses are {addresses}. If you ever have to open one of them yourself, navigate to "
        "exactly that address.\n"
        "</portals>"
    )


# Added to the system prompt of every agent decision (after browser-use's prompt and Jarvis's rules).
PORTAL_PROMPT = _portal_prompt()


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """What Jarvis expects from a model on a 12 GB+ GPU at num_ctx=8192 (num_gpu=99)."""

    label: str
    timeout_scale: float  # multiplier applied to JARVIS_LLM_TIMEOUT


# The two models offered by run_jarvis.bat's menu. Other models still work; their timeout is
# derived from their parameter count and from how much of them actually fits in VRAM. At the
# 8K context Jarvis now uses, the 14B fits in a 12 GB+ GPU, so it is only modestly slower.
MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen2.5:14b": ModelProfile("recommended 14B at Q4 (~9 GB); fits a 12 GB+ GPU at num_ctx=8192", 1.5),
    "qwen2.5:7b": ModelProfile("lighter/faster 7B fallback; fits easily in VRAM at num_ctx=8192", 1.0),
}
_LARGE_MODEL_SCALE = 2.0  # unknown models with 13B+ parameters
_PARTIAL_OFFLOAD_SCALE = 3.0  # any model that does not fit entirely in VRAM
_FULL_GPU_SHARE = 0.95

# Identical decisions in a row before the model is asked once to change course. Reading a
# long page legitimately takes several identical scrolls, so scrolling gets more slack.
_REPEAT_LIMIT = 3
_REPEAT_LIMIT_SCROLL = 6
# A second consecutive `wait` is almost never productive (the page has already settled), so it
# is broken immediately rather than after _REPEAT_LIMIT: never wait twice in a row.
_WAIT_LIMIT = 2
_NO_WAIT_PROMPT = (
    "You already chose 'wait' on the previous step, so do NOT wait again - waiting will not change the page. "
    "Inspect the elements in browser_state now and take a concrete action instead: click the element you need, "
    "input text, scroll to find it, or navigate to a more specific URL. If the answer is already visible, call "
    "done with it."
)

# Fallback one-liners for actions that browser-use registers without a description.
_ACTION_HINTS: dict[str, str] = {
    "done": "Finish the task and give the user the final answer in text.",
    "search": "Search the web with a search engine.",
    "navigate": "Open a URL in the current tab, or in a new tab.",
    "go_back": "Go back to the previous page.",
    "wait": "Wait a few seconds for the page to load.",
    "click": "Click an element by its [index] from browser_state.",
    "input": "Type text into an input element by its [index].",
    "upload_file": "Upload a file to a file input by its [index].",
    "send_keys": "Press keys or shortcuts, e.g. Enter, Escape, Control+L.",
    "dropdown_options": "List the options of a dropdown by its [index].",
    "select_dropdown": "Choose a dropdown option by its exact text.",
}
# Example "brain" fields for the catalogue's two sample replies (one action step, one finish).
_ACT_FIELDS: dict[str, str] = {
    "evaluation_previous_goal": "Success: the page loaded.",
    "memory": "On the site; the search box is element 12.",
    "next_goal": "Click the search box.",
}
_FINISH_FIELDS: dict[str, str] = {
    "evaluation_previous_goal": "Success: the page shows what was asked.",
    "memory": "The page states the answer the user asked for.",
    "next_goal": "Report the answer to the user.",
}


class OllamaHealthError(RuntimeError):
    """Raised when Ollama is unreachable or the configured model cannot be served."""


class RepairFeedback:
    """One-slot mailbox that carries a corrective note from a failed step into the next LLM call.

    browser-use records a step whose output failed validation only as "Agent failed to
    output in the right format.", so the specific reason would otherwise be lost. The
    primary and fallback models share one mailbox, so the note survives browser-use
    switching to the fallback model mid-task.
    """

    def __init__(self) -> None:
        self._note: str | None = None

    def put(self, note: str) -> None:
        self._note = note

    def take(self) -> str | None:
        note, self._note = self._note, None
        return note


@dataclass
class JarvisChatOllama(ChatOllama):
    """browser-use ``ChatOllama`` with JSON repair, corrective re-prompting and a reusable HTTP client."""

    max_repair_attempts: int = DEFAULT_REPAIR_ATTEMPTS
    context_window: int = DEFAULT_CTX_SIZE
    feedback: RepairFeedback = field(default_factory=RepairFeedback)
    _client: OllamaAsyncClient | None = field(default=None, init=False, repr=False, compare=False)
    _schemas: dict[int, tuple[type[BaseModel], dict[str, Any], list[str], str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _recent_decisions: deque[str] = field(
        default_factory=lambda: deque(maxlen=_REPEAT_LIMIT_SCROLL), init=False, repr=False, compare=False
    )

    def get_client(self) -> OllamaAsyncClient:
        """Reuse one connection pool instead of opening a new HTTP client for every call."""
        if self._client is None:
            self._client = OllamaAsyncClient(host=self.host, timeout=self.timeout, **(self.client_params or {}))
        return self._client

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        client, self._client = self._client, None
        http_client = getattr(client, "_client", None)
        if http_client is not None:
            await http_client.aclose()

    def reset_repetition(self) -> None:
        """Forget the recent-decision history, so the repeat guard does not re-fire straight after
        a stall recovery hands the model a brand-new instruction to execute."""
        self._recent_decisions.clear()

    async def ainvoke(
        self, messages: list[BaseMessage], output_format: type[T] | None = None, **kwargs: Any
    ) -> ChatInvokeCompletion[T] | ChatInvokeCompletion[str]:
        if output_format is None:
            # Free-text calls (page extraction, history compaction) need no schema repair.
            return await super().ainvoke(messages, None, **kwargs)
        return await self._ainvoke_structured(messages, output_format)

    async def _ainvoke_structured(self, messages: list[BaseMessage], output_format: type[T]) -> ChatInvokeCompletion[T]:
        schema, action_names, catalogue = self._describe(output_format)
        sections = (PORTAL_PROMPT, catalogue) if action_names else (catalogue,)
        conversation = _with_system_additions(messages, *sections)
        note = self.feedback.take()
        if note:
            conversation.append(UserMessage(content=note))
        if "done" in action_names:
            conversation.append(UserMessage(content=_DECISION_REMINDER))
        self._warn_if_context_is_tight(conversation)

        attempts = self.max_repair_attempts + 1
        error = "the model returned nothing"
        for attempt in range(1, attempts + 1):
            response = await self._chat(conversation, schema)
            raw = response.message.content or ""
            truncated = response.done_reason == "length"
            parsed, error, dropped = _parse_reply(raw, output_format, action_names)
            if parsed is not None:
                if attempt > 1:
                    logger.info("%s produced valid action JSON after %d corrective re-prompt(s).", self.model, attempt - 1)
                if dropped:
                    logger.warning("Ignored unsupported action(s) from %s: %s", self.model, ", ".join(dropped))
                    self.feedback.put(_dropped_actions_note(dropped, action_names))
                if action_names:
                    parsed, response = await self._break_repetition(conversation, raw, schema, output_format, action_names, parsed, response)
                return ChatInvokeCompletion(completion=parsed, usage=_usage(response), stop_reason=response.done_reason)

            if truncated:
                error = f"{error} (the reply hit the {MAX_OUTPUT_TOKENS}-token output limit and was cut off)"
            logger.warning("%s returned unusable action JSON (attempt %d/%d): %s", self.model, attempt, attempts, error)
            conversation = [
                *conversation,
                AssistantMessage(content=_clip(raw, _REJECTED_ECHO_LIMIT) or "(empty reply)"),
                UserMessage(content=_correction_prompt(error, action_names, truncated)),
            ]

        self.feedback.put(_failure_note(error, action_names))
        # status_code 502 lets browser-use switch to the configured fallback model.
        raise ModelProviderError(
            message=f"{self.model} returned invalid action JSON {attempts} times in a row: {error}",
            status_code=502,
            model=self.name,
        )

    async def _break_repetition(
        self,
        conversation: list[BaseMessage],
        raw: str,
        schema: dict[str, Any],
        output_format: type[T],
        action_names: Sequence[str],
        parsed: T,
        response: ChatResponse,
    ) -> tuple[T, ChatResponse]:
        """Ask the model once to change course when it keeps making the identical decision.

        browser-use's own loop detection only adds a soft hint, which 7B models ignore: they
        will wait or re-open the same page until the step budget runs out.
        """
        signature = _decision_signature(parsed)
        # Circuit breaker: forbid consecutive waits. A second wait in a row (without the page
        # still loading) means the model is stalling, so force an element inspection at once.
        recent_all = list(self._recent_decisions)
        if _is_wait(signature) and recent_all and _is_wait(recent_all[-1]):
            logger.warning("%s chose 'wait' twice in a row; forcing an inspection instead.", self.model)
            retry_conversation = [*conversation, AssistantMessage(content=raw), UserMessage(content=_NO_WAIT_PROMPT)]
            retry = await self._chat(retry_conversation, schema)
            retried, _, _ = _parse_reply(retry.message.content or "", output_format, action_names)
            if retried is not None and not _is_wait(_decision_signature(retried)):
                parsed, response, signature = retried, retry, _decision_signature(retried)
            self._recent_decisions.append(signature)
            return parsed, response
        limit = _REPEAT_LIMIT_SCROLL if signature.startswith('[{"scroll"') else _REPEAT_LIMIT
        recent = list(self._recent_decisions)[-(limit - 1) :]
        if signature and len(recent) == limit - 1 and all(previous == signature for previous in recent):
            logger.warning("%s chose the same action %d times in a row; asking it to change course.", self.model, limit)
            retry_conversation = [
                *conversation,
                AssistantMessage(content=raw),
                UserMessage(content=_repetition_prompt(limit)),
            ]
            retry = await self._chat(retry_conversation, schema)
            retried, _, _ = _parse_reply(retry.message.content or "", output_format, action_names)
            if retried is not None:
                parsed, response = retried, retry
                signature = _decision_signature(retried)
        self._recent_decisions.append(signature)
        return parsed, response

    def _describe(self, output_format: type[BaseModel]) -> tuple[dict[str, Any], list[str], str]:
        """Schema, action names and action catalogue for ``output_format`` (cached per output type).

        The cache entry keeps a reference to the type itself, so its ``id`` cannot be reused
        by another type while the entry exists (browser-use builds new output types per page).
        """
        cached = self._schemas.get(id(output_format))
        if cached is None or cached[0] is not output_format:
            schema = output_format.model_json_schema()
            cached = (output_format, schema, _action_names(schema), _action_catalogue(schema))
            self._schemas[id(output_format)] = cached
        return cached[1], cached[2], cached[3]

    async def _chat(self, conversation: list[BaseMessage], schema: dict[str, Any]) -> ChatResponse:
        options, top_level = self._split_chat_options()
        try:
            return await self.get_client().chat(
                model=self.model,
                messages=OllamaMessageSerializer.serialize_messages(conversation),
                format=schema,
                options=options,
                **top_level,
            )
        except httpx.TimeoutException as exc:
            # A plain TimeoutError (not ModelProviderError) so browser-use does not escalate
            # a slow reply to the even slower fallback model.
            raise TimeoutError(f"Ollama ({self.model}) did not reply within {self.timeout} s") from exc
        except ResponseError as exc:
            status = exc.status_code if exc.status_code > 0 else 502
            raise ModelProviderError(message=f"Ollama rejected the request: {exc.error}", status_code=status, model=self.name) from exc
        except (ConnectionError, httpx.HTTPError) as exc:
            raise ModelProviderError(message=f"Cannot reach Ollama at {self.host}: {exc}", status_code=503, model=self.name) from exc

    def _warn_if_context_is_tight(self, conversation: Sequence[BaseMessage]) -> None:
        estimated = _estimate_tokens(conversation)
        budget = self.context_window - MAX_OUTPUT_TOKENS
        if estimated > budget:
            logger.warning(
                "Prompt is roughly %d tokens but only %d fit beside the reply budget in num_ctx=%d; "
                "Ollama will drop the oldest context. Split the task or raise OLLAMA_CTX_SIZE.",
                estimated,
                budget,
                self.context_window,
            )


@dataclass(frozen=True, slots=True)
class OllamaStatus:
    """Outcome of :meth:`LLMEngine.check_health`."""

    endpoint: str
    model: str
    fallback_model: str | None
    context_window: int
    model_max_context: int | None
    loaded_bytes: int | None
    vram_bytes: int | None
    parameters_b: float | None = None
    timeout_scale: float = 1.0

    @property
    def gpu_share(self) -> float | None:
        """Fraction of the loaded model that sits in VRAM (1.0 = fully on the GPU)."""
        if not self.loaded_bytes or self.vram_bytes is None:
            return None
        return min(1.0, self.vram_bytes / self.loaded_bytes)


class LLMEngine:
    """Verifies the Ollama server and builds the chat models used by the agent."""

    request_timeout_s: float = 10.0
    load_timeout_s: float = 300.0  # loading a 14B model from disk the first time can take minutes

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: str | None = None
        self._fallback_model: str | None = None
        self._timeout_scale = 1.0
        self.status: OllamaStatus | None = None

    @property
    def model(self) -> str | None:
        """The primary model actually in use (resolved by :meth:`check_health`)."""
        return self._model

    @property
    def llm_timeout(self) -> int:
        """Seconds one model reply may take: ``JARVIS_LLM_TIMEOUT`` scaled for the selected model.

        A model that runs partly on the CPU (qwen2.5:14b at 32K context on a 10 GB GPU)
        answers several times slower, so its budget is raised accordingly.
        """
        return int(self._settings.llm_timeout * self._timeout_scale)

    @property
    def fallback_model(self) -> str | None:
        """The pulled fallback model, or ``None`` when escalation is unavailable."""
        return self._fallback_model

    def ollama_options(self) -> dict[str, Any]:
        """Runtime options sent with every request. ``num_ctx``/``num_gpu`` must stay identical
        across requests, or Ollama reloads the model."""
        return {
            "num_ctx": self._settings.ollama_ctx_size,
            "num_gpu": self._settings.ollama_num_gpu,  # keep all layers on the GPU (no CPU spill)
            "temperature": 0.0,
            "num_predict": MAX_OUTPUT_TOKENS,
            "keep_alive": self._settings.ollama_keep_alive,
        }

    async def check_health(self, *, warm_up: bool = True) -> OllamaStatus:
        """Confirm Ollama is reachable and the model is pulled, then load it into VRAM/RAM.

        Raises:
            OllamaHealthError: with an actionable message if anything is missing.
        """
        settings = self._settings
        async with aiohttp.ClientSession() as session:
            tags = await self._request(session, "GET", "/api/tags", timeout_s=self.request_timeout_s)
            available = _installed_models(tags)
            primary = _match_model(settings.ollama_model, available)
            fallback = _match_model(settings.ollama_fallback_model, available) if settings.ollama_fallback_model else None

            if primary is None:
                if fallback is None:
                    installed = ", ".join(sorted(available)) or "none"
                    raise OllamaHealthError(
                        f"Model '{settings.ollama_model}' is not pulled in Ollama (installed: {installed}). "
                        f"Run:  ollama pull {settings.ollama_model}"
                    )
                logger.warning("Model %s is not pulled; using the fallback %s instead.", settings.ollama_model, fallback)
                primary, fallback = fallback, None
            if fallback == primary:
                fallback = None
            if settings.ollama_fallback_model and fallback is None and _normalize_model(settings.ollama_fallback_model) != primary:
                logger.info(
                    "Fallback model %s is not pulled, so automatic escalation is off (enable it with: ollama pull %s).",
                    settings.ollama_fallback_model,
                    settings.ollama_fallback_model,
                )

            max_context, parameters_b = await self._model_metadata(session, primary)
            if max_context and settings.ollama_ctx_size > max_context:
                logger.warning(
                    "OLLAMA_CTX_SIZE=%d is larger than %s's trained context of %d tokens; quality may drop.",
                    settings.ollama_ctx_size,
                    primary,
                    max_context,
                )
            if warm_up:
                await self._warm_up(session, primary)
            loaded_bytes, vram_bytes = await self._memory_usage(session, primary)

        gpu_share = min(1.0, vram_bytes / loaded_bytes) if loaded_bytes and vram_bytes is not None else None
        self._model, self._fallback_model = primary, fallback
        self._timeout_scale = _timeout_scale(primary, parameters_b, gpu_share)
        self.status = OllamaStatus(
            endpoint=settings.ollama_endpoint,
            model=primary,
            fallback_model=fallback,
            context_window=settings.ollama_ctx_size,
            model_max_context=max_context,
            loaded_bytes=loaded_bytes,
            vram_bytes=vram_bytes,
            parameters_b=parameters_b,
            timeout_scale=self._timeout_scale,
        )
        self._log_status(self.status)
        return self.status

    def create_llms(self) -> tuple[JarvisChatOllama, JarvisChatOllama | None]:
        """Build fresh primary/fallback chat models for one task (they share a feedback mailbox)."""
        if self._model is None:
            raise RuntimeError("LLMEngine.check_health() must succeed before chat models are created")
        feedback = RepairFeedback()
        primary = self._build(self._model, feedback)
        fallback = self._build(self._fallback_model, feedback) if self._fallback_model else None
        return primary, fallback

    async def chat(
        self, prompt: str, *, system: str | None = None, num_predict: int = 512,
        temperature: float = 0.3, timeout_s: float | None = None,
        history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        """A plain free-text completion from the primary model (no JSON schema).

        This is the "Native LLM" tier used by the conversational / self-reflection / email-drafting
        bypass and the intent classifier - it answers directly without launching browser-use. Reuses
        the same num_ctx/num_gpu as the agent so the already-loaded model is not reloaded.
        ``timeout_s`` overrides the per-reply budget (the classifier uses a short one). ``history``
        is the rolling conversation window (alternating user/assistant messages, oldest first).
        Raises ``OllamaHealthError`` on failure.
        """
        if self._model is None:
            raise OllamaHealthError("LLMEngine.check_health() must succeed before chat() is used.")
        messages = chat_messages(prompt, system=system, history=history)
        options = {
            "num_ctx": self._settings.ollama_ctx_size,
            "num_gpu": self._settings.ollama_num_gpu,
            "temperature": temperature,
            "num_predict": num_predict,
        }
        budget = float(timeout_s) if timeout_s else float(self.llm_timeout)
        client = OllamaAsyncClient(host=self._settings.ollama_endpoint, timeout=budget)
        try:
            response = await asyncio.wait_for(
                client.chat(model=self._model, messages=messages, options=options, keep_alive=self._settings.ollama_keep_alive),
                timeout=budget + 5.0,
            )
        except (httpx.HTTPError, ConnectionError, ResponseError) as exc:
            raise OllamaHealthError(f"The local model could not answer: {exc}") from exc
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise OllamaHealthError(f"The local model did not answer within {budget:.0f}s.") from exc
        finally:
            http_client = getattr(client, "_client", None)
            if http_client is not None:
                with contextlib.suppress(Exception):
                    await http_client.aclose()
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if content is None and isinstance(response, dict):  # defensive: dict-shaped response
            content = (response.get("message") or {}).get("content")
        return (content or "").strip()

    def _build(self, model: str, feedback: RepairFeedback) -> JarvisChatOllama:
        return JarvisChatOllama(
            model=model,
            host=self._settings.ollama_endpoint,
            timeout=float(self.llm_timeout),
            ollama_options=self.ollama_options(),
            context_window=self._settings.ollama_ctx_size,
            feedback=feedback,
        )

    async def _request(
        self,
        session: aiohttp.ClientSession,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout_s: float,
    ) -> dict[str, Any]:
        url = f"{self._settings.ollama_endpoint}{path}"
        try:
            async with session.request(method, url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)) as response:
                body = await response.text()
                if response.status != 200:
                    raise OllamaHealthError(f"Ollama {method} {path} failed with HTTP {response.status}: {_clip(body, 300)}")
        except aiohttp.ClientConnectorError as exc:
            raise OllamaHealthError(
                f"Ollama is not reachable at {self._settings.ollama_endpoint} ({exc.os_error or exc}). "
                "Start it with `ollama serve` (run_jarvis.bat does this automatically)."
            ) from exc
        except TimeoutError as exc:
            raise OllamaHealthError(f"Ollama {method} {path} timed out after {timeout_s:.0f} s.") from exc
        except aiohttp.ClientError as exc:
            raise OllamaHealthError(f"Ollama {method} {path} failed: {exc}") from exc
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError as exc:
            raise OllamaHealthError(f"Ollama {method} {path} returned invalid JSON: {_clip(body, 200)}") from exc
        return data if isinstance(data, dict) else {}

    async def _warm_up(self, session: aiohttp.ClientSession, model: str) -> None:
        """Load the model with the exact ``num_ctx`` the agent uses, so step 1 does not trigger a reload."""
        logger.info("Loading %s into memory (num_ctx=%d)...", model, self._settings.ollama_ctx_size)
        loop = asyncio.get_running_loop()
        started = loop.time()
        payload = {
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": self._settings.ollama_keep_alive,
            # Same num_ctx AND num_gpu as inference, or Ollama reloads the model on the first step.
            "options": {"num_ctx": self._settings.ollama_ctx_size, "num_gpu": self._settings.ollama_num_gpu},
        }
        try:
            await self._request(session, "POST", "/api/generate", payload=payload, timeout_s=self.load_timeout_s)
        except OllamaHealthError as exc:
            raise OllamaHealthError(f"Ollama could not load {model}: {exc}") from exc
        logger.info("%s loaded in %.1f s.", model, loop.time() - started)

    async def _model_metadata(self, session: aiohttp.ClientSession, model: str) -> tuple[int | None, float | None]:
        """Trained context length and parameter count (in billions) reported by ``/api/show``."""
        try:
            info = await self._request(session, "POST", "/api/show", payload={"model": model}, timeout_s=self.request_timeout_s)
        except OllamaHealthError as exc:
            logger.debug("Could not read model metadata: %s", exc)
            return None, None
        context_length = next(
            (
                value
                for key, value in (info.get("model_info") or {}).items()
                if key.endswith(".context_length") and isinstance(value, int)
            ),
            None,
        )
        return context_length, _parameters_in_billions(str((info.get("details") or {}).get("parameter_size", "")))

    async def _memory_usage(self, session: aiohttp.ClientSession, model: str) -> tuple[int | None, int | None]:
        try:
            running = await self._request(session, "GET", "/api/ps", timeout_s=self.request_timeout_s)
        except OllamaHealthError as exc:
            logger.debug("Could not read loaded models: %s", exc)
            return None, None
        for entry in running.get("models") or []:
            names = {_normalize_model(str(entry.get(key, ""))) for key in ("name", "model")}
            if model in names:
                return entry.get("size"), entry.get("size_vram")
        return None, None

    def _log_status(self, status: OllamaStatus) -> None:
        details = [f"num_ctx {status.context_window}"]
        if status.loaded_bytes:
            details.append(f"{status.loaded_bytes / 1024**3:.1f} GiB in memory")
        share = status.gpu_share
        if share is not None:
            details.append(f"{share:.0%} on GPU")
        details.append(f"fallback {status.fallback_model}" if status.fallback_model else "no fallback model")
        logger.info("Ollama ready: %s (%s)", status.model, ", ".join(details))
        profile = MODEL_PROFILES.get(status.model)
        if profile is not None:
            logger.info("%s: %s.", status.model, profile.label)
        if status.timeout_scale > 1.0:
            logger.info("Model replies may take up to %d s each (JARVIS_LLM_TIMEOUT x %.0f).", self.llm_timeout, status.timeout_scale)
        if share is not None and share < 0.999 and (profile is None or profile.timeout_scale <= 1.0):
            logger.warning(
                "%s does not fit entirely in VRAM; the CPU share will slow every step. "
                "A smaller OLLAMA_CTX_SIZE or model frees VRAM.",
                status.model,
            )


def _timeout_scale(model: str, parameters_b: float | None, gpu_share: float | None) -> float:
    """Timeout multiplier for ``model``: its profile, its size, and how much of it sits on the GPU."""
    profile = MODEL_PROFILES.get(model)
    if profile is not None:
        scale = profile.timeout_scale
    elif parameters_b is not None and parameters_b >= 13:
        scale = _LARGE_MODEL_SCALE
    else:
        scale = 1.0
    if gpu_share is not None and gpu_share < _FULL_GPU_SHARE:
        scale = max(scale, _PARTIAL_OFFLOAD_SCALE)
    return scale


def _parameters_in_billions(parameter_size: str) -> float | None:
    """Parse Ollama's ``parameter_size`` (e.g. ``"14.8B"`` or ``"494M"``) into billions."""
    match = re.match(r"\s*([\d.]+)\s*([BbMm])", parameter_size)
    if not match:
        return None
    value = float(match.group(1))
    return value if match.group(2).lower() == "b" else value / 1000


# --------------------------------------------------------------------------- model names


def _normalize_model(name: str) -> str:
    """Lower-case a model name and add Ollama's implicit ``:latest`` tag."""
    cleaned = name.strip().lower()
    if cleaned and ":" not in cleaned.rsplit("/", 1)[-1]:
        cleaned += ":latest"
    return cleaned


def _installed_models(tags: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for entry in tags.get("models") or []:
        for key in ("name", "model"):
            value = entry.get(key)
            if isinstance(value, str) and value:
                names.add(_normalize_model(value))
    return names


def _match_model(wanted: str, available: set[str]) -> str | None:
    normalized = _normalize_model(wanted)
    return normalized if normalized in available else None


# --------------------------------------------------------------------------- reply repair


def _resolver(schema: dict[str, Any]) -> Callable[[Any], dict[str, Any]]:
    """Return a function that follows ``$ref`` pointers into ``schema['$defs']``."""
    definitions: dict[str, Any] = schema.get("$defs", {})

    def resolve(node: Any) -> dict[str, Any]:
        for _ in range(16):  # follow $ref chains, guarding against cycles
            if not isinstance(node, dict) or "$ref" not in node:
                break
            node = definitions.get(str(node["$ref"]).rsplit("/", 1)[-1], {})
        return node if isinstance(node, dict) else {}

    return resolve


def _action_specs(schema: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """``(action_name, property_schema)`` pairs allowed by a browser-use ``AgentOutput`` schema.

    The ``action`` items point (via ``$ref``) to a union definition whose ``anyOf``
    variants each reference a single-property model such as ``{"click": {...}}``.
    """
    resolve = _resolver(schema)
    specs: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    pending: list[Any] = [schema.get("properties", {}).get("action", {}).get("items", {})]
    for _ in range(1000):
        if not pending:
            break
        node = resolve(pending.pop(0))
        variants = node.get("anyOf") or node.get("oneOf")
        if variants:
            pending.extend(variants)
            continue
        for name, spec in node.get("properties", {}).items():
            if name not in seen:
                seen.add(name)
                specs.append((name, spec))
    return specs


def _action_names(schema: dict[str, Any]) -> list[str]:
    """List the action names allowed by a browser-use ``AgentOutput`` JSON schema."""
    return [name for name, _ in _action_specs(schema)]


def _action_catalogue(schema: dict[str, Any]) -> str:
    """Describe every allowed action, its parameters and a reply example in plain text."""
    resolve = _resolver(schema)
    specs = _action_specs(schema)
    lines: list[str] = []
    for name, spec in specs:
        params_schema = resolve(spec)
        description = _first_sentence(str(spec.get("description") or "")) or _ACTION_HINTS.get(name, "")
        required = set(params_schema.get("required", []))
        params: list[str] = []
        for param, param_spec in params_schema.get("properties", {}).items():
            if param in required:
                detail = "required"
            elif "default" in param_spec:
                detail = f"default {json.dumps(param_spec['default'])}"
            else:
                detail = "optional"
            params.append(f"{param} ({_type_label(param_spec, resolve)}, {detail})")
        if description and description[-1] not in ".!?":
            description += "."
        line = f"- {name}: {description}" if description else f"- {name}:"
        line += f" Params: {', '.join(params)}." if params else " No params."
        lines.append(line)
    if not lines:
        return ""

    brain_keys = [key for key in schema.get("required", []) if key != "action"]
    examples = []
    if any(name == "click" for name, _ in specs):
        act = {key: _ACT_FIELDS.get(key, "...") for key in brain_keys}
        examples.append(json.dumps({**act, "action": [{"click": {"index": 12}}]}, ensure_ascii=False))
    if any(name == "done" for name, _ in specs):
        finish = {key: _FINISH_FIELDS.get(key, "...") for key in brain_keys}
        done = {"done": {"text": "<the complete answer for the user>", "success": True}}
        examples.append(json.dumps({**finish, "action": [done]}, ensure_ascii=False))
    return (
        "<available_actions>\n"
        'These are the only actions. Each item of "action" is {"<action name>": {<params>}}.\n'
        + "\n".join(lines)
        + "\nExample replies:\n"
        + "\n".join(examples)
        + "\n</available_actions>"
    )


def _with_system_additions(messages: Sequence[BaseMessage], *sections: str) -> list[BaseMessage]:
    """Copy ``messages`` with ``sections`` appended to the system prompt (a stable prefix Ollama can cache)."""
    result = list(messages)
    addition = "\n\n".join(section for section in sections if section)
    if not addition:
        return result
    for index, message in enumerate(result):
        if isinstance(message, SystemMessage):
            text = _message_text(message.content)
            result[index] = message.model_copy(update={"content": f"{text}\n\n{addition}"})
            return result
    return [SystemMessage(content=addition), *result]


def _type_label(spec: dict[str, Any], resolve: Callable[[Any], dict[str, Any]]) -> str:
    node = resolve(spec)
    kind = node.get("type")
    if isinstance(kind, list):
        return "|".join(str(item) for item in kind if item != "null") or "any"
    if kind == "array":
        item_kind = _type_label(node.get("items", {}), resolve)
        return f"list of {item_kind}"
    if kind:
        return str(kind)
    if "enum" in node:
        return "one of " + "/".join(str(item) for item in node["enum"])
    for key in ("anyOf", "oneOf"):
        if key in node:
            labels = [_type_label(option, resolve) for option in node[key] if resolve(option).get("type") != "null"]
            return "|".join(dict.fromkeys(labels)) or "any"
    return "any"


def _first_sentence(text: str, limit: int = 180) -> str:
    text = " ".join(text.split())
    match = re.search(r"(?<=[.!?])\s", text)
    sentence = text[: match.start()] if match else text
    return _clip(sentence, limit)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(getattr(part, "text", "")) for part in content or [] if getattr(part, "text", None))


def _parse_reply(raw: str, output_format: type[T], action_names: Sequence[str]) -> tuple[T | None, str, list[str]]:
    """Validate a model reply, salvaging common small-model mistakes.

    Returns ``(parsed, error, dropped_actions)``; ``parsed`` is ``None`` when the reply is unusable.
    """
    text = raw.strip()
    if not text:
        return None, "the reply was empty", []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        candidate = _extract_json_object(text)
        if candidate is None:
            return None, "the reply is not valid JSON (no complete JSON object found)", []
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return None, f"the reply is not valid JSON ({exc.msg} at character {exc.pos})", []

    dropped: list[str] = []
    if action_names:  # agent decision: repair the action list; other schemas are validated as-is
        data, dropped = _normalize_payload(data, output_format, set(action_names))
    if isinstance(data, dict) and not data.get("action") and dropped:
        return (
            None,
            f"unsupported action(s) {', '.join(dropped)}; they do not exist in this browser-only environment",
            dropped,
        )
    try:
        return output_format.model_validate(data), "", dropped
    except ValidationError as exc:
        return None, _summarize_validation_error(exc), dropped


def _extract_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` block in ``text``, ignoring braces inside strings."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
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
                return text[start : index + 1]
    return None


def _normalize_payload(data: Any, output_format: type[BaseModel], action_names: set[str]) -> tuple[Any, list[str]]:
    """Fix structural mistakes in a decoded reply and drop actions that do not exist."""
    if isinstance(data, list):
        data = {"action": data}
    if not isinstance(data, dict):
        return data, []
    data = dict(data)

    nested = data.pop("current_state", None)  # older browser-use format nested the brain fields
    if isinstance(nested, dict):
        for key, value in nested.items():
            data.setdefault(key, value)
    if "action" not in data:
        for alias in _ACTION_ALIASES:
            if alias in data:
                data["action"] = data.pop(alias)
                break

    dropped: list[str] = []
    allowed_keys = set(output_format.model_fields)
    for key in [key for key in data if key not in allowed_keys]:
        data.pop(key)
        if _looks_like_shell(key):
            dropped.append(key)

    actions = data.get("action")
    if isinstance(actions, (dict, str)):
        actions = [actions]
    if isinstance(actions, list):
        cleaned: list[dict[str, Any]] = []
        for item in actions:
            for name, params in _iter_actions(item):
                if name in action_names:
                    cleaned.append({name: {} if params is None else params})
                else:
                    dropped.append(name)
        data["action"] = cleaned
    return data, dropped


def _looks_like_shell(key: str) -> bool:
    """True for keys such as ``bash``, ``run_command`` or ``executeShell`` (word match, so ``description`` is not)."""
    return any(token.lower() in _SHELL_WORDS for token in _KEY_TOKEN_RE.findall(key))


def _iter_actions(item: Any) -> Iterator[tuple[str, Any]]:
    """Yield ``(action_name, params)`` pairs from one action entry in any common shape."""
    if isinstance(item, str):
        yield item.strip(), {}
        return
    if not isinstance(item, dict):
        yield _clip(repr(item), 40), None
        return
    name = item.get("name") or item.get("tool")
    if isinstance(name, str) and set(item) <= {"name", "tool", *_PARAM_KEYS}:
        params = next((item[key] for key in _PARAM_KEYS if key in item), {})
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                params = {}
        yield name, params
        return
    yield from item.items()  # canonical {"click": {...}}; several keys become several actions


def _summarize_validation_error(exc: ValidationError, limit: int = 4) -> str:
    messages: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "reply"
        message = f"{location}: {error.get('msg', 'invalid value')}"
        if message not in messages:
            messages.append(message)
    shown = "; ".join(messages[:limit])
    extra = len(messages) - limit
    return f"schema validation failed: {shown}" + (f" (plus {extra} more)" if extra > 0 else "")


def _correction_prompt(error: str, action_names: Sequence[str], truncated: bool) -> str:
    lines = [
        f"Your previous reply was rejected: {error}.",
        "Answer again with exactly ONE JSON object that matches the required schema. No prose, no markdown fences.",
        'The "action" field must be a non-empty list. Each item is an object with exactly one key, '
        "the action name, mapped to that action's parameters.",
        f"Valid action names: {', '.join(action_names)}.",
        "You only control a web browser. There is no shell, terminal, PowerShell, Python or file-system "
        "command execution, so never write such commands.",
    ]
    if truncated:
        lines.insert(1, "Your reply was too long and got cut off: keep memory, evaluation and goals to one short sentence each.")
    return "\n".join(lines)


def _repetition_prompt(times: int) -> str:
    return (
        f"You have now chosen exactly this action {times} times in a row without getting what you need. "
        "Do something different: navigate to the right site or a more specific URL, search, open a result, "
        "or scroll. Remember that only the 'Current tab' in browser_state is your page. If the task cannot be "
        "completed, call done with success=false and explain why."
    )


def _decision_signature(parsed: BaseModel) -> str:
    """Stable fingerprint of a decision's actions, used to spot a model stuck in a loop."""
    try:
        actions = [action.model_dump(exclude_none=True, mode="json") for action in getattr(parsed, "action", [])]
        return json.dumps(actions, sort_keys=True)
    except (TypeError, ValueError):
        return ""


def _is_wait(signature: str) -> bool:
    """True when a decision signature's first (only meaningful) action is ``wait``."""
    return signature.startswith('[{"wait"')


def _failure_note(error: str, action_names: Sequence[str]) -> str:
    return (
        f"Jarvis note: your previous reply could not be used ({error}). Reply with one valid JSON object and "
        f"choose actions only from: {', '.join(action_names)}. There is no shell or terminal, only browser actions."
    )


def _dropped_actions_note(dropped: Sequence[str], action_names: Sequence[str]) -> str:
    return (
        f"Jarvis note: your last reply contained unsupported action(s) {', '.join(dropped)}, which were ignored. "
        f"Only these browser actions exist: {', '.join(action_names)}."
    )


def _usage(response: ChatResponse) -> ChatInvokeUsage | None:
    prompt_tokens = response.prompt_eval_count or 0
    completion_tokens = response.eval_count or 0
    if not prompt_tokens and not completion_tokens:
        return None
    return ChatInvokeUsage(
        prompt_tokens=prompt_tokens,
        prompt_cached_tokens=None,
        prompt_cache_creation_tokens=None,
        prompt_image_tokens=None,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def _estimate_tokens(messages: Iterable[BaseMessage]) -> int:
    chars = 0
    for message in messages:
        content = message.content
        if isinstance(content, str):
            chars += len(content)
        elif content:
            chars += sum(len(getattr(part, "text", "") or "") for part in content)
    return int(chars / _CHARS_PER_TOKEN)


def chat_messages(
    prompt: str, *, system: str | None = None, history: Sequence[dict[str, str]] | None = None
) -> list[dict[str, str]]:
    """Ollama chat messages: the system prompt, then the conversation window, then the new user turn.

    History entries that are not well-formed ``{"role": "user"|"assistant", "content": str}`` dicts
    are skipped, so a bad window can never break the request.
    """
    messages = [{"role": "system", "content": system}] if system else []
    for turn in history or ():
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and str(turn.get("content", "")).strip():
            messages.append({"role": str(turn["role"]), "content": str(turn["content"])})
    messages.append({"role": "user", "content": prompt})
    return messages


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
