"""Google Gemini API adapter (``generate_content``, function calling, thought signatures).

The reply's parts are kept whole in ``provider_state`` and sent back unchanged: Gemini models from
generation 3 on sign their reasoning (``thought_signature`` on function-call and text parts) and reject
a history whose function calls lost their signature (finish reason ``MISSING_THOUGHT_SIGNATURE``), so
the history is append-only.

- Tools are declared with ``parameters_json_schema``, which takes the tool's JSON Schema as it is
  (``additionalProperties``, ``enum``, ``default``); ``parameters`` would take only the OpenAPI subset.
- Function responses go back in a ``user`` turn, one per call, with the call's ``id`` when the model
  gave one. Images a tool returned follow the function responses in the same turn as inline parts.
- Gemini caches prompt prefixes implicitly; a marked prefix (``Text.cache_prefix``) needs no marker on
  the wire, and there is no cache-write charge. ``prompt_token_count`` includes the cached tokens.
- Thinking tokens are billed as output and are reported apart (``thoughts_token_count``), so the
  output is ``candidates_token_count + thoughts_token_count``.

The key is read from ``GEMINI_API_KEY``, else ``GOOGLE_API_KEY``.
"""
from __future__ import annotations

import importlib
import os
import time
from typing import Any

from .base import Capabilities, Image, Reply, Request, ToolCall, Usage, with_retries
from .pricing import Price, cost

KEY_VARIABLES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")
#: finish reasons of a candidate the provider stopped on its content policies
_REFUSALS = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
                       "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "MODEL_ARMOR", "JAILBREAK"})
_FINISHED = frozenset({"", "STOP", "FINISH_REASON_UNSPECIFIED"})
_RETRYABLE_STATUS = (408, 429)


def _name(value: Any) -> str:
    """An SDK enum member, its string value or None, as the enum name."""
    if value is None:
        return ""
    return str(getattr(value, "value", value)).rsplit(".", 1)[-1].upper()


def _parts(parts) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in parts:
        if isinstance(p, Image):
            if p.label:
                out.append({"text": p.label})
            out.append({"inline_data": {"mime_type": p.media_type, "data": p.data}})
        elif p.text:
            out.append({"text": p.text})
    return out


def _provider_ids(state) -> set[str]:
    return {fc["id"] for part in state or () if (fc := part.get("function_call")) and fc.get("id")}


def to_wire(request: Request) -> dict[str, Any]:
    """The ``contents`` and ``tools`` of a request."""
    contents: list[dict[str, Any]] = []
    #: the previous assistant turn's calls: id -> (function name, the id to send back or None)
    calls: dict[str, tuple[str, str | None]] = {}
    for m in request.messages:
        if m.role == "assistant":
            if m.provider_state:
                parts = list(m.provider_state)
                given = _provider_ids(m.provider_state)
            else:
                parts = _parts(m.parts) + [{"function_call": {"id": c.id, "name": c.name, "args": dict(c.arguments)}}
                                           for c in m.calls]
                given = {c.id for c in m.calls}
            calls = {c.id: (c.name, c.id if c.id in given else None) for c in m.calls}
            if parts:
                contents.append({"role": "model", "parts": parts})
            continue
        parts, images = [], []
        for r in m.results:
            name, call_id = calls.get(r.call_id, (r.call_id, None))
            text = "\n".join(p.text for p in r.parts if not isinstance(p, Image)) or "(no output)"
            response: dict[str, Any] = {"name": name, "response": {"error" if r.is_error else "output": text}}
            if call_id:
                response["id"] = call_id
            parts.append({"function_response": response})
            images += _parts([p for p in r.parts if isinstance(p, Image)])
        parts += images + _parts(m.parts)
        if parts:
            contents.append({"role": "user", "parts": parts})
    tools = [{"function_declarations": [
        {"name": t.name, "description": t.description,
         "parameters_json_schema": dict(t.parameters) or {"type": "object", "properties": {}}}
        for t in request.tools]}] if request.tools else []
    return {"contents": contents, "tools": tools}


def from_wire(response: Any, seconds: float, price: Price) -> Reply:
    u = getattr(response, "usage_metadata", None)

    def count(field: str) -> int:
        return int(getattr(u, field, 0) or 0)
    prompt = count("prompt_token_count") + count("tool_use_prompt_token_count")
    cached = count("cached_content_token_count")
    thoughts = count("thoughts_token_count")
    plain, out = max(0, prompt - cached), count("candidates_token_count") + thoughts
    usage = Usage(input_tokens=plain, output_tokens=out, reasoning_tokens=thoughts, cached_tokens=cached,
                  seconds=seconds, usd=cost(price, input_tokens=plain, output_tokens=out, cached_tokens=cached))
    model = getattr(response, "model_version", "") or ""
    blocked = _name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
    if blocked and blocked != "BLOCKED_REASON_UNSPECIFIED":
        return Reply(stop="refusal", usage=usage, model=model, error=f"the prompt was blocked: {blocked}")
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return Reply(stop="error", usage=usage, model=model, error="the response has no candidate")
    candidate = candidates[0]
    parts = list(getattr(getattr(candidate, "content", None), "parts", None) or [])
    text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
    thinking = "\n".join(t for p in parts if getattr(p, "thought", False) and (t := (getattr(p, "text", "") or "").strip()))
    reason = _name(getattr(candidate, "finish_reason", None))
    if reason in _REFUSALS:
        return Reply(text=text, stop="refusal", usage=usage, model=model, error=f"finish reason {reason}")
    if reason == "MAX_TOKENS":
        return Reply(text=text, stop="max_tokens", usage=usage, model=model,
                     error="the reply hit max_output_tokens before it finished")
    if reason not in _FINISHED:
        return Reply(text=text, stop="error", usage=usage, model=model, error=f"finish reason {reason}")
    functions = [fc for p in parts if (fc := getattr(p, "function_call", None)) is not None]
    calls = tuple(ToolCall(fc.id or f"call-{i}", fc.name or "", dict(fc.args or {})) for i, fc in enumerate(functions))
    state = [p.model_dump(exclude_none=True) for p in parts]
    return Reply(calls=calls, text=text, stop="tool_use" if calls else "end", usage=usage,
                 provider_state=state, model=model, thinking=thinking)


def _transport_errors() -> tuple[type[BaseException], ...]:
    """The HTTP client's connection and timeout errors (the SDK uses httpx2, older releases httpx)."""
    out = []
    for module in ("httpx2", "httpx"):
        try:
            out.append(importlib.import_module(module).TransportError)
        except ImportError:
            pass
    return tuple(out)


class GoogleAdapter:
    capabilities = Capabilities(images=True, append_only_history=True)

    def __init__(self, model: str, *, price: Price, thinking_level: str = "medium", max_output_tokens: int = 32000,
                 attempts: int = 3, client: Any = None):
        if thinking_level and thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {THINKING_LEVELS} (or empty for the model's default), "
                             f"got {thinking_level!r}")
        self.model, self.thinking_level, self.max_output_tokens = model, thinking_level, max_output_tokens
        self.price, self.attempts = price, attempts
        self.name = f"google/{model}"
        self._client = client

    def _get_client(self):
        if self._client is None:
            from google import genai
            key = next((v for k in KEY_VARIABLES if (v := os.environ.get(k))), None)
            if not key:
                raise ValueError(f"no Gemini API key: set {' or '.join(KEY_VARIABLES)}")
            # retries are with_retries' alone; timeout in milliseconds
            self._client = genai.Client(api_key=key, vertexai=False,
                                        http_options={"timeout": 600_000, "retry_options": {"attempts": 1}})
        return self._client

    def _kwargs(self, request: Request) -> dict[str, Any]:
        wire = to_wire(request)
        config: dict[str, Any] = {"system_instruction": request.system, "max_output_tokens": self.max_output_tokens,
                                  "candidate_count": 1, "automatic_function_calling": {"disable": True}}
        if wire["tools"]:
            config["tools"] = wire["tools"]
        thinking = {**({"thinking_level": self.thinking_level} if self.thinking_level else {}),
                    **({"include_thoughts": True} if request.thinking_summary else {})}
        if thinking:
            config["thinking_config"] = thinking
        return {"model": self.model, "contents": wire["contents"], "config": config}

    def _once(self, request: Request) -> Reply:
        from google.genai import errors
        t0 = time.monotonic()
        try:
            response = self._get_client().models.generate_content(**self._kwargs(request))
        except errors.APIError as exc:
            code = int(exc.code or 0)
            again = code in _RETRYABLE_STATUS or code >= 500
            return Reply(stop="error", error=f"{'retryable: ' if again else ''}HTTP {code}: {exc.message or exc.status}")
        except _transport_errors() as exc:
            return Reply(stop="error", error=f"retryable: connection: {type(exc).__name__}: {exc}")
        return from_wire(response, round(time.monotonic() - t0, 2), self.price)

    def respond(self, request: Request) -> Reply:
        return with_retries(lambda: self._once(request), attempts=self.attempts)
