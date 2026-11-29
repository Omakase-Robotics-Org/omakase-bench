"""The Gemini adapter: the request as built, replies as parsed, failures as replies. No network."""
from types import SimpleNamespace as NS

import pytest

from omakase_bench.models import build
from omakase_bench.models.base import Image, Message, Request, Text, ToolCall, ToolResult, ToolSpec
from omakase_bench.models.pricing import PRICES, price_for

MODEL = "gemini-4-neon"
PRICE = price_for(f"google/{MODEL}")
MOVE = ToolSpec("move_ee", "Move the end effector.", {
    "type": "object", "properties": {"x": {"type": "number"}, "arm": {"type": "string", "enum": ["left", "right"]},
                                     "speed": {"type": "number", "default": 0.1}},
    "required": ["x", "arm"], "additionalProperties": False})
FINISH = ToolSpec("finish", "Done.", {})


def _adapter(client=None, **options):
    from omakase_bench.models.google import GoogleAdapter
    return GoogleAdapter(MODEL, price=PRICE, client=client if client is not None else object(), **options)


def _dump(value):
    """``model_dump(exclude_none=True)`` of a stand-in for an SDK model."""
    if isinstance(value, NS):
        return {k: _dump(v) for k, v in vars(value).items() if v is not None and k != "model_dump"}
    return value


def part(**kw):
    """A response part as the SDK gives it: every field present, unset ones None."""
    for field in ("thought", "text", "function_call"):
        kw.setdefault(field, None)
    p = NS(**kw)
    p.model_dump = lambda **options: _dump(p)
    return p


def response(parts, finish="STOP", usage=None, **kw):
    usage = usage or {"prompt_token_count": 100, "candidates_token_count": 10}
    return NS(candidates=[NS(content=NS(role="model", parts=parts), finish_reason=finish)],
              usage_metadata=NS(**usage), model_version=MODEL, prompt_feedback=kw.pop("prompt_feedback", None), **kw)


def _ee_request(**kw):
    parts = (Text("PREFIX", cache_prefix=True), Text("rows"), Image(b"png", "image/png", label="Current:"), Text("ask"))
    return Request("SYSTEM", [Message("user", parts)], (), max_calls=0, **kw)


# --- request shaping -----------------------------------------------------------------------------------------

def test_the_system_prompt_images_and_thinking_level_go_into_the_request():
    kw = _adapter()._kwargs(_ee_request())
    assert kw["model"] == MODEL
    config = kw["config"]
    assert config["system_instruction"] == "SYSTEM" and config["max_output_tokens"] == 32000
    assert config["thinking_config"] == {"thinking_level": "medium"} and "tools" not in config
    assert config["automatic_function_calling"] == {"disable": True}
    assert kw["contents"] == [{"role": "user", "parts": [
        {"text": "PREFIX"}, {"text": "rows"}, {"text": "Current:"},
        {"inline_data": {"mime_type": "image/png", "data": b"png"}}, {"text": "ask"}]}]
    # a thinking summary is asked for only when the request says so; an empty level leaves the model's default
    asked = _adapter(thinking_level="")._kwargs(_ee_request(thinking_summary=True))
    assert asked["config"]["thinking_config"] == {"include_thoughts": True}
    assert "thinking_config" not in _adapter(thinking_level="")._kwargs(_ee_request())["config"]
    with pytest.raises(ValueError, match="thinking_level"):
        _adapter(thinking_level="extreme")


def test_tools_become_function_declarations_with_their_json_schema_unchanged():
    kw = _adapter()._kwargs(Request("SYSTEM", [Message("user", (Text("TASK"),))], (MOVE, FINISH), max_calls=1))
    (tool,) = kw["config"]["tools"]
    move, finish = tool["function_declarations"]
    assert move == {"name": "move_ee", "description": "Move the end effector.", "parameters_json_schema": dict(MOVE.parameters)}
    assert finish["parameters_json_schema"] == {"type": "object", "properties": {}}


def test_a_tool_turn_sends_back_the_model_parts_and_one_function_response_per_call():
    signed = part(function_call=NS(id="fc-1", name="camera_image", args={"camera": "head"}), thought_signature=b"sig")
    from omakase_bench.models.google import from_wire, to_wire
    first = from_wire(response([part(text="Looking.", thought_signature=b"t"), signed]), 1.0, PRICE)
    assert first.stop == "tool_use" and first.calls == (ToolCall("fc-1", "camera_image", {"camera": "head"}),)
    results = (ToolResult("fc-1", (Text('{"camera": "head"}'), Image(b"jpg", "image/jpeg", label="head camera:"))),)
    request = Request("SYSTEM", [Message("user", (Text("TASK"),)), first.as_message(),
                                 Message("user", results=results)], (MOVE,), max_calls=1)
    contents = to_wire(request)["contents"]
    assert contents[1] == {"role": "model", "parts": first.provider_state}
    assert contents[1]["parts"][1]["thought_signature"] == b"sig"            # carried back unchanged
    assert contents[2] == {"role": "user", "parts": [
        {"function_response": {"name": "camera_image", "response": {"output": '{"camera": "head"}'}, "id": "fc-1"}},
        {"text": "head camera:"}, {"inline_data": {"mime_type": "image/jpeg", "data": b"jpg"}}]}


def test_calls_without_a_provider_id_get_one_and_are_answered_by_name_only():
    from omakase_bench.models.google import from_wire, to_wire
    first = from_wire(response([part(function_call=NS(id=None, name="get_state", args=None)),
                                part(function_call=NS(id=None, name="open_gripper", args={"arm": "left"}))]), 1.0, PRICE)
    assert [(c.id, c.name, dict(c.arguments)) for c in first.calls] == [
        ("call-0", "get_state", {}), ("call-1", "open_gripper", {"arm": "left"})]
    results = (ToolResult("call-0", (Text("{}"),)), ToolResult("call-1", (Text("not run: one function call per turn"),), True))
    contents = to_wire(Request("S", [Message("user", (Text("T"),)), first.as_message(), Message("user", results=results)]))["contents"]
    assert contents[2]["parts"] == [
        {"function_response": {"name": "get_state", "response": {"output": "{}"}}},
        {"function_response": {"name": "open_gripper", "response": {"error": "not run: one function call per turn"}}}]


def test_a_history_without_provider_state_is_rebuilt_from_the_neutral_parts():
    from omakase_bench.models.google import to_wire
    assistant = Message("assistant", parts=(Text("ok"),), calls=(ToolCall("c1", "get_state", {}),))
    contents = to_wire(Request("S", [assistant, Message("user", results=(ToolResult("c1", ()),))]))["contents"]
    assert contents[0] == {"role": "model", "parts": [{"text": "ok"}, {"function_call": {"id": "c1", "name": "get_state", "args": {}}}]}
    assert contents[1]["parts"] == [{"function_response": {"name": "get_state", "response": {"output": "(no output)"}, "id": "c1"}}]


def test_the_sdk_accepts_the_request_and_round_trips_a_signed_reply():
    genai = pytest.importorskip("google.genai")
    from omakase_bench.models.google import from_wire, to_wire
    types = genai.types
    kw = _adapter()._kwargs(Request("SYSTEM", [Message("user", (Text("TASK"), Image(b"png", label="head:")))],
                                    (MOVE, FINISH), max_calls=1, thinking_summary=True))
    config = types.GenerateContentConfig.model_validate(kw["config"])
    assert config.tools[0].function_declarations[0].parameters_json_schema["additionalProperties"] is False
    assert config.thinking_config.thinking_level == types.ThinkingLevel.MEDIUM and config.thinking_config.include_thoughts
    for content in kw["contents"]:
        types.Content.model_validate(content)
    sdk_response = types.GenerateContentResponse.model_validate({
        "candidates": [{"content": {"role": "model", "parts": [
            {"text": "Plan: look first.", "thought": True},
            {"function_call": {"id": "fc-9", "name": "move_ee", "args": {"x": 0.2, "arm": "left"}}, "thought_signature": b"opaque"}]},
            "finish_reason": "STOP"}],
        "usage_metadata": {"prompt_token_count": 1200, "cached_content_token_count": 1000, "candidates_token_count": 30,
                           "thoughts_token_count": 70},
        "model_version": MODEL})
    reply = from_wire(sdk_response, 0.5, PRICE)
    assert reply.calls == (ToolCall("fc-9", "move_ee", {"x": 0.2, "arm": "left"}),) and reply.thinking == "Plan: look first."
    assert reply.text == ""                                                   # a thought is not the answer
    back = to_wire(Request("S", [reply.as_message(), Message("user", results=(ToolResult("fc-9", (Text("{}"),)),))]))
    model_turn = types.Content.model_validate(back["contents"][0])
    assert model_turn.parts[1].thought_signature == b"opaque" and model_turn.parts[1].function_call.id == "fc-9"
    types.Content.model_validate(back["contents"][1])


# --- reply parsing and cost ----------------------------------------------------------------------------------

def test_usage_is_split_into_plain_cached_and_thinking_tokens_and_costed():
    from omakase_bench.models.google import from_wire
    usage = {"prompt_token_count": 10_000, "cached_content_token_count": 4_000, "candidates_token_count": 1_000,
             "thoughts_token_count": 500}
    reply = from_wire(response([part(text="a: L hold | R hold")], usage=usage), 2.0, PRICE)
    u = reply.usage
    assert (u.input_tokens, u.cached_tokens, u.cache_write_tokens, u.output_tokens, u.reasoning_tokens) == (
        6_000, 4_000, 0, 1_500, 500)
    # 6k plain at $3, 4k read at $0.15, 1.5k out (thinking included) at $15 per million
    assert u.usd == pytest.approx((6_000 * 3 + 4_000 * 0.15 + 1_500 * 15) / 1e6)
    assert reply.text == "a: L hold | R hold" and reply.stop == "end" and reply.model == MODEL and u.seconds == 2.0
    p = PRICES["google/gemini-4-neon"]
    assert (p.input, p.output, p.cached_input, p.cache_write, p.assumed) == (3.0, 15.0, 0.15, 0.0, False)


def test_thought_parts_are_the_summary_not_the_text():
    from omakase_bench.models.google import from_wire
    reply = from_wire(response([part(text="Mirror the centre. ", thought=True), part(text="", thought=True),
                                part(text="move: e5")]), 1.0, PRICE)
    assert reply.thinking == "Mirror the centre." and reply.text == "move: e5"
    assert [p.get("thought") for p in reply.provider_state] == [True, True, None]


def test_refusals_truncation_and_malformed_calls_are_replies_not_exceptions():
    from omakase_bench.models.google import from_wire
    assert from_wire(response([], finish="SAFETY"), 1.0, PRICE).stop == "refusal"
    blocked = from_wire(NS(candidates=[], usage_metadata=None, model_version=MODEL,
                           prompt_feedback=NS(block_reason="PROHIBITED_CONTENT")), 1.0, PRICE)
    assert blocked.stop == "refusal" and "PROHIBITED_CONTENT" in blocked.error and blocked.usage.usd == 0
    cut = from_wire(response([part(text="a: L")], finish="MAX_TOKENS"), 1.0, PRICE)
    assert cut.stop == "max_tokens" and cut.text == "a: L"
    broken = from_wire(response([], finish="MALFORMED_FUNCTION_CALL"), 1.0, PRICE)
    assert broken.stop == "error" and "MALFORMED_FUNCTION_CALL" in broken.error and broken.calls == ()
    empty = from_wire(NS(candidates=None, usage_metadata=None, model_version="", prompt_feedback=None), 1.0, PRICE)
    assert empty.stop == "error" and "no candidate" in empty.error
    # an SDK enum member reads like its name
    pytest.importorskip("google.genai")
    from google.genai import types
    assert from_wire(response([], finish=types.FinishReason.RECITATION), 1.0, PRICE).stop == "refusal"
    assert from_wire(response([part(text="x")], finish=types.FinishReason.STOP), 1.0, PRICE).stop == "end"


# --- failures, retries and the client ------------------------------------------------------------------------

class FakeClient:
    """``client.models.generate_content`` raising each of ``errors`` in turn, then answering."""

    def __init__(self, *errors, answer=None):
        self.errors, self.answer, self.calls = list(errors), answer, []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        return self.answer


def test_rate_limits_server_errors_and_dropped_connections_are_retried_others_are_not(monkeypatch):
    pytest.importorskip("google.genai")
    import httpx2
    from google.genai import errors

    from omakase_bench.models import base
    monkeypatch.setattr(base.time, "sleep", lambda seconds: None)

    def api_error(cls, code, status):
        return cls(code, {"error": {"code": code, "message": status.lower(), "status": status}})

    request = Request("S", [Message("user", (Text("hello"),))])
    ok = response([part(text="hi")])
    for error, attempts, stop in ((api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED"), 2, "end"),
                                  (api_error(errors.ServerError, 503, "UNAVAILABLE"), 2, "end"),
                                  (httpx2.ConnectError("connection reset"), 2, "end"),
                                  (api_error(errors.ClientError, 400, "INVALID_ARGUMENT"), 1, "error")):
        client = FakeClient(error, answer=ok)
        reply = _adapter(client).respond(request)
        assert (len(client.calls), reply.stop) == (attempts, stop), error
    client = FakeClient(*[api_error(errors.ServerError, 500, "INTERNAL")] * 5, answer=ok)
    reply = _adapter(client, attempts=3).respond(request)
    assert len(client.calls) == 3 and reply.stop == "error" and reply.error.startswith("retryable: HTTP 500")
    bad = _adapter(FakeClient(api_error(errors.ClientError, 400, "INVALID_ARGUMENT"))).respond(request)
    assert bad.error == "HTTP 400: invalid_argument"


def test_the_key_is_read_from_gemini_api_key_then_google_api_key(monkeypatch):
    genai = pytest.importorskip("google.genai")
    made = []
    monkeypatch.setattr(genai, "Client", lambda **kw: made.append(kw) or object())
    from omakase_bench.models.google import GoogleAdapter
    for env, key in (({"GEMINI_API_KEY": "g", "GOOGLE_API_KEY": "o"}, "g"), ({"GOOGLE_API_KEY": "o"}, "o")):
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        GoogleAdapter(MODEL, price=PRICE)._get_client()
        assert made[-1]["api_key"] == key and made[-1]["vertexai"] is False
    assert made[-1]["http_options"]["retry_options"] == {"attempts": 1}     # retries are with_retries' alone
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(ValueError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        GoogleAdapter(MODEL, price=PRICE)._get_client()


def test_the_registry_builds_the_adapter_with_its_options_and_names_the_extra(monkeypatch):
    import importlib.util

    from omakase_bench.models import installed, providers
    assert "google" in providers()
    assert installed("no_such_package_xyz.sub") is False                      # a missing parent is not an error
    if installed("google.genai"):
        adapter = build("google/gemini-4-neon", thinking_level="low", max_output_tokens="2048")
        assert adapter.name == "google/gemini-4-neon" and adapter.price == PRICE
        assert (adapter.thinking_level, adapter.max_output_tokens) == ("low", 2048)
        with pytest.raises(ValueError, match="unknown model option 'effort'"):
            build("google/gemini-4-neon", effort="low")
    found = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "google.genai" else found(name, *a))
    with pytest.raises(ValueError, match="the google.genai client library is not installed: uv sync --extra google"):
        build("google/gemini-4-neon")

