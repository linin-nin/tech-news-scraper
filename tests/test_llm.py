"""Anthropic provider: request shape and response handling, with the SDK's HTTP layer mocked."""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest

from news_agent.llm import AnthropicLLM, LLMError

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}


def make(handler, **kw) -> AnthropicLLM:
    client = anthropic.Anthropic(
        api_key="test-key", base_url="https://api.anthropic.test", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicLLM("claude-opus-5-5", client=client, **kw)


def message(text="{\"ok\": true}", stop_reason="end_turn", **extra):
    body = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": text}] if text is not None else [],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    body.update(extra)
    return body


def test_request_shape_with_structured_output_and_fallback():
    seen = {}

    def handler(request):
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=message())

    assert make(handler, effort="medium").complete_json("sys", "user", SCHEMA) == {"ok": True}
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == "sys" and body["messages"] == [{"role": "user", "content": "user"}]
    assert body["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert "thinking" not in body and "temperature" not in body


def test_no_fallback_uses_plain_endpoint():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta")
        return httpx2.Response(200, json=message())

    make(handler, refusal_fallback=False).complete_json("s", "u", SCHEMA)
    assert "fallbacks" not in seen["body"] and seen["beta"] is None


@pytest.mark.parametrize(
    "resp, err",
    [
        (message(None, "refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": None}), "declined"),
        (message('{"ok": tr', "max_tokens"), "truncated"),
        (message("not json"), "invalid JSON"),
    ],
)
def test_bad_responses_raise_llm_error(resp, err):
    with pytest.raises(LLMError, match=err):
        make(lambda r: httpx2.Response(200, json=resp)).complete_json("s", "u", SCHEMA)


def test_api_error_becomes_llm_error():
    def handler(request):
        return httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})

    with pytest.raises(LLMError, match="401"):
        make(handler).complete_json("s", "u", SCHEMA)
