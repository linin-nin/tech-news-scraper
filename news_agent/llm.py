"""Pluggable LLM providers that return schema-validated JSON.

Providers:
  * anthropic  - Claude via the official Anthropic SDK (default: claude-opus-5-5)
  * openai     - any OpenAI-compatible Chat Completions endpoint (optional `openai` package)
  * none       - no LLM; the pipeline falls back to heuristic ranking and extractive summaries
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from .config import Settings

logger = logging.getLogger(__name__)

# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1")


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000) -> dict[str, Any]:
        ...


class AnthropicLLM:
    name = "anthropic"

    def __init__(
        self, model: str, effort: str = "medium", refusal_fallback: bool = True, timeout: float = 180.0, client=None
    ):
        import anthropic  # imported lazily so `LLM_PROVIDER=none` needs no SDK

        self._anthropic = anthropic
        # Credentials resolve from ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self.client = client or anthropic.Anthropic(timeout=timeout, max_retries=3)
        self.model = model
        self.effort = effort
        self.refusal_fallback = refusal_fallback and model in _FALLBACK_MODELS

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000) -> dict[str, Any]:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        try:
            if self.refusal_fallback:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                response = self.client.messages.create(**kwargs)
        except self._anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except self._anthropic.APIConnectionError as exc:
            raise LLMError(f"Anthropic connection error: {exc}") from exc

        if response.stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            raise LLMError(f"Model declined the request (category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMError("Response truncated at max_tokens")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if not text:
            raise LLMError("Empty response from model")
        usage = response.usage
        logger.info(
            "LLM call ok: model=%s in=%s out=%s request_id=%s",
            response.model, usage.input_tokens, usage.output_tokens, getattr(response, "_request_id", None),
        )
        return _parse_json(text)


class OpenAICompatibleLLM:
    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, timeout: float = 180.0):
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise LLMError("LLM_PROVIDER=openai requires `pip install openai`") from exc
        self._openai = openai
        self.client = openai.OpenAI(base_url=base_url, timeout=timeout, max_retries=3)
        self.model = model

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000) -> dict[str, Any]:
        prompt = (
            f"{user}\n\nRespond with a single JSON object that conforms to this JSON Schema:\n"
            f"{json.dumps(schema)}"
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            )
        except self._openai.OpenAIError as exc:
            raise LLMError(f"OpenAI-compatible API error: {exc}") from exc
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("Response truncated at max_tokens")
        return _parse_json(choice.message.content or "")


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("Model returned JSON that is not an object")
    return data


def create_llm(settings: Settings) -> LLMClient | None:
    """Return the configured LLM client, or None when running without an LLM."""
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(
            settings.llm_model,
            effort=settings.llm_effort,
            refusal_fallback=settings.llm_refusal_fallback,
            timeout=settings.llm_timeout,
        )
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(settings.llm_model, base_url=settings.openai_base_url, timeout=settings.llm_timeout)
    raise ValueError(f"Unknown LLM provider {settings.llm_provider}")
