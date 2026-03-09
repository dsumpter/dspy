"""Anthropic provider client using the native anthropic SDK.

This is an optional provider - requires `pip install anthropic` or `pip install dspy[anthropic]`.
"""

import json
import os
import threading
import types
from typing import Any, AsyncIterator

from dspy.clients.exceptions import ContextWindowExceededError
from dspy.clients.providers.base import BaseLLMProvider
from dspy.clients.stream_utils import _Choice, _CompletionResponse, _Message, _Usage


def _require_anthropic():
    """Import and return the anthropic module, raising a helpful error if not installed."""
    try:
        import anthropic

        return anthropic
    except ImportError:
        raise ImportError(
            "The `anthropic` package is required to use Anthropic models. "
            "Install it with: pip install anthropic\n"
            "Or install dspy with the anthropic extra: pip install 'dspy[anthropic]'"
        )


def _convert_messages_to_anthropic(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI-style messages to Anthropic format.

    Returns (system_prompt, anthropic_messages) tuple.
    """
    system_parts = []
    anthropic_messages = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        system_parts.append(block["text"])
            continue

        if role == "assistant":
            anthropic_messages.append({"role": "assistant", "content": content})
        else:
            anthropic_messages.append({"role": "user", "content": content})

    system = "\n\n".join(system_parts) if system_parts else None
    return system, anthropic_messages


def _convert_anthropic_response(response) -> _CompletionResponse:
    """Convert an Anthropic message response to OpenAI ChatCompletion format."""
    content_parts = []
    tool_calls = []
    reasoning_content = None

    for block in response.content:
        if block.type == "text":
            content_parts.append(block.text)
        elif block.type == "thinking":
            reasoning_content = block.thinking
        elif block.type == "tool_use":
            tool_calls.append(
                {
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                }
            )

    content = "".join(content_parts) if content_parts else None

    finish_reason_map = {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
    }
    finish_reason = finish_reason_map.get(response.stop_reason, "stop")

    usage = _Usage(
        prompt_tokens=response.usage.input_tokens,
        completion_tokens=response.usage.output_tokens,
        total_tokens=response.usage.input_tokens + response.usage.output_tokens,
    )

    return _CompletionResponse(
        id=response.id,
        model=response.model,
        choices=[
            _Choice(
                index=0,
                message=_Message(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls or None,
                    reasoning_content=reasoning_content,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


# Kwargs that map to a different Anthropic parameter name
_KWARG_RENAMES = {
    "max_completion_tokens": "max_tokens",
}

# Kwargs silently dropped (not supported or handled elsewhere)
_KWARG_IGNORE = {
    "n",
    "response_format",
    "stream_options",
    "reasoning_effort",
    "seed",
    "logprobs",
    "frequency_penalty",
    "presence_penalty",
}


def _translate_kwargs_for_anthropic(kwargs: dict) -> dict:
    """Translate OpenAI-style kwargs to Anthropic format."""
    translated = {}

    for key, value in kwargs.items():
        if key in _KWARG_IGNORE:
            continue
        if value is None and key in ("temperature", "top_p"):
            continue
        if value is None and key in ("max_tokens", "max_completion_tokens"):
            continue
        if key == "stop" and value is not None:
            translated["stop_sequences"] = value if isinstance(value, list) else [value]
        elif key == "tools":
            translated["tools"] = _convert_tools_to_anthropic(value)
        elif key in _KWARG_RENAMES:
            translated[_KWARG_RENAMES[key]] = value
        else:
            translated[key] = value

    if "max_tokens" not in translated:
        translated["max_tokens"] = 4096

    return translated


def _convert_tools_to_anthropic(openai_tools: list[dict]) -> list[dict]:
    """Convert OpenAI-format tool definitions to Anthropic format."""
    anthropic_tools = []
    for tool in openai_tools:
        if tool.get("type") == "function":
            func = tool["function"]
            anthropic_tools.append(
                {
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                }
            )
    return anthropic_tools


def _make_openai_chunk(delta_text):
    """Create a minimal OpenAI-compatible stream chunk from a text delta."""
    return types.SimpleNamespace(
        id=None,
        model=None,
        choices=[
            types.SimpleNamespace(
                delta=types.SimpleNamespace(
                    content=delta_text,
                    role=None,
                    tool_calls=None,
                    reasoning_content=None,
                ),
                finish_reason=None,
            )
        ],
    )


_anthropic_client_cache: dict[tuple, object] = {}
_anthropic_client_lock = threading.Lock()


class AnthropicLLMProvider(BaseLLMProvider):
    """Provider client for Anthropic Claude models using the native anthropic SDK."""

    def _strip_provider_prefix(self, model: str) -> str:
        if model.startswith("anthropic/"):
            return model[len("anthropic/") :]
        return model

    def _get_client(self, api_key=None, base_url=None, max_retries=3, is_async=False):
        anthropic = _require_anthropic()
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        cache_key = (key, base_url, max_retries, is_async)
        if cache_key not in _anthropic_client_cache:
            with _anthropic_client_lock:
                if cache_key not in _anthropic_client_cache:
                    client_kwargs = {"api_key": key, "max_retries": max_retries}
                    if base_url:
                        client_kwargs["base_url"] = base_url
                    cls = anthropic.AsyncAnthropic if is_async else anthropic.Anthropic
                    _anthropic_client_cache[cache_key] = cls(**client_kwargs)
        return _anthropic_client_cache[cache_key]

    def _extract_client_kwargs(self, kwargs: dict) -> tuple[dict, dict]:
        """Extract client-level kwargs from request kwargs.

        Returns (client_kwargs, request_kwargs) tuple.
        """
        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        base_url = request_kwargs.pop("api_base", None) or request_kwargs.pop("base_url", None)
        return {"api_key": api_key, "base_url": base_url}, request_kwargs

    def _build_create_kwargs(self, model, messages, kwargs):
        """Build the kwargs dict for an Anthropic messages.create call."""
        client_kwargs, request_kwargs = self._extract_client_kwargs(kwargs)
        model_name = self._strip_provider_prefix(model)
        system, anthropic_messages = _convert_messages_to_anthropic(messages)
        translated = _translate_kwargs_for_anthropic(request_kwargs)

        create_kwargs = {"model": model_name, "messages": anthropic_messages, **translated}
        if system:
            create_kwargs["system"] = system
        return client_kwargs, create_kwargs

    def completion(self, model, messages, num_retries=3, headers=None, **kwargs):
        anthropic = _require_anthropic()
        client_kwargs, create_kwargs = self._build_create_kwargs(model, messages, kwargs)
        if headers:
            create_kwargs["extra_headers"] = headers

        client = self._get_client(**client_kwargs, max_retries=num_retries)
        try:
            response = client.messages.create(**create_kwargs)
            return _convert_anthropic_response(response)
        except anthropic.BadRequestError as e:
            if "too long" in str(e).lower() or "too many tokens" in str(e).lower():
                raise ContextWindowExceededError(str(e)) from e
            raise

    async def acompletion(self, model, messages, num_retries=3, headers=None, **kwargs):
        anthropic = _require_anthropic()
        client_kwargs, create_kwargs = self._build_create_kwargs(model, messages, kwargs)
        if headers:
            create_kwargs["extra_headers"] = headers

        client = self._get_client(**client_kwargs, max_retries=num_retries, is_async=True)
        try:
            response = await client.messages.create(**create_kwargs)
            return _convert_anthropic_response(response)
        except anthropic.BadRequestError as e:
            if "too long" in str(e).lower() or "too many tokens" in str(e).lower():
                raise ContextWindowExceededError(str(e)) from e
            raise

    def text_completion(self, model, prompt, num_retries=3, headers=None, **kwargs):
        messages = [{"role": "user", "content": prompt}]
        return self.completion(model, messages, num_retries=num_retries, headers=headers, **kwargs)

    async def atext_completion(self, model, prompt, num_retries=3, headers=None, **kwargs):
        messages = [{"role": "user", "content": prompt}]
        return await self.acompletion(model, messages, num_retries=num_retries, headers=headers, **kwargs)

    def embedding(self, model, input, **kwargs):
        raise NotImplementedError(
            "Anthropic does not provide an embedding API. "
            "Use an OpenAI-compatible embedding model instead (e.g., 'openai/text-embedding-3-small')."
        )

    async def aembedding(self, model, input, **kwargs):
        raise NotImplementedError(
            "Anthropic does not provide an embedding API. "
            "Use an OpenAI-compatible embedding model instead (e.g., 'openai/text-embedding-3-small')."
        )

    async def astream_completion(self, model, messages, headers=None, **kwargs) -> AsyncIterator:
        kwargs.pop("stream", None)
        client_kwargs, create_kwargs = self._build_create_kwargs(model, messages, kwargs)
        if headers:
            create_kwargs["extra_headers"] = headers

        client = self._get_client(**client_kwargs, is_async=True)

        async with client.messages.stream(**create_kwargs) as stream:
            async for event in stream:
                if hasattr(event, "type") and event.type == "content_block_delta":
                    if hasattr(event.delta, "text"):
                        yield _make_openai_chunk(event.delta.text)
