"""Anthropic provider client using the native anthropic SDK.

This is an optional provider - requires `pip install anthropic` or `pip install dspy[anthropic]`.
"""

import os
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
                        "arguments": __import__("json").dumps(block.input),
                    },
                }
            )

    content = "".join(content_parts) if content_parts else None

    # Map Anthropic stop reasons to OpenAI finish reasons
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
                    tool_calls=tool_calls if tool_calls else None,
                    reasoning_content=reasoning_content,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _translate_kwargs_for_anthropic(kwargs: dict) -> dict:
    """Translate OpenAI-style kwargs to Anthropic format."""
    translated = {}

    for key, value in kwargs.items():
        if key == "max_tokens":
            translated["max_tokens"] = value
        elif key == "max_completion_tokens":
            translated["max_tokens"] = value
        elif key == "temperature":
            if value is not None:
                translated["temperature"] = value
        elif key == "top_p":
            if value is not None:
                translated["top_p"] = value
        elif key == "stop":
            if value is not None:
                translated["stop_sequences"] = value if isinstance(value, list) else [value]
        elif key == "tools":
            translated["tools"] = _convert_tools_to_anthropic(value)
        elif key == "stream":
            translated["stream"] = value
        elif key == "n":
            pass  # Anthropic doesn't support n>1
        elif key == "response_format":
            pass  # Handled differently for Anthropic
        elif key == "stream_options":
            pass  # Not applicable
        elif key == "reasoning_effort":
            pass  # Handled separately
        elif key in ("seed", "logprobs", "frequency_penalty", "presence_penalty"):
            pass  # Not supported by Anthropic
        else:
            translated[key] = value

    # Ensure max_tokens is set (Anthropic requires it)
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


class AnthropicLLMProvider(BaseLLMProvider):
    """Provider client for Anthropic Claude models using the native anthropic SDK."""

    def _strip_provider_prefix(self, model: str) -> str:
        if model.startswith("anthropic/"):
            return model[len("anthropic/") :]
        return model

    def _create_client(self, api_key=None, is_async=False):
        anthropic = _require_anthropic()
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if is_async:
            return anthropic.AsyncAnthropic(api_key=key)
        return anthropic.Anthropic(api_key=key)

    def completion(self, model, messages, num_retries=3, headers=None, **kwargs):
        anthropic = _require_anthropic()
        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        request_kwargs.pop("api_base", None)
        request_kwargs.pop("base_url", None)

        client = self._create_client(api_key=api_key)
        model_name = self._strip_provider_prefix(model)
        system, anthropic_messages = _convert_messages_to_anthropic(messages)
        translated = _translate_kwargs_for_anthropic(request_kwargs)

        create_kwargs = {"model": model_name, "messages": anthropic_messages, **translated}
        if system:
            create_kwargs["system"] = system

        try:
            response = client.messages.create(**create_kwargs)
            return _convert_anthropic_response(response)
        except anthropic.BadRequestError as e:
            if "too long" in str(e).lower() or "too many tokens" in str(e).lower():
                raise ContextWindowExceededError(str(e)) from e
            raise

    async def acompletion(self, model, messages, num_retries=3, headers=None, **kwargs):
        anthropic = _require_anthropic()
        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        request_kwargs.pop("api_base", None)
        request_kwargs.pop("base_url", None)

        client = self._create_client(api_key=api_key, is_async=True)
        model_name = self._strip_provider_prefix(model)
        system, anthropic_messages = _convert_messages_to_anthropic(messages)
        translated = _translate_kwargs_for_anthropic(request_kwargs)

        create_kwargs = {"model": model_name, "messages": anthropic_messages, **translated}
        if system:
            create_kwargs["system"] = system

        try:
            response = await client.messages.create(**create_kwargs)
            return _convert_anthropic_response(response)
        except anthropic.BadRequestError as e:
            if "too long" in str(e).lower() or "too many tokens" in str(e).lower():
                raise ContextWindowExceededError(str(e)) from e
            raise

    def text_completion(self, model, prompt, num_retries=3, headers=None, **kwargs):
        # Anthropic doesn't have a text completion API, use chat completion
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
        anthropic = _require_anthropic()
        from dspy.clients.stream_utils import StreamChunk

        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        request_kwargs.pop("api_base", None)
        request_kwargs.pop("base_url", None)
        request_kwargs.pop("stream", None)

        client = self._create_client(api_key=api_key, is_async=True)
        model_name = self._strip_provider_prefix(model)
        system, anthropic_messages = _convert_messages_to_anthropic(messages)
        translated = _translate_kwargs_for_anthropic(request_kwargs)

        create_kwargs = {"model": model_name, "messages": anthropic_messages, **translated}
        if system:
            create_kwargs["system"] = system

        async with client.messages.stream(**create_kwargs) as stream:
            async for event in stream:
                if hasattr(event, "type") and event.type == "content_block_delta":
                    if hasattr(event.delta, "text"):
                        # Convert to OpenAI-compatible stream chunk format
                        chunk = _AnthropicStreamChunk(delta_text=event.delta.text)
                        yield chunk
