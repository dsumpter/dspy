"""Streaming utilities for LLM providers.

Provides a unified StreamChunk type and a stream-to-completion builder
to replace litellm.ModelResponseStream and litellm.stream_chunk_builder.
"""


class StreamChunk:
    """A wrapper for streaming response chunks from any LLM provider.

    Provides a unified interface for stream chunks regardless of the underlying
    provider SDK (OpenAI, Anthropic, etc.). Used in isinstance checks throughout
    the streaming pipeline.
    """

    def __init__(self, raw_chunk):
        self._raw = raw_chunk
        self.predict_id = None

    @property
    def choices(self):
        return self._raw.choices

    def json(self):
        if hasattr(self._raw, "model_dump_json"):
            return self._raw.model_dump_json()
        import json

        content = ""
        if self._raw.choices:
            content = getattr(self._raw.choices[0].delta, "content", "") or ""
        return json.dumps({"choices": [{"delta": {"content": content}}]})

    def __getattr__(self, name):
        if name.startswith("_") or name in ("predict_id",):
            raise AttributeError(name)
        return getattr(self._raw, name)


def build_completion_from_chunks(chunks):
    """Build a complete completion response from a list of stream chunks.

    Replaces litellm.stream_chunk_builder(). Assembles streamed deltas into
    a single response object compatible with the OpenAI ChatCompletion format.

    Args:
        chunks: List of StreamChunk or raw provider stream chunks.

    Returns:
        A response object with .choices, .usage, .model attributes matching
        the OpenAI ChatCompletion format.
    """
    content_parts = []
    reasoning_content_parts = []
    tool_calls_parts = {}
    role = "assistant"
    finish_reason = None
    usage_data = None
    response_model = None
    response_id = None

    for chunk in chunks:
        raw = chunk._raw if isinstance(chunk, StreamChunk) else chunk

        if hasattr(raw, "id") and raw.id:
            response_id = raw.id
        if hasattr(raw, "model") and raw.model:
            response_model = raw.model

        if not hasattr(raw, "choices") or not raw.choices:
            # Usage-only chunk (last chunk with stream_options)
            if hasattr(raw, "usage") and raw.usage:
                usage_data = raw.usage
            continue

        choice = raw.choices[0]
        delta = choice.delta if hasattr(choice, "delta") else None

        if delta:
            if hasattr(delta, "content") and delta.content:
                content_parts.append(delta.content)
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                reasoning_content_parts.append(delta.reasoning_content)
            if hasattr(delta, "role") and delta.role:
                role = delta.role
            if hasattr(delta, "tool_calls") and delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_parts:
                        tool_calls_parts[idx] = {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }
                    if tc.id:
                        tool_calls_parts[idx]["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            tool_calls_parts[idx]["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            tool_calls_parts[idx]["function"]["arguments"] += tc.function.arguments

        if hasattr(choice, "finish_reason") and choice.finish_reason:
            finish_reason = choice.finish_reason

    content = "".join(content_parts) if content_parts else None
    reasoning_content = "".join(reasoning_content_parts) if reasoning_content_parts else None

    tool_calls = None
    if tool_calls_parts:
        tool_calls = [tool_calls_parts[idx] for idx in sorted(tool_calls_parts.keys())]

    # Build a response object that matches what dspy expects
    return _CompletionResponse(
        id=response_id or "chatcmpl-dspy",
        model=response_model or "",
        choices=[
            _Choice(
                index=0,
                message=_Message(
                    role=role,
                    content=content,
                    tool_calls=tool_calls,
                    reasoning_content=reasoning_content,
                ),
                finish_reason=finish_reason or "stop",
            )
        ],
        usage=_Usage.from_raw(usage_data),
    )


class _ModelDumpDict(dict):
    def model_dump(self):
        def normalize(value):
            if isinstance(value, dict):
                normalized = {k: normalize(v) for k, v in value.items()}
                if "token" in normalized and "logprob" in normalized:
                    normalized.setdefault("bytes", None)
                return normalized
            if isinstance(value, list):
                return [normalize(item) for item in value]
            return value

        return normalize(dict(self))


class _Message:
    """Minimal message object compatible with OpenAI ChatCompletionMessage."""

    def __init__(
        self,
        role="assistant",
        content=None,
        tool_calls=None,
        reasoning_content=None,
        provider_specific_fields=None,
        **kwargs,
    ):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content
        self.provider_specific_fields = provider_specific_fields or {}
        for key, value in kwargs.items():
            setattr(self, key, value)


class _Choice:
    """Minimal choice object compatible with OpenAI ChatCompletion Choice."""

    def __init__(self, index=0, message=None, finish_reason="stop", **kwargs):
        self.index = index
        self.message = message
        self.finish_reason = finish_reason
        for key, value in kwargs.items():
            if key == "logprobs" and isinstance(value, dict):
                value = _ModelDumpDict(value)
            setattr(self, key, value)


class _Usage:
    """Dict-compatible usage object matching OpenAI CompletionUsage.

    Supports ``dict(usage)`` so callers can treat it like a mapping.
    """

    def __init__(self, prompt_tokens=0, completion_tokens=0, total_tokens=0, **kwargs):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        for k, v in kwargs.items():
            setattr(self, k, v)

    @classmethod
    def from_raw(cls, raw_usage):
        if raw_usage is None:
            return cls()
        if hasattr(raw_usage, "model_dump"):
            return cls(**raw_usage.model_dump())
        if isinstance(raw_usage, dict):
            return cls(**raw_usage)
        return cls(
            prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(raw_usage, "total_tokens", 0) or 0,
        )

    def _as_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def __iter__(self):
        return iter(self._as_dict().items())

    def keys(self):
        return self._as_dict().keys()

    def __getitem__(self, key):
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


class _CompletionResponse:
    """Minimal response object compatible with OpenAI ChatCompletion."""

    def __init__(self, id="", model="", choices=None, usage=None, **kwargs):
        self.id = id
        self.model = model
        self.choices = choices or []
        self.usage = usage or _Usage()
        self.cache_hit = False
        for k, v in kwargs.items():
            setattr(self, k, v)
