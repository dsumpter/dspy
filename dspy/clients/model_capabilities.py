"""Model capability registry for determining LLM feature support.

Provides supports_function_calling(), supports_response_schema(),
supports_reasoning(), and get_supported_openai_params().
"""

import re


def _parse_provider_model(model: str) -> tuple[str, str]:
    """Parse 'provider/model_name' string into (provider, model_name)."""
    if "/" in model:
        parts = model.split("/", 1)
        return parts[0].lower(), parts[1]
    return "openai", model


def supports_function_calling(model: str) -> bool:
    """Check if a model supports function calling / tool use."""
    return True


_RESPONSE_SCHEMA_UNSUPPORTED = {"anthropic"}

_BASE_PARAMS = [
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "n",
    "stream",
    "logprobs",
    "seed",
]

_PROVIDER_PARAMS = {
    "openai": _BASE_PARAMS + ["response_format", "tools", "tool_choice", "stream_options"],
    "azure": _BASE_PARAMS + ["response_format", "tools", "tool_choice", "stream_options"],
    "azure_ai": _BASE_PARAMS + ["response_format", "tools", "tool_choice", "stream_options"],
    "anthropic": ["temperature", "max_tokens", "top_p", "stop", "stream", "tools", "tool_choice"],
}

# Most providers support the same set
_DEFAULT_EXTRA_PARAMS = ["response_format", "tools", "tool_choice"]


def supports_response_schema(model: str, custom_llm_provider: str | None = None) -> bool:
    """Check if a model supports structured outputs (response_format with json_schema)."""
    provider, _ = _parse_provider_model(model)
    provider = custom_llm_provider or provider
    return provider not in _RESPONSE_SCHEMA_UNSUPPORTED


def supports_reasoning(model: str) -> bool:
    """Check if a model supports native reasoning (extended thinking)."""
    provider, model_name = _parse_provider_model(model)
    model_lower = model_name.lower()

    if provider in ("openai", "azure", "azure_ai"):
        if re.match(r"^o[1345]", model_lower):
            return True
        if model_lower.startswith("gpt-5"):
            return True
        return False
    if provider == "anthropic":
        return "claude" in model_lower
    if provider == "deepseek":
        return "reasoner" in model_lower

    return False


def get_supported_openai_params(model: str, custom_llm_provider: str | None = None) -> list[str]:
    """Get the list of supported OpenAI-compatible parameters for a model."""
    provider, _ = _parse_provider_model(model)
    provider = custom_llm_provider or provider

    if provider in _PROVIDER_PARAMS:
        return _PROVIDER_PARAMS[provider]

    return _BASE_PARAMS + _DEFAULT_EXTRA_PARAMS
