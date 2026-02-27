"""Model capability registry for determining LLM feature support.

Replaces litellm.supports_function_calling(), litellm.supports_response_schema(),
litellm.supports_reasoning(), and litellm.get_supported_openai_params().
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
    provider, model_name = _parse_provider_model(model)

    if provider in ("openai", "azure", "azure_ai"):
        return True
    if provider == "anthropic":
        return True
    if provider in ("google", "gemini", "vertex_ai"):
        return True
    if provider in ("groq", "together", "together_ai", "fireworks", "fireworks_ai", "deepseek", "openrouter"):
        return True
    if provider == "ollama":
        return True

    # Default: assume supported for unknown providers (OpenAI-compatible)
    return True


def supports_response_schema(model: str, custom_llm_provider: str | None = None) -> bool:
    """Check if a model supports structured outputs (response_format with json_schema)."""
    provider, model_name = _parse_provider_model(model)
    provider = custom_llm_provider or provider

    if provider in ("openai", "azure", "azure_ai"):
        return True
    if provider == "anthropic":
        return False
    if provider in ("google", "gemini", "vertex_ai"):
        return True
    if provider in ("groq", "together", "together_ai", "fireworks", "fireworks_ai"):
        return True
    if provider == "deepseek":
        return True
    if provider == "ollama":
        return True

    # Default: conservative - assume not supported
    return False


def supports_reasoning(model: str) -> bool:
    """Check if a model supports native reasoning (extended thinking)."""
    provider, model_name = _parse_provider_model(model)
    model_lower = model_name.lower()

    if provider in ("openai", "azure", "azure_ai"):
        # o1, o3, o4, gpt-5 family
        if re.match(r"^o[1345]", model_lower):
            return True
        if model_lower.startswith("gpt-5"):
            return True
        return False
    if provider == "anthropic":
        # Claude models with extended thinking
        if "claude" in model_lower:
            return True
        return False
    if provider == "deepseek":
        if "reasoner" in model_lower:
            return True
        return False

    return False


def get_supported_openai_params(model: str, custom_llm_provider: str | None = None) -> list[str] | None:
    """Get the list of supported OpenAI-compatible parameters for a model.

    Returns None if the model/provider is unknown (which disables features
    that depend on knowing the supported params, like response_format in JSONAdapter).
    """
    provider, model_name = _parse_provider_model(model)
    provider = custom_llm_provider or provider

    base_params = [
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

    if provider in ("openai", "azure", "azure_ai"):
        return base_params + ["response_format", "tools", "tool_choice", "stream_options"]
    if provider == "anthropic":
        return ["temperature", "max_tokens", "top_p", "stop", "stream", "tools", "tool_choice"]
    if provider in ("google", "gemini", "vertex_ai"):
        return base_params + ["response_format", "tools", "tool_choice"]
    if provider in ("groq", "together", "together_ai"):
        return base_params + ["response_format", "tools", "tool_choice"]
    if provider in ("fireworks", "fireworks_ai"):
        return base_params + ["response_format", "tools", "tool_choice"]
    if provider == "deepseek":
        return base_params + ["response_format", "tools", "tool_choice"]
    if provider == "ollama":
        return base_params + ["response_format", "tools", "tool_choice"]
    if provider == "openrouter":
        return base_params + ["response_format", "tools", "tool_choice"]

    # For unknown providers, return a reasonable set of params
    return base_params + ["response_format"]
