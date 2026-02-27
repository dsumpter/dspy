"""Provider registry for LLM clients.

Auto-detects the provider from a model string (e.g., 'openai/gpt-4o')
and returns the appropriate provider client.
"""

import importlib.util
from functools import lru_cache

from dspy.clients.providers.base import BaseLLMProvider
from dspy.clients.providers.openai_client import OpenAILLMProvider

# Providers that use OpenAI-compatible APIs (same SDK, different base_url)
_OPENAI_COMPATIBLE_PROVIDERS = {
    "openai",
    "azure",
    "azure_ai",
    "groq",
    "together",
    "together_ai",
    "fireworks",
    "fireworks_ai",
    "deepseek",
    "openrouter",
    "ollama",
}


def _detect_provider(model: str) -> str:
    """Detect the provider from a model string.

    Args:
        model: Model string like 'openai/gpt-4o' or 'gpt-4o'.

    Returns:
        Provider name string (e.g., 'openai', 'anthropic').
    """
    if "/" in model:
        return model.split("/", 1)[0].lower()
    return "openai"


def get_provider_client(model: str) -> BaseLLMProvider:
    """Get the appropriate provider client for a model.

    Args:
        model: Model string like 'openai/gpt-4o' or 'anthropic/claude-3-5-sonnet'.

    Returns:
        A BaseLLMProvider instance configured for the detected provider.

    Raises:
        ImportError: If the required optional SDK is not installed.
    """
    provider = _detect_provider(model)

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        return OpenAILLMProvider(provider=provider)

    if provider == "anthropic":
        from dspy.clients.providers.anthropic_client import AnthropicLLMProvider

        return AnthropicLLMProvider()

    if provider in ("google", "gemini", "vertex_ai"):
        # Google provider - check if google-genai is available, otherwise try OpenAI-compatible
        if importlib.util.find_spec("google.genai") is not None:
            # TODO: Implement Google GenAI provider
            pass
        # Fall back to OpenAI-compatible (many Google models support this)
        return OpenAILLMProvider(provider=provider)

    # Default: try OpenAI-compatible for unknown providers
    return OpenAILLMProvider(provider=provider)


__all__ = [
    "BaseLLMProvider",
    "OpenAILLMProvider",
    "get_provider_client",
]
