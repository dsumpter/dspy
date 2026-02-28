"""Provider registry for LLM clients.

Auto-detects the provider from a model string (e.g., 'openai/gpt-4o')
and returns the appropriate provider client.
"""

from dspy.clients.providers.base import BaseLLMProvider
from dspy.clients.providers.openai_client import OPENAI_COMPATIBLE_PROVIDERS, OpenAILLMProvider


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

    if provider in OPENAI_COMPATIBLE_PROVIDERS:
        return OpenAILLMProvider(provider=provider)

    if provider == "anthropic":
        from dspy.clients.providers.anthropic_client import AnthropicLLMProvider

        return AnthropicLLMProvider()

    # TODO: Implement native Google GenAI provider (google, gemini, vertex_ai)
    # Default: try OpenAI-compatible for unknown providers
    return OpenAILLMProvider(provider=provider)


__all__ = [
    "BaseLLMProvider",
    "OpenAILLMProvider",
    "get_provider_client",
]
