"""OpenAI provider client using the native openai SDK.

Handles OpenAI models and any OpenAI-compatible API endpoints
(Groq, Together, Fireworks, DeepSeek, OpenRouter, Ollama, vLLM, etc.).
"""

import os
import threading
from typing import Any, AsyncIterator, Iterator

import openai

from dspy.clients.exceptions import ContextWindowExceededError
from dspy.clients.providers.base import BaseLLMProvider

# Known OpenAI-compatible provider base URLs
_PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "together_ai": "https://api.together.xyz/v1",
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "fireworks_ai": "https://api.fireworks.ai/inference/v1",
    "deepseek": "https://api.deepseek.com",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}

# Environment variable names for API keys per provider
_PROVIDER_API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "together": "TOGETHER_API_KEY",
    "together_ai": "TOGETHER_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "fireworks_ai": "FIREWORKS_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "ollama": None,  # Ollama doesn't need an API key
}

# Client cache to avoid recreating clients per request
_client_cache: dict[tuple, openai.OpenAI | openai.AsyncOpenAI] = {}
_client_lock = threading.Lock()


def _get_client(api_key=None, base_url=None, max_retries=3, is_async=False):
    """Get or create a cached OpenAI client."""
    cache_key = (api_key, base_url, max_retries, is_async)
    if cache_key not in _client_cache:
        with _client_lock:
            if cache_key not in _client_cache:
                cls = openai.AsyncOpenAI if is_async else openai.OpenAI
                kwargs = {"max_retries": max_retries}
                if api_key:
                    kwargs["api_key"] = api_key
                if base_url:
                    kwargs["base_url"] = base_url
                _client_cache[cache_key] = cls(**kwargs)
    return _client_cache[cache_key]


def _wrap_openai_error(e: openai.APIError):
    """Convert OpenAI API errors to DSPy exceptions."""
    error_code = getattr(e, "code", None)
    error_message = str(e).lower()
    if (
        error_code == "context_length_exceeded"
        or "context_length" in error_message
        or "context window" in error_message
        or "maximum context length" in error_message
        or "too many tokens" in error_message
    ):
        raise ContextWindowExceededError(str(e)) from e
    raise


class OpenAILLMProvider(BaseLLMProvider):
    """Provider client for OpenAI and OpenAI-compatible APIs.

    Supports OpenAI, Azure OpenAI, Groq, Together, Fireworks, DeepSeek,
    OpenRouter, Ollama, vLLM, and any other OpenAI-compatible endpoint.
    """

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self._base_url = _PROVIDER_BASE_URLS.get(provider)

    def _resolve_client_kwargs(self, kwargs: dict) -> tuple[dict, dict]:
        """Extract client-level kwargs (api_key, base_url) from request kwargs.

        Returns (client_kwargs, request_kwargs) tuple.
        """
        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        api_base = request_kwargs.pop("api_base", None) or request_kwargs.pop("base_url", None)

        if not api_key and self.provider in _PROVIDER_API_KEY_ENV:
            env_var = _PROVIDER_API_KEY_ENV[self.provider]
            if env_var:
                api_key = os.environ.get(env_var)

        base_url = api_base or self._base_url

        return {"api_key": api_key, "base_url": base_url}, request_kwargs

    def _strip_provider_prefix(self, model: str) -> str:
        """Strip provider prefix from model string for API calls.

        OpenAI API expects just the model name (e.g., 'gpt-4o'), not 'openai/gpt-4o'.
        But some providers like 'together/meta-llama/...' need the model path after the provider.
        """
        if "/" not in model:
            return model

        parts = model.split("/", 1)
        provider_prefix = parts[0].lower()

        # If the prefix matches a known provider, strip it
        known_providers = {
            "openai", "azure", "azure_ai", "groq", "together", "together_ai",
            "fireworks", "fireworks_ai", "deepseek", "openrouter", "ollama",
        }
        if provider_prefix in known_providers:
            return parts[1]
        return model

    def completion(self, model, messages, num_retries=3, headers=None, **kwargs):
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, max_retries=num_retries, is_async=False)
        model_name = self._strip_provider_prefix(model)

        try:
            return client.chat.completions.create(
                model=model_name,
                messages=messages,
                extra_headers=headers,
                **request_kwargs,
            )
        except openai.APIError as e:
            _wrap_openai_error(e)

    async def acompletion(self, model, messages, num_retries=3, headers=None, **kwargs):
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, max_retries=num_retries, is_async=True)
        model_name = self._strip_provider_prefix(model)

        try:
            return await client.chat.completions.create(
                model=model_name,
                messages=messages,
                extra_headers=headers,
                **request_kwargs,
            )
        except openai.APIError as e:
            _wrap_openai_error(e)

    def text_completion(self, model, prompt, num_retries=3, headers=None, **kwargs):
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, max_retries=num_retries, is_async=False)
        model_name = self._strip_provider_prefix(model)

        try:
            return client.completions.create(
                model=model_name,
                prompt=prompt,
                extra_headers=headers,
                **request_kwargs,
            )
        except openai.APIError as e:
            _wrap_openai_error(e)

    async def atext_completion(self, model, prompt, num_retries=3, headers=None, **kwargs):
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, max_retries=num_retries, is_async=True)
        model_name = self._strip_provider_prefix(model)

        try:
            return await client.completions.create(
                model=model_name,
                prompt=prompt,
                extra_headers=headers,
                **request_kwargs,
            )
        except openai.APIError as e:
            _wrap_openai_error(e)

    def embedding(self, model, input, **kwargs):
        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        api_base = request_kwargs.pop("api_base", None) or request_kwargs.pop("base_url", None)
        base_url = api_base or self._base_url
        request_kwargs.pop("caching", None)

        client = _get_client(api_key=api_key, base_url=base_url, is_async=False)
        model_name = self._strip_provider_prefix(model)

        return client.embeddings.create(model=model_name, input=input, **request_kwargs)

    async def aembedding(self, model, input, **kwargs):
        request_kwargs = dict(kwargs)
        api_key = request_kwargs.pop("api_key", None)
        api_base = request_kwargs.pop("api_base", None) or request_kwargs.pop("base_url", None)
        base_url = api_base or self._base_url
        request_kwargs.pop("caching", None)

        client = _get_client(api_key=api_key, base_url=base_url, is_async=True)
        model_name = self._strip_provider_prefix(model)

        return await client.embeddings.create(model=model_name, input=input, **request_kwargs)

    def responses(self, model, num_retries=3, headers=None, **kwargs):
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, max_retries=num_retries, is_async=False)
        model_name = self._strip_provider_prefix(model)

        try:
            return client.responses.create(
                model=model_name,
                extra_headers=headers,
                **request_kwargs,
            )
        except openai.APIError as e:
            _wrap_openai_error(e)

    async def aresponses(self, model, num_retries=3, headers=None, **kwargs):
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, max_retries=num_retries, is_async=True)
        model_name = self._strip_provider_prefix(model)

        try:
            return await client.responses.create(
                model=model_name,
                extra_headers=headers,
                **request_kwargs,
            )
        except openai.APIError as e:
            _wrap_openai_error(e)

    async def astream_completion(self, model, messages, headers=None, **kwargs) -> AsyncIterator:
        client_kwargs, request_kwargs = self._resolve_client_kwargs(kwargs)
        client = _get_client(**client_kwargs, is_async=True)
        model_name = self._strip_provider_prefix(model)

        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                stream=True,
                extra_headers=headers,
                **request_kwargs,
            )
            async for chunk in response:
                yield chunk
        except openai.APIError as e:
            _wrap_openai_error(e)
