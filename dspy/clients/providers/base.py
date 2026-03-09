"""Base class for LLM provider clients."""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Iterator


class BaseLLMProvider(ABC):
    """Abstract base class for LLM provider clients.

    Each provider client wraps a native SDK and provides a unified interface
    for completions, embeddings, and streaming.
    """

    @abstractmethod
    def completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        num_retries: int = 3,
        headers: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Synchronous chat completion.

        Returns an OpenAI ChatCompletion-compatible response object.
        """
        raise NotImplementedError

    @abstractmethod
    async def acompletion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        num_retries: int = 3,
        headers: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Asynchronous chat completion.

        Returns an OpenAI ChatCompletion-compatible response object.
        """
        raise NotImplementedError

    def text_completion(
        self,
        model: str,
        prompt: str,
        num_retries: int = 3,
        headers: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Synchronous text completion."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support text completion.")

    async def atext_completion(
        self,
        model: str,
        prompt: str,
        num_retries: int = 3,
        headers: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Asynchronous text completion."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support text completion.")

    def embedding(
        self,
        model: str,
        input: list[str],
        **kwargs,
    ):
        """Synchronous embedding."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support embeddings.")

    async def aembedding(
        self,
        model: str,
        input: list[str],
        **kwargs,
    ):
        """Asynchronous embedding."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support embeddings.")

    def responses(
        self,
        model: str,
        num_retries: int = 3,
        headers: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Synchronous OpenAI Responses API call."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support the Responses API.")

    async def aresponses(
        self,
        model: str,
        num_retries: int = 3,
        headers: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Asynchronous OpenAI Responses API call."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support the Responses API.")

    def stream_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        headers: dict[str, Any] | None = None,
        **kwargs,
    ) -> Iterator:
        """Synchronous streaming chat completion. Returns an iterator of chunks."""
        raise NotImplementedError

    async def astream_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        headers: dict[str, Any] | None = None,
        **kwargs,
    ) -> AsyncIterator:
        """Asynchronous streaming chat completion. Returns an async iterator of chunks."""
        raise NotImplementedError
