"""Mock LLM response types for testing.

These replace litellm types (ModelResponse, Choices, Message, etc.)
for tests that construct mock LLM responses, since litellm is no
longer a core dependency.
"""

from dspy.clients.stream_utils import (
    _Choice as Choices,
    _CompletionResponse as ModelResponse,
    _Message as Message,
    _Usage as Usage,
)


class Function:
    """Mock replacement for litellm.utils.Function."""

    def __init__(self, name="", arguments=""):
        self.name = name
        self.arguments = arguments

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


class ChatCompletionMessageToolCall:
    """Mock replacement for litellm.utils.ChatCompletionMessageToolCall."""

    def __init__(self, id="", type="function", function=None):
        self.id = id
        self.type = type
        self.function = function or Function()

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


class Delta:
    """Mock replacement for litellm.types.utils.Delta."""

    def __init__(self, content=None, role=None, tool_calls=None, reasoning_content=None, provider_specific_fields=None):
        self.content = content
        self.role = role
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content
        self.provider_specific_fields = provider_specific_fields or {}


class StreamingChoices:
    """Mock replacement for litellm.types.utils.StreamingChoices."""

    def __init__(self, delta=None, finish_reason=None, index=0):
        self.delta = delta or Delta()
        self.finish_reason = finish_reason
        self.index = index


class ModelResponseStream:
    """Mock replacement for litellm.types.utils.ModelResponseStream."""

    def __init__(self, id="", model="", choices=None, usage=None):
        self.id = id
        self.model = model
        self.choices = choices or []
        self.usage = usage


__all__ = [
    "Choices",
    "ChatCompletionMessageToolCall",
    "Delta",
    "Function",
    "Message",
    "ModelResponse",
    "ModelResponseStream",
    "StreamingChoices",
    "Usage",
]
