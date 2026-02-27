"""DSPy-specific exceptions for LLM provider errors."""


class ContextWindowExceededError(Exception):
    """Raised when the input exceeds the model's context window."""

    pass
