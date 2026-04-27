"""Factory function for creating the appropriate LLM service based on provider."""

from __future__ import annotations

from .genai_service import TextGenerationService


def create_service(provider: str = "openai") -> TextGenerationService:
    """Create and return the appropriate text generation service.

    Args:
        provider: Which LLM provider to use. ``"openai"`` (default) or ``"gemini"``.

    Returns:
        A :class:`TextGenerationService` instance for the requested provider.

    Raises:
        ValueError: If *provider* is not a recognised name.
    """
    provider = provider.lower().strip()

    if provider == "openai":
        from .openai_service import OpenAIService
        return OpenAIService()

    if provider == "gemini":
        from .gemini_service import GeminiService
        return GeminiService()

    raise ValueError(
        f"Unknown provider {provider!r}. Supported providers: 'openai', 'gemini'."
    )
