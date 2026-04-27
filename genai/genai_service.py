"""Generic interfaces for generative AI services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Union


class TextGenerationService(ABC):
    """Abstract interface for services that produce research idea candidates."""

    @abstractmethod
    def brainstorm_research_ideas(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, object]]:
        """Return structured research ideas derived from the supplied prompt."""
    
    @abstractmethod
    def generate_text(
        self,
        user_prompt: str,
        system_prompt: str,
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        """Generate text completion from the supplied prompts.
        
        Args:
            user_prompt: User instruction or query
            system_prompt: System context and instructions
            model: Model identifier to use
            temperature: Sampling temperature (None = use default).
                Silently ignored for reasoning models (o1, o3, gpt-5*).
            max_output_tokens: Max output tokens (thinking + visible output).
            reasoning_effort: Reasoning effort for thinking models
                ("low", "medium", "high", or "none").
            
        Returns:
            Generated text string
        """
    
    @abstractmethod
    def generate_text_with_images(
        self,
        user_prompt: str,
        system_prompt: str,
        images: List[Union[str, Path]],
        model: str,
        temperature: Optional[float],
        max_output_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        """Generate text completion from prompts and images (VLM).
        
        Args:
            user_prompt: User instruction or query
            system_prompt: System context and instructions
            images: List of image file paths to include in the prompt
            model: VLM model identifier to use (e.g., gpt-5-mini)
            temperature: Sampling temperature (None = use default).
                Silently ignored for reasoning models.
            max_output_tokens: Max output tokens (thinking + visible output).
            reasoning_effort: Reasoning effort for thinking models.
            
        Returns:
            Generated text string
        """