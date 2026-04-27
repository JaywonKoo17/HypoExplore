"""Base agent class for all research agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from dataclasses import dataclass


@dataclass
class AgentConfig:
    """Configuration for an agent."""
    model: str = "gpt-5-mini"
    temperature: Optional[float] = None
    gpu_id: Optional[int] = None  # Default GPU ID for experiments (None = use default 0)
    save_model_graph: bool = False  # Generate torchviz computation graph
    max_output_tokens: Optional[int] = None  # Max output tokens (thinking + visible); raise for reasoning models
    reasoning_effort: Optional[str] = None  # Reasoning effort for thinking models: "low", "medium", "high", "none"


class BaseAgent(ABC):
    """Base class for all agents in the research system."""
    
    def __init__(self, service, config: AgentConfig | None = None):
        """Initialize the agent with a generative AI service.
        
        Args:
            service: The text generation service (e.g., OpenAIService)
            config: Configuration for the agent
        """
        self.service = service
        self.config = config or AgentConfig()
    
    @abstractmethod
    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Execute the agent's main task.

        Args:
            input_data: Input data for the agent
            memory: Shared memory system for storing and retrieving information

        Returns:
            Output data from the agent
        """
        pass

