"""Agent system for HypoExplore: hypothesis-driven neural architecture discovery."""

from __future__ import annotations

from agents.base_agent import BaseAgent, AgentConfig
from agents.brainstorming_agent import BrainstormingAgent
from agents.coding_agent import CodingAgent
from agents.feedback_agents import FeedbackOrchestrator
from agents.experiment_runner import ExperimentRunner
from agents.hypothesis_synthesis_agent import HypothesisSynthesisAgent
from agents.memory_agent import MemoryAgent
from agents.tree_orchestrator import TreeResearchOrchestrator

from memory import TreeMemory, IdeaNode, NodeStatus, SelectionConfig
from memory.causal_memory import CausalMemory

__all__ = [
    "BaseAgent",
    "AgentConfig",
    "BrainstormingAgent",
    "CodingAgent",
    "FeedbackOrchestrator",
    "ExperimentRunner",
    "HypothesisSynthesisAgent",
    "MemoryAgent",
    "TreeResearchOrchestrator",
    "TreeMemory",
    "IdeaNode",
    "NodeStatus",
    "SelectionConfig",
    "CausalMemory",
]
