"""Memory systems for HypoExplore.

Two complementary memory structures:
- TreeMemory: trajectory tree tracking lineage of architecture ideas
- CausalMemory: hypothesis bank tracking causal hypotheses, evidence and confidence
"""

from __future__ import annotations

from memory.tree_memory import TreeMemory, IdeaNode, NodeStatus, SelectionConfig
from memory.causal_memory import CausalMemory, CausalHypothesis, HypothesisEvidence

__all__ = [
    "TreeMemory",
    "IdeaNode",
    "NodeStatus",
    "SelectionConfig",
    "CausalMemory",
    "CausalHypothesis",
    "HypothesisEvidence",
]
