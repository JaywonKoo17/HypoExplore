"""Tree-based memory system for evolutionary research idea exploration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from memory.causal_memory import CausalMemory
from datetime import datetime
from pathlib import Path
import json
import random
from enum import Enum


class NodeStatus(Enum):
    """Status of a research idea node."""
    PROPOSED = "proposed"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PRUNED = "pruned"
    PROMISING = "promising"
    FAILED = "failed"
    DUPLICATE = "duplicate"


@dataclass
class SelectionConfig:
    """Configuration for the hypothesis-availability parent-selection strategy.

    Only the weights driving the hypothesis-availability strategy are kept.
    """
    # Quality component (used to compute the per-node "quality" score)
    accuracy_weight: float = 0.8        # Weight on normalized accuracy
    training_time_weight: float = 0.2   # Weight on training-time efficiency
    # Hypothesis-availability strategy weights
    ha_accuracy_weight: float = 0.85    # Accuracy weight inside the quality term
    ha_efficiency_weight: float = 0.15  # Training-time efficiency weight inside the quality term
    ha_quality_weight: float = 0.6      # Final-score weight on quality
    ha_availability_weight: float = 0.4 # Final-score weight on hypothesis availability
    ha_stochastic: bool = True          # If True, weighted random sampling; if False, deterministic top-k
    ha_child_penalty_enabled: bool = False  # Optional child-success penalty
    ha_child_penalty_min_children: int = 3  # Minimum children before penalty applies

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary for serialization."""
        return {
            "accuracy_weight": self.accuracy_weight,
            "training_time_weight": self.training_time_weight,
            "ha_accuracy_weight": self.ha_accuracy_weight,
            "ha_efficiency_weight": self.ha_efficiency_weight,
            "ha_quality_weight": self.ha_quality_weight,
            "ha_availability_weight": self.ha_availability_weight,
            "ha_stochastic": self.ha_stochastic,
            "ha_child_penalty_enabled": self.ha_child_penalty_enabled,
            "ha_child_penalty_min_children": self.ha_child_penalty_min_children,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "SelectionConfig":
        """Create from dictionary."""
        return cls(
            accuracy_weight=data.get("accuracy_weight", 0.8),
            training_time_weight=data.get("training_time_weight", 0.2),
            ha_accuracy_weight=data.get("ha_accuracy_weight", 0.85),
            ha_efficiency_weight=data.get("ha_efficiency_weight", 0.15),
            ha_quality_weight=data.get("ha_quality_weight", 0.6),
            ha_availability_weight=data.get("ha_availability_weight", 0.4),
            ha_stochastic=data.get("ha_stochastic", True),
            ha_child_penalty_enabled=data.get("ha_child_penalty_enabled", False),
            ha_child_penalty_min_children=data.get("ha_child_penalty_min_children", 3),
        )


@dataclass
class IdeaNode:
    """Node in the research idea tree.
    
    Each node represents a research idea with its complete history:
    - The idea itself
    - Architecture graph (DAG representation)
    - All code implementations
    - All experiment results
    - All feedback received
    - Evolution metadata
    - Novelty metrics
    """
    
    # Unique identifier
    node_id: str
    
    # Tree structure
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    
    # Idea data
    idea: Dict[str, Any] = field(default_factory=dict)

    # Evolution metadata
    generation: int = 0  # Depth in tree (root = 0)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Status
    status: str = NodeStatus.PROPOSED.value
    
    # Research artifacts
    code_attempts: List[Dict[str, Any]] = field(default_factory=list)
    hyperparameters: List[Dict[str, Any]] = field(default_factory=list)
    experiments: List[Dict[str, Any]] = field(default_factory=list)
    feedback: List[Dict[str, Any]] = field(default_factory=list)
    
    # Performance metrics (aggregated)
    best_accuracy: float = 0.0
    best_loss: float = float('inf')
    best_training_time: Optional[float] = None  # Best (lowest) training time in seconds
    total_iterations: int = 0
    
    # Selection metadata (for choosing which nodes to evolve from)
    selection_score: float = 0.0
    times_selected: int = 0
    
    # Hypothesis tracking fields
    tested_hypothesis_id: Optional[str] = None
    # The hypothesis ID this experiment was designed to test
    # Set during brainstorming, e.g., "hyp_3" or None if not testing specific hypothesis
    
    hypothesis_prediction: Optional[Dict[str, str]] = None
    # Prediction made before running experiment
    # Format: {"if_supports": "accuracy improves by >1%", "if_contradicts": "accuracy drops or no change"}
    
    hypothesis_evidence_type: Optional[str] = None
    # Result after experiment: "supports", "contradicts", or "neutral"
    # Set by CausalAgent after analyzing results
    
    hypothesis_evidence_strength: Optional[float] = None
    # How strong the evidence was: 0.0 to 1.0
    # Set by CausalAgent after analyzing results

    # LLM Judge novelty gate results (optional)
    judge_novel: Optional[bool] = None
    judge_reasoning: Optional[str] = None
    judge_most_similar_to: Optional[str] = None
    judge_shared_principles: Optional[str] = None
    judge_new_contribution: Optional[str] = None

    def add_code(self, code_result: Dict[str, Any]) -> None:
        """Add a code implementation attempt."""
        self.code_attempts.append({
            **code_result,
            "timestamp": datetime.now().isoformat()
        })
    
    def add_hyperparameters(
        self,
        hyperparams: Dict[str, Any],
        iteration: int,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add hyperparameters for an iteration."""
        entry = {
            "iteration": iteration,
            "hyperparameters": hyperparams,
            "timestamp": datetime.now().isoformat()
        }
        if metadata is not None:
            entry["metadata"] = metadata
        self.hyperparameters.append(entry)
    
    def add_experiment(self, experiment: Dict[str, Any]) -> None:
        """Add experiment results."""
        self.experiments.append({
            **experiment,
            "timestamp": datetime.now().isoformat()
        })
        
        # Update best metrics
        metrics = experiment.get("metrics", {})
        # Prefer top1_accuracy over accuracy for consistency with new detailed evaluation
        accuracy = metrics.get("top1_accuracy") or metrics.get("accuracy", 0.0)
        loss = metrics.get("loss", float('inf'))
        training_time = metrics.get("training_time_seconds")
        
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
        if loss < self.best_loss:
            self.best_loss = loss
        if training_time is not None:
            if self.best_training_time is None or training_time < self.best_training_time:
                self.best_training_time = training_time
        
        self.total_iterations += 1

    
    def add_feedback(
        self, 
        feedback_data: Dict[str, Any],
        config: Optional["SelectionConfig"] = None,
        timeout_seconds: Optional[float] = None
    ) -> None:
        """Add feedback analysis.
        
        Args:
            feedback_data: Feedback dictionary
            config: SelectionConfig for score calculation (uses defaults if None)
            timeout_seconds: Optional timeout for experiments, used to normalize training time score
        """
        self.feedback.append({
            **feedback_data,
            "timestamp": datetime.now().isoformat()
        })
        
        # Update selection score based on feedback (now includes training_time if timeout_seconds provided)
        self._update_selection_score(feedback_data, config, timeout_seconds=timeout_seconds)
    
    def _update_selection_score(
        self, 
        feedback_data: Dict[str, Any],
        config: Optional["SelectionConfig"] = None,
        timeout_seconds: Optional[float] = None
    ) -> None:
        """Update selection score based on feedback and novelty.
        
        Higher score = more likely to be selected as parent for evolution.
        
        Score combines (weights from config):
        - Performance (accuracy): configurable weight
        - Novelty (W-L embedding based): configurable weight
        - Exploration bonus (less selected): configurable weight
        - Training time efficiency: configurable weight (lower time = higher score)
          (only included if timeout_seconds is provided)
        
        Components with weight=0 are skipped for efficiency.
        
        Args:
            feedback_data: Feedback dictionary with analyses (unused, kept for compatibility)
            config: SelectionConfig with weights (uses defaults if None)
            timeout_seconds: Optional timeout for experiments, used to normalize training time score.
                           If None, training_time component is skipped even if weight > 0.
        """
        # Use defaults if config not provided
        if config is None:
            config = SelectionConfig()
        
        score = 0.0
        
        # Only calculate components with non-zero weights
        if config.accuracy_weight > 0:
            score += config.accuracy_weight * self.best_accuracy

        # Training time component: Score = 1 - runtime / timeout_seconds
        # Normalized to [0, 1]: faster training = higher score
        # At timeout limit (runtime=timeout): score = 0
        # Instant completion (runtime=0): score = 1
        if config.training_time_weight > 0 and timeout_seconds is not None and self.best_training_time is not None:
            if self.best_training_time >= 0:
                training_time_score = max(0.0, 1.0 - self.best_training_time / timeout_seconds)
            else:
                training_time_score = 1.0  # Negative time shouldn't happen
            score += config.training_time_weight * training_time_score

        self.selection_score = max(0.0, score)

    def mark_selected(self) -> None:
        """Mark this node as selected for evolution."""
        self.times_selected += 1

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of this node."""
        return {
            "node_id": self.node_id,
            "title": self.idea.get("title", ""),
            "generation": self.generation,
            "status": self.status,
            "parent_id": self.parent_id,
            "num_children": len(self.children_ids),
            "best_accuracy": self.best_accuracy,
            "best_loss": self.best_loss,
            "best_training_time": self.best_training_time,
            "total_iterations": self.total_iterations,
            "selection_score": self.selection_score,
            "times_selected": self.times_selected,
            "created_at": self.created_at
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "idea": self.idea,
            "generation": self.generation,
            "created_at": self.created_at,
            "status": self.status,
            "code_attempts": self.code_attempts,
            "hyperparameters": self.hyperparameters,
            "experiments": self.experiments,
            "feedback": self.feedback,
            "best_accuracy": self.best_accuracy,
            "best_loss": self.best_loss,
            "best_training_time": self.best_training_time,
            "total_iterations": self.total_iterations,
            "selection_score": self.selection_score,
            "times_selected": self.times_selected,
            "tested_hypothesis_id": self.tested_hypothesis_id,
            "hypothesis_prediction": self.hypothesis_prediction,
            "hypothesis_evidence_type": self.hypothesis_evidence_type,
            "hypothesis_evidence_strength": self.hypothesis_evidence_strength,
            "judge_novel": self.judge_novel,
            "judge_reasoning": self.judge_reasoning,
            "judge_most_similar_to": self.judge_most_similar_to,
            "judge_shared_principles": self.judge_shared_principles,
            "judge_new_contribution": self.judge_new_contribution
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IdeaNode:
        """Create from dictionary."""
        # Drop legacy fields that may exist in older saved JSON.
        for legacy_key in (
            "architecture_graph", "wl_embedding", "novelty_score",
            "architecture_pseudocode",
        ):
            data.pop(legacy_key, None)
        # Hypothesis tracking fields (backward compatibility)
        if "tested_hypothesis_id" not in data:
            data["tested_hypothesis_id"] = None
        if "hypothesis_prediction" not in data:
            data["hypothesis_prediction"] = None
        if "hypothesis_evidence_type" not in data:
            data["hypothesis_evidence_type"] = None
        if "hypothesis_evidence_strength" not in data:
            data["hypothesis_evidence_strength"] = None
        if "best_training_time" not in data:
            data["best_training_time"] = None
        # LLM Judge fields (backward compatibility)
        for judge_field in ("judge_novel", "judge_reasoning", "judge_most_similar_to",
                            "judge_shared_principles", "judge_new_contribution"):
            if judge_field not in data:
                data[judge_field] = None
        data.pop("max_training_time", None)  # no longer used; ignore if present in old saves
        obj = cls(**data)
        # Recompute best_training_time from experiments when loading older data that lacked it
        if obj.best_training_time is None and obj.experiments:
            times = [
                e.get("metrics", {}).get("training_time_seconds")
                for e in obj.experiments
                if e.get("metrics", {}).get("training_time_seconds") is not None
            ]
            if times:
                obj.best_training_time = min(times)
        return obj


class TreeMemory:
    """Tree-based memory system for evolutionary research exploration.
    
    Structure:
    - Root node(s): Initial research ideas
    - Child nodes: Ideas evolved from parents
    - Each node contains complete history: idea + code + experiments + feedback
    
    Selection Strategy:
    - Select promising nodes based on performance and novelty
    - Evolve new ideas as children of selected nodes
    - Track lineage and enable pruning of unproductive branches
    """
    
    def __init__(
        self,
        workspace_dir: Optional[Path] = None,
        selection_config: Optional[SelectionConfig] = None,
        timeout_seconds: float = 900.0,
    ):
        """Initialize tree memory.

        Args:
            workspace_dir: Directory for persisting memory
            selection_config: Configuration for selection scoring weights
            timeout_seconds: Timeout for experiments, used to normalize training time score
        """
        self.nodes: Dict[str, IdeaNode] = {}  # node_id -> IdeaNode
        self.root_ids: List[str] = []  # IDs of root nodes (generation 0)
        self.next_node_index: int = 0
        self.selection_config = selection_config or SelectionConfig()
        self.timeout_seconds = timeout_seconds

        self.workspace_dir = workspace_dir
        if workspace_dir:
            workspace_dir.mkdir(parents=True, exist_ok=True)
            self.memory_file = workspace_dir / "tree_memory.json"
            self._load_from_disk()
    
    def add_root_idea(self, idea: Dict[str, Any]) -> str:
        """Add a root-level research idea (generation 0).
        
        Args:
            idea: Research idea dictionary
            
        Returns:
            node_id of the created node
        """
        node_id = self._generate_node_id()
        
        node = IdeaNode(
            node_id=node_id,
            parent_id=None,
            idea=idea,
            generation=0,
            status=NodeStatus.PROPOSED.value
        )
        
        self.nodes[node_id] = node
        self.root_ids.append(node_id)
        self._save_to_disk()
        
        return node_id
    
    def add_child_idea(self, parent_id: str, idea: Dict[str, Any]) -> str:
        """Add a child idea evolved from a parent node.
        
        Args:
            parent_id: ID of parent node
            idea: Research idea dictionary
            
        Returns:
            node_id of the created node
        """
        parent = self.nodes.get(parent_id)
        if not parent:
            raise ValueError(f"Parent node {parent_id} not found")
        
        node_id = self._generate_node_id()
        
        node = IdeaNode(
            node_id=node_id,
            parent_id=parent_id,
            idea=idea,
            generation=parent.generation + 1,
            status=NodeStatus.PROPOSED.value
        )
        
        self.nodes[node_id] = node
        parent.children_ids.append(node_id)
        
        self._save_to_disk()
        
        return node_id
    
    def get_node(self, node_id: str) -> Optional[IdeaNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)
    
    def update_node_status(self, node_id: str, status: NodeStatus) -> None:
        """Update the status of a node."""
        node = self.nodes.get(node_id)
        if node:
            node.status = status.value
            self._save_to_disk()
    
    def add_code_to_node(self, node_id: str, code_result: Dict[str, Any]) -> None:
        """Add code implementation to a node."""
        node = self.nodes.get(node_id)
        if node:
            node.add_code(code_result)
            self._save_to_disk()
    
    def add_hyperparameters_to_node(
        self, 
        node_id: str, 
        hyperparams: Dict[str, Any], 
        iteration: int,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add hyperparameters to a node."""
        node = self.nodes.get(node_id)
        if node:
            node.add_hyperparameters(hyperparams, iteration, metadata)
            self._save_to_disk()
    
    def add_experiment_to_node(self, node_id: str, experiment: Dict[str, Any]) -> None:
        """Add experiment results to a node."""
        node = self.nodes.get(node_id)
        if node:
            node.add_experiment(experiment)
            # Update selection score with timeout_seconds for complete scoring (including training_time)
            node._update_selection_score({}, self.selection_config, timeout_seconds=self.timeout_seconds)
            node.status = NodeStatus.IN_PROGRESS.value
            self._save_to_disk()
    
    def add_feedback_to_node(self, node_id: str, feedback: Dict[str, Any]) -> None:
        """Add feedback to a node."""
        node = self.nodes.get(node_id)
        if node:
            node.add_feedback(feedback, self.selection_config, timeout_seconds=self.timeout_seconds)
            self._save_to_disk()
    
    def select_nodes_for_evolution(
        self,
        count: int,
        causal_memory: Optional['CausalMemory'] = None
    ) -> List[IdeaNode]:
        """Select parent nodes via the hypothesis-availability strategy."""
        return self._select_hypothesis_availability_nodes(count, causal_memory)

    def compute_hypothesis_availability_scores(
        self,
        causal_memory: Optional['CausalMemory'] = None
    ) -> List[Dict[str, Any]]:
        """Compute hypothesis-availability scores for all eligible nodes.

        Returns a list of score-detail dicts (sorted by score descending) with
        keys: node_id, title, acc, norm_acc, efficiency, quality, availability,
        child_penalty, score.  Also includes 'total_active' (hypothesis count)
        and 'node' (the IdeaNode reference) for convenience.
        """
        candidates = [
            node for node in self.nodes.values()
            if node.status in [NodeStatus.COMPLETED.value, NodeStatus.PROMISING.value,
                               NodeStatus.IN_PROGRESS.value]
        ]

        if not candidates:
            return []

        # ── QUALITY components ──────────────────────────────────────────
        accuracies = [n.best_accuracy for n in candidates]
        min_acc = min(accuracies)
        max_acc = max(accuracies)
        acc_range = max_acc - min_acc

        max_training_time = self.timeout_seconds if self.timeout_seconds else 900.0

        # ── AVAILABILITY: precompute per-hypothesis evidence node sets ──
        total_active = 0
        hyp_evidence_nodes: list[set[str]] = []
        if causal_memory is not None:
            for hyp in causal_memory.hypotheses.values():
                evidence_nodes: set[str] = set()
                evidence_nodes.update(hyp.supporting_experiments)
                evidence_nodes.update(hyp.contradicting_experiments)
                hyp_evidence_nodes.append(evidence_nodes)
            total_active = len(hyp_evidence_nodes)

        # ── Score each candidate ────────────────────────────────────────
        results: list[Dict[str, Any]] = []
        for node in candidates:
            norm_acc = ((node.best_accuracy - min_acc) / acc_range) if acc_range > 0 else 0.5

            if node.best_training_time is not None and node.best_training_time > 0:
                efficiency = 1.0 - (node.best_training_time / max_training_time)
            else:
                efficiency = 0.5

            quality = (self.selection_config.ha_accuracy_weight * norm_acc +
                      self.selection_config.ha_efficiency_weight * efficiency)

            if total_active > 0:
                lineage_ids = {n.node_id for n in self.get_lineage(node.node_id)}
                tested_count = sum(
                    1 for ev_nodes in hyp_evidence_nodes
                    if ev_nodes & lineage_ids
                )
                untested_frac = (total_active - tested_count) / total_active
            else:
                untested_frac = 0.5

            child_penalty = ""
            if self.selection_config.ha_child_penalty_enabled:
                direct_children = [
                    self.nodes[cid] for cid in node.children_ids
                    if cid in self.nodes
                ]
                if len(direct_children) >= self.selection_config.ha_child_penalty_min_children:
                    successes = sum(
                        1 for c in direct_children
                        if c.best_accuracy is not None and c.best_accuracy > 0
                           and c.status != NodeStatus.FAILED.value
                    )
                    if successes == 0:
                        untested_frac *= 0.3
                        child_penalty = " (x0.3 all-fail)"
                    elif successes / len(direct_children) < 0.5:
                        untested_frac *= 0.7
                        child_penalty = " (x0.7 low-success)"

            availability = untested_frac
            score = max(self.selection_config.ha_quality_weight * quality +
                       self.selection_config.ha_availability_weight * availability, 0.001)

            # Store sub-scores on the node for tree visualization
            node._ha_scores = {
                "quality": quality,
                "availability": availability,
                "child_penalty": child_penalty,
                "score": score,
            }
            node.selection_score = score

            results.append({
                "node": node,
                "node_id": node.node_id,
                "title": node.idea.get("title", "Untitled"),
                "acc": node.best_accuracy,
                "norm_acc": norm_acc,
                "efficiency": efficiency,
                "quality": quality,
                "availability": availability,
                "child_penalty": child_penalty,
                "score": score,
                "total_active": total_active,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def print_hypothesis_availability_scores(
        self,
        causal_memory: Optional['CausalMemory'] = None,
        header: str = ""
    ) -> List[Dict[str, Any]]:
        """Compute and print hypothesis-availability scores for all eligible nodes.

        Args:
            causal_memory: Optional CausalMemory for availability computation.
            header: Optional header line printed before the table.

        Returns:
            The score-detail list (same as compute_hypothesis_availability_scores).
        """
        details = self.compute_hypothesis_availability_scores(causal_memory)
        if not details:
            return details

        total_active = details[0]["total_active"]
        total_weight = sum(d["score"] for d in details)

        if header:
            print(header)
        print(f"  [hypothesis_availability] {len(details)} candidates, "
              f"{total_active} active hypotheses")
        for d in details:
            prob = d["score"] / total_weight if total_weight > 0 else 0
            print(f"    {d['node_id']:>8s} | acc={d['acc']:.3f} norm={d['norm_acc']:.2f} "
                  f"eff={d['efficiency']:.2f} | Q={d['quality']:.3f} A={d['availability']:.2f}"
                  f"{d['child_penalty']} | score={d['score']:.3f} p={prob:.2%}"
                  f"  \"{d['title'][:40]}\"")
        return details

    def _select_hypothesis_availability_nodes(
        self,
        count: int,
        causal_memory: Optional['CausalMemory'] = None
    ) -> List[IdeaNode]:
        """Select parents via quality + hypothesis-availability scoring.

        Two-factor additive score (weights from selection_config):
          score = quality_weight * quality + availability_weight * availability

        Quality  = accuracy_weight * min-max-normalised accuracy + efficiency_weight * efficiency
        Availability = fraction of active hypotheses NOT yet tested on this node's lineage,
                       penalised when direct children mostly fail.

        Selection mode controlled by selection_config.ha_stochastic:
          False (default): deterministic top-k by score
          True: stochastic proportional sampling (weighted random.choices)
        """
        details = self.print_hypothesis_availability_scores(causal_memory)
        if not details:
            return []

        if self.selection_config.ha_stochastic:
            # Stochastic proportional selection
            candidates = [d["node"] for d in details]
            scores = [d["score"] for d in details]
            sampled = random.choices(candidates, weights=scores, k=count)
            # Deduplicate while preserving order
            seen: set[str] = set()
            selected: list[IdeaNode] = []
            for node in sampled:
                if node.node_id not in seen:
                    seen.add(node.node_id)
                    selected.append(node)
            mode = "stochastic"
        else:
            # Deterministic top-k (details already sorted by score descending)
            selected = [d["node"] for d in details[:count]]
            mode = "deterministic"

        print(f"  [hypothesis_availability] Selected ({mode}): "
              f"{', '.join(n.node_id for n in selected)}")

        for node in selected:
            node.mark_selected()

        return selected
    
    def get_lineage(self, node_id: str) -> List[IdeaNode]:
        """Get the lineage (path from root to node)."""
        lineage = []
        node = self.nodes.get(node_id)
        
        while node:
            lineage.insert(0, node)
            node = self.nodes.get(node.parent_id) if node.parent_id else None
        
        return lineage

    def get_ancestor_ids(self, node_id: str) -> Set[str]:
        """Walk parent pointers from node to root. Return set of node IDs."""
        ids: Set[str] = set()
        node = self.nodes.get(node_id)
        while node:
            ids.add(node.node_id)
            node = self.nodes.get(node.parent_id) if node.parent_id else None
        return ids
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the tree."""
        total_nodes = len(self.nodes)
        by_generation = {}
        by_status = {}
        
        for node in self.nodes.values():
            # By generation
            gen = node.generation
            by_generation[gen] = by_generation.get(gen, 0) + 1
            
            # By status
            status = node.status
            by_status[status] = by_status.get(status, 0) + 1
        
        # Find best performing nodes
        completed_nodes = [
            n for n in self.nodes.values() 
            if n.status == NodeStatus.COMPLETED.value
        ]
        completed_nodes.sort(key=lambda n: n.best_accuracy, reverse=True)
        
        return {
            "total_nodes": total_nodes,
            "num_roots": len(self.root_ids),
            "by_generation": by_generation,
            "by_status": by_status,
            "max_generation": max(by_generation.keys()) if by_generation else 0,
            "best_nodes": [n.get_summary() for n in completed_nodes[:5]],
            "total_experiments": sum(n.total_iterations for n in self.nodes.values())
        }
    
    def visualize_tree(self, max_depth: Optional[int] = None) -> str:
        """Generate a text visualization of the tree.
        
        Args:
            max_depth: Maximum depth to visualize
            
        Returns:
            String representation of the tree
        """
        lines = []
        lines.append("Research Idea Tree")
        lines.append("=" * 80)
        
        for root_id in self.root_ids:
            self._visualize_node(root_id, "", True, lines, 0, max_depth)
        
        lines.append("")
        lines.append(self._format_top_nodes_summary())
        return "\n".join(lines)

    def _format_top_nodes_summary(self) -> str:
        """Format top 5 nodes by accuracy and top 5 by best (minimum) training time."""
        lines = []
        nodes_list = list(self.nodes.values())

        by_acc = sorted(
            [n for n in nodes_list if n.best_accuracy > 0 and n.status != NodeStatus.DUPLICATE.value],
            key=lambda n: n.best_accuracy,
            reverse=True,
        )[:5]
        lines.append("Top 5 by Accuracy")
        lines.append("-" * 80)
        if not by_acc:
            lines.append("  (no nodes with completed experiments)")
        else:
            lines.append(f"  {'Rank':<5} {'Name':<52} {'Accuracy':<10} {'Time(s)':<10}")
            lines.append("  " + "-" * 76)
            for i, n in enumerate(by_acc, 1):
                name = (n.idea.get("title") or "Untitled")[:50]
                acc = f"{n.best_accuracy:.4f}"
                time_s = f"{n.best_training_time:.1f}" if n.best_training_time is not None else "N/A"
                lines.append(f"  {i:<5} {name:<52} {acc:<10} {time_s:<10}")
        lines.append("")

        by_time = sorted(
            [n for n in nodes_list if n.best_training_time is not None and n.status != NodeStatus.DUPLICATE.value],
            key=lambda n: n.best_training_time,
        )[:5]
        lines.append("Top 5 by Best (Minimum) Training Time")
        lines.append("-" * 80)
        if not by_time:
            lines.append("  (no nodes with recorded training time)")
        else:
            lines.append(f"  {'Rank':<5} {'Name':<52} {'Accuracy':<10} {'Time(s)':<10}")
            lines.append("  " + "-" * 76)
            for i, n in enumerate(by_time, 1):
                name = (n.idea.get("title") or "Untitled")[:50]
                acc = f"{n.best_accuracy:.4f}" if n.best_accuracy > 0 else "N/A"
                time_s = f"{n.best_training_time:.1f}"
                lines.append(f"  {i:<5} {name:<52} {acc:<10} {time_s:<10}")
        return "\n".join(lines)

    def _visualize_node(
        self,
        node_id: str,
        prefix: str,
        is_last: bool,
        lines: List[str],
        depth: int,
        max_depth: Optional[int]
    ) -> None:
        """Recursively visualize a node and its children."""
        if max_depth is not None and depth > max_depth:
            return

        node = self.nodes.get(node_id)
        if not node:
            return

        # Build the line for this node
        connector = "└── " if is_last else "├── "
        title = node.idea.get("title", "Untitled")
        status_icon = self._get_status_icon(node.status)

        # Build score components based on config weights / strategy
        score_parts = [f"Gen {node.generation}"]

        accuracy_str = f"{node.best_accuracy:.4f}" if node.best_accuracy > 0 else "N/A"
        score_parts.append(f"Acc: {accuracy_str}")

        if node.best_training_time is not None:
            score_parts.append(f"Time: {node.best_training_time:.1f}s")
        else:
            score_parts.append("Time: N/A")

        ha = getattr(node, '_ha_scores', None)
        if ha:
            score_parts.append(f"Q: {ha['quality']:.3f}")
            score_parts.append(f"A: {ha['availability']:.2f}{ha.get('child_penalty', '')}")
            score_parts.append(f"Score: {ha['score']:.3f}")
        else:
            score_parts.append(f"Score: {node.selection_score:.3f}")

        line = f"{prefix}{connector}{status_icon} {title} ({', '.join(score_parts)})"
        if node.status == NodeStatus.DUPLICATE.value:
            similar_to = node.judge_most_similar_to or "unknown"
            line += f" [DUPLICATE of {similar_to}]"
        lines.append(line)
        
        # Prepare prefix for children
        if is_last:
            child_prefix = prefix + "    "
        else:
            child_prefix = prefix + "│   "
        
        # Visualize children
        for i, child_id in enumerate(node.children_ids):
            is_last_child = (i == len(node.children_ids) - 1)
            self._visualize_node(child_id, child_prefix, is_last_child, lines, depth + 1, max_depth)
    
    def _get_status_icon(self, status: str) -> str:
        """Get an icon for a node status."""
        icons = {
            NodeStatus.PROPOSED.value: "○",
            NodeStatus.IN_PROGRESS.value: "◐",
            NodeStatus.COMPLETED.value: "●",
            NodeStatus.PROMISING.value: "★",
            NodeStatus.FAILED.value: "✗",
            NodeStatus.PRUNED.value: "⊗",
            NodeStatus.DUPLICATE.value: "⊘"
        }
        return icons.get(status, "?")
    
    def _generate_node_id(self) -> str:
        """Generate a sequential node ID."""
        node_id = f"node_{self.next_node_index}"
        self.next_node_index += 1
        return node_id
    
    def _save_to_disk(self) -> None:
        """Persist tree memory to disk."""
        if not self.workspace_dir:
            return
        
        data = {
            "nodes": {
                node_id: node.to_dict() 
                for node_id, node in self.nodes.items()
            },
            "root_ids": self.root_ids,
            "next_node_index": self.next_node_index,
            "selection_config": self.selection_config.to_dict()
        }
        
        with open(self.memory_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _load_from_disk(self) -> None:
        """Load tree memory from disk."""
        if not self.memory_file.exists():
            return
        
        with open(self.memory_file, 'r') as f:
            data = json.load(f)
        
        self.nodes = {
            node_id: IdeaNode.from_dict(node_data)
            for node_id, node_data in data.get("nodes", {}).items()
        }
        self.root_ids = data.get("root_ids", [])
        self.next_node_index = data.get("next_node_index", len(self.nodes))
        
        # Load selection config if saved, otherwise keep the one passed to __init__
        if "selection_config" in data:
            self.selection_config = SelectionConfig.from_dict(data["selection_config"])
    
    def save(self) -> None:
        """Explicitly save memory to disk."""
        self._save_to_disk()
    
    def export_best_path(self) -> List[Dict[str, Any]]:
        """Export the path to the best performing idea.
        
        Returns:
            List of ideas from root to best leaf
        """
        # Find best leaf node
        leaves = [n for n in self.nodes.values()
                  if not n.children_ids and n.status != NodeStatus.DUPLICATE.value]
        if not leaves:
            return []
        
        best_leaf = max(leaves, key=lambda n: n.best_accuracy)
        
        # Get lineage
        lineage = self.get_lineage(best_leaf.node_id)
        
        return [
            {
                "node_id": n.node_id,
                "generation": n.generation,
                "idea": n.idea,
                "best_accuracy": n.best_accuracy,
                "experiments": n.experiments
            }
            for n in lineage
        ]

