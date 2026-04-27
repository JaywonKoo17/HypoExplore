"""Causal hypothesis memory system for hypothesis-driven neural architecture search.

This module provides a CausalMemory class that tracks causal hypotheses about
architectural patterns, updates confidence based on experimental evidence, and
supports epistemic-driven exploration.

Key features:
- Confidence updates based on supporting/contradicting evidence
- Semantic deduplication using Gemini embeddings
- Epistemic value computation for parent selection
"""

from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


logger = logging.getLogger(__name__)


@dataclass
class CausalHypothesis:
    """Represents a causal hypothesis about architectural patterns.
    
    Attributes:
        id: Unique identifier (e.g., "hyp_0", "hyp_1")
        text: Human-readable hypothesis text
        confidence: Confidence score between 0.0 and 1.0 (starts at 0.5)
        supporting_experiments: Node IDs where evidence supported this hypothesis
        contradicting_experiments: Node IDs where evidence contradicted this hypothesis
        source_node: Node ID that first proposed this hypothesis
        created_at: ISO timestamp when hypothesis was created
        last_updated: ISO timestamp when hypothesis was last updated
        tags: List of tags for categorization (e.g., ["attention", "efficiency"])
        embedding: Optional numpy array for semantic similarity matching
    """
    id: str
    text: str
    confidence: float = 0.5
    supporting_experiments: List[str] = field(default_factory=list)
    contradicting_experiments: List[str] = field(default_factory=list)
    source_node: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())
    tags: List[str] = field(default_factory=list)
    scope: str = ""                      # Where hypothesis applies and doesn't
    prediction: str = ""                 # Expected direction of effect
    falsification_criteria: str = ""     # What would disprove this
    embedding: Optional[np.ndarray] = None

    # Per-hypothesis evidence log with agent attribution
    evidence_log: List[Dict[str, Any]] = field(default_factory=list)
    # Format: {"node_id": str, "agent": str, "evidence_type": str,
    #          "strength": float, "reasoning": str, "timestamp": str}

    # Implementation knowledge accumulated from experiments (error tracking)
    implementation_notes: Dict[str, Any] = field(default_factory=lambda: {
        "common_failures": [],      # [{"issue": str, "frequency": int}]
        "recommended_practices": []  # [str]
    })

    # Related hypothesis IDs (bidirectional connections)
    connected_hypotheses: List[str] = field(default_factory=list)

    # Agent that created this hypothesis
    created_by: str = ""
    
    def total_evidence_count(self) -> int:
        """Return total number of evidence points."""
        return len(self.supporting_experiments) + len(self.contradicting_experiments)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "text": self.text,
            "confidence": self.confidence,
            "supporting_experiments": self.supporting_experiments,
            "contradicting_experiments": self.contradicting_experiments,
            "source_node": self.source_node,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "tags": self.tags,
            "scope": self.scope,
            "prediction": self.prediction,
            "falsification_criteria": self.falsification_criteria,
            "embedding": self.embedding.tolist() if self.embedding is not None else None,
            "evidence_log": self.evidence_log,
            "implementation_notes": self.implementation_notes,
            "connected_hypotheses": self.connected_hypotheses,
            "created_by": self.created_by
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CausalHypothesis":
        """Create from dictionary with backward compatibility for new fields."""
        embedding = None
        if data.get("embedding") is not None:
            embedding = np.array(data["embedding"], dtype=np.float32)

        # Backward compatibility: construct default implementation_notes if missing
        default_impl_notes = {
            "common_failures": [],
            "recommended_practices": []
        }
        impl_notes = data.get("implementation_notes", default_impl_notes)
        # Ensure all keys exist (in case of partial migration)
        for key, default_val in default_impl_notes.items():
            if key not in impl_notes:
                impl_notes[key] = default_val
        # Remove deprecated keys from old data
        impl_notes.pop("success_count", None)
        impl_notes.pop("total_count", None)

        return cls(
            id=data["id"],
            text=data["text"],
            confidence=data.get("confidence", 0.5),
            supporting_experiments=data.get("supporting_experiments", []),
            contradicting_experiments=data.get("contradicting_experiments", []),
            source_node=data.get("source_node", ""),
            created_at=data.get("created_at", datetime.now().isoformat()),
            last_updated=data.get("last_updated", datetime.now().isoformat()),
            tags=data.get("tags", []),
            scope=data.get("scope", ""),
            prediction=data.get("prediction", ""),
            falsification_criteria=data.get("falsification_criteria", ""),
            embedding=embedding,
            # Backward-compatible new fields
            evidence_log=data.get("evidence_log", []),
            implementation_notes=impl_notes,
            connected_hypotheses=data.get("connected_hypotheses", []),
            created_by=data.get("created_by", "")
        )


@dataclass
class HypothesisEvidence:
    """Represents evidence for or against a hypothesis.
    
    Attributes:
        experiment_id: Node ID that provided this evidence
        evidence_type: "supports", "contradicts", or "neutral"
        strength: Evidence strength between 0.0 and 1.0
        reasoning: Brief explanation of the evidence
        timestamp: ISO timestamp when evidence was recorded
    """
    experiment_id: str
    evidence_type: str  # "supports", "contradicts", "neutral"
    strength: float
    reasoning: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "experiment_id": self.experiment_id,
            "evidence_type": self.evidence_type,
            "strength": self.strength,
            "reasoning": self.reasoning,
            "timestamp": self.timestamp
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HypothesisEvidence":
        """Create from dictionary."""
        return cls(
            experiment_id=data["experiment_id"],
            evidence_type=data["evidence_type"],
            strength=data.get("strength", 0.5),
            reasoning=data.get("reasoning", ""),
            timestamp=data.get("timestamp", datetime.now().isoformat())
        )


class CausalMemory:
    """Memory system for tracking causal hypotheses about architectural patterns.
    
    This class manages a collection of hypotheses, updates their confidence based
    on experimental evidence, and provides methods for retrieval and analysis.
    
    Key features:
    - Confidence updates
    - Semantic deduplication using Gemini embeddings
    - Epistemic value computation for exploration-exploitation balance
    - Context generation for brainstorming prompts
    
    Example:
        >>> memory = CausalMemory(learning_rate=0.15)
        >>> hyp_id = memory.add_hypothesis(
        ...     text="SE blocks improve accuracy via channel attention",
        ...     source_node="node_0",
        ...     tags=["attention", "efficiency"]
        ... )
        >>> memory.update_confidence(
        ...     hyp_id=hyp_id,
        ...     evidence_type="supports",
        ...     strength=0.8,
        ...     experiment_id="node_1"
        ... )
    """
    
    def __init__(
        self,
        learning_rate: float = 0.15,
        similarity_threshold: float = 0.80,
        use_embeddings: bool = True,
        max_active_hypotheses: Optional[int] = None,
        confirmed_threshold: float = 0.75,
        refuted_threshold: float = 0.25,
        record_neutral_evidence: bool = True,
    ):
        """Initialize the causal memory system.

        Args:
            learning_rate: Alpha for Confidence updates (default 0.15)
            similarity_threshold: Cosine similarity threshold for hypothesis
                                  deduplication (default 0.80)
            use_embeddings: Whether to initialize Gemini embedding client for
                           semantic similarity. Set to False to skip initialization
                           (falls back to exact text matching). Default True.
            max_active_hypotheses: Maximum number of hypotheses to store.
                                  None = no cap (disabled by default).
            confirmed_threshold: Confidence above which a hypothesis is considered
                                confirmed (default 0.75).
            refuted_threshold: Confidence below which a hypothesis is considered
                              refuted (default 0.25).
            record_neutral_evidence: Whether to record neutral/not_testable evidence
                                    in evidence_log (default True = old behavior).
        """
        self.learning_rate = learning_rate
        self.similarity_threshold = similarity_threshold
        self.use_embeddings = use_embeddings
        self.max_active_hypotheses = max_active_hypotheses
        self.confirmed_threshold = confirmed_threshold
        self.refuted_threshold = refuted_threshold
        self.record_neutral_evidence = record_neutral_evidence

        # Core storage
        self.hypotheses: Dict[str, CausalHypothesis] = {}
        self.evidence_history: List[HypothesisEvidence] = []

        # ID counter
        self._next_id: int = 0

        # Gemini embedding client for semantic similarity
        self.encoder = None
        if self.use_embeddings:
            self._init_encoder()
        else:
            logger.info("CausalMemory: embeddings disabled, using exact text matching")
        
        logger.info(
            f"CausalMemory initialized with learning_rate={learning_rate}, "
            f"similarity_threshold={similarity_threshold}, "
            f"max_active_hypotheses={max_active_hypotheses}, "
            f"confirmed_threshold={confirmed_threshold}, "
            f"refuted_threshold={refuted_threshold}, "
            f"record_neutral_evidence={record_neutral_evidence}"
        )
    
    _API_KEY_ENV_VARS = [
        "GOOGLE_API_KEY", "GOOGLE_API_KEY1", "GOOGLE_API_KEY2", "GOOGLE_API_KEY3",
        "GOOGLE_API_KEY4", "GOOGLE_API_KEY5", "GOOGLE_API_KEY6",
        "GOOGLE_API_KEY7", "GOOGLE_API_KEY8", "GOOGLE_API_KEY9", "GOOGLE_API_KEY10",
        "GOOGLE_API_KEY11", "GOOGLE_API_KEY12", "GOOGLE_API_KEY13",
        "GOOGLE_API_KEY14", "GOOGLE_API_KEY15", "GOOGLE_API_KEY16", "GOOGLE_API_KEY17",
        "GOOGLE_API_KEY18", "GOOGLE_API_KEY19", "GOOGLE_API_KEY20",
    ]

    def _init_encoder(self) -> None:
        """Initialize Gemini embedding clients from all available API keys in test.env."""
        if not HAS_GENAI:
            logger.warning(
                "google-genai not installed. "
                "Hypothesis deduplication will use exact text matching only."
            )
            return

        try:
            from dotenv import load_dotenv
            _repo_root = Path(__file__).resolve().parent.parent
            for env_file in ("test.env", ".env"):
                env_path = _repo_root / env_file
                if env_path.exists():
                    load_dotenv(dotenv_path=env_path, override=False)
        except ImportError:
            pass

        self._clients: List = []
        self._current_client_idx = 0
        seen_keys: set = set()
        for var in self._API_KEY_ENV_VARS:
            key = os.getenv(var)
            if key and key not in seen_keys:
                seen_keys.add(key)
                try:
                    self._clients.append(genai.Client(api_key=key))
                    logger.debug(f"CausalMemory: Gemini client initialized from {var}")
                except Exception as e:
                    logger.warning(f"Failed to create Gemini client from {var}: {e}")

        if self._clients:
            self.encoder = self._clients[0]
            n = len(self._clients)
            logger.info(f"CausalMemory: {n} Gemini API keys loaded for rotation")
            print(f"CausalMemory: {n} API keys loaded for rotation", flush=True)
        else:
            logger.warning(
                "No GOOGLE_API_KEY* found. "
                "Hypothesis deduplication will use exact text matching only."
            )
            self.encoder = None

    def _get_next_client(self):
        """Return the next Gemini client via round-robin rotation."""
        if not self._clients:
            return None
        client = self._clients[self._current_client_idx]
        self._current_client_idx = (self._current_client_idx + 1) % len(self._clients)
        return client

    def _compute_embedding(self, text: str) -> Optional[np.ndarray]:
        """Compute embedding using Gemini embedding API with key rotation.

        Rotates through all available API keys on each call and retries
        with the next key on rate-limit errors.

        Args:
            text: Text to embed

        Returns:
            Numpy array embedding, or None if encoder unavailable
        """
        if self.encoder is None:
            return None

        import time as _time
        import re as _re

        n_clients = len(self._clients) if hasattr(self, '_clients') else 1
        max_attempts = max(n_clients * 2, 3)

        for attempt in range(max_attempts):
            client = self._get_next_client() if hasattr(self, '_clients') else self.encoder
            try:
                result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=text,
                    config={"output_dimensionality": 256}
                )
                embedding = np.array(result.embeddings[0].values, dtype=np.float32)
                return embedding
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    match = _re.search(r"retry\s*in\s*([\d.]+)\s*s", err_str, _re.IGNORECASE)
                    wait = float(match.group(1)) + 1.0 if match else 2.0 ** attempt
                    logger.warning(
                        f"CausalMemory embed attempt {attempt + 1}/{max_attempts} "
                        f"rate-limited, rotating key. Retrying in {wait:.1f}s..."
                    )
                    _time.sleep(wait)
                else:
                    logger.warning(f"Failed to compute Gemini embedding: {e}")
                    return None

        logger.warning("All CausalMemory embed attempts exhausted (rate limit)")
        return None
    
    def _cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
    
    def _find_similar_hypothesis(
        self,
        embedding: np.ndarray,
        threshold: float
    ) -> Optional[str]:
        """Find an existing hypothesis similar to the given embedding.
        
        Args:
            embedding: Embedding to compare against
            threshold: Minimum similarity threshold
            
        Returns:
            Hypothesis ID if similar one exists, None otherwise
        """
        best_id = None
        best_similarity = threshold
        
        for hyp_id, hyp in self.hypotheses.items():
            if hyp.embedding is None:
                continue
            
            similarity = self._cosine_similarity(embedding, hyp.embedding)
            if similarity > best_similarity:
                best_similarity = similarity
                best_id = hyp_id
        
        return best_id
    
    # =========================================================================
    # Core Methods
    # =========================================================================
    
    def add_hypothesis(
        self,
        text: str,
        source_node: str,
        initial_confidence: float = 0.5,
        tags: Optional[List[str]] = None,
        connected_hypotheses: Optional[List[str]] = None,
        initial_evidence: Optional[Dict[str, Any]] = None,
        created_by: str = "",
        memory_agent: Optional[Any] = None,
        top_k_similar: int = 5,
        scope: str = "",
        prediction: str = "",
        falsification_criteria: str = "",
    ) -> str:
        """Add a new hypothesis, or return existing ID if similar one exists.

        This method supports two deduplication modes:

        1. **Automatic (default)**: Uses semantic similarity to automatically
           deduplicate. If similarity > threshold, returns existing ID.

        2. **Agent-based**: If a MemoryAgent is provided, it retrieves the top-k
           similar hypotheses and lets the agent decide whether to create new
           or merge with existing. The agent can also suggest connections.

        When merging (either mode), the initial_evidence and tags are added to
        the existing hypothesis.

        Args:
            text: Human-readable hypothesis text
            source_node: Node ID that proposed this hypothesis
            initial_confidence: Starting confidence (default 0.5 = maximum uncertainty)
            tags: Optional list of tags for categorization
            connected_hypotheses: Optional list of hypothesis IDs to link to (bidirectional)
            initial_evidence: Optional initial evidence dict with keys:
                - node_id: str (required)
                - agent: str (required)
                - evidence_type: str ("supports", "contradicts", "neutral") (required)
                - strength: float (required)
                - reasoning: str (optional)
            created_by: Agent that created this hypothesis (e.g., "brainstorming", "causal_insight")
            memory_agent: Optional MemoryAgent instance for intelligent deduplication.
                         If None, uses automatic similarity-based deduplication.
            top_k_similar: Number of similar hypotheses to retrieve for agent (default 5)

        Returns:
            Hypothesis ID (existing if deduplicated/merged, new otherwise)
        """
        if tags is None:
            tags = []

        # Compute embedding for similarity check (used by both modes)
        embedding = self._compute_embedding(text)

        # =====================================================================
        # Mode 1: Agent-based deduplication (if memory_agent provided)
        # =====================================================================
        if memory_agent is not None and self.hypotheses:
            # Get top-k similar hypotheses
            similar_hypotheses = self.get_top_k_similar_hypotheses(
                text=text,
                k=top_k_similar,
                min_similarity=0.0  # Let agent see all candidates
            )

            if similar_hypotheses:
                # Build input for MemoryAgent
                agent_input = {
                    "new_hypothesis": {
                        "text": text,
                        "tags": tags,
                        "source_node": source_node,
                        "initial_confidence": initial_confidence,
                        "initial_evidence": initial_evidence,
                        "created_by": created_by
                    },
                    "similar_hypotheses": similar_hypotheses
                }

                # Call MemoryAgent for decision
                agent_result = memory_agent.run(agent_input, self)

                if agent_result.get("status") == "success":
                    decision = agent_result.get("decision", "create_new")
                    merge_with = agent_result.get("merge_with")
                    connect_to = agent_result.get("connect_to", [])

                    if decision == "merge" and merge_with and merge_with in self.hypotheses:
                        existing_hyp = self.hypotheses[merge_with]
                        print(f"  [CausalMemory] MERGED by MemoryAgent:")
                        print(f"    New: \"{text[:80]}{'...' if len(text) > 80 else ''}\"")
                        print(f"    Into: {merge_with} - \"{existing_hyp.text[:60]}{'...' if len(existing_hyp.text) > 60 else ''}\"")
                        print(f"    Created by: {created_by or 'unknown'}")
                        logger.info(
                            f"MemoryAgent decided to merge '{text[:50]}...' "
                            f"with existing {merge_with}"
                        )

                        # Merge: add evidence and tags to existing hypothesis

                        # Add initial evidence to existing hypothesis
                        if initial_evidence:
                            required_keys = ["node_id", "agent", "evidence_type", "strength"]
                            if all(k in initial_evidence for k in required_keys):
                                self.add_evidence(
                                    hypothesis_id=merge_with,
                                    node_id=initial_evidence["node_id"],
                                    agent=initial_evidence["agent"],
                                    evidence_type=initial_evidence["evidence_type"],
                                    strength=initial_evidence["strength"],
                                    reasoning=initial_evidence.get("reasoning", "")
                                )

                        # Merge tags (avoid duplicates)
                        for tag in tags:
                            if tag not in existing_hyp.tags:
                                existing_hyp.tags.append(tag)

                        # Process connections suggested by agent
                        for connect_id in connect_to:
                            if connect_id in self.hypotheses:
                                self.connect_hypotheses(merge_with, connect_id)
                                print(f"    Connected to: {connect_id}")

                        return merge_with

                    if decision == "reject":
                        quality_issues = agent_result.get("quality_issues", [])
                        print(f"  [CausalMemory] REJECTED by MemoryAgent:")
                        print(f"    Text: \"{text[:80]}{'...' if len(text) > 80 else ''}\"")
                        print(f"    Issues: {', '.join(quality_issues) if quality_issues else 'Quality check failed'}")
                        logger.info(f"MemoryAgent rejected hypothesis: '{text[:50]}...' Issues: {quality_issues}")
                        return None

                    # If decision is create_new, process connections after creation
                    # (handled below after creating the hypothesis)
                    if decision == "create_new":
                        print(f"  [CausalMemory] MemoryAgent APPROVED new hypothesis:")
                        print(f"    Text: \"{text[:80]}{'...' if len(text) > 80 else ''}\"")
                        if connect_to:
                            print(f"    Will connect to: {', '.join(connect_to)}")
                    if connect_to:
                        # Store connections to process after creation
                        if connected_hypotheses is None:
                            connected_hypotheses = []
                        connected_hypotheses = list(set(connected_hypotheses + connect_to))

        # =====================================================================
        # Mode 2: Automatic similarity-based deduplication (fallback)
        # =====================================================================
        elif memory_agent is None:
            existing_id = None

            # Try embedding-based similarity first
            if embedding is not None:
                existing_id = self._find_similar_hypothesis(
                    embedding, self.similarity_threshold
                )

            # Fall back to exact text match if no embeddings
            if existing_id is None and embedding is None:
                for hyp_id, hyp in self.hypotheses.items():
                    if hyp.text.lower() == text.lower():
                        existing_id = hyp_id
                        break

            if existing_id is not None:
                existing_hyp = self.hypotheses[existing_id]
                print(f"  [CausalMemory] AUTO-DEDUPLICATED:")
                print(f"    New: \"{text[:80]}{'...' if len(text) > 80 else ''}\"")
                print(f"    Matches: {existing_id} - \"{existing_hyp.text[:60]}{'...' if len(existing_hyp.text) > 60 else ''}\"")
                print(f"    Created by: {created_by or 'unknown'}")
                logger.info(
                    f"Auto-deduplicated hypothesis: '{text[:50]}...' "
                    f"matches existing {existing_id}"
                )

                # Add evidence and tags to existing hypothesis

                if initial_evidence:
                    required_keys = ["node_id", "agent", "evidence_type", "strength"]
                    if all(k in initial_evidence for k in required_keys):
                        self.add_evidence(
                            hypothesis_id=existing_id,
                            node_id=initial_evidence["node_id"],
                            agent=initial_evidence["agent"],
                            evidence_type=initial_evidence["evidence_type"],
                            strength=initial_evidence["strength"],
                            reasoning=initial_evidence.get("reasoning", "")
                        )

                # Merge tags
                for tag in tags:
                    if tag not in existing_hyp.tags:
                        existing_hyp.tags.append(tag)

                return existing_id

        # =====================================================================
        # Check hypothesis cap before creating new hypothesis
        # =====================================================================
        if (self.max_active_hypotheses is not None
                and len(self.hypotheses) >= self.max_active_hypotheses):
            print(f"  [CausalMemory] CAP REACHED ({self.max_active_hypotheses}). "
                  f"Skipping: \"{text[:60]}...\"")
            return None

        # =====================================================================
        # Create new hypothesis
        # =====================================================================
        hyp_id = f"hyp_{self._next_id}"
        self._next_id += 1

        hypothesis = CausalHypothesis(
            id=hyp_id,
            text=text,
            confidence=initial_confidence,
            source_node=source_node,
            tags=tags,
            scope=scope,
            prediction=prediction,
            falsification_criteria=falsification_criteria,
            embedding=embedding,
            evidence_log=[],
            implementation_notes={
                "common_failures": [],
                "recommended_practices": []
            },
            connected_hypotheses=[],
            created_by=created_by
        )

        self.hypotheses[hyp_id] = hypothesis

        # Process initial evidence if provided
        if initial_evidence:
            required_keys = ["node_id", "agent", "evidence_type", "strength"]
            if all(k in initial_evidence for k in required_keys):
                self.add_evidence(
                    hypothesis_id=hyp_id,
                    node_id=initial_evidence["node_id"],
                    agent=initial_evidence["agent"],
                    evidence_type=initial_evidence["evidence_type"],
                    strength=initial_evidence["strength"],
                    reasoning=initial_evidence.get("reasoning", "")
                )
            else:
                logger.warning(
                    f"Initial evidence missing required keys {required_keys}, skipping"
                )

        # Process connected hypotheses if provided
        connections_made = []
        if connected_hypotheses:
            for connected_id in connected_hypotheses:
                if connected_id in self.hypotheses:
                    self.connect_hypotheses(hyp_id, connected_id)
                    connections_made.append(connected_id)
                else:
                    logger.warning(
                        f"Cannot connect to non-existent hypothesis {connected_id}"
                    )

        # Print new hypothesis creation
        print(f"  [CausalMemory] NEW HYPOTHESIS CREATED:")
        print(f"    ID: {hyp_id}")
        print(f"    Text: \"{text[:100]}{'...' if len(text) > 100 else ''}\"")
        print(f"    Confidence: {initial_confidence:.2f}")
        print(f"    Created by: {created_by or 'unknown'}")
        if tags:
            print(f"    Tags: {', '.join(tags)}")
        if connections_made:
            print(f"    Connected to: {', '.join(connections_made)}")

        logger.info(
            f"Added new hypothesis {hyp_id}: '{text[:50]}...' "
            f"(confidence={initial_confidence:.2f}, created_by={created_by})"
        )

        return hyp_id
    
    def update_confidence(
        self,
        hyp_id: str,
        evidence_type: str,
        strength: float,
        experiment_id: str,
        reasoning: str = ""
    ) -> bool:
        """Update hypothesis confidence based on experimental evidence.
        
        Uses Update rules:
        - supports: c_new = c_old + learning_rate * strength * (1 - c_old)
        - contradicts: c_new = c_old - learning_rate * strength * c_old
        - neutral: no change
        
        Args:
            hyp_id: Hypothesis ID to update
            evidence_type: "supports", "contradicts", or "neutral"
            strength: Evidence strength between 0.0 and 1.0
            experiment_id: Node ID that provided this evidence
            reasoning: Optional explanation of the evidence
            
        Returns:
            True if update successful, False if hypothesis not found
        """
        if hyp_id not in self.hypotheses:
            logger.warning(f"Hypothesis {hyp_id} not found for update")
            return False
        
        hypothesis = self.hypotheses[hyp_id]
        old_confidence = hypothesis.confidence
        
        # Apply update based on evidence type
        if evidence_type == "supports":
            new_confidence = old_confidence + self.learning_rate * strength * (1 - old_confidence)
            hypothesis.supporting_experiments.append(experiment_id)
        elif evidence_type == "contradicts":
            new_confidence = old_confidence - self.learning_rate * strength * old_confidence
            hypothesis.contradicting_experiments.append(experiment_id)
        elif evidence_type == "neutral":
            new_confidence = old_confidence
        elif evidence_type == "not_testable":
            # not_testable doesn't change confidence - experiment was inconclusive
            # (e.g., code bug prevented fair hypothesis evaluation)
            new_confidence = old_confidence
        else:
            logger.warning(f"Unknown evidence type: {evidence_type}")
            return False
        
        # Clamp confidence to [0.01, 0.99]
        new_confidence = max(0.01, min(0.99, new_confidence))
        
        # Update hypothesis
        hypothesis.confidence = new_confidence
        hypothesis.last_updated = datetime.now().isoformat()

        # Record evidence
        evidence = HypothesisEvidence(
            experiment_id=experiment_id,
            evidence_type=evidence_type,
            strength=strength,
            reasoning=reasoning
        )
        self.evidence_history.append(evidence)

        # Print confidence update (only if confidence actually changed)
        if evidence_type != "neutral" and evidence_type != "not_testable":
            direction = "↑" if new_confidence > old_confidence else "↓"
            print(f"  [CausalMemory] CONFIDENCE UPDATED:")
            print(f"    Hypothesis: {hyp_id} - \"{hypothesis.text[:60]}{'...' if len(hypothesis.text) > 60 else ''}\"")
            print(f"    {old_confidence:.3f} {direction} {new_confidence:.3f} ({evidence_type}, strength={strength:.2f})")
            if reasoning:
                print(f"    Reason: {reasoning[:100]}{'...' if len(reasoning) > 100 else ''}")

        logger.info(
            f"Updated {hyp_id}: confidence {old_confidence:.3f} -> {new_confidence:.3f} "
            f"({evidence_type}, strength={strength:.2f})"
        )

        return True

    def add_evidence(
        self,
        hypothesis_id: str,
        node_id: str,
        agent: str,
        evidence_type: str,
        strength: float,
        reasoning: str = ""
    ) -> bool:
        """Add evidence to a hypothesis and update its confidence.

        This method appends detailed evidence to the hypothesis's evidence_log
        and calls update_confidence() to perform confidence update.

        Args:
            hypothesis_id: ID of the hypothesis to update
            node_id: Node ID that provided this evidence
            agent: Name of the agent providing evidence (e.g., "causal_insight", "diagnostic")
            evidence_type: "supports", "contradicts", or "neutral"
            strength: Evidence strength between 0.0 and 1.0
            reasoning: Optional explanation of the evidence

        Returns:
            True if successful, False if hypothesis not found or invalid input
        """
        if hypothesis_id not in self.hypotheses:
            logger.warning(f"Hypothesis {hypothesis_id} not found for add_evidence")
            return False

        # Validate evidence_type
        valid_types = {"supports", "contradicts", "neutral", "not_testable"}
        if evidence_type not in valid_types:
            logger.warning(f"Invalid evidence_type: {evidence_type}. Must be one of {valid_types}")
            return False

        # Clamp strength to [0.0, 1.0]
        strength = max(0.0, min(1.0, strength))

        # Skip neutral/not_testable evidence if configured (reduces log noise)
        if evidence_type in ("neutral", "not_testable") and not self.record_neutral_evidence:
            return True

        hypothesis = self.hypotheses[hypothesis_id]

        # Append to evidence log
        evidence_entry = {
            "node_id": node_id,
            "agent": agent,
            "evidence_type": evidence_type,
            "strength": strength,
            "reasoning": reasoning,
            "timestamp": datetime.now().isoformat()
        }
        hypothesis.evidence_log.append(evidence_entry)

        # Call existing update_confidence() to perform confidenceupdate
        # This also adds to supporting/contradicting_experiments and evidence_history
        success = self.update_confidence(
            hyp_id=hypothesis_id,
            evidence_type=evidence_type,
            strength=strength,
            experiment_id=node_id,
            reasoning=reasoning
        )

        logger.info(
            f"Added evidence from {agent} to {hypothesis_id}: "
            f"{evidence_type} (strength={strength:.2f})"
        )

        return success

    def add_implementation_note(
        self,
        hypothesis_id: str,
        failure_mode: Optional[str] = None,
        recommendation: Optional[str] = None
    ) -> bool:
        """Add implementation knowledge to a hypothesis when errors occur.

        Tracks failure modes and recommendations for implementing patterns.
        Only call this method when there is an error related to the hypothesis.

        Args:
            hypothesis_id: ID of the hypothesis to update
            failure_mode: Description of a failure mode encountered
            recommendation: Optional implementation recommendation

        Returns:
            True if successful, False if hypothesis not found
        """
        if hypothesis_id not in self.hypotheses:
            logger.warning(f"Hypothesis {hypothesis_id} not found for add_implementation_note")
            return False

        hypothesis = self.hypotheses[hypothesis_id]
        impl = hypothesis.implementation_notes

        # Add failure mode if provided
        if failure_mode:
            if not isinstance(failure_mode, str):
                failure_mode = str(failure_mode)
            failure_mode = failure_mode.strip()
            if failure_mode:
                # Check if this failure mode already exists
                existing = None
                for entry in impl["common_failures"]:
                    if entry["issue"] == failure_mode:
                        existing = entry
                        break

                if existing:
                    existing["frequency"] += 1
                else:
                    impl["common_failures"].append({
                        "issue": failure_mode,
                        "frequency": 1
                    })

        # Add recommendation if provided (avoid duplicates)
        if recommendation:
            if not isinstance(recommendation, str):
                recommendation = str(recommendation)
            recommendation = recommendation.strip()
            if recommendation and recommendation not in impl["recommended_practices"]:
                impl["recommended_practices"].append(recommendation)

        # Update timestamp
        hypothesis.last_updated = datetime.now().isoformat()

        logger.info(
            f"Updated implementation notes for {hypothesis_id}: "
            f"{len(impl['common_failures'])} failure modes tracked"
        )

        return True

    def connect_hypotheses(
        self,
        hyp_id_1: str,
        hyp_id_2: str
    ) -> bool:
        """Connect two hypotheses bidirectionally.

        Creates a link between two related hypotheses. The link is bidirectional:
        if A links to B, then B also links to A.

        Args:
            hyp_id_1: First hypothesis ID
            hyp_id_2: Second hypothesis ID

        Returns:
            True if connection successful, False if either hypothesis not found
        """
        if hyp_id_1 not in self.hypotheses:
            logger.warning(f"Hypothesis {hyp_id_1} not found for connection")
            return False

        if hyp_id_2 not in self.hypotheses:
            logger.warning(f"Hypothesis {hyp_id_2} not found for connection")
            return False

        if hyp_id_1 == hyp_id_2:
            logger.warning("Cannot connect a hypothesis to itself")
            return False

        hyp_1 = self.hypotheses[hyp_id_1]
        hyp_2 = self.hypotheses[hyp_id_2]

        # Add bidirectional connection (avoid duplicates)
        if hyp_id_2 not in hyp_1.connected_hypotheses:
            hyp_1.connected_hypotheses.append(hyp_id_2)

        if hyp_id_1 not in hyp_2.connected_hypotheses:
            hyp_2.connected_hypotheses.append(hyp_id_1)

        # Update timestamps
        now = datetime.now().isoformat()
        hyp_1.last_updated = now
        hyp_2.last_updated = now

        logger.info(f"Connected hypotheses {hyp_id_1} <-> {hyp_id_2}")

        return True

    def get_top_k_similar_hypotheses(
        self,
        text: str,
        k: int = 5,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """Get top-k hypotheses most similar to the given text.

        This method is used by the MemoryAgent to retrieve candidate hypotheses
        for deduplication decisions.

        Args:
            text: The hypothesis text to compare against
            k: Maximum number of hypotheses to return (default 5)
            min_similarity: Minimum similarity threshold (default 0.0 = return all)

        Returns:
            List of dicts with hypothesis info and similarity scores, sorted by
            similarity descending. Each dict contains:
                - id: Hypothesis ID
                - text: Hypothesis text
                - confidence: Current confidence score
                - tags: List of tags
                - evidence_count: Total evidence points
                - similarity_score: Cosine similarity with query text
        """
        if not self.hypotheses:
            return []

        # Compute embedding for query text
        query_embedding = self._compute_embedding(text)

        if query_embedding is None:
            # Fall back to exact text matching if embeddings unavailable
            for hyp_id, hyp in self.hypotheses.items():
                if hyp.text.lower() == text.lower():
                    return [{
                        "id": hyp_id,
                        "text": hyp.text,
                        "confidence": hyp.confidence,
                        "tags": hyp.tags,
                        "evidence_count": hyp.total_evidence_count(),
                        "similarity_score": 1.0
                    }]
            return []

        # Compute similarities for all hypotheses
        similarities = []
        for hyp_id, hyp in self.hypotheses.items():
            if hyp.embedding is None:
                continue

            similarity = self._cosine_similarity(query_embedding, hyp.embedding)
            if similarity >= min_similarity:
                similarities.append({
                    "id": hyp_id,
                    "text": hyp.text,
                    "confidence": hyp.confidence,
                    "tags": hyp.tags,
                    "evidence_count": hyp.total_evidence_count(),
                    "similarity_score": similarity
                })

        # Sort by similarity descending and return top-k
        similarities.sort(key=lambda x: x["similarity_score"], reverse=True)
        return similarities[:k]

    def get_hypothesis(self, hyp_id: str) -> Optional[CausalHypothesis]:
        """Get a hypothesis by ID.
        
        Args:
            hyp_id: Hypothesis ID to retrieve
            
        Returns:
            CausalHypothesis if found, None otherwise
        """
        return self.hypotheses.get(hyp_id)
    
    # =========================================================================
    # Thompson-Diverse Hypothesis Selection
    # =========================================================================

    def thompson_sample(self, hypothesis: CausalHypothesis) -> float:
        """Draw one sample from Beta(alpha, beta) derived from hypothesis evidence.

        Pure reader -- does NOT modify anything.
        alpha = 1.0 + sum of supporting evidence strengths
        beta  = 1.0 + sum of contradicting evidence strengths
        If evidence records don't have per-record strength, strength=1.0 is used.
        """
        alpha = 1.0 + sum(
            entry.get("strength", 1.0)
            for entry in hypothesis.evidence_log
            if entry.get("evidence_type") == "supports"
        )
        beta_param = 1.0 + sum(
            entry.get("strength", 1.0)
            for entry in hypothesis.evidence_log
            if entry.get("evidence_type") == "contradicts"
        )
        return random.betavariate(alpha, beta_param)

    def select_hypotheses_thompson_diverse(
        self,
        ancestor_node_ids: Set[str],
        exclude_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return up to K=4 hypotheses using a novel gate + two selection slots.

        Novel gate (pre-filter):
            Only hypotheses whose evidence nodes have NO overlap with
            *ancestor_node_ids* pass through.  If the gate empties the
            pool, the full pool is used as fallback.

        Slot 1 -- Exploit:  top 2 by Thompson sampling (from gated pool).
        Slot 2 -- Explore:  top 2 by epistemic value  (from gated pool,
                            excluding exploit picks).

        Each slot also excludes hypothesis IDs in *exclude_ids* (sibling
        exclusion).

        Args:
            ancestor_node_ids: Set of node IDs from the current parent to root.
                Used by the novel gate to filter already-tested hypotheses.
            exclude_ids: Optional set of hypothesis IDs to exclude from all
                slots (e.g. hypotheses already assigned to siblings).

        Returns:
            List of dicts ``[{"slot": str, "hypothesis": CausalHypothesis,
            "reason": str}, ...]`` with up to 4 entries.
        """
        if not self.hypotheses:
            return []

        exclude_ids = exclude_ids or set()
        selected: List[Dict[str, Any]] = []
        picked_ids: Set[str] = set()

        available = [
            h for h in self.hypotheses.values()
            if h.id not in exclude_ids
        ]
        if not available:
            return []

        # -- Novel Gate (pre-filter) --------------------------------------
        gated = [
            h for h in available
            if not (
                set(h.supporting_experiments + h.contradicting_experiments)
                & ancestor_node_ids
            )
        ]
        if not gated:
            gated = available  # fallback: all pass when gate empties pool

        # -- Slot 1: Exploit (top 2 by Thompson sample) -------------------
        samples = {h.id: self.thompson_sample(h) for h in gated}
        ranked = sorted(gated, key=lambda h: samples[h.id], reverse=True)
        for h in ranked[:2]:
            selected.append({
                "slot": "exploit",
                "hypothesis": h,
                "reason": f"Highest Thompson sample (theta={samples[h.id]:.3f})",
            })
            picked_ids.add(h.id)

        # -- Slot 2: Explore (top 2 by epistemic value) -------------------
        remaining = [h for h in gated if h.id not in picked_ids]
        if remaining:
            def _epistemic(h: CausalHypothesis) -> float:
                return 1.0 - abs(2.0 * h.confidence - 1.0)

            ranked = sorted(remaining, key=_epistemic, reverse=True)
            for h in ranked[:2]:
                selected.append({
                    "slot": "explore",
                    "hypothesis": h,
                    "reason": f"Highest epistemic value ({_epistemic(h):.3f})",
                })
                picked_ids.add(h.id)

        return selected

    def compile_thompson_diverse_context(
        self,
        ancestor_node_ids: Set[str],
        exclude_ids: Optional[Set[str]] = None,
    ) -> str:
        """Compile thompson-diverse selections into a markdown context string.

        The output has two sections matching the two selection slots:
        - "Hypotheses that worked" for Exploit picks (up to 2)
        - "Hypotheses that are uncertain" for Explore picks (up to 2)

        All hypotheses have already passed the novel gate (untested on
        the parent's lineage) before selection.

        Each entry includes hypothesis ID, text, strength, selection reason,
        and full evidence_log reasoning.

        Args:
            ancestor_node_ids: Passed through to select_hypotheses_thompson_diverse.
            exclude_ids: Passed through to select_hypotheses_thompson_diverse.

        Returns:
            Formatted markdown string for the {hypothesis_memory} template
            variable, or empty string if no hypotheses exist.
        """
        selections = self.select_hypotheses_thompson_diverse(
            ancestor_node_ids=ancestor_node_ids,
            exclude_ids=exclude_ids,
        )
        if not selections:
            return ""

        slot_to_section = {
            "exploit": "## Hypotheses that worked (exploit — build on these):",
            "explore": "## Hypotheses that are uncertain (explore — gather evidence):",
        }

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for entry in selections:
            grouped.setdefault(entry["slot"], []).append(entry)

        sections: List[str] = []
        for slot, entries in grouped.items():
            lines = [slot_to_section[slot]]
            for entry in entries:
                h: CausalHypothesis = entry["hypothesis"]
                reason = entry["reason"]

                lines.append(f"• [{h.id}] {h.text}")
                lines.append(f"  Strength: {h.confidence:.2f}")
                lines.append(f"  Selection: {reason}")
                if h.scope:
                    lines.append(f"  Scope: {h.scope}")
                if h.prediction:
                    lines.append(f"  Prediction: {h.prediction}")
                if h.falsification_criteria:
                    lines.append(f"  Falsification: {h.falsification_criteria}")

                if h.evidence_log:
                    lines.append("  Reasoning:")
                    for ev in h.evidence_log:
                        node_id = ev.get("node_id", "unknown")
                        ev_type = ev.get("evidence_type", "neutral")
                        strength = ev.get("strength", 0.5)
                        reasoning = ev.get("reasoning", "")
                        if reasoning:
                            lines.append(
                                f"    - [{node_id}] {ev_type} ({strength:.2f}): "
                                f"\"{reasoning}\""
                            )
                else:
                    lines.append("  Reasoning:")
                    lines.append("    (no evidence yet)")

                lines.append("")
            sections.append("\n".join(lines))

        return "\n\n".join(sections)


    def compile_hypothesis_list_for_synthesis(self) -> str:
        """Compile all hypotheses in condensed format for synthesis agent.

        Returns a compact representation of every hypothesis in memory,
        including ID, confidence, tags, text, scope, prediction, and
        falsification criteria. Used by HypothesisSynthesisAgent to check
        for deduplication against the full hypothesis set.

        Returns:
            Formatted string of all hypotheses, or "No existing hypotheses."
        """
        if not self.hypotheses:
            return "No existing hypotheses."

        lines = []
        for hyp_id, h in self.hypotheses.items():
            lines.append(
                f"[{h.id}] (confidence: {h.confidence:.2f}, tags: {h.tags}) {h.text}"
            )
            if h.scope:
                lines.append(f"  Scope: {h.scope}")
            if h.prediction:
                lines.append(f"  Prediction: {h.prediction}")
            if h.falsification_criteria:
                lines.append(f"  Falsification: {h.falsification_criteria}")
            lines.append("")
        return "\n".join(lines)

    # =========================================================================
    # Persistence
    # =========================================================================
    
    def save(self, filepath: str) -> None:
        """Save complete state to JSON file.
        
        Handles numpy arrays by converting to lists.
        
        Args:
            filepath: Path to save the JSON file
        """
        data = {
            "hypotheses": {
                hyp_id: hyp.to_dict()
                for hyp_id, hyp in self.hypotheses.items()
            },
            "evidence_history": [
                evidence.to_dict() for evidence in self.evidence_history
            ],
            "_next_id": self._next_id,
            "learning_rate": self.learning_rate,
            "similarity_threshold": self.similarity_threshold,
            "max_active_hypotheses": self.max_active_hypotheses,
            "confirmed_threshold": self.confirmed_threshold,
            "refuted_threshold": self.refuted_threshold,
            "record_neutral_evidence": self.record_neutral_evidence,
        }
        
        filepath_obj = Path(filepath)
        filepath_obj.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath_obj, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(
            f"Saved CausalMemory to {filepath}: "
            f"{len(self.hypotheses)} hypotheses, "
            f"{len(self.evidence_history)} evidence points"
        )
    
    def load(self, filepath: str) -> None:
        """Load state from JSON file.
        
        Reconstructs numpy arrays from lists.
        Note: Does NOT reinitialize the encoder (assumes it's already initialized).
        
        Args:
            filepath: Path to load the JSON file from
        """
        filepath_obj = Path(filepath)
        
        if not filepath_obj.exists():
            logger.warning(f"File not found: {filepath}")
            return
        
        with open(filepath_obj, 'r') as f:
            data = json.load(f)
        
        # Reconstruct hypotheses
        self.hypotheses = {
            hyp_id: CausalHypothesis.from_dict(hyp_data)
            for hyp_id, hyp_data in data.get("hypotheses", {}).items()
        }
        
        # Reconstruct evidence history
        self.evidence_history = [
            HypothesisEvidence.from_dict(evidence_data)
            for evidence_data in data.get("evidence_history", [])
        ]
        
        # Restore state
        self._next_id = data.get("_next_id", len(self.hypotheses))
        self.learning_rate = data.get("learning_rate", 0.15)
        self.similarity_threshold = data.get("similarity_threshold", 0.85)
        self.max_active_hypotheses = data.get("max_active_hypotheses")
        self.confirmed_threshold = data.get("confirmed_threshold", 0.75)
        self.refuted_threshold = data.get("refuted_threshold", 0.25)
        self.record_neutral_evidence = data.get("record_neutral_evidence", True)
        
        logger.info(
            f"Loaded CausalMemory from {filepath}: "
            f"{len(self.hypotheses)} hypotheses, "
            f"{len(self.evidence_history)} evidence points"
        )
    
    # =========================================================================
    # Statistics
    # =========================================================================
    
    def get_statistics(self) -> Dict[str, Any]:
        """Return summary statistics about the hypothesis collection.
        
        Returns:
            Dictionary with:
            - total_hypotheses: Number of hypotheses
            - avg_confidence: Average confidence (or 0 if empty)
            - high_confidence_count: Hypotheses with confidence > 0.75
            - low_confidence_count: Hypotheses with confidence < 0.25
            - uncertain_count: Hypotheses with 0.25 <= confidence <= 0.75
            - total_evidence_points: Total evidence records
            - most_tested_hypothesis: ID with most evidence (or None)
        """
        total = len(self.hypotheses)
        
        if total == 0:
            return {
                "total_hypotheses": 0,
                "avg_confidence": 0.0,
                "high_confidence_count": 0,
                "low_confidence_count": 0,
                "uncertain_count": 0,
                "total_evidence_points": 0,
                "most_tested_hypothesis": None
            }
        
        confidences = [h.confidence for h in self.hypotheses.values()]
        avg_confidence = sum(confidences) / len(confidences)
        
        high_count = sum(1 for c in confidences if c > self.confirmed_threshold)
        low_count = sum(1 for c in confidences if c < self.refuted_threshold)
        uncertain_count = sum(1 for c in confidences if self.refuted_threshold <= c <= self.confirmed_threshold)
        
        # Find most tested hypothesis
        most_tested_id = None
        max_evidence = 0
        for hyp_id, hyp in self.hypotheses.items():
            evidence_count = hyp.total_evidence_count()
            if evidence_count > max_evidence:
                max_evidence = evidence_count
                most_tested_id = hyp_id
        
        return {
            "total_hypotheses": total,
            "avg_confidence": avg_confidence,
            "high_confidence_count": high_count,
            "low_confidence_count": low_count,
            "uncertain_count": uncertain_count,
            "total_evidence_points": len(self.evidence_history),
            "most_tested_hypothesis": most_tested_id
        }
    
