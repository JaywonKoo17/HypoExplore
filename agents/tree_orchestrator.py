"""Tree-based orchestrator for evolutionary research workflow."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from pathlib import Path
from datetime import datetime
import json
import shutil
import time
from copy import deepcopy

from agents.brainstorming_agent import BrainstormingAgent
from agents.coding_agent import CodingAgent
from agents.feedback_agents import FeedbackOrchestrator
from agents.experiment_runner import ExperimentRunner
from agents.hypothesis_synthesis_agent import HypothesisSynthesisAgent
from agents.memory_agent import MemoryAgent
from agents.base_agent import AgentConfig
from memory import TreeMemory, NodeStatus, IdeaNode
from memory.tree_memory import SelectionConfig
from memory.causal_memory import CausalMemory
from novelty.intra_judge import IntraNoveltyJudge


# Default hyperparameters used when no config is provided
DEFAULT_HYPERPARAMETERS: Dict[str, Any] = {
    "optimizer": "sgd",
    "learning_rate": 0.1,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 5e-4,
    "batch_size": 512,
    "epochs": 60,
    "lr_schedule": "cosine",
    "warmup_epochs": 5,
    "label_smoothing": 0.1,
    "gradient_clip": 1.0,
}


class TreeResearchOrchestrator:
    """Orchestrates evolutionary research workflow using tree-based memory.
    
    Workflow:
    1. Generate root ideas (generation 0)
    2. For each root idea, iterate to improve
    3. Select best nodes and evolve them (generation 1)
    4. Repeat evolution process for N generations
    5. Tree grows with better ideas evolving from promising parents
    
    The tree structure enables:
    - Tracking lineage of ideas
    - Selecting best branches to explore
    - Pruning unsuccessful branches
    - Learning from feedback to evolve better ideas
    """
    
    def __init__(
        self,
        service,
        workspace_dir: Path,
        config: Optional[AgentConfig] = None,
        feedback_config: Optional[Dict[str, Any]] = None,
        causal_memory: Optional[CausalMemory] = None,
        causal_memory_config: Optional[Dict[str, Any]] = None,
        selection_config: Optional[SelectionConfig] = None,
        prompt_config: Optional[Dict[str, Any]] = None,
        novelty_config: Optional[Dict[str, Any]] = None,
        experiment_config: Optional[Dict[str, Any]] = None,
        search_config: Optional[Dict[str, Any]] = None
    ):
        """Initialize the tree research orchestrator.

        Args:
            service: Text generation service (e.g., OpenAIService)
            workspace_dir: Directory for storing all outputs
            config: Configuration for agents
            feedback_config: Configuration for feedback agents (mode, agent toggles, VLM settings)
            causal_memory: Optional pre-initialized CausalMemory instance
            causal_memory_config: Optional config dict for CausalMemory initialization
                Keys: enabled, learning_rate, similarity_threshold, save_path, context
            selection_config: Optional SelectionConfig for parent selection scoring weights
            prompt_config: Optional dict with prompt configurations for each agent type
                Keys: brainstorming, coding, quantitative, qualitative, causal, diagnostic.
            novelty_config: Optional config dict for the LLM-as-a-Judge redundancy filter
                Keys:
                - enabled: bool (default True) - Enable the binary novelty gate
                - llm_judge: nested dict with model, temperature, top_k, prompt, embedding_dimensionality
            experiment_config: Optional config dict for ExperimentRunner initialization
                Keys:
                - timeout_seconds: int (default 900) - Maximum training time in seconds
        """
        self.service = service
        self.workspace_dir = workspace_dir
        self.config = config or AgentConfig()
        self.feedback_config = feedback_config or {}
        self.selection_config = selection_config  # For selection scoring weights
        self.prompt_config = prompt_config or {}  # Store for agent initialization
        self.causal_memory_config = causal_memory_config or {}  # Store for context config
        self.top_k_similar = self.causal_memory_config.get("top_k_similar", 5)
        self.brainstorming_max_new_hypotheses = self.causal_memory_config.get(
            "brainstorming_max_new_hypotheses", 2
        )
        self.novelty_config = novelty_config or {}  # LLM-judge redundancy filter config
        self.experiment_config = experiment_config or {}  # Store for experiment runner config
        self.timeout_seconds = self.experiment_config.get("timeout_seconds", 900)  # Default 15 min
        self.search_config = search_config or {}  # Store for web search config

        # Initialize CausalMemory
        self.causal_memory = self._init_causal_memory(
            causal_memory, causal_memory_config
        )

        # Initialize agents with prompt configurations
        self.brainstorming_agent = BrainstormingAgent(
            service,
            config,
            workspace_dir=workspace_dir,
            feedback_config=feedback_config,
            prompt_config=self.prompt_config.get("brainstorming"),
            search_config=self.search_config
        )
        self.coding_agent = CodingAgent(
            service, 
            config, 
            workspace_dir=workspace_dir,
            prompt_config=self.prompt_config.get("coding")
        )
        # Select training script based on dataset (cifar10 vs medmnist)
        dataset = self.experiment_config.get("dataset", "cifar10")
        repo_root = Path(__file__).resolve().parent.parent
        if dataset and dataset.lower() in ("dermamnist", "tissuemnist", "breastmnist", "organsmnist"):
            training_script = repo_root / "problems" / "medmnist-classification" / "train.py"
        else:
            training_script = repo_root / "problems" / "cifar10-classification" / "train.py"
        self.experiment_runner = ExperimentRunner(
            workspace_dir,
            training_script=training_script,
            timeout_seconds=self.timeout_seconds
        )
        self.feedback_orchestrator = FeedbackOrchestrator(
            service,
            config,
            workspace_dir=workspace_dir,
            feedback_config=feedback_config,
            prompt_config=self.prompt_config
        )

        # Initialize HypothesisSynthesisAgent if enabled in causal_memory config
        self.hypothesis_synthesis_agent = None
        synthesis_config_dict = self.causal_memory_config.get("hypothesis_synthesis", {})
        if synthesis_config_dict.get("enabled", False) and self.causal_memory is not None:
            synthesis_agent_config = AgentConfig(
                model=synthesis_config_dict.get("model", "gpt-5-mini"),
                temperature=synthesis_config_dict.get("temperature", 0.3),
                gpu_id=self.config.gpu_id
            )
            self.hypothesis_synthesis_agent = HypothesisSynthesisAgent(
                service=service,
                config=synthesis_agent_config,
                prompt_config=self.prompt_config.get("hypothesis_synthesis"),
                workspace_dir=workspace_dir,
                max_new_hypotheses=synthesis_config_dict.get("max_new_hypotheses", 2),
            )
            logging.info("HypothesisSynthesisAgent initialized for batch hypothesis processing")

        # Initialize MemoryAgent for LLM-powered hypothesis deduplication
        self.memory_agent = None
        if self.causal_memory_config.get("use_memory_agent", False) and self.causal_memory is not None:
            memory_agent_config = AgentConfig(
                model=self.config.model,
                temperature=0.3,
                gpu_id=self.config.gpu_id
            )
            self.memory_agent = MemoryAgent(
                service=service,
                config=memory_agent_config,
                prompt_config=self.prompt_config.get("memory_agent"),
                workspace_dir=workspace_dir
            )
            logging.info("MemoryAgent initialized for hypothesis deduplication")

        # Initialize tree memory with selection config and timeout for training time normalization
        self.memory = TreeMemory(
            workspace_dir=workspace_dir / "memory",
            selection_config=self.selection_config,
            timeout_seconds=self.timeout_seconds
        )

        # Initialize LLM Judge (redundancy filter)
        self.intra_judge = None
        self._judge_max_retries = 2
        if self.novelty_config.get("enabled", True):
            self._init_intra_judge(self.novelty_config)

        # Tracking
        self.current_generation = 0
        # Default GPU ID (can be overridden by hyperparameters)
        self.default_gpu_id = self.config.gpu_id
        
        # Code skipping configuration (set externally if needed)
        self.skip_code_generation = False
        self.code_path = None
    
    def _init_causal_memory(
        self,
        causal_memory: Optional[CausalMemory],
        causal_memory_config: Optional[Dict[str, Any]]
    ) -> Optional[CausalMemory]:
        """Initialize CausalMemory from config or use provided instance.
        
        Args:
            causal_memory: Optional pre-initialized CausalMemory
            causal_memory_config: Optional config dict with keys:
                - enabled: bool (default True)
                - learning_rate: float (default 0.15)
                - similarity_threshold: float (default 0.80)
                - save_path: str or None (default: workspace/memory/causal_memory.json)
        
        Returns:
            CausalMemory instance or None if disabled
        """
        # If pre-initialized instance provided, use it
        if causal_memory is not None:
            self.causal_memory_path = self.workspace_dir / "memory" / "causal_memory.json"
            return causal_memory
        
        # Parse config
        cm_config = causal_memory_config or {}
        
        # Check if enabled (default to True for backward compatibility)
        if not cm_config.get("enabled", True):
            logging.info("CausalMemory disabled by config")
            self.causal_memory_path = None
            return None
        
        # Get parameters
        learning_rate = cm_config.get("learning_rate", 0.15)
        similarity_threshold = cm_config.get("similarity_threshold", 0.80)
        save_path = cm_config.get("save_path")
        max_active = cm_config.get("max_active_hypotheses")
        confirmed_threshold = cm_config.get("confirmed_threshold", 0.75)
        refuted_threshold = cm_config.get("refuted_threshold", 0.25)
        record_neutral = cm_config.get("record_neutral_evidence", True)

        # Determine save path
        if save_path:
            self.causal_memory_path = Path(save_path)
        else:
            self.causal_memory_path = self.workspace_dir / "memory" / "causal_memory.json"

        # Create CausalMemory instance
        memory = CausalMemory(
            learning_rate=learning_rate,
            similarity_threshold=similarity_threshold,
            use_embeddings=True,
            max_active_hypotheses=max_active,
            confirmed_threshold=confirmed_threshold,
            refuted_threshold=refuted_threshold,
            record_neutral_evidence=record_neutral,
        )
        
        # Load existing data if available
        if self.causal_memory_path.exists():
            try:
                memory.load(str(self.causal_memory_path))
                logging.info(
                    f"Loaded causal memory with {len(memory.hypotheses)} hypotheses "
                    f"from {self.causal_memory_path}"
                )
            except Exception as e:
                logging.warning(f"Failed to load causal memory: {e}")
        else:
            logging.info("Starting with empty causal memory")
        
        return memory
    
    def _save_causal_memory(self) -> None:
        """Save causal memory to disk."""
        if self.causal_memory is None or self.causal_memory_path is None:
            return
        
        try:
            # Ensure directory exists
            self.causal_memory_path.parent.mkdir(parents=True, exist_ok=True)
            self.causal_memory.save(str(self.causal_memory_path))
        except Exception as e:
            logging.error(f"Failed to save causal memory: {e}")
    
    def _init_intra_judge(self, novelty_cfg: Dict[str, Any]) -> None:
        """Initialize the IntraNoveltyJudge from config.

        Args:
            novelty_cfg: The 'novelty' section of the config dict.
        """
        from agents.brainstorming_agent import load_prompt_template

        judge_cfg = novelty_cfg.get("llm_judge", {})
        self._judge_max_retries = judge_cfg.get("max_duplicate_retries", 2)

        # Load prompt from file
        prompt_name = judge_cfg.get("prompt", "intra_judge_system_prompt")
        system_prompt = load_prompt_template(prompt_name)

        # Detect provider from the service type
        from genai.gemini_service import GeminiService
        provider = "gemini" if isinstance(self.service, GeminiService) else "openai"

        self.intra_judge = IntraNoveltyJudge(
            system_prompt=system_prompt,
            judge_model=judge_cfg.get("model", "gpt-5-mini"),
            judge_temperature=judge_cfg.get("temperature", 0.1),
            top_k=judge_cfg.get("top_k", 3),
            provider=provider,
            output_dimensionality=judge_cfg.get("embedding_dimensionality", 256),
        )

        self._load_intra_judge_archive()
        logging.info(
            f"IntraNoveltyJudge initialized (provider={provider}, "
            f"model={judge_cfg.get('model', 'gpt-5-mini')}, "
            f"max_retries={self._judge_max_retries})"
        )

    def _load_intra_judge_archive(self) -> None:
        """Load intra-judge archive from disk if it exists."""
        if self.intra_judge is None:
            return
        archive_path = self.workspace_dir / "memory" / "intra_judge_archive.json"
        if archive_path.exists():
            try:
                self.intra_judge.load_archive(str(archive_path))
                print(f"  Loaded intra-judge archive with {len(self.intra_judge._archive)} entries")
            except Exception as e:
                logging.warning(f"Failed to load intra-judge archive: {e}")

    def _save_intra_judge_archive(self) -> None:
        """Save intra-judge archive to disk."""
        if self.intra_judge is None:
            return
        archive_path = self.workspace_dir / "memory" / "intra_judge_archive.json"
        try:
            self.intra_judge.save_archive(str(archive_path))
        except Exception as e:
            logging.warning(f"Failed to save intra-judge archive: {e}")

    def _check_novelty_gate(
        self,
        node_id: str,
        code_result: Dict[str, Any]
    ) -> tuple:
        """Run the LLM judge novelty gate on a node.

        Args:
            node_id: ID of the node to check.
            code_result: Code generation result dict with 'model_code' key.

        Returns:
            Tuple of (is_novel: bool, judgment_data: dict).
        """
        node = self.memory.get_node(node_id)
        if not node:
            return True, {}

        idea = node.idea
        candidate = {
            "node_id": node_id,
            "title": idea.get("title", ""),
            "description": idea.get("description", ""),
            "code": code_result.get("model_code", ""),
        }

        judgment = self.intra_judge.judge(candidate)

        # Store judgment in node
        node.judge_novel = judgment.novel
        node.judge_reasoning = judgment.reasoning
        node.judge_most_similar_to = judgment.most_similar_to
        node.judge_shared_principles = judgment.shared_principles
        node.judge_new_contribution = judgment.new_contribution

        # If novel, add to archive
        if judgment.novel:
            self.intra_judge.add_to_archive(candidate)
            self._save_intra_judge_archive()

        # Save judgment to node workspace
        node_workspace = self._get_node_workspace(node_id)
        timestamp = datetime.now().isoformat()

        judgment_file = node_workspace / "novelty_judgment.json"
        judgment_data = {
            "node_id": node_id,
            "novel": judgment.novel,
            "reasoning": judgment.reasoning,
            "most_similar_to": judgment.most_similar_to,
            "similarity_score": judgment.similarity_score,
            "shared_principles": judgment.shared_principles,
            "new_contribution": judgment.new_contribution,
            "timestamp": timestamp,
        }
        try:
            judgment_file.write_text(json.dumps(judgment_data, indent=2))
        except Exception as e:
            logging.warning(f"Failed to save novelty judgment: {e}")

        # Save prompts and raw response separately for debugging/analysis
        prompts_dir = node_workspace / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        # First node is auto-marked novel without an LLM call — write explanatory note
        if not judgment.system_prompt and not judgment.user_prompt and not judgment.raw_response:
            prompt_text = (
                f"=== SYSTEM PROMPT ===\n\n"
                f"[Skipped: first node in archive — automatically marked as novel]\n\n"
                f"=== USER PROMPT ===\n\n"
                f"[No LLM call made]\n\n"
                f"=== RAW RESPONSE ===\n\n"
                f"[No LLM call made]\n"
            )
        else:
            prompt_text = (
                f"=== SYSTEM PROMPT ===\n\n"
                f"{judgment.system_prompt}\n\n"
                f"=== USER PROMPT ===\n\n"
                f"{judgment.user_prompt}\n\n"
                f"=== RAW RESPONSE ===\n\n"
                f"{judgment.raw_response}\n"
            )
        try:
            (prompts_dir / "intra_judge_prompt.txt").write_text(prompt_text)
        except Exception as e:
            logging.warning(f"Failed to save intra-judge prompt: {e}")

        return judgment.novel, judgment_data

    def _setup_hypothesis_tracking(self, node_id: str) -> None:
        """Setup hypothesis tracking from new output schema.

        Handles the hypothesis-aware brainstorming output format:
        - existing_hypotheses: List of hypothesis IDs (e.g., ["hyp_X", "hyp_Y"])
        - new_hypotheses: Add to CausalMemory via add_hypothesis() with reasoning

        Args:
            node_id: ID of the node to setup tracking for
        """
        if self.causal_memory is None:
            return

        node = self.memory.get_node(node_id)
        if not node or not node.idea:
            return

        idea = node.idea

        # Handle new output schema: existing_hypotheses and new_hypotheses
        existing = idea.get("existing_hypotheses", [])
        new = idea.get("new_hypotheses", [])

        # Also handle legacy format for backward compatibility
        legacy_tested_hyp_id = idea.get("tested_hypothesis_id")
        legacy_new_hyp_text = idea.get("new_hypothesis_text")

        # Validate existing hypotheses (just check they exist, no updates)
        # existing_hypotheses should be a list of IDs (e.g., ["hyp_1", "hyp_2"])
        for hyp_ref in existing:
            if isinstance(hyp_ref, str):
                hyp_id = hyp_ref
            elif isinstance(hyp_ref, dict):
                hyp_id = hyp_ref.get("hypothesis_id") or hyp_ref.get("hyp_id")
            else:
                continue

            # Skip entries that aren't valid hypothesis IDs (LLM sometimes
            # outputs full hypothesis text instead of the ID)
            if hyp_id and not hyp_id.startswith("hyp_"):
                logging.debug(f"Ignoring non-ID existing_hypotheses entry: {hyp_id[:80]}...")
                continue

            if hyp_id and not self.causal_memory.get_hypothesis(hyp_id):
                logging.warning(f"Referenced hypothesis {hyp_id} not found in CausalMemory")

        # Add new hypotheses to CausalMemory with reasoning as initial evidence
        new_hypothesis_ids = []
        for new_hyp in new[:self.brainstorming_max_new_hypotheses]:
            text = new_hyp.get("text", "")
            if not text:
                continue

            tags = new_hyp.get("tags", [])
            initial_confidence = new_hyp.get("initial_confidence", 0.5)
            raw_connected = new_hyp.get("connected_hypotheses", [])
            connected = [c for c in raw_connected if isinstance(c, str) and c.startswith("hyp_")]
            reasoning = new_hyp.get("reasoning", "")

            # Build initial_evidence from reasoning field
            initial_evidence = None
            if reasoning:
                initial_evidence = {
                    "node_id": node_id,
                    "agent": "brainstorming",
                    "evidence_type": "neutral",
                    "strength": 0.5,
                    "reasoning": reasoning
                }

            hyp_id = self.causal_memory.add_hypothesis(
                text=text,
                source_node=node_id,
                initial_confidence=initial_confidence,
                tags=tags,
                connected_hypotheses=connected,
                initial_evidence=initial_evidence,
                created_by="brainstorming",
                memory_agent=self.memory_agent,
                top_k_similar=self.top_k_similar,
                scope=new_hyp.get("scope", ""),
                prediction=new_hyp.get("prediction", ""),
                falsification_criteria=new_hyp.get("falsification_criteria", ""),
            )
            if hyp_id is not None:
                new_hypothesis_ids.append(hyp_id)
                logging.info(f"Added new hypothesis {hyp_id} from brainstorming: {text[:60]}...")
            else:
                logging.info(f"Hypothesis rejected by MemoryAgent: {text[:60]}...")

        # Store new hypothesis IDs on idea
        if new_hypothesis_ids:
            idea["new_hypothesis_ids"] = new_hypothesis_ids

        # Handle legacy format (tested_hypothesis_id = "new" with new_hypothesis_text)
        if not new and legacy_tested_hyp_id == "new" and legacy_new_hyp_text:
            hyp_id = self.causal_memory.add_hypothesis(
                text=legacy_new_hyp_text,
                source_node=node_id,
                tags=idea.get("hypothesis_tags", []),
                created_by="brainstorming",
                memory_agent=self.memory_agent,
                top_k_similar=self.top_k_similar
            )
            if hyp_id is not None:
                logging.info(f"Added new hypothesis {hyp_id} (legacy format): {legacy_new_hyp_text[:60]}...")
                idea["new_hypothesis_ids"] = [hyp_id]
            else:
                logging.info(f"Hypothesis rejected by MemoryAgent (legacy format): {legacy_new_hyp_text[:60]}...")

        # Set node.tested_hypothesis_id from brainstorming output
        # Priority: 1) first existing hypothesis referenced, 2) first new hypothesis, 3) legacy field
        if not node.tested_hypothesis_id:
            if existing and isinstance(existing[0], str) and self.causal_memory.get_hypothesis(existing[0]):
                node.tested_hypothesis_id = existing[0]
                logging.info(f"Set node {node_id} tested_hypothesis_id to existing: {existing[0]}")
            elif new_hypothesis_ids:
                node.tested_hypothesis_id = new_hypothesis_ids[0]
                logging.info(f"Set node {node_id} tested_hypothesis_id to new: {new_hypothesis_ids[0]}")
            elif legacy_tested_hyp_id and legacy_tested_hyp_id != "new":
                node.tested_hypothesis_id = legacy_tested_hyp_id
                logging.info(f"Set node {node_id} tested_hypothesis_id to legacy: {legacy_tested_hyp_id}")

        # Also set hypothesis_prediction if present in idea
        if not node.hypothesis_prediction:
            prediction = idea.get("hypothesis_prediction")
            if prediction and isinstance(prediction, dict):
                node.hypothesis_prediction = prediction

    def _update_causal_memory_from_feedback(
        self,
        node_id: str,
        feedback: Dict[str, Any]
    ) -> None:
        """Update causal memory based on feedback from analysis agents.

        When HypothesisSynthesisAgent is enabled, all feedback agent outputs are
        synthesized in a single LLM call. Otherwise, falls back to per-agent
        sequential processing.

        Args:
            node_id: ID of the node that was evaluated
            feedback: Feedback dictionary from FeedbackOrchestrator
        """
        if self.causal_memory is None:
            return

        node = self.memory.get_node(node_id)
        if not node:
            return

        analyses = feedback.get("analyses", {})
        if not analyses:
            return

        # ========================================================================
        # Path A: HypothesisSynthesisAgent (batch processing)
        # ========================================================================
        if self.hypothesis_synthesis_agent is not None:
            self._update_causal_memory_via_synthesis(node_id, node, analyses)
            return

        # ========================================================================
        # Path B: Per-agent sequential processing (fallback)
        # ========================================================================
        self._update_causal_memory_per_agent(node_id, node, analyses)

    def _update_causal_memory_via_synthesis(
        self,
        node_id: str,
        node: Any,
        analyses: Dict[str, Any]
    ) -> None:
        """Update causal memory using HypothesisSynthesisAgent (single LLM call).

        Collects all feedback agent outputs, calls the synthesis agent once,
        then applies the synthesized updates to causal memory.

        Args:
            node_id: ID of the node that was evaluated
            node: The IdeaNode instance
            analyses: Dict of per-agent feedback outputs
        """
        # Build synthesis input
        experiment_metrics = node.experiments[-1] if node.experiments else {}
        synthesis_input = {
            "node_id": node_id,
            "experiment_status": node.status.value if hasattr(node.status, 'value') else str(node.status),
            "experiment_metrics": experiment_metrics,
            "feedback_outputs": analyses,
            "existing_hypotheses": self.causal_memory.compile_hypothesis_list_for_synthesis()
        }

        # Call synthesis agent (ONE LLM call replaces multiple MemoryAgent calls)
        result = self.hypothesis_synthesis_agent.run(synthesis_input, self.causal_memory)

        # Save synthesis output under the node directory
        self._save_hypothesis_synthesis_json(node_id, result)

        if result.get("status") != "success":
            logging.warning(f"HypothesisSynthesis failed for {node_id}, falling back to per-agent")
            self._update_causal_memory_per_agent(node_id, node, analyses)
            return

        memory_updated = False

        # Process synthesized hypothesis updates
        for update in result.get("hypothesis_updates", []):
            hyp_id = update.get("hyp_id")
            if not hyp_id or hyp_id not in self.causal_memory.hypotheses:
                continue

            evidence_type = update.get("evidence_type", "neutral")
            strength = update.get("strength", 0.5)
            reasoning = update.get("reasoning", "")

            self.causal_memory.add_evidence(
                hypothesis_id=hyp_id,
                node_id=node_id,
                agent="hypothesis_synthesis",
                evidence_type=evidence_type,
                strength=strength,
                reasoning=reasoning
            )

            # Store evidence in node (use last update)
            node.hypothesis_evidence_type = evidence_type
            node.hypothesis_evidence_strength = strength
            memory_updated = True

            hyp = self.causal_memory.get_hypothesis(hyp_id)
            logging.info(
                f"Synthesis updated {hyp_id} confidence to {hyp.confidence:.3f} "
                f"({evidence_type}, strength={strength:.2f})"
            )

        # Process synthesized new hypotheses (already deduplicated by synthesis agent)
        for new_hyp in result.get("new_hypotheses", []):
            text = new_hyp.get("text", "")
            if not text:
                continue

            # Build initial evidence
            reasoning = new_hyp.get("reasoning", "")
            initial_evidence = None
            if reasoning:
                initial_evidence = {
                    "node_id": node_id,
                    "agent": "hypothesis_synthesis",
                    "evidence_type": "neutral",
                    "strength": 0.5,
                    "reasoning": reasoning
                }

            hyp_id = self.causal_memory.add_hypothesis(
                text=text,
                source_node=node_id,
                initial_confidence=new_hyp.get("initial_confidence", 0.5),
                tags=new_hyp.get("tags", []),
                initial_evidence=initial_evidence,
                created_by="hypothesis_synthesis",
                memory_agent=self.memory_agent,
                top_k_similar=self.top_k_similar,
                scope=new_hyp.get("scope", ""),
                prediction=new_hyp.get("prediction", ""),
                falsification_criteria=new_hyp.get("falsification_criteria", ""),
                connected_hypotheses=new_hyp.get("connected_hypotheses", []),
            )

            logging.info(f"Synthesis created hypothesis {hyp_id}: {text[:60]}...")
            memory_updated = True

        # Process implementation notes (passed through from diagnostic)
        for note in result.get("implementation_notes", []):
            hyp_id = note.get("hyp_id")
            if not hyp_id or hyp_id not in self.causal_memory.hypotheses:
                continue

            common_failure = note.get("common_failure")
            recommended_practice = note.get("recommended_practice")

            # Coerce recommended_practice to string if LLM returned a dict/list
            if isinstance(recommended_practice, dict):
                recommended_practice = recommended_practice.get("text") or str(recommended_practice)
            if isinstance(recommended_practice, list):
                recommended_practice = "; ".join(str(x) for x in recommended_practice)

            failure_mode = None
            if common_failure and isinstance(common_failure, dict):
                failure_mode = common_failure.get("issue")
                # Coerce failure_mode to string if nested dict
                if isinstance(failure_mode, dict):
                    failure_mode = failure_mode.get("text") or str(failure_mode)

            if failure_mode or recommended_practice:
                self.causal_memory.add_implementation_note(
                    hypothesis_id=hyp_id,
                    failure_mode=failure_mode,
                    recommendation=recommended_practice
                )
                logging.info(
                    f"Synthesis added implementation note to {hyp_id}: "
                    f"failure={failure_mode[:50] if failure_mode else 'None'}"
                )
                memory_updated = True

        if memory_updated:
            self._save_causal_memory()

    def _update_causal_memory_per_agent(
        self,
        node_id: str,
        node: Any,
        analyses: Dict[str, Any]
    ) -> None:
        """Update causal memory using per-agent sequential processing (fallback).

        Args:
            node_id: ID of the node that was evaluated
            node: The IdeaNode instance
            analyses: Dict of per-agent feedback outputs
        """
        memory_updated = False

        # ========================================================================
        # Process CausalAgent hypotheses (for successful experiments)
        # ========================================================================
        causal = analyses.get("causal", {})

        if causal.get("status") == "success":
            for update in causal.get("hypothesis_updates", []):
                hyp_id = update.get("hyp_id") or node.tested_hypothesis_id
                if not hyp_id:
                    continue

                evidence_type = update.get("evidence_type", "neutral")
                strength = update.get("strength", 0.5)
                reasoning = update.get("reasoning", "")

                success = self.causal_memory.update_confidence(
                    hyp_id=hyp_id,
                    evidence_type=evidence_type,
                    strength=strength,
                    experiment_id=node_id,
                    reasoning=reasoning
                )

                if success:
                    hyp = self.causal_memory.get_hypothesis(hyp_id)
                    logging.info(
                        f"Updated {hyp_id} confidence to {hyp.confidence:.3f} "
                        f"({evidence_type}, strength={strength:.2f})"
                    )
                    memory_updated = True

                node.hypothesis_evidence_type = evidence_type
                node.hypothesis_evidence_strength = strength

            for new_hyp in causal.get("new_hypotheses", []):
                text = new_hyp.get("text", "")
                if not text:
                    continue

                reasoning = new_hyp.get("reasoning", "")
                initial_evidence = None
                if reasoning:
                    initial_evidence = {
                        "node_id": node_id,
                        "agent": "causal",
                        "evidence_type": "neutral",
                        "strength": 0.5,
                        "reasoning": reasoning
                    }

                hyp_id = self.causal_memory.add_hypothesis(
                    text=text,
                    source_node=node_id,
                    initial_confidence=new_hyp.get("initial_confidence", 0.5),
                    tags=new_hyp.get("tags", []),
                    initial_evidence=initial_evidence,
                    created_by="causal",
                    memory_agent=self.memory_agent,
                    top_k_similar=self.top_k_similar,
                    scope=new_hyp.get("scope", ""),
                    prediction=new_hyp.get("prediction", ""),
                    falsification_criteria=new_hyp.get("falsification_criteria", ""),
                )
                logging.info(f"CausalInsight discovered hypothesis {hyp_id}: {text[:60]}...")
                memory_updated = True

        # ========================================================================
        # Process DiagnosticAgent evidence (for failed/timeout experiments)
        # ========================================================================
        diagnostic = analyses.get("diagnostic", {})

        if diagnostic.get("status_analyzed") in ("timeout", "failed"):
            for update in diagnostic.get("evidence_updates", []):
                hyp_id = update.get("hyp_id")
                if not hyp_id:
                    continue

                evidence_type = update.get("evidence_type", "not_testable")
                strength = update.get("strength", 0.5)
                reasoning = update.get("reasoning", "")

                success = self.causal_memory.add_evidence(
                    hypothesis_id=hyp_id,
                    node_id=node_id,
                    agent="diagnostic",
                    evidence_type=evidence_type,
                    strength=strength,
                    reasoning=reasoning
                )

                if success:
                    hyp = self.causal_memory.get_hypothesis(hyp_id)
                    logging.info(
                        f"Diagnostic updated {hyp_id} confidence to {hyp.confidence:.3f} "
                        f"({evidence_type}, strength={strength:.2f})"
                    )
                    memory_updated = True

                node.hypothesis_evidence_type = evidence_type
                node.hypothesis_evidence_strength = strength

            for note in diagnostic.get("implementation_notes", []):
                hyp_id = note.get("hyp_id")
                if not hyp_id:
                    continue

                common_failure = note.get("common_failure")
                recommended_practice = note.get("recommended_practice")

                failure_mode = None
                if common_failure and isinstance(common_failure, dict):
                    failure_mode = common_failure.get("issue")

                if failure_mode or recommended_practice:
                    success = self.causal_memory.add_implementation_note(
                        hypothesis_id=hyp_id,
                        failure_mode=failure_mode,
                        recommendation=recommended_practice
                    )
                    if success:
                        logging.info(
                            f"Diagnostic added implementation note to {hyp_id}: "
                            f"failure={failure_mode[:50] if failure_mode else 'None'}..."
                        )
                        memory_updated = True

            for new_hyp in diagnostic.get("new_hypotheses", []):
                text = new_hyp.get("text", "")
                if not text:
                    continue

                tags = new_hyp.get("tags", [])
                if "failure_pattern" not in tags:
                    tags.append("failure_pattern")

                reasoning = new_hyp.get("reasoning", "")
                initial_evidence = None
                if reasoning:
                    initial_evidence = {
                        "node_id": node_id,
                        "agent": "diagnostic",
                        "evidence_type": "neutral",
                        "strength": 0.5,
                        "reasoning": reasoning
                    }

                hyp_id = self.causal_memory.add_hypothesis(
                    text=text,
                    source_node=node_id,
                    initial_confidence=new_hyp.get("initial_confidence", 0.35),
                    tags=tags,
                    initial_evidence=initial_evidence,
                    created_by="diagnostic",
                    memory_agent=self.memory_agent,
                    top_k_similar=self.top_k_similar,
                    scope=new_hyp.get("scope", ""),
                    prediction=new_hyp.get("prediction", ""),
                    falsification_criteria=new_hyp.get("falsification_criteria", ""),
                )
                logging.info(f"Diagnostic discovered hypothesis {hyp_id}: {text[:60]}...")
                memory_updated = True

        # ========================================================================
        # Process QuantitativeAgent hypotheses (for successful experiments)
        # ========================================================================
        quantitative = analyses.get("quantitative", {})

        if quantitative.get("status") == "success":
            for update in quantitative.get("hypothesis_updates", []):
                hyp_id = update.get("hyp_id") or node.tested_hypothesis_id
                if not hyp_id:
                    continue

                evidence_type = update.get("evidence_type", "neutral")
                strength = update.get("strength", 0.5)
                reasoning = update.get("reasoning", "")

                success = self.causal_memory.add_evidence(
                    hypothesis_id=hyp_id,
                    node_id=node_id,
                    agent="quantitative",
                    evidence_type=evidence_type,
                    strength=strength,
                    reasoning=reasoning
                )

                if success:
                    hyp = self.causal_memory.get_hypothesis(hyp_id)
                    logging.info(
                        f"Quantitative updated {hyp_id} confidence to {hyp.confidence:.3f} "
                        f"({evidence_type}, strength={strength:.2f})"
                    )
                    memory_updated = True

            for new_hyp in quantitative.get("new_hypotheses", []):
                text = new_hyp.get("text", "")
                if not text:
                    continue

                tags = new_hyp.get("tags", [])
                if "efficiency" not in tags:
                    tags.append("efficiency")

                reasoning = new_hyp.get("reasoning", "")
                initial_evidence = None
                if reasoning:
                    initial_evidence = {
                        "node_id": node_id,
                        "agent": "quantitative",
                        "evidence_type": "neutral",
                        "strength": 0.5,
                        "reasoning": reasoning
                    }

                hyp_id = self.causal_memory.add_hypothesis(
                    text=text,
                    source_node=node_id,
                    initial_confidence=new_hyp.get("initial_confidence", 0.5),
                    tags=tags,
                    initial_evidence=initial_evidence,
                    created_by="quantitative",
                    memory_agent=self.memory_agent,
                    top_k_similar=self.top_k_similar,
                    scope=new_hyp.get("scope", ""),
                    prediction=new_hyp.get("prediction", ""),
                    falsification_criteria=new_hyp.get("falsification_criteria", ""),
                )
                logging.info(f"Quantitative discovered hypothesis {hyp_id}: {text[:60]}...")
                memory_updated = True

        # ========================================================================
        # Process QualitativeAgent hypotheses (for successful experiments)
        # ========================================================================
        qualitative = analyses.get("qualitative", {})

        if qualitative.get("status") == "success" or qualitative.get("num_misclassified_samples", 0) > 0:
            for update in qualitative.get("hypothesis_updates", []):
                hyp_id = update.get("hyp_id") or node.tested_hypothesis_id
                if not hyp_id:
                    continue

                evidence_type = update.get("evidence_type", "neutral")
                strength = update.get("strength", 0.5)
                reasoning = update.get("reasoning", "")

                success = self.causal_memory.add_evidence(
                    hypothesis_id=hyp_id,
                    node_id=node_id,
                    agent="qualitative",
                    evidence_type=evidence_type,
                    strength=strength,
                    reasoning=reasoning
                )

                if success:
                    hyp = self.causal_memory.get_hypothesis(hyp_id)
                    logging.info(
                        f"Qualitative updated {hyp_id} confidence to {hyp.confidence:.3f} "
                        f"({evidence_type}, strength={strength:.2f})"
                    )
                    memory_updated = True

            for new_hyp in qualitative.get("new_hypotheses", []):
                text = new_hyp.get("text", "")
                if not text:
                    continue

                tags = new_hyp.get("tags", [])
                if "error_pattern" not in tags:
                    tags.append("error_pattern")

                reasoning = new_hyp.get("reasoning", "")
                initial_evidence = None
                if reasoning:
                    initial_evidence = {
                        "node_id": node_id,
                        "agent": "qualitative",
                        "evidence_type": "neutral",
                        "strength": 0.5,
                        "reasoning": reasoning
                    }

                hyp_id = self.causal_memory.add_hypothesis(
                    text=text,
                    source_node=node_id,
                    initial_confidence=new_hyp.get("initial_confidence", 0.5),
                    tags=tags,
                    initial_evidence=initial_evidence,
                    created_by="qualitative",
                    memory_agent=self.memory_agent,
                    top_k_similar=self.top_k_similar,
                    scope=new_hyp.get("scope", ""),
                    prediction=new_hyp.get("prediction", ""),
                    falsification_criteria=new_hyp.get("falsification_criteria", ""),
                )
                logging.info(f"Qualitative discovered hypothesis {hyp_id}: {text[:60]}...")
                memory_updated = True

        if memory_updated:
            self._save_causal_memory()
    
    def _get_hypothesis_context_for_feedback(
        self,
        node_id: str
    ) -> Dict[str, Any]:
        """Build hypothesis context for CausalAgent.
        
        Args:
            node_id: ID of the node being evaluated
            
        Returns:
            Dictionary with hypothesis context fields
        """
        if self.causal_memory is None:
            return {}
        
        node = self.memory.get_node(node_id)
        if not node:
            return {}
        
        context = {}
        
        # Get hypothesis text if testing one
        if node.tested_hypothesis_id:
            hyp = self.causal_memory.get_hypothesis(node.tested_hypothesis_id)
            if hyp:
                context["tested_hypothesis_id"] = node.tested_hypothesis_id
                context["tested_hypothesis_text"] = hyp.text
                context["hypothesis_prediction"] = node.hypothesis_prediction
        
        # Format existing hypotheses for context (limit for token efficiency)
        existing = []
        for h in list(self.causal_memory.hypotheses.values())[:15]:
            existing.append({
                "id": h.id,
                "text": h.text,
                "confidence": h.confidence,
                "tags": h.tags,
                "supporting_count": len(h.supporting_experiments),
                "contradicting_count": len(h.contradicting_experiments)
            })
        
        if existing:
            context["existing_hypotheses"] = existing
        
        return context
    
    def run_evolutionary_research(
        self,
        research_direction: str,
        num_root_ideas: int = 5,
        num_generations: int = 50,
        max_recovery_attempts: int = 10,
        max_refinement_steps: int = 5,
        root_ideas: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run the evolutionary research loop.

        Each generation selects one parent via the hypothesis-availability
        strategy and evolves a single child from it.
        """
        overall_start_time = time.time()

        print(f"\n{'='*80}")
        print(f"Starting Evolutionary Research: {research_direction}")
        print(f"Generations: {num_generations}, Root Ideas: {num_root_ideas}")
        print(f"{'='*80}\n")

        # Store parameters for use in _process_node
        self.max_recovery_attempts = max_recovery_attempts
        self.max_refinement_steps = max_refinement_steps
        self._current_research_direction = research_direction

        # Initialize timing tracker
        self.timing_stats = {
            "overall_start": datetime.now().isoformat(),
            "generations": {},
            "nodes": {}
        }

        # Track processed nodes across all generations (used for duplicate detection)
        processed_nodes = set()

        # Generation 0: Create root ideas
        print("=" * 80)
        print("GENERATION 0: Root Ideas")
        print("=" * 80)
        gen0_start = time.time()
        root_node_ids = self._generate_root_ideas(research_direction, num_root_ideas, root_ideas)
        print(f"  [TIMING] Root idea generation: {time.time() - gen0_start:.1f}s")

        # Process each root idea (replace duplicates with fresh brainstorms)
        pending_node_ids = list(root_node_ids)
        replacement_counts = {}  # track per-slot replacement attempts
        root_slot_map = {}  # maps node_id -> original slot key for replacement tracking
        root_rejected_ideas = {}  # slot_key -> list of rejected idea summaries

        for rid in pending_node_ids:
            root_slot_map[rid] = rid

        while pending_node_ids:
            node_id = pending_node_ids.pop(0)
            if node_id in processed_nodes:
                continue

            processed_nodes.add(node_id)
            node_start = time.time()
            result = self._process_node(node_id)
            node_elapsed = time.time() - node_start
            self.timing_stats["nodes"][node_id] = {
                "gen": 0,
                "duration_seconds": node_elapsed
            }
            print(f"  [TIMING] Node {node_id} total: {node_elapsed:.1f}s ({node_elapsed/60:.1f}m)")

            # If node was a duplicate, generate a fresh replacement
            if result.get("status") == "duplicate":
                slot_key = root_slot_map.get(node_id, node_id)
                replacement_counts[slot_key] = replacement_counts.get(slot_key, 0) + 1
                if replacement_counts[slot_key] <= self._judge_max_retries:
                    # Collect duplicate info for the replacement prompt
                    dup_node = self.memory.get_node(node_id)
                    if slot_key not in root_rejected_ideas:
                        root_rejected_ideas[slot_key] = []
                    root_rejected_ideas[slot_key].append({
                        "title": dup_node.idea.get("title", "") if dup_node and dup_node.idea else "",
                        "description": dup_node.idea.get("description", "") if dup_node and dup_node.idea else "",
                        "judge_reasoning": dup_node.judge_reasoning if dup_node else "",
                        "most_similar_to": dup_node.judge_most_similar_to if dup_node else "",
                        "shared_principles": dup_node.judge_shared_principles if dup_node else "",
                    })

                    print(f"       Generating replacement for duplicate {node_id} "
                          f"(attempt {replacement_counts[slot_key]}/{self._judge_max_retries})...")
                    replacement_ids = self._generate_root_ideas(
                        research_direction, 1,
                        rejected_duplicates=root_rejected_ideas.get(slot_key, [])
                    )
                    for rid in replacement_ids:
                        root_slot_map[rid] = slot_key
                    pending_node_ids.extend(replacement_ids)
                    root_node_ids.extend(replacement_ids)
                else:
                    print(f"       ⚠ Max replacements reached for slot — skipping")

        gen0_elapsed = time.time() - gen0_start
        self.timing_stats["generations"][0] = gen0_elapsed
        print(f"\n  [TIMING] Generation 0 complete: {gen0_elapsed:.1f}s ({gen0_elapsed/60:.1f}m)")

        # Print tree status and detailed scores for generation 0
        print("\n" + "=" * 80)
        print("Tree Status after Generation 0")
        print("=" * 80)
        print(self.memory.visualize_tree(max_depth=1))

        # Print detailed scores for root nodes
        print("\n" + "-" * 80)
        print("Detailed Scores for Generation 0 Nodes:")
        print("-" * 80)
        for node_id in root_node_ids:
            node = self.memory.get_node(node_id)
            if node:
                exploration = 1.0 / (1.0 + node.times_selected)
                print(f"  Node {node_id}: Acc={node.best_accuracy:.4f}, "
                      f"Exploration={exploration:.4f}, "
                      f"Score={node.selection_score:.3f}")
        print("-" * 80)
        
        # Evolutionary generations (optional, can be disabled if auto-evolution handles it)
        for gen in range(1, num_generations + 1):
            gen_start = time.time()
            print(f"\n{'='*80}")
            print(f"GENERATION {gen}: Evolving from Best Ideas")
            print(f"{'='*80}\n")
            
            # Select parent nodes and evolve (one parent, one child per generation)
            evolve_start = time.time()
            child_node_ids = self._evolve_generation(research_direction)
            print(f"  [TIMING] Idea evolution (LLM): {time.time() - evolve_start:.1f}s")
            
            if not child_node_ids:
                print(f"No child ideas generated in generation {gen}. Stopping.")
                break
            
            # Process each evolved idea (replace duplicates with fresh brainstorms)
            pending_child_ids = list(child_node_ids)
            evo_replacement_counts = {}  # track per-slot replacement attempts
            evo_slot_map = {}  # maps node_id -> original slot key for replacement tracking
            evo_rejected_ideas = {}  # slot_key -> list of rejected idea summaries

            for cid in pending_child_ids:
                evo_slot_map[cid] = cid

            while pending_child_ids:
                node_id = pending_child_ids.pop(0)
                if node_id in processed_nodes:
                    continue

                processed_nodes.add(node_id)
                node_start = time.time()
                result = self._process_node(node_id)
                node_elapsed = time.time() - node_start
                self.timing_stats["nodes"][node_id] = {
                    "gen": gen,
                    "duration_seconds": node_elapsed
                }
                print(f"  [TIMING] Node {node_id} total: {node_elapsed:.1f}s ({node_elapsed/60:.1f}m)")

                # If node was a duplicate, generate a fresh replacement from same parent
                if result.get("status") == "duplicate":
                    slot_key = evo_slot_map.get(node_id, node_id)
                    evo_replacement_counts[slot_key] = evo_replacement_counts.get(slot_key, 0) + 1
                    if evo_replacement_counts[slot_key] <= self._judge_max_retries:
                        dup_node = self.memory.get_node(node_id)
                        parent_id = dup_node.parent_id if dup_node else None
                        if parent_id:
                            # Collect duplicate info for the replacement prompt
                            if slot_key not in evo_rejected_ideas:
                                evo_rejected_ideas[slot_key] = []
                            evo_rejected_ideas[slot_key].append({
                                "title": dup_node.idea.get("title", "") if dup_node and dup_node.idea else "",
                                "description": dup_node.idea.get("description", "") if dup_node and dup_node.idea else "",
                                "judge_reasoning": dup_node.judge_reasoning if dup_node else "",
                                "most_similar_to": dup_node.judge_most_similar_to if dup_node else "",
                                "shared_principles": dup_node.judge_shared_principles if dup_node else "",
                            })

                            print(f"       Generating replacement for duplicate {node_id} from parent {parent_id} "
                                  f"(attempt {evo_replacement_counts[slot_key]}/{self._judge_max_retries})...")
                            brainstorm_input = {
                                "mode": "evolve",
                                "research_direction": research_direction,
                                "count": 1,
                                "specific_parent_id": parent_id,
                                "parent_count": 1,
                                "rejected_duplicates": evo_rejected_ideas.get(slot_key, []),
                            }
                            if self.causal_memory is not None:
                                brainstorm_input["causal_memory"] = self.causal_memory
                                brainstorm_input["hypothesis_selection_strategy"] = (
                                    self.causal_memory_config
                                        .get("context", {})
                                        .get("hypothesis_selection", "thompson_diverse")
                                )
                            new_result = self.brainstorming_agent.run(brainstorm_input, self.memory)
                            new_ids = new_result.get("node_ids", [])
                            for nid in new_ids:
                                evo_slot_map[nid] = slot_key
                            pending_child_ids.extend(new_ids)
                            child_node_ids.extend(new_ids)
                        else:
                            print(f"       ⚠ No parent for duplicate {node_id} — cannot replace")
                    else:
                        print(f"       ⚠ Max replacements reached for slot — skipping")
            
            gen_elapsed = time.time() - gen_start
            self.timing_stats["generations"][gen] = gen_elapsed
            print(f"\n  [TIMING] Generation {gen} complete: {gen_elapsed:.1f}s ({gen_elapsed/60:.1f}m)")
            
            # Print tree status
            print("\n" + "=" * 80)
            print(f"Tree Status after Generation {gen}")
            print("=" * 80)
            print(self.memory.visualize_tree(max_depth=gen + 1))
            
            # Print detailed scores for all nodes in current generation
            print("\n" + "-" * 80)
            print(f"Detailed Scores for Generation {gen} Nodes:")
            print("-" * 80)
            for node_id in child_node_ids:
                node = self.memory.get_node(node_id)
                if node:
                    exploration = 1.0 / (1.0 + node.times_selected)
                    hyp_info = f", hyp={node.tested_hypothesis_id}" if node.tested_hypothesis_id else ""
                    print(f"  Node {node_id}: Acc={node.best_accuracy:.4f}, "
                          f"Exploration={exploration:.4f}, "
                          f"Score={node.selection_score:.3f}{hyp_info}")
            print("-" * 80)
            
            # Log causal memory statistics per generation
            if self.causal_memory is not None:
                stats = self.causal_memory.get_statistics()
                print(f"\n  Causal Memory: {stats['total_hypotheses']} hypotheses "
                      f"({stats['high_confidence_count']} confirmed, "
                      f"{stats['low_confidence_count']} refuted, "
                      f"{stats['uncertain_count']} uncertain)")
        
        # Final summary
        summary = self._generate_evolutionary_summary()
        
        # Ensure memory is saved at the end
        self.memory.save()
        self._save_causal_memory()
        
        # Log causal memory statistics
        if self.causal_memory is not None:
            stats = self.causal_memory.get_statistics()
            print(f"\nCausal Memory Statistics:")
            print(f"  Total Hypotheses: {stats['total_hypotheses']}")
            print(f"  High Confidence (confirmed): {stats['high_confidence_count']}")
            print(f"  Low Confidence (refuted): {stats['low_confidence_count']}")
            print(f"  Uncertain: {stats['uncertain_count']}")
            print(f"  Total Evidence Points: {stats['total_evidence_points']}")
        
        overall_elapsed = time.time() - overall_start_time
        self.timing_stats["overall_duration_seconds"] = overall_elapsed
        self.timing_stats["overall_end"] = datetime.now().isoformat()
        
        print(f"\n{'='*80}")
        print("Evolutionary Research Complete!")
        print(f"{'='*80}\n")
        
        # Print timing summary
        print("TIMING SUMMARY")
        print("-" * 40)
        for gen_id, gen_time in sorted(self.timing_stats.get("generations", {}).items()):
            print(f"  Generation {gen_id}: {gen_time:.1f}s ({gen_time/60:.1f}m)")
        print(f"  Overall: {overall_elapsed:.1f}s ({overall_elapsed/60:.1f}m)")
        print()
        
        # Add timing to summary
        summary["timing"] = self.timing_stats
        
        self._print_summary(summary)
        
        return summary
    
    def _generate_root_ideas(
        self,
        research_direction: str,
        count: int,
        root_ideas: Optional[List[Dict[str, Any]]] = None,
        rejected_duplicates: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Generate root-level research ideas or use provided root ideas.

        Args:
            research_direction: Research direction (used for generation if root_ideas not provided)
            count: Number of root ideas to generate (ignored if root_ideas is provided)
            root_ideas: Optional list of idea dictionaries to use as root nodes.
                      If provided, these will be added directly to memory instead of generating.
            rejected_duplicates: Optional list of previously rejected duplicate idea summaries
                      to include in the brainstorming prompt so the LLM avoids similar ideas.

        Returns:
            List of node IDs for root ideas
        """
        # If root ideas are provided, add them directly to memory
        if root_ideas is not None:
            print(f"Using {len(root_ideas)} provided root ideas...")
            node_ids = []
            for idea in root_ideas:
                node_id = self.memory.add_root_idea(idea)
                node_ids.append(node_id)
            
            print(f"✓ Added {len(node_ids)} root ideas\n")
            
            # Print root ideas
            for i, node_id in enumerate(node_ids, 1):
                node = self.memory.get_node(node_id)
                if node:
                    print(f"  {i}. {node.idea.get('title', 'Untitled')}")
            print()
            
            return node_ids
        
        # Otherwise, generate root ideas using the brainstorming agent
        print(f"Generating {count} root ideas...")

        input_data = {
            "research_direction": research_direction,
            "count": count,
            "mode": "root",
            # Pass causal_memory for hypothesis-aware prompts (no context for root)
            "causal_memory": self.causal_memory,
        }
        if rejected_duplicates:
            input_data["rejected_duplicates"] = rejected_duplicates

        result = self.brainstorming_agent.run(input_data, self.memory)
        node_ids = result.get("node_ids", [])
        
        print(f"✓ Generated {len(node_ids)} root ideas\n")
        
        # Print root ideas
        for i, node_id in enumerate(node_ids, 1):
            node = self.memory.get_node(node_id)
            if node:
                print(f"  {i}. {node.idea.get('title', 'Untitled')}")
        print()
        
        return node_ids
    
    def _evolve_generation(self, research_direction: str) -> List[str]:
        """Evolve one new child from a single hypothesis-availability-selected parent."""
        print(f"Selecting 1 parent node via 'hypothesis_availability' strategy...")

        hypothesis_selection_strategy = (
            self.causal_memory_config.get("context", {})
            .get("hypothesis_selection", "thompson_diverse")
        )
        logging.info(f"Using {hypothesis_selection_strategy} hypothesis selection (per-parent)")

        input_data = {
            "research_direction": research_direction,
            "count": 1,
            "mode": "evolve",
            "parent_selection_strategy": "hypothesis_availability",
            "parent_count": 1,
            "causal_memory": self.causal_memory,
            "causal_memory_context": None,  # per-parent context computed inside the brainstorming agent
            "hypothesis_selection_strategy": hypothesis_selection_strategy,
        }
        
        result = self.brainstorming_agent.run(input_data, self.memory)
        node_ids = result.get("node_ids", [])
        parent_ids = result.get("parent_ids", [])
        
        # Hypothesis tracking deferred to _process_node (after judge approval)

        print(f"✓ Evolved {len(node_ids)} new ideas from {len(parent_ids)} parents\n")
        
        # Print parent-child relationships
        for parent_id in parent_ids:
            parent = self.memory.get_node(parent_id)
            if parent:
                print(f"  Parent: {parent.idea.get('title', 'Untitled')} ")
                print(f"    (Score: {parent.selection_score:.3f}, Acc: {parent.best_accuracy:.3f})")
                
                # Find children of this parent
                for node_id in node_ids:
                    node = self.memory.get_node(node_id)
                    if node and node.parent_id == parent_id:
                        print(f"    → Child: {node.idea.get('title', 'Untitled')}")
                print()
        
        return node_ids

    def _mark_node_as_duplicate(self, node_id: str) -> None:
        """Mark node as DUPLICATE and move artifacts to duplicates/ subdirectory."""
        node = self.memory.get_node(node_id)
        if not node:
            return

        self.memory.update_node_status(node_id, NodeStatus.DUPLICATE)
        logging.info(f"Marked {node_id} as DUPLICATE (similar to: {node.judge_most_similar_to})")

        node_workspace = self._get_node_workspace(node_id)
        duplicates_dir = node_workspace / "duplicates"
        duplicates_dir.mkdir(parents=True, exist_ok=True)

        for item in node_workspace.iterdir():
            if item.name == "duplicates":
                continue
            try:
                shutil.move(str(item), str(duplicates_dir / item.name))
            except Exception as e:
                logging.warning(f"Failed to move {item} to duplicates/: {e}")

        marker = {
            "node_id": node_id,
            "status": "duplicate",
            "judge_novel": node.judge_novel,
            "judge_reasoning": node.judge_reasoning,
            "most_similar_to": node.judge_most_similar_to,
            "timestamp": datetime.now().isoformat()
        }
        (node_workspace / "DUPLICATE_MARKER.json").write_text(
            json.dumps(marker, indent=2)
        )
        self.memory.save()

    def _process_node(self, node_id: str) -> Dict[str, Any]:
        """Process a single node through the full pipeline (exactly once).
        
        Args:
            node_id: ID of the node to process
            
        Returns:
            Results from processing this node
        """
        node_timing = {}
        
        node = self.memory.get_node(node_id)
        if not node:
            return {"error": "Node not found"}
        
        idea = node.idea
        title = idea.get("title", "Untitled")
        
        print(f"\n{'─'*80}")
        print(f"Processing: {title} (Gen {node.generation})")
        print(f"{'─'*80}")
        
        self.memory.update_node_status(node_id, NodeStatus.IN_PROGRESS)
        
        # Each node is processed exactly once
        iteration_dir = self._prepare_iteration_dir(node_id, 1)
        
        # Write brainstormed idea at node level (not in iteration folder)
        print(f"  1. Writing brainstormed idea...")
        node_workspace = self._get_node_workspace(node_id)
        self._write_brainstormed_idea(
            node_workspace,  # Save at node level, not iteration level
            idea,
            1,
            identifier=node_id,
            generation=node.generation
        )

        # Step 2: Code Implementation (or load from file)
        should_skip = (self.skip_code_generation and self.code_path and node.generation == 0)
        if should_skip:
            print(f"  2. Loading code from provided path (skipping generation for root node)...")
            step_start = time.time()
            code_result = self._load_code_from_path(
                node_id,
                self.code_path,
                iteration_dir=iteration_dir
            )
            node_timing["code_generation"] = time.time() - step_start
            print(f"       [TIMING] Code loading: {node_timing['code_generation']:.1f}s")
        else:
            print(f"  2. Implementing model...")
            step_start = time.time()
            code_result = self._implement_model(
                node_id,
                1,
                iteration_dir=iteration_dir
            )
            node_timing["code_generation"] = time.time() - step_start
            print(f"       [TIMING] Code generation: {node_timing['code_generation']:.1f}s")
        
        # Step 2b: Novelty Gate (LLM Judge)
        if self.intra_judge is not None:
            print(f"  2b. Running LLM novelty gate...")
            step_start = time.time()
            is_novel, judgment_data = self._check_novelty_gate(node_id, code_result)
            node_timing["novelty_gate"] = time.time() - step_start
            print(f"       [TIMING] Novelty gate: {node_timing['novelty_gate']:.1f}s")

            if is_novel:
                print(f"       ✓ Novel — proceeding")
                self._setup_hypothesis_tracking(node_id)
                self._save_causal_memory()
            else:
                print(f"       ⊘ Duplicate detected (similar to {judgment_data.get('most_similar_to', '?')}) — terminating node")
                self._mark_node_as_duplicate(node_id)
                return {"status": "duplicate"}
        else:
            # No judge configured — setup hypothesis tracking unconditionally
            self._setup_hypothesis_tracking(node_id)
            self._save_causal_memory()

        # Step 3: Load hyperparameters from config or use defaults
        step_start = time.time()
        print("  3. Loading hyperparameters...")
        hp_result = self._get_hyperparameters(
            node_id=node_id,
            iteration=1,
            code_result=code_result,
        )
        node_timing["hyperparameter_loading"] = time.time() - step_start
        hyperparams = hp_result.get("hyperparameters", {})
        
        # Step 4: Run Experiment (with retry loop for failures and refinement loop for improvement)
        print(f"  4. Running experiment...")
        step_start = time.time()
        exp_result, successful_code, recovery_attempts = self._run_experiment_with_retry(
            node_id=node_id,
            code_result=code_result,
            hyperparams=hyperparams,
            iteration=1,
            max_recovery_attempts=self.max_recovery_attempts
        )
        node_timing["experiment_with_retry"] = time.time() - step_start
        print(f"       [TIMING] Experiment (with {recovery_attempts} recovery attempts): {node_timing['experiment_with_retry']:.1f}s ({node_timing['experiment_with_retry']/60:.1f}m)")

        # Check for success and refine if needed
        refinement_attempts = 0
        if exp_result.get("status") == "success":
            # Calculate the actual last iteration used by retry loop
            # Initial attempt is iteration 1, each recovery attempt adds 1
            # So the last iteration is 1 + recovery_attempts
            actual_last_iteration = 1 + recovery_attempts
            step_start = time.time()
            exp_result, refinement_attempts = self._refine_experiment(
                node_id=node_id,
                initial_exp_result=exp_result,
                initial_code_result=successful_code,  # Use the code that actually worked
                initial_hyperparams=hyperparams,
                base_iteration=actual_last_iteration,
                max_refinement_steps=self.max_refinement_steps
            )
            node_timing["refinement"] = time.time() - step_start
            print(f"       [TIMING] Refinement ({refinement_attempts} steps): {node_timing['refinement']:.1f}s ({node_timing['refinement']/60:.1f}m)")
        
        # Persist tuned hyperparameters with actual values used
        used_hyperparams = exp_result.get("used_hyperparameters", hyperparams)
        self.memory.add_hyperparameters_to_node(
            node_id,
            used_hyperparams,
            1,
            hp_result.get("metadata")
        )

        # Step 5: Get Feedback
        print(f"  5. Analyzing results...")
        step_start = time.time()
        feedback = self._get_feedback(node_id, exp_result, 1)
        node_timing["feedback_analysis"] = time.time() - step_start
        print(f"       [TIMING] Feedback analysis: {node_timing['feedback_analysis']:.1f}s")

        # Save aggregated feedback.json at node level
        self._save_feedback_json(node_id)
        
        # Print node timing summary
        print(f"\n       [TIMING SUMMARY for {node_id}]")
        for step_name, step_time in node_timing.items():
            print(f"         - {step_name}: {step_time:.1f}s")
        total_node_time = sum(node_timing.values())
        print(f"         - TOTAL: {total_node_time:.1f}s ({total_node_time/60:.1f}m)")

        # Check recovery status
        exp_status = exp_result.get("status", "").lower()
        if exp_status == "success":
            print(f"  ✓ Success!")
        elif recovery_attempts >= 10:
            print(f"  ⚠ Failed after {recovery_attempts} recovery attempts.")

        # Mark as completed
        node = self.memory.get_node(node_id)
        self.memory.update_node_status(node_id, NodeStatus.COMPLETED)

        # Update selection score based on final performance
        if node and node.best_accuracy > 0.7:  # Example threshold
            self.memory.update_node_status(node_id, NodeStatus.PROMISING)

        if node:
            print(f"\n  ✓ Completed: Best Accuracy = {node.best_accuracy:.4f}")
            self._save_node_scores(node_id)

        return {"status": "success" if exp_status == "success" else "failed"}
    
    def _load_code_from_path(
        self,
        node_id: str,
        code_path: str,
        iteration_dir: Optional[Path] = None
    ) -> Dict:
        """Load code from a provided path instead of generating it.
        
        Args:
            node_id: ID of the node
            code_path: Path to directory containing model.py and config.py files
            iteration_dir: Directory for saving code (if None, uses code_path)
            
        Returns:
            Dictionary with code result structure matching what coding agent produces
        """
        code_dir = Path(code_path)
        if not code_dir.exists():
            raise FileNotFoundError(f"Code directory not found: {code_dir}")
        
        model_file = code_dir / "model.py"
        config_file = code_dir / "config.py"
        
        if not model_file.exists():
            raise FileNotFoundError(f"model.py not found in {code_dir}")
        if not config_file.exists():
            raise FileNotFoundError(f"config.py not found in {code_dir}")
        
        # Read the code files
        model_code = model_file.read_text()
        config_code = config_file.read_text()
        
        # Determine output directory
        if iteration_dir is None:
            iteration_dir = code_dir
        else:
            iteration_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files to iteration directory
        output_model_path = iteration_dir / "model.py"
        output_config_path = iteration_dir / "config.py"
        
        output_model_path.write_text(model_code)
        output_config_path.write_text(config_code)
        
        # Create code result structure matching what coding agent produces
        code_result = {
            "status": "success",
            "model_path": str(output_model_path),
            "config_path": str(output_config_path),
            "model_code": model_code,
            "config_code": config_code,
            "message": f"Code loaded from {code_dir}"
        }
        
        # Add to memory
        self.memory.add_code_to_node(node_id, code_result)
        
        return code_result
    
    def _gather_implementation_notes(self, node_id: str) -> str:
        """Gather implementation notes from hypotheses this node is testing.

        Looks up all hypothesis IDs referenced by the node (from
        ``existing_hypotheses`` in the idea dict and from
        ``tested_hypothesis_id`` on the node itself), retrieves each
        hypothesis from :pyattr:`self.causal_memory`, and formats their
        ``implementation_notes`` (known failure modes and recommended
        practices) into a human-readable string.

        Returns an empty string when causal memory is disabled or when none
        of the referenced hypotheses carry implementation notes.
        """
        if not self.causal_memory:
            return ""

        node = self.memory.get_node(node_id)
        if not node:
            return ""

        # Collect hypothesis IDs from idea and node
        hyp_ids: set[str] = set()
        idea = node.idea or {}
        for hid in idea.get("existing_hypotheses", []):
            hyp_ids.add(hid)
        if node.tested_hypothesis_id:
            hyp_ids.add(node.tested_hypothesis_id)

        if not hyp_ids:
            return ""

        sections: list[str] = []
        for hid in sorted(hyp_ids):
            hyp = self.causal_memory.get_hypothesis(hid)
            if not hyp:
                continue
            notes = hyp.implementation_notes
            failures = notes.get("common_failures", [])
            practices = notes.get("recommended_practices", [])
            if not failures and not practices:
                continue

            lines = [f"[{hid}] {hyp.text} (confidence: {hyp.confidence:.2f})"]
            if failures:
                lines.append("  Known failure modes:")
                for f in failures:
                    lines.append(f"    - {f['issue']} (seen {f['frequency']}x)")
            if practices:
                lines.append("  Recommended practices:")
                for p in practices:
                    lines.append(f"    - {p}")
            sections.append("\n".join(lines))

        if not sections:
            return ""
        return "\n\n".join(sections)

    def _implement_model(
        self,
        node_id: str,
        iteration: int,
        iteration_dir: Optional[Path] = None
    ) -> Dict:
        """Implement model using coding agent."""
        node = self.memory.get_node(node_id)
        if not node:
            return {}

        input_data = {
            "idea": node.idea,
            "problem_spec": "Classification task",  # Placeholder
            "iteration": iteration,
            "node_id": node_id,
        }
        if iteration_dir:
            input_data["output_dir"] = iteration_dir

        # Pass implementation notes from causal hypotheses (if any)
        impl_notes = self._gather_implementation_notes(node_id)
        if impl_notes:
            input_data["implementation_notes"] = impl_notes

        code_result = self.coding_agent.run(input_data, self.memory)
        self.memory.add_code_to_node(node_id, code_result)

        return code_result
    
    def _get_hyperparameters(
        self,
        node_id: str,
        iteration: int,
        code_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Get hyperparameters from config file or use defaults."""
        import ast

        config_path = code_result.get("config_path")
        config_code = code_result.get("config_code", "")

        # Try to load config from file or code
        config_dict: Dict[str, Any] = {}
        source_text = ""

        if config_path:
            try:
                source_text = Path(config_path).read_text()
            except OSError:
                source_text = ""
        if not source_text:
            source_text = config_code or ""

        # Parse config dict from source
        if source_text:
            try:
                tree = ast.parse(source_text)
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and target.id == "config":
                                try:
                                    config_dict = ast.literal_eval(node.value)
                                except (ValueError, SyntaxError):
                                    pass
            except SyntaxError:
                pass

        if config_dict:
            hyperparameters = deepcopy(config_dict)
            source = "config"
        else:
            hyperparameters = deepcopy(DEFAULT_HYPERPARAMETERS)
            source = "fallback"

        # Set default GPU ID if not specified
        if "gpu_id" not in hyperparameters and "gpu" not in hyperparameters:
            if self.default_gpu_id is not None:
                hyperparameters["gpu_id"] = self.default_gpu_id

        metadata = {
            "strategy": "config_or_defaults",
            "notes": [
                "Hyperparameters sourced from "
                + ("generated config file." if source == "config" else "default values."),
            ],
            "iteration": iteration,
            "context": {
                "node_id": node_id,
                "source": source,
                "config_path": config_path,
            },
        }

        return {
            "status": "loaded",
            "iteration": iteration,
            "hyperparameters": hyperparameters,
            "metadata": metadata,
        }
    
    def _run_experiment(
        self,
        node_id: str,
        code_result: Dict[str, Any],
        hyperparams: Dict,
        iteration: int,
        iteration_dir: Optional[Path] = None
    ) -> Dict:
        """Run experiment using experiment runner."""
        model_path = code_result.get("model_path")
        config_path = code_result.get("config_path")
        if model_path:
            model_path = Path(model_path)
        else:
            model_path = None
        
        if config_path:
            config_path = Path(config_path)
        else:
            config_path = None
        
        # Get iteration directory for saving experiment files
        if iteration_dir is None:
            iteration_dir = self._prepare_iteration_dir(node_id, iteration)

        # Inject orchestrator-level config into hyperparams
        if self.config and self.config.save_model_graph:
            hyperparams = {**hyperparams, "save_model_graph": True}

        # Inject dataset for MedMNIST (passed to experiment runner as env EXPERIMENT_DATASET)
        dataset = self.experiment_config.get("dataset", "cifar10")
        if dataset and dataset.lower() in ("dermamnist", "tissuemnist", "breastmnist", "organsmnist"):
            hyperparams = {**hyperparams, "dataset": dataset.lower()}

        # Inject MedMNIST image size (passed to experiment runner as env MEDMNIST_SIZE)
        medmnist_size = self.experiment_config.get("medmnist_size")
        if medmnist_size:
            hyperparams = {**hyperparams, "medmnist_size": int(medmnist_size)}

        if self.feedback_config.get("heatmaps", False):
            hyperparams = {
                **hyperparams,
                "generate_heatmaps": True,
                "num_heatmap_samples": self.feedback_config.get("num_error_samples", 5),
            }

        results = self.experiment_runner.run_experiment(
            model_path=model_path,
            config_path=config_path,
            hyperparameters=hyperparams,
            iteration=iteration,
            model_id=node_id,
            iteration_dir=iteration_dir
        )
        
        # Add experiment to node
        self.memory.add_experiment_to_node(node_id, results)
        
        return results
    
    def _run_experiment_with_retry(
        self,
        node_id: str,
        code_result: Dict[str, Any],
        hyperparams: Dict,
        iteration: int,
        max_recovery_attempts: int = 10
    ) -> tuple[Dict, Dict, int]:
        """Run experiment with retry loop for failures.
        
        Returns:
            Tuple of (experiment_result, successful_code_result, recovery_attempts)
        """
        node = self.memory.get_node(node_id)
        if not node:
            return {"status": "failed", "error": "Node not found"}, code_result, 0

        idea = node.idea
        current_code_result = code_result
        recovery_attempts = 0
        consecutive_timeouts = 0
        best_timeout_accuracy = 0.0
        MAX_CONSECUTIVE_TIMEOUTS = 3

        for attempt in range(1, max_recovery_attempts + 1):
            # Calculate effective iteration for directory storage
            # For the first attempt, it's just 'iteration'.
            # For retries, it increments: iter1, iter2, iter3...
            effective_iteration = iteration + attempt - 1
            
            # Get iteration directory for saving experiment files
            iteration_dir = self._prepare_iteration_dir(node_id, effective_iteration)
            
            # Run experiment
            exp_result = self._run_experiment(
                node_id=node_id,
                code_result=current_code_result,
                hyperparams=hyperparams,
                iteration=iteration,
                iteration_dir=iteration_dir
            )
            
            # Check if successful
            if exp_result.get("status") == "success":
                return exp_result, current_code_result, recovery_attempts
            
            # Failed - try to recover
            recovery_attempts = attempt
            error_message = exp_result.get("error") or exp_result.get("message") or "Experiment failed"

            # Track consecutive timeouts for early exit
            if exp_result.get("status") == "timeout":
                consecutive_timeouts += 1
                # Extract best accuracy from partial metrics
                partial_metrics = exp_result.get("metrics", {})
                if partial_metrics:
                    partial_acc = (
                        partial_metrics.get("accuracy")
                        or partial_metrics.get("best_test_accuracy")
                        or partial_metrics.get("test_accuracy")
                        or 0.0
                    )
                    if partial_acc and partial_acc > best_timeout_accuracy:
                        best_timeout_accuracy = partial_acc

                if consecutive_timeouts >= MAX_CONSECUTIVE_TIMEOUTS:
                    print(f"       ⛔ {consecutive_timeouts} consecutive timeouts. Stopping retries.")
                    print(f"       → Best accuracy before timeout: {best_timeout_accuracy:.4f}")
                    exp_result["best_timeout_accuracy"] = best_timeout_accuracy
                    break
            else:
                consecutive_timeouts = 0  # Reset on non-timeout error

            if attempt < max_recovery_attempts:
                # Extract last non-empty line (the actual error, e.g., "RuntimeError: ...")
                error_lines = [line.strip() for line in error_message.strip().split('\n') if line.strip()]
                error_summary = error_lines[-1] if error_lines else error_message
                print(f"       ⚠ Attempt {attempt} failed: {error_summary}")
                
                # Check if this is a CUDA out of memory error
                is_cuda_oom = self._is_cuda_out_of_memory_error(error_message, exp_result)
                
                if is_cuda_oom:
                    print(f"       → CUDA out of memory detected. Regenerating with smaller architecture...")
                else:
                    print(f"       → Regenerating code (attempt {attempt + 1}/{max_recovery_attempts})...")
                
                # Prepare next iteration number and directory for the retry
                next_iteration = effective_iteration + 1
                next_dir = self._prepare_iteration_dir(node_id, next_iteration)
                
                # Prepare previous_code and previous_feedback for coding agent
                previous_code = current_code_result  # This should contain config_code and model_code
                
                if is_cuda_oom:
                    # For CUDA OOM, use fix mode — model architecture must shrink
                    execution = exp_result.get("execution", {})

                    # Auto-reduce batch size for OOM (halve it, minimum 8)
                    old_batch_size = hyperparams.get("batch_size", 128)
                    new_batch_size = max(8, old_batch_size // 2)
                    if new_batch_size < old_batch_size:
                        hyperparams["batch_size"] = new_batch_size
                        print(f"       → Auto-reduced batch_size: {old_batch_size} → {new_batch_size}")
                        batch_size_note = f"Batch size has been automatically reduced from {old_batch_size} to {new_batch_size}. "
                    else:
                        batch_size_note = f"Batch size is already at minimum ({old_batch_size}). "

                    previous_feedback = {
                        "is_refinement": False,  # FIX mode — model architecture must shrink
                        "error": error_message,
                        "stderr_excerpt": execution.get("stderr_excerpt", ""),
                        "stderr_log": execution.get("stderr_log", ""),
                        "stdout_log": execution.get("stdout_log", ""),
                        "status": "failed",
                        "feedback_text": (
                            f"CUDA out of memory error. {batch_size_note}"
                            "You MUST also reduce the model's memory footprint by: "
                            "(1) reducing hidden dimensions, number of heads, or layer count, "
                            "(2) replacing memory-heavy pairwise operations (e.g., [B,N,M,D] tensor expansions) with efficient alternatives (chunked attention, depthwise convolutions), "
                            "(3) using sequential/chunked processing instead of full materialization of large tensors. "
                            "IMPORTANT: Reducing epochs does NOT fix OOM — OOM is a per-batch memory issue, not a total training time issue. "
                            "Focus on making each forward/backward pass fit in GPU memory."
                        )
                    }
                else:
                    # For other errors, use fix mode
                    previous_feedback = {
                        "is_refinement": False,
                        "error": error_message,
                        "stderr_excerpt": exp_result.get("execution", {}).get("stderr_excerpt", ""),
                        "stderr_log": exp_result.get("execution", {}).get("stderr_log", ""),
                        "status": "failed"
                    }
                
                # Regenerate code with error context
                coding_input = {
                    "idea": idea,
                    "problem_spec": self._build_failure_problem_spec(idea, error_message),
                    "iteration": next_iteration,
                    "node_id": node_id,
                    "output_dir": next_dir,
                    "previous_code": previous_code,
                    "previous_feedback": previous_feedback,
                }

                # Pass implementation notes from causal hypotheses (if any)
                impl_notes = self._gather_implementation_notes(node_id)
                if impl_notes:
                    coding_input["implementation_notes"] = impl_notes

                try:
                    new_code_result = self.coding_agent.run(coding_input, self.memory)
                    if new_code_result.get("status") == "success":
                        current_code_result = new_code_result
                        # Add to memory so subsequent retries see this attempt
                        self.memory.add_code_to_node(node_id, current_code_result)
                    else:
                        print(f"       ⚠ Code generation failed: {new_code_result.get('message', 'Unknown error')}")
                        # Continue with old code
                except Exception as e:
                    print(f"       ⚠ Code generation exception: {e}")
                    # Continue with old code
        
        # All attempts exhausted
        return exp_result, current_code_result, recovery_attempts
    
    def _is_cuda_out_of_memory_error(self, error_message: str, exp_result: Dict[str, Any]) -> bool:
        """Check if the error is a CUDA out of memory error.
        
        Args:
            error_message: Error message string
            exp_result: Experiment result dictionary
            
        Returns:
            True if CUDA OOM error detected, False otherwise
        """
        error_lower = error_message.lower()
        
        # Check error message for CUDA OOM indicators
        cuda_oom_patterns = [
            "cuda out of memory",
            "out of memory",
            "cudaerror: out of memory",
            "runtimeerror: cuda out of memory",
            "cuda oom",
            "allocated",
            "cudaerror",
        ]
        
        # Check if any pattern matches
        for pattern in cuda_oom_patterns:
            if pattern in error_lower:
                return True
        
        # Also check stderr for CUDA OOM messages
        stderr_excerpt = exp_result.get("execution", {}).get("stderr_excerpt", "")
        if stderr_excerpt:
            stderr_lower = stderr_excerpt.lower()
            for pattern in cuda_oom_patterns:
                if pattern in stderr_lower:
                    return True
        
        # Check stderr_log file if available
        stderr_log_path = exp_result.get("execution", {}).get("stderr_log")
        if stderr_log_path and Path(stderr_log_path).exists():
            try:
                stderr_content = Path(stderr_log_path).read_text().lower()
                for pattern in cuda_oom_patterns:
                    if pattern in stderr_content:
                        return True
            except Exception:
                pass
        
        return False
    
    def _build_failure_problem_spec(self, idea: Dict[str, Any], error_message: str) -> str:
        """Build problem spec for code regeneration after failure."""
        idea_title = idea.get("title", "Unnamed Idea")
        return (
            f"The latest experiment for '{idea_title}' failed with the error below.\n\n"
            f"{error_message}\n\n"
            "Diagnose the failure, fix the implementation, and produce an updated model "
            "and configuration that addresses the issue."
        )

    def _refine_experiment(
        self,
        node_id: str,
        initial_exp_result: Dict[str, Any],
        initial_code_result: Dict[str, Any],
        initial_hyperparams: Dict[str, Any],
        base_iteration: int,
        max_refinement_steps: int = 5,  # Increased from 5
        min_improvement_threshold: float = 0.005,  # 0.5% per step
        patience: int = 2  # Allow 2 steps without significant improvement before stopping
    ) -> tuple[Dict, int]:
        """Iteratively refine the model until improvement plateaus.
        
        Uses a patience mechanism: continues refinement as long as we see
        improvements within the last 'patience' steps, even if individual
        step improvements are small.
        """
        print(f"\n  4b. Refining model (max {max_refinement_steps} steps, patience={patience})...")
        
        current_exp = initial_exp_result
        current_code = initial_code_result
        current_hyperparams = initial_hyperparams
        current_accuracy = current_exp.get("metrics", {}).get("accuracy", 0.0)
        best_accuracy = current_accuracy  # Track best overall accuracy
        best_exp = current_exp
        
        refinement_steps = 0
        steps_without_improvement = 0  # Counter for patience mechanism
        next_iteration = base_iteration + 1  # Track the next iteration to use
        refinement_history = []  # Track what was tried in each step
        
        for step in range(1, max_refinement_steps + 1):
            iteration = next_iteration
            next_iteration += 1  # Increment for next step
            
            # Prepare feedback for refinement
            feedback_data = {
                "is_refinement": True,
                "stdout_log": current_exp.get("execution", {}).get("stdout_log", ""),
                "best_accuracy": current_accuracy,
                "feedback_text": "Refine the model to improve accuracy.",
                "refinement_history": refinement_history.copy() if refinement_history else []
            }

            # Include error context if previous refinement step failed
            if current_exp.get("last_error"):
                feedback_data["error"] = current_exp["last_error"]
                feedback_data["stderr_excerpt"] = current_exp.get("last_stderr_excerpt", "")
                feedback_data["feedback_text"] = (
                    f"Previous refinement caused an error. Fix the config to resolve: {current_exp['last_error']}"
                )
            
            # Prepare iteration directory
            iteration_dir = self._prepare_iteration_dir(node_id, iteration)
            
            # Request refined code
            node = self.memory.get_node(node_id)
            coding_input = {
                "idea": node.idea,
                "problem_spec": "Refinement",
                "iteration": iteration,
                "node_id": node_id,
                "output_dir": iteration_dir,
                "previous_code": current_code,
                "previous_feedback": feedback_data,
            }

            refined_code = self.coding_agent.run(coding_input, self.memory)
            
            if refined_code.get("status") != "success":
                print(f"       ⚠ Refinement code generation failed: {refined_code.get('message')}")
                break
                
            self.memory.add_code_to_node(node_id, refined_code)
            
            # Extract new hyperparameters from new config
            new_hyperparams_result = self._get_hyperparameters(
                node_id, iteration, refined_code
            )
            new_hyperparams = new_hyperparams_result.get("hyperparameters", {})
            
            refined_exp = self._run_experiment(
                node_id=node_id,
                code_result=refined_code,
                hyperparams=new_hyperparams,
                iteration=iteration,
                iteration_dir=iteration_dir
            )
            
            # Check if the refined experiment failed (execution error)
            exp_status = refined_exp.get("status", "failed")
            if exp_status != "success":
                error_msg = refined_exp.get("error") or refined_exp.get("message") or "Experiment failed"
                print(f"       ⚠ Step {step}: Experiment failed: {error_msg[:80]}...")
                print(f"       → Continuing refinement with error context...")

                # Add failed experiment to memory for context
                self.memory.add_experiment_to_node(node_id, refined_exp)

                # Stay in refinement mode but include error info for next iteration
                # The error will be passed via feedback_data in the next loop iteration
                # Store error context for next refinement step
                current_exp = {
                    **current_exp,
                    "last_error": error_msg,
                    "last_stderr_excerpt": refined_exp.get("execution", {}).get("stderr_excerpt", ""),
                }

                # Add to refinement history
                step_summary = refined_code.get("change_summary", "Config changes attempted")
                refinement_history.append({
                    "step": step,
                    "outcome": "failed",
                    "error": error_msg[:100],
                    "summary": step_summary
                })

                steps_without_improvement += 1
                refinement_steps = step
                if steps_without_improvement >= patience:
                    print(f"       Convergence reached (no improvement for {patience} steps).")
                    break
                continue  # Continue to next refinement step with error context
            
            new_accuracy = refined_exp.get("metrics", {}).get("accuracy", 0.0)
            improvement = new_accuracy - current_accuracy
            improvement_from_best = new_accuracy - best_accuracy
            
            print(f"       Step {step}: Acc {current_accuracy:.4f} -> {new_accuracy:.4f} "
                  f"(Delta: {improvement:+.4f}, vs Best: {improvement_from_best:+.4f})")
            
            # Add to memory
            self.memory.add_experiment_to_node(node_id, refined_exp)
            
            # Update best tracking
            if new_accuracy > best_accuracy:
                best_accuracy = new_accuracy
                best_exp = refined_exp
                steps_without_improvement = 0  # Reset patience counter
                print("       ✓ New best accuracy! Continuing refinement.")
            elif improvement > min_improvement_threshold:
                # Still making progress even if not best
                steps_without_improvement = 0
                print("       ✓ Progress made. Continuing refinement.")
            else:
                steps_without_improvement += 1
                print(f"       → Small/no improvement (patience: {patience - steps_without_improvement} steps left)")
            
            # Always update current state to allow exploring from new positions
            current_exp = refined_exp
            current_code = refined_code
            current_hyperparams = new_hyperparams
            current_accuracy = new_accuracy
            refinement_steps = step

            # Add to refinement history
            step_summary = refined_code.get("change_summary", "Config changes applied")
            refinement_history.append({
                "step": step,
                "outcome": "success",
                "accuracy": new_accuracy,
                "improvement": improvement,
                "summary": step_summary
            })
            
            # Check patience
            if steps_without_improvement >= patience:
                print(f"       Convergence reached (no improvement for {patience} steps).")
                break
        
        # Return the best experiment result, not necessarily the last one
        print(f"       Refinement complete. Best accuracy: {best_accuracy:.4f}")
        return best_exp, refinement_steps
    
    def _get_feedback(
        self,
        node_id: str,
        experiment_result: Dict,
        iteration: int,
        iteration_dir: Optional[Path] = None
    ) -> Dict:
        """Get feedback using feedback orchestrator.
        
        Args:
            node_id: ID of the node
            experiment_result: Experiment results dictionary
            iteration: Iteration number
            iteration_dir: Optional iteration directory (if not provided, derived from experiment)
            
        Returns:
            Feedback analysis dictionary
        """
        node = self.memory.get_node(node_id)
        if not node:
            return {}
        
        # Get iteration_dir from experiment execution if not provided
        if iteration_dir is None:
            execution = experiment_result.get("execution", {})
            stdout_log = execution.get("stdout_log")
            if stdout_log:
                iteration_dir = Path(stdout_log).parent
        
        input_data = {
            "idea": node.idea,
            "experiment_results": experiment_result,
            "iteration": iteration,
            "model_id": node_id,
            "iteration_dir": str(iteration_dir) if iteration_dir else None,
            "research_direction": getattr(self, "_current_research_direction", ""),
        }
        
        # Add hypothesis context for CausalAgent
        hypothesis_context = self._get_hypothesis_context_for_feedback(node_id)
        input_data.update(hypothesis_context)
        
        feedback = self.feedback_orchestrator.run(input_data, self.memory)
        self.memory.add_feedback_to_node(node_id, feedback)

        # Update causal memory based on feedback
        self._update_causal_memory_from_feedback(node_id, feedback)

        return feedback
    
    def _generate_evolutionary_summary(self) -> Dict[str, Any]:
        """Generate a summary of the evolutionary research process."""
        stats = self.memory.get_statistics()
        
        # Get best path (lineage)
        best_path = self.memory.export_best_path()
        
        summary = {
            "timestamp": datetime.now().isoformat(),
            "statistics": stats,
            "best_path": best_path,
            "tree_visualization": self.memory.visualize_tree()
        }
        
        # Add causal memory statistics
        if self.causal_memory is not None:
            cm_stats = self.causal_memory.get_statistics()
            summary["causal_memory"] = {
                "total_hypotheses": cm_stats["total_hypotheses"],
                "avg_confidence": cm_stats["avg_confidence"],
                "high_confidence_count": cm_stats["high_confidence_count"],
                "low_confidence_count": cm_stats["low_confidence_count"],
                "uncertain_count": cm_stats["uncertain_count"],
                "total_evidence_points": cm_stats["total_evidence_points"]
            }
        
        return summary
    
    def _print_summary(self, summary: Dict[str, Any]) -> None:
        """Print research summary."""
        stats = summary.get("statistics", {})
        
        print("RESEARCH SUMMARY")
        print("=" * 80)
        print(f"Total Nodes: {stats.get('total_nodes', 0)}")
        print(f"Max Generation: {stats.get('max_generation', 0)}")
        print(f"Total Experiments: {stats.get('total_experiments', 0)}")
        print()
        
        print("By Generation:")
        for gen, count in stats.get("by_generation", {}).items():
            print(f"  Generation {gen}: {count} ideas")
        print()
        
        print("By Status:")
        for status, count in stats.get("by_status", {}).items():
            print(f"  {status}: {count}")
        dup_count = stats.get("by_status", {}).get("duplicate", 0)
        if dup_count > 0:
            print(f"\n  ⊘ {dup_count} node(s) marked as DUPLICATE (rejected by IntraJudge)")
        print()

        print("Top 5 Performing Ideas:")
        for i, node_summary in enumerate(stats.get("best_nodes", [])[:5], 1):
            print(f"  {i}. {node_summary.get('title', 'Untitled')}")
            print(f"     Gen: {node_summary.get('generation', 0)}, "
                  f"Acc: {node_summary.get('best_accuracy', 0):.4f}, "
                  f"Score: {node_summary.get('selection_score', 0):.3f}")
        print()
        
        print("Best Evolutionary Path:")
        best_path = summary.get("best_path", [])
        for node_info in best_path:
            gen = node_info.get("generation", 0)
            title = node_info.get("idea", {}).get("title", "Untitled")
            acc = node_info.get("best_accuracy", 0)
            print(f"  Gen {gen}: {title} (Acc: {acc:.4f})")
            if gen < len(best_path) - 1:
                print(f"           ↓")
        print()
        
        # Print causal memory summary
        if "causal_memory" in summary:
            cm = summary["causal_memory"]
            print("Causal Memory Summary:")
            print(f"  Total Hypotheses: {cm.get('total_hypotheses', 0)}")
            print(f"  Avg Confidence: {cm.get('avg_confidence', 0):.3f}")
            print(f"  Confirmed: {cm.get('high_confidence_count', 0)}")
            print(f"  Refuted: {cm.get('low_confidence_count', 0)}")
            print(f"  Uncertain: {cm.get('uncertain_count', 0)}")
            print(f"  Evidence Points: {cm.get('total_evidence_points', 0)}")
            print()
        
        print("Full Tree Structure:")
        print(summary.get("tree_visualization", ""))

    def _get_node_workspace(self, node_id: str) -> Path:
        """Return the workspace directory for a specific node."""
        node_root = self.workspace_dir / "nodes" / node_id
        node_root.mkdir(parents=True, exist_ok=True)
        return node_root
    
    def _prepare_iteration_dir(self, node_id: str, iteration: int) -> Path:
        """Ensure iteration directory exists and return it."""
        node_root = self._get_node_workspace(node_id)
        iteration_dir = node_root / f"iter{iteration}"
        iteration_dir.mkdir(parents=True, exist_ok=True)
        return iteration_dir
    
    def _write_brainstormed_idea(
        self,
        target_dir: Path,
        idea: Dict[str, Any],
        iteration: int,
        identifier: Optional[str] = None,
        generation: Optional[int] = None
    ) -> Path:
        """Persist the brainstormed idea at node level (not in iteration folder).

        Supports both standard schema (summary, hypothesis) and hypothesis-aware
        schema (description, intuition, new_hypotheses).
        """
        idea_path = target_dir / "brainstormed_idea.txt"

        # Detect which schema is being used
        is_hypothesis_schema = "description" in idea or "intuition" in idea

        content_lines = [
            f"Iteration: {iteration}",
            f"Generation: {generation if generation is not None else 'N/A'}",
            f"Node ID: {identifier or 'N/A'}",
            f"Title: {idea.get('title', '')}",
        ]

        if is_hypothesis_schema:
            # Hypothesis-aware schema
            content_lines.extend([
                f"Description: {idea.get('description', '')}",
                f"Intuition: {idea.get('intuition', '')}",
                f"Novelty: {idea.get('novelty', '')}",
                f"Target Improvement: {idea.get('target_improvement', '')}",
            ])
            # Track fields already written
            written_keys = {
                "title", "description", "intuition", "novelty", "target_improvement"
            }
        else:
            # Standard schema
            content_lines.extend([
                f"Summary: {idea.get('summary', '')}",
                f"Hypothesis: {idea.get('hypothesis', '')}",
                f"Novelty: {idea.get('novelty', '')}",
                f"Target Improvement: {idea.get('target_improvement', '')}",
                f"Impact: {idea.get('impact', '')}",
                f"Next Steps: {idea.get('next_steps', '')}",
            ])
            written_keys = {
                "title", "summary", "hypothesis", "novelty",
                "target_improvement", "impact", "next_steps"
            }

        # Write remaining keys (architecture_spec, new_hypotheses, reasoning, etc.)
        additional_keys = sorted(
            key for key in idea.keys()
            if key not in written_keys
        )
        for key in additional_keys:
            value = idea.get(key)
            if value is None:
                continue
            formatted = json.dumps(value, indent=2) if isinstance(value, (dict, list)) else str(value)
            content_lines.append(f"{key}: {formatted}")

        idea_path.write_text("\n".join(content_lines))
        return idea_path
    
    def _save_feedback_json(self, node_id: str) -> None:
        """Save feedback from each agent to separate JSON files at node level.

        Creates files like:
        - quantitative_feedback.json
        - qualitative_feedback.json
        - causal_feedback.json
        - diagnostic_feedback.json
        - feedback_summary.json (metadata about all agents)
        """
        node = self.memory.get_node(node_id)
        if not node or not node.feedback:
            return
        
        node_workspace = self._get_node_workspace(node_id)
        
        # Collect all agent analyses across all feedback entries
        agent_feedbacks: Dict[str, List[Dict[str, Any]]] = {}
        
        for feedback_entry in node.feedback:
            analyses = feedback_entry.get("analyses", {})
            iteration = feedback_entry.get("iteration")
            mode = feedback_entry.get("mode", "unknown")
            status = feedback_entry.get("status", "unknown")
            model_id = feedback_entry.get("model_id")
            
            # Extract each agent's analysis
            for agent_name, agent_data in analyses.items():
                if agent_name not in agent_feedbacks:
                    agent_feedbacks[agent_name] = []
                
                # Add metadata to each agent entry
                agent_entry = {
                    "iteration": iteration,
                    "mode": mode,
                    "status": status,
                    "model_id": model_id,
                    "data": agent_data
                }
                agent_feedbacks[agent_name].append(agent_entry)
        
        # Save each agent's feedback to a separate file
        saved_files = []
        for agent_name, entries in agent_feedbacks.items():
            agent_file = node_workspace / f"{agent_name}_feedback.json"
            agent_file.write_text(json.dumps({
                "node_id": node_id,
                "agent": agent_name,
                "total_entries": len(entries),
                "feedback": entries
            }, indent=2))
            saved_files.append(agent_name)

    def _save_hypothesis_synthesis_json(self, node_id: str, result: Dict[str, Any]) -> None:
        """Save the Hypothesis Synthesis Agent output under the node directory."""
        node_workspace = self._get_node_workspace(node_id)
        output_file = node_workspace / "hypothesis_synthesis.json"

        save_data = {
            "node_id": node_id,
            "agent": "hypothesis_synthesis",
            "status": result.get("status", "unknown"),
            "hypothesis_updates": result.get("hypothesis_updates", []),
            "new_hypotheses": result.get("new_hypotheses", []),
            "implementation_notes": result.get("implementation_notes", []),
        }

        if result.get("status") == "error":
            save_data["error"] = result.get("error", "")

        output_file.write_text(json.dumps(save_data, indent=2))
        logging.info(f"Saved hypothesis synthesis output to {output_file}")

    def _save_node_scores(self, node_id: str) -> None:
        """Save hypothesis_availability scores for a node to a text file."""
        node = self.memory.get_node(node_id)
        if not node:
            return

        # Refresh hypothesis_availability scores for all nodes so relative
        # scores stay up-to-date as new nodes are added.
        self.memory.compute_hypothesis_availability_scores(
            causal_memory=self.causal_memory
        )
        node = self.memory.get_node(node_id)

        node_workspace = self._get_node_workspace(node_id)
        scores_file = node_workspace / "scores.txt"

        ha = getattr(node, '_ha_scores', None)
        if ha:
            scores_content = f"""Node Scores (hypothesis_availability)
======================================
Node ID: {node_id}
Generation: {node.generation}
Accuracy: {node.best_accuracy:.4f}
Quality: {ha['quality']:.3f}
Availability: {ha['availability']:.2f}{ha.get('child_penalty', '')}
Selection Score: {ha['score']:.3f}
Times Selected: {node.times_selected}
Updated: {datetime.now().isoformat()}
"""
        else:
            scores_content = f"""Node Scores (hypothesis_availability)
======================================
Node ID: {node_id}
Generation: {node.generation}
Accuracy: {node.best_accuracy:.4f}
Selection Score: {node.selection_score:.3f}
Times Selected: {node.times_selected}
Updated: {datetime.now().isoformat()}
"""

        scores_file.write_text(scores_content)

