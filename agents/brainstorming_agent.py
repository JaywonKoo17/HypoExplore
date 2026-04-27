"""Brainstorming Agent for generating research ideas."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.base_agent import BaseAgent, AgentConfig


def load_prompt_template(prompt_name: str) -> str:
    """Load a prompt template from the prompts directory.
    
    Args:
        prompt_name: Name of the prompt file (without .txt extension)
        
    Returns:
        Prompt template string
    """
    prompt_file = Path(__file__).parent.parent / "prompts" / f"{prompt_name}.txt"
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    return prompt_file.read_text()


class BrainstormingAgent(BaseAgent):
    """Agent that designs novel neural network architectures for CIFAR-10.
    
    For each architecture, it proposes:
    - Hypothesis about why the architecture will work
    - Novelty claims explaining what's innovative
    - Target improvements (accuracy, efficiency, etc.)
    
    Note: All architectures are evaluated using standardized metrics:
    accuracy, training time, and FLOPs.
    
    This agent generates architectures as follows:
    - "root" mode: Generate num_root_ideas root architectures (generation 0), one per LLM call
    - "evolve" mode: Generate one architecture evolved from a parent node (generation N+1)
    """
    
    def __init__(
        self,
        service,
        config: AgentConfig | None = None,
        workspace_dir: Optional[Path] = None,
        feedback_config: Optional[Dict[str, Any]] = None,
        prompt_config: Optional[Dict[str, str]] = None,
        search_config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(service, config)
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None
        self.feedback_config = feedback_config or {}

        # Curated papers grounding. Web-search mode is not shipped.
        self.search_config = search_config or {}
        self.curated_papers = self.search_config.get("_curated_papers", [])

        # Configurable prompt file names (without .txt extension).
        # The released pipeline always runs in batch root mode with curated
        # paper grounding and hypothesis-aware evolution, so we only ship the
        # four prompts that match those two modes.
        self.prompt_config = prompt_config or {}
        self.batch_root_system_prompt = self.prompt_config.get(
            "batch_root_system", "brainstorming_batch_root_system_prompt"
        )
        self.batch_root_user_prompt = self.prompt_config.get(
            "batch_root_user", "brainstorming_batch_root_user_prompt"
        )
        self.evolution_system_prompt = self.prompt_config.get(
            "evolution_system", "brainstorming_evolution_system_prompt"
        )
        self.evolution_user_prompt = self.prompt_config.get(
            "evolution_user", "brainstorming_evolution_user_prompt"
        )

    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Generate neural network architectures based on a research direction.

        Args:
            input_data: Should contain:
                - 'research_direction': Guidance on what type of architecture to explore
                - 'count': Number of architectures to generate (for root mode, num_root_ideas)
                - 'mode': 'root' or 'evolve' (default: 'root')
            memory: TreeMemory instance

        Returns:
            Dictionary with 'ideas', 'node_ids', 'mode', 'generation', and 'status'
        """
        research_direction = input_data.get("research_direction", "")
        count = input_data.get("count", 1)
        mode = input_data.get("mode", "root")
        output_dir_value = input_data.get("output_dir")
        output_dir = Path(output_dir_value) if output_dir_value else None

        rejected_duplicates = input_data.get("rejected_duplicates", [])

        if mode == "root":
            causal_memory = input_data.get("causal_memory", None)
            result = self._generate_root_ideas(
                research_direction, count, memory, causal_memory=causal_memory,
                rejected_duplicates=rejected_duplicates
            )
        elif mode == "evolve":
            parent_count = input_data.get("parent_count", 1)
            causal_memory = input_data.get("causal_memory", None)
            causal_memory_context = input_data.get("causal_memory_context", None)
            hypothesis_selection_strategy = input_data.get(
                "hypothesis_selection_strategy", "thompson_diverse"
            )
            specific_parent_id = input_data.get("specific_parent_id", None)
            result = self._evolve_ideas(
                research_direction, count, memory, parent_count,
                causal_memory=causal_memory,
                causal_memory_context=causal_memory_context,
                hypothesis_selection_strategy=hypothesis_selection_strategy,
                specific_parent_id=specific_parent_id,
                rejected_duplicates=rejected_duplicates
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        output_path = self._save_output(
            result=result,
            research_direction=research_direction,
            output_dir=output_dir
        )
        if output_path:
            result["output_path"] = str(output_path)
        
        return result
    
    def _generate_root_ideas(
        self,
        research_direction: str,
        count: int,
        memory: Any,
        causal_memory: Any = None,
        rejected_duplicates: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate ``count`` root ideas in a single batched LLM call.

        The released pipeline always runs with curated paper grounding and
        hypothesis-aware brainstorming, so we always use the curated batch
        root prompt and inject ``{curated_related_papers}`` + ``{count}``.
        """
        system_prompt = load_prompt_template(
            self.batch_root_system_prompt
        ).replace(
            "{curated_related_papers}", self._format_curated_papers_section()
        ).replace("{count}", str(count))
        user_prompt = self._build_batch_root_user_prompt(research_direction, count)

        # Append rejected duplicates context if available
        rejected_section = self._format_rejected_duplicates_section(rejected_duplicates)
        if rejected_section:
            user_prompt = user_prompt + "\n\n" + rejected_section

        self._save_prompts(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            prompt_type="batch_root",
            generation=0
        )

        ideas = self.service.brainstorm_research_ideas(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            model=self.config.model,
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            reasoning_effort=self.config.reasoning_effort,
            use_hypothesis_schema=True,
            include_related_papers=True,
        )

        if not ideas:
            print(f"Warning: Batch root generation returned no ideas")
            return {
                "ideas": [],
                "node_ids": [],
                "mode": "root",
                "batch_mode": True,
                "generation": 0,
                "status": "no_ideas"
            }

        if len(ideas) < count:
            print(f"Warning: Requested {count} ideas but only received {len(ideas)}")

        all_ideas: List[Dict[str, Any]] = []
        node_ids: List[str] = []
        for idea in ideas[:count]:
            all_ideas.append(idea)
            node_id = memory.add_root_idea(idea)
            node_ids.append(node_id)
            self._save_prompts_to_node(
                node_id=node_id,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                prompt_type="batch_root",
                generation=0
            )

        return {
            "ideas": all_ideas,
            "node_ids": node_ids,
            "mode": "root",
            "batch_mode": True,
            "generation": 0,
            "status": "success"
        }

    def _evolve_ideas(
        self,
        research_direction: str,
        count: int,
        memory: Any,
        parent_count: int,
        causal_memory: Any = None,
        causal_memory_context: Optional[str] = None,
        hypothesis_selection_strategy: Optional[str] = None,
        specific_parent_id: Optional[str] = None,
        rejected_duplicates: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Evolve architectures from promising parent nodes.

        Args:
            research_direction: Overall research direction
            count: Number of ideas to generate (total across all parents)
            memory: TreeMemory instance
            parent_count: Number of parent nodes to select and evolve from
            causal_memory: Optional CausalMemory for epistemic-based parent selection
            causal_memory_context: Optional formatted string from CausalMemory
                containing learned insights about why architectural patterns work
            hypothesis_selection_strategy: Strategy for selecting which hypotheses
                to show. Defaults to "thompson_diverse" (per-parent context
                computed dynamically).
            specific_parent_id: Optional specific parent node ID for targeted
                regeneration (e.g., after novelty gate rejection). Bypasses
                select_nodes_for_evolution.
            rejected_duplicates: Optional list of previously rejected duplicate idea
                summaries to include in the prompt so the LLM avoids similar ideas.

        Returns:
            Dictionary with evolved architectures and their node IDs
        """
        if specific_parent_id:
            parent_node = memory.get_node(specific_parent_id)
            parent_nodes = [parent_node] if parent_node else []
        else:
            parent_nodes = memory.select_nodes_for_evolution(
                count=parent_count,
                causal_memory=causal_memory,
            )
        
        if not parent_nodes:
            # No parents available, fall back to root generation
            return self._generate_root_ideas(research_direction, 1, memory)
        
        all_ideas = []
        all_node_ids = []
        
        # Calculate how many ideas to generate per parent
        # count is total ideas to generate (parent_count * children_per_parent from orchestrator)
        ideas_per_parent = count // parent_count if parent_count > 0 else 1
        
        # Use hypothesis-aware prompts when causal_memory is enabled (even if empty)
        has_causal_context = causal_memory is not None

        for parent_node in parent_nodes:
            # Compute per-parent hypothesis context using thompson_diverse selection.
            effective_causal_context = causal_memory_context
            if causal_memory is not None:
                ancestor_ids = memory.get_ancestor_ids(parent_node.node_id)
                # Sibling exclusion: gather tested_hypothesis_id from existing
                # children of this parent in the current generation
                exclude_ids: set = set()
                for cid in parent_node.children_ids:
                    child = memory.get_node(cid)
                    if child and child.tested_hypothesis_id:
                        exclude_ids.add(child.tested_hypothesis_id)
                effective_causal_context = causal_memory.compile_thompson_diverse_context(
                    ancestor_node_ids=ancestor_ids,
                    exclude_ids=exclude_ids if exclude_ids else None,
                )

            # Build hypothesis-aware curated evolution prompt.
            system_prompt = load_prompt_template(
                self.evolution_system_prompt
            ).replace("{curated_related_papers}", self._format_curated_papers_section())
            user_prompt = self._build_evolution_user_prompt(
                research_direction,
                parent_node,
                ideas_per_parent,
                memory,
                causal_memory_context=effective_causal_context,
                causal_memory=causal_memory
            )

            # Append rejected duplicates context if available
            rejected_section = self._format_rejected_duplicates_section(rejected_duplicates)
            if rejected_section:
                user_prompt = user_prompt + "\n\n" + rejected_section

            self._save_prompts(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                prompt_type="evolution",
                generation=parent_node.generation + 1,
                parent_id=parent_node.node_id
            )

            ideas = self.service.brainstorm_research_ideas(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=self.config.model,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                reasoning_effort=self.config.reasoning_effort,
                use_hypothesis_schema=True,
                is_evolution_mode=True,
                include_related_papers=True,
            )

            # Store as child nodes
            for idea in ideas:
                # Add evolution metadata to idea
                idea["parent_id"] = parent_node.node_id
                idea["parent_title"] = parent_node.idea.get("title", "")
                idea["evolution_type"] = "refinement"

                # Extract causal hypothesis tracking if present
                idea = self._extract_causal_tracking(idea)

                node_id = memory.add_child_idea(parent_node.node_id, idea)
                all_node_ids.append(node_id)

                # Also save prompts to node-level directory
                self._save_prompts_to_node(
                    node_id=node_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    prompt_type="evolution",
                    generation=parent_node.generation + 1,
                    parent_id=parent_node.node_id
                )

            all_ideas.extend(ideas)
        
        return {
            "ideas": all_ideas,
            "node_ids": all_node_ids,
            "mode": "evolve",
            "parent_ids": [n.node_id for n in parent_nodes],
            "generation": parent_nodes[0].generation + 1 if parent_nodes else 1,
            "status": "success"
        }
    
    def _build_batch_root_user_prompt(self, research_direction: str, count: int) -> str:
        """Build user prompt for hypothesis-aware batch root generation."""
        template = load_prompt_template(self.batch_root_user_prompt)
        return template.format(research_direction=research_direction, count=count)

    def _extract_causal_tracking(self, idea: Dict[str, Any]) -> Dict[str, Any]:
        """Extract causal hypothesis tracking fields from LLM response.
        
        Maps the optional causal_hypothesis_test field to IdeaNode-compatible fields.
        
        Args:
            idea: Parsed idea dictionary from LLM response
            
        Returns:
            Updated idea dictionary with extracted causal tracking fields
        """
        causal_test = idea.get("causal_hypothesis_test", {})
        
        if causal_test and isinstance(causal_test, dict):
            # Extract and map to IdeaNode compatible fields
            tests_existing = causal_test.get("tests_existing")
            proposes_new = causal_test.get("proposes_new_insight")
            prediction = causal_test.get("prediction")
            
            if tests_existing and tests_existing != "null":
                # Testing an existing hypothesis from causal memory
                idea["tested_hypothesis_id"] = tests_existing
            elif proposes_new and proposes_new != "null":
                # Proposing a new causal hypothesis
                idea["tested_hypothesis_id"] = "new"
                idea["new_hypothesis_text"] = proposes_new
            
            if prediction and isinstance(prediction, dict):
                idea["hypothesis_prediction"] = {
                    "if_supports": prediction.get("if_works", ""),
                    "if_contradicts": prediction.get("if_fails", "")
                }
        
        return idea

    def _format_curated_papers_section(self) -> str:
        """Format the curated papers list into a string for prompt injection.

        Returns:
            Formatted string listing curated papers with metadata.
        """
        if not self.curated_papers:
            return ""

        lines = []
        for i, paper in enumerate(self.curated_papers, 1):
            title = paper.get("title", "Untitled")
            year = paper.get("year", "")
            venue = paper.get("venue", "")
            url = paper.get("url", "")
            key_idea = paper.get("key_idea", "")
            tags = paper.get("tags", [])

            venue_year = f" ({venue} {year})" if venue and year else f" ({year})" if year else ""
            lines.append(f"{i}. {title}{venue_year}")
            if url:
                lines.append(f"   URL: {url}")
            if key_idea:
                lines.append(f"   Key idea: {key_idea}")
            if tags:
                lines.append(f"   Tags: {', '.join(tags)}")
            lines.append("")

        return "\n".join(lines)

    def _format_rejected_duplicates_section(
        self,
        rejected_duplicates: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Format previously rejected duplicate ideas into a prompt section.

        This tells the LLM what ideas were already rejected by the novelty judge
        so it can propose something fundamentally different.

        Args:
            rejected_duplicates: List of rejected idea summaries, each containing
                title, description, judge_reasoning, most_similar_to, shared_principles.

        Returns:
            Formatted string section, or empty string if no rejected duplicates.
        """
        if not rejected_duplicates:
            return ""

        lines = [
            "## Previously Rejected Ideas (Duplicate)",
            "The following ideas were rejected by the novelty judge as too similar "
            "to existing architectures. You MUST propose something fundamentally different.",
            ""
        ]

        for i, dup in enumerate(rejected_duplicates, 1):
            title = dup.get("title", "Untitled")
            description = dup.get("description", "")
            reasoning = dup.get("judge_reasoning", "")
            similar_to = dup.get("most_similar_to", "")
            shared = dup.get("shared_principles", "")

            lines.append(f"### Rejected Idea {i}: {title}")
            if description:
                lines.append(f"  Description: {description}")
            if reasoning:
                lines.append(f"  Rejected because: {reasoning}")
            if similar_to:
                lines.append(f"  Too similar to: {similar_to}")
            if shared:
                lines.append(f"  Shared principles to avoid: {shared}")
            lines.append("")

        lines.append(
            "IMPORTANT: Do NOT reuse the core mechanisms or principles listed above. "
            "Propose a genuinely novel architecture with different foundational ideas."
        )

        return "\n".join(lines)

    def _format_parent_architecture(self, parent_node: Any, causal_memory: Any = None) -> str:
        """Format parent architecture info from brainstorming output.

        Args:
            parent_node: Parent IdeaNode
            causal_memory: Optional CausalMemory for resolving hypothesis IDs to text

        Returns:
            Formatted string with all brainstorming output fields
        """
        idea = parent_node.idea
        lines = []

        # Basic fields
        lines.append(f"Title: {idea.get('title', 'N/A')}")
        lines.append(f"Description: {idea.get('description', idea.get('summary', 'N/A'))}")
        lines.append(f"Intuition: {idea.get('intuition', 'N/A')}")
        lines.append(f"Novelty: {idea.get('novelty', 'N/A')}")
        lines.append(f"Target Improvement: {idea.get('target_improvement', 'N/A')}")
        lines.append("")

        # Reasoning section (from new output schema - may not exist for old nodes)
        reasoning = idea.get('reasoning', {})
        if reasoning and isinstance(reasoning, dict):
            lines.append("Reasoning (design decisions):")
            lines.append(f"- Parent Analysis: {reasoning.get('parent_analysis', 'N/A')}")
            lines.append(f"- Failure Analysis: {reasoning.get('failure_analysis', 'N/A')}")
            lines.append(f"- Hypothesis Usage: {reasoning.get('hypothesis_usage', 'N/A')}")
            lines.append(f"- Proposed Changes: {reasoning.get('proposed_changes', 'N/A')}")
            lines.append("")

        # Architecture spec
        arch_spec = idea.get('architecture_spec', {})
        if arch_spec and isinstance(arch_spec, dict):
            lines.append("Architecture Spec:")
            lines.append(f"- Core Ideas: {arch_spec.get('core_ideas', 'N/A')}")

            core_blocks = arch_spec.get('core_blocks', [])
            if core_blocks:
                blocks_str = "; ".join(str(b) for b in core_blocks)
                lines.append(f"- Core Blocks: {blocks_str}")
            else:
                lines.append("- Core Blocks: N/A")

            lines.append(f"- Network Structure: {arch_spec.get('network_structure', 'N/A')}")

            tunable = arch_spec.get('tunable_aspects', [])
            if tunable:
                lines.append(f"- Tunable Aspects: {', '.join(str(t) for t in tunable)}")

            invariants = arch_spec.get('invariants', [])
            if invariants:
                lines.append(f"- Invariants: {', '.join(str(i) for i in invariants)}")
            lines.append("")

        # Related papers (from web search, if available)
        related_papers = idea.get('related_papers', [])
        if related_papers:
            lines.append("Related Papers:")
            for p in related_papers:
                if isinstance(p, dict):
                    title = p.get('title', 'Unknown')
                    year = p.get('year', '')
                    key_idea = p.get('key_idea', '')
                    difference = p.get('difference_from_proposal', '')
                    lines.append(f"  - {title} ({year})")
                    if key_idea:
                        lines.append(f"    Key idea: {key_idea}")
                    if difference:
                        lines.append(f"    Difference from parent: {difference}")
                else:
                    lines.append(f"  - {p}")
            lines.append("")

        # Hypothesis references — show IDs with full text for context
        existing_hyps = idea.get('existing_hypotheses', [])
        if existing_hyps:
            lines.append("Existing Hypotheses Being Tested:")
            for h in existing_hyps:
                hyp_id = h if isinstance(h, str) else h.get("hyp_id", str(h))
                hyp_text = ""
                if causal_memory:
                    hyp_obj = causal_memory.get_hypothesis(hyp_id)
                    if hyp_obj:
                        hyp_text = f' — "{hyp_obj.text}"'
                lines.append(f"  - [{hyp_id}]{hyp_text}")

        new_hyps = idea.get('new_hypotheses', [])
        new_hyp_ids = idea.get('new_hypothesis_ids', [])
        if new_hyps:
            lines.append("New Hypotheses Proposed by This Architecture:")
            for i, h in enumerate(new_hyps):
                text = h.get('text', str(h)) if isinstance(h, dict) else str(h)
                hyp_id = new_hyp_ids[i] if i < len(new_hyp_ids) else "unregistered"
                lines.append(f'  - [{hyp_id}] "{text}"')

        return "\n".join(lines)

    def _format_parent_performance(self, parent_node: Any) -> str:
        """Format parent performance metrics.

        Args:
            parent_node: Parent IdeaNode

        Returns:
            Formatted string with accuracy, training time, and novelty score
        """
        lines = []

        if parent_node.best_accuracy > 0:
            lines.append(f"Accuracy: {parent_node.best_accuracy:.4f}")
        else:
            lines.append("Accuracy: N/A (not yet evaluated)")

        # Training time
        best_training_time = getattr(parent_node, 'best_training_time', None)
        if best_training_time is not None:
            lines.append(f"Training Time: {best_training_time:.1f}s")
        else:
            lines.append("Training Time: N/A")

        # Hypothesis testing result
        tested_hyp_id = getattr(parent_node, 'tested_hypothesis_id', None)
        if tested_hyp_id:
            lines.append(f"Tested Hypothesis: {tested_hyp_id}")
            evidence_type = getattr(parent_node, 'hypothesis_evidence_type', None)
            evidence_strength = getattr(parent_node, 'hypothesis_evidence_strength', None)
            if evidence_type:
                lines.append(f"Hypothesis Result: {evidence_type} (strength: {evidence_strength:.2f})")
            else:
                lines.append("Hypothesis Result: Not yet evaluated")
        else:
            lines.append("Tested Hypothesis: None")

        return "\n".join(lines)

    def _format_feedback_summary(
        self,
        parent_node: Any,
        causal_memory: Any = None
    ) -> str:
        """Format feedback summary from all feedback agents.

        Includes reasoning, actionable_feedback, hypothesis_updates, and new_hypotheses
        from each feedback agent.

        Args:
            parent_node: Parent IdeaNode
            causal_memory: Optional CausalMemory for fetching current hypothesis strength

        Returns:
            Formatted string with all feedback agent outputs
        """
        if not parent_node.feedback:
            return "No feedback available."

        latest_feedback = parent_node.feedback[-1]
        analyses = latest_feedback.get("analyses", {})

        lines = []

        # Define agents to process
        agent_names = ["quantitative", "qualitative", "causal", "diagnostic"]
        agent_display = {
            "quantitative": "Quantitative Agent",
            "qualitative": "Qualitative Agent",
            "causal": "Causal Agent",
            "diagnostic": "Diagnostic Agent",
        }

        for agent_name in agent_names:
            analysis = analyses.get(agent_name, {})
            if not analysis or not isinstance(analysis, dict):
                continue

            # Skip if agent didn't run successfully
            if analysis.get("status") != "success":
                continue

            lines.append(f"## {agent_display.get(agent_name, agent_name)}:")

            # Get reasoning and actionable_feedback from llm_analysis or top-level
            llm_analysis = analysis.get("llm_analysis", {})

            reasoning = analysis.get("reasoning") or llm_analysis.get("reasoning", "N/A")
            lines.append(f"Reasoning: {reasoning}")

            actionable_fb = analysis.get("actionable_feedback") or llm_analysis.get("actionable_feedback", "N/A")
            lines.append(f"Actionable Feedback: {actionable_fb}")

            # Hypothesis updates
            hyp_updates = analysis.get("hypothesis_updates", []) or llm_analysis.get("hypothesis_updates", [])
            if hyp_updates:
                lines.append("Hypothesis Updates:")
                for update in hyp_updates:
                    if not isinstance(update, dict):
                        continue
                    hyp_id = update.get("hyp_id", "unknown")
                    evidence_type = update.get("evidence_type", "neutral")
                    strength = update.get("strength", 0.5)
                    update_reasoning = update.get("reasoning", "")

                    # Resolve hypothesis text and current strength from causal_memory
                    hyp_text = ""
                    current_strength = "N/A"
                    if causal_memory and hyp_id != "unknown":
                        hyp = causal_memory.get_hypothesis(hyp_id)
                        if hyp:
                            current_strength = f"{hyp.confidence:.2f}"
                            hyp_text = f' "{hyp.text}"'

                    lines.append(f"  - [{hyp_id}]{hyp_text} → {evidence_type} (evidence_strength: {strength:.2f}) | current_strength: {current_strength}")
                    if update_reasoning:
                        lines.append(f"    Reasoning: {update_reasoning}")

            # New hypotheses
            new_hyps = analysis.get("new_hypotheses", []) or llm_analysis.get("new_hypotheses", [])
            if new_hyps:
                lines.append("New Hypotheses:")
                for hyp in new_hyps:
                    if not isinstance(hyp, dict):
                        continue
                    text = hyp.get("text", "")
                    init_conf = hyp.get("initial_confidence", 0.5)
                    hyp_reasoning = hyp.get("reasoning", "")

                    lines.append(f"  - \"{text}\" (initial confidence: {init_conf:.2f})")
                    if hyp_reasoning:
                        lines.append(f"    Reasoning: {hyp_reasoning}")

            lines.append("")

        return "\n".join(lines) if lines else "No feedback available."

    def _build_evolution_user_prompt(
        self,
        research_direction: str,
        parent_node: Any,
        count: int,
        memory: Any,
        causal_memory_context: Optional[str] = None,
        causal_memory: Any = None
    ) -> str:
        """Build hypothesis-aware user prompt for evolving ideas from a parent."""
        template = load_prompt_template(self.evolution_user_prompt)
        hypothesis_memory = (causal_memory_context or "").strip()
        format_kwargs = {
            "research_direction": research_direction,
            "parent_architecture": self._format_parent_architecture(parent_node, causal_memory),
            "parent_performance": self._format_parent_performance(parent_node),
            "feedback_summary": self._format_feedback_summary(parent_node, causal_memory),
            "hypothesis_memory": hypothesis_memory,
        }
        return template.format(**format_kwargs)
    
    def _save_output(
        self,
        result: Dict[str, Any],
        research_direction: str,
        output_dir: Optional[Path]
    ) -> Optional[Path]:
        """Persist brainstorming result to a text file.
        
        Only saves if output_dir is explicitly provided (should be node/iteration directory).
        No longer saves to top-level brainstorming_outputs directory.
        """
        if not output_dir:
            return None
        
        target_dir = Path(output_dir)
        
        target_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_direction = self._sanitize_for_filename(research_direction) or "research"
        filename = f"{timestamp}_{result.get('mode', 'root')}_{safe_direction}.txt"
        file_path = target_dir / filename
        
        lines: List[str] = [
            f"Timestamp: {timestamp}",
            f"Mode: {result.get('mode', '')}",
            f"Generation: {result.get('generation', '')}",
            f"Research Direction: {research_direction}",
            ""
        ]
        
        ideas = result.get("ideas", [])
        if ideas:
            lines.append("Ideas:")
            for idx, idea in enumerate(ideas, 1):
                lines.append(f"--- Idea {idx} ---")
                lines.append(json.dumps(idea, indent=2))
                lines.append("")
        else:
            lines.append("Ideas: None")
        
        file_path.write_text("\n".join(lines))
        return file_path
    
    @staticmethod
    def _sanitize_for_filename(value: str) -> str:
        """Create a filesystem-safe fragment from an arbitrary string."""
        safe = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in value.strip()
        )
        safe = safe.strip("_")
        return safe[:50]
    
    def _save_prompts(
        self,
        system_prompt: str,
        user_prompt: str,
        prompt_type: str,
        generation: int,
        parent_id: Optional[str] = None
    ) -> Optional[Path]:
        """Save the system and user prompts to the workspace.
        
        Args:
            system_prompt: The system prompt that was used
            user_prompt: The user prompt that was used
            prompt_type: Type of prompt (e.g., 'root', 'evolution', 'auto_evolution')
            generation: Generation number
            parent_id: Parent node ID (for evolution prompts)
            
        Returns:
            Path to the saved prompt file, or None if workspace not configured
        """
        if not self.workspace_dir:
            return None
        
        # Create prompts directory in workspace
        prompts_dir = self.workspace_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if parent_id:
            filename = f"{timestamp}_{prompt_type}_gen{generation}_parent{parent_id[:8]}.txt"
        else:
            filename = f"{timestamp}_{prompt_type}_gen{generation}.txt"
        
        prompt_file = prompts_dir / filename
        
        # Format the content
        content_parts = [
            "=" * 80,
            "BRAINSTORMING AGENT PROMPTS",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Prompt Type: {prompt_type}",
            f"Generation: {generation}",
        ]
        
        if parent_id:
            content_parts.append(f"Parent ID: {parent_id}")
        
        content_parts.extend([
            "=" * 80,
            "",
            "SYSTEM PROMPT:",
            "-" * 80,
            system_prompt,
            "",
            "=" * 80,
            "",
            "USER PROMPT:",
            "-" * 80,
            user_prompt,
            "",
            "=" * 80,
        ])
        
        prompt_file.write_text("\n".join(content_parts))
        return prompt_file

    def _save_prompts_to_node(
        self,
        node_id: str,
        system_prompt: str,
        user_prompt: str,
        prompt_type: str,
        generation: int,
        parent_id: Optional[str] = None
    ) -> Optional[Path]:
        """Save prompts to the node-level prompts_used directory.

        Args:
            node_id: ID of the node to save prompts for
            system_prompt: The system prompt that was used
            user_prompt: The user prompt that was used
            prompt_type: Type of prompt (e.g., 'root', 'evolution', 'auto_evolution')
            generation: Generation number
            parent_id: Parent node ID (for evolution prompts)

        Returns:
            Path to the saved prompt file, or None if workspace not configured
        """
        if not self.workspace_dir:
            return None

        # Create prompts_used directory under node
        node_dir = self.workspace_dir / "nodes" / node_id
        prompts_dir = node_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)

        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename_parts = [timestamp, f"brainstorming_{prompt_type}", f"gen{generation}"]
        if parent_id:
            filename_parts.append(f"parent{parent_id[:8]}")
        filename = "_".join(filename_parts) + ".txt"

        prompt_file = prompts_dir / filename

        # Format the content
        content_parts = [
            "=" * 80,
            "BRAINSTORMING AGENT PROMPTS",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Node ID: {node_id}",
            f"Prompt Type: {prompt_type}",
            f"Generation: {generation}",
        ]

        if parent_id:
            content_parts.append(f"Parent ID: {parent_id}")

        content_parts.extend([
            "=" * 80,
            "",
            "SYSTEM PROMPT:",
            "-" * 80,
            system_prompt,
            "",
            "=" * 80,
            "",
            "USER PROMPT:",
            "-" * 80,
            user_prompt,
            "",
            "=" * 80,
        ])

        prompt_file.write_text("\n".join(content_parts))
        return prompt_file

