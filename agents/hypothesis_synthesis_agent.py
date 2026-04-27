"""Hypothesis Synthesis Agent for consolidating multi-agent feedback into deduplicated hypothesis updates."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.base_agent import BaseAgent, AgentConfig


logger = logging.getLogger(__name__)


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


class HypothesisSynthesisAgent(BaseAgent):
    """Agent that synthesizes multi-agent feedback into deduplicated hypothesis updates.

    Replaces per-agent MemoryAgent calls with a single LLM call that:
    1. Deduplicates hypothesis updates from multiple feedback agents
    2. Merges overlapping new hypothesis proposals
    3. Checks new hypotheses against all existing hypotheses in memory
    4. Limits new hypotheses to max 2 per node
    5. Passes through implementation_notes from diagnostic agent
    """

    def __init__(
        self,
        service,
        config: AgentConfig | None = None,
        prompt_config: Optional[Dict[str, str]] = None,
        workspace_dir: Optional[Path] = None,
        max_new_hypotheses: int = 2,
    ):
        """Initialize the HypothesisSynthesisAgent.

        Args:
            service: The text generation service (e.g., OpenAIService)
            config: Configuration for the agent (model, temperature, etc.)
            prompt_config: Optional custom prompt file names (system, user keys)
            workspace_dir: Optional workspace directory for saving prompts
            max_new_hypotheses: Maximum new hypotheses per synthesis (default 2)
        """
        super().__init__(service, config)

        self.max_new_hypotheses = max_new_hypotheses
        self.prompt_config = prompt_config or {}
        self.system_prompt_name = self.prompt_config.get(
            "system", "hypothesis_synthesis_system_prompt"
        )
        self.user_prompt_name = self.prompt_config.get(
            "user", "hypothesis_synthesis_user_prompt"
        )
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None

    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Synthesize multi-agent feedback into deduplicated hypothesis updates.

        Args:
            input_data: Should contain:
                - 'node_id': ID of the node that was evaluated
                - 'experiment_status': 'success', 'timeout', or 'failed'
                - 'experiment_metrics': Dict of experiment results
                - 'feedback_outputs': Dict of per-agent feedback outputs
                - 'existing_hypotheses': Formatted string of all hypotheses
            memory: CausalMemory instance (for interface consistency)

        Returns:
            Dictionary with:
                - 'hypothesis_updates': List of synthesized evidence updates
                - 'new_hypotheses': List of new deduplicated hypotheses (max 2)
                - 'implementation_notes': List of implementation notes (from diagnostic)
                - 'status': 'success' or 'error'
        """
        node_id = input_data.get("node_id", "unknown")
        feedback_outputs = input_data.get("feedback_outputs", {})

        if not feedback_outputs:
            return {
                "hypothesis_updates": [],
                "new_hypotheses": [],
                "implementation_notes": [],
                "status": "success"
            }

        # Build prompts
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(input_data)

        # Save prompts for debugging
        self._save_prompts(system_prompt, user_prompt, node_id)

        try:
            response = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=self.config.model,
                temperature=self.config.temperature or 0.3,
                max_output_tokens=self.config.max_output_tokens,
                reasoning_effort=self.config.reasoning_effort,
            )

            result = self._parse_response(response)
            result["status"] = "success"
            result["raw_response"] = response

            n_updates = len(result.get("hypothesis_updates", []))
            n_new = len(result.get("new_hypotheses", []))
            n_impl = len(result.get("implementation_notes", []))
            logger.info(
                f"HypothesisSynthesis for {node_id}: "
                f"{n_updates} updates, {n_new} new hypotheses, "
                f"{n_impl} implementation notes"
            )
            print(f"  [HypothesisSynthesis] Synthesized: {n_updates} updates, {n_new} new hypotheses, {n_impl} impl notes")

            return result

        except Exception as e:
            logger.error(f"HypothesisSynthesisAgent error: {e}")
            return {
                "hypothesis_updates": [],
                "new_hypotheses": [],
                "implementation_notes": [],
                "status": "error",
                "error": str(e)
            }

    def _build_system_prompt(self) -> str:
        """Build the system prompt."""
        return load_prompt_template(self.system_prompt_name)

    def _build_user_prompt(self, input_data: Dict[str, Any]) -> str:
        """Build the user prompt with all feedback data."""
        template = load_prompt_template(self.user_prompt_name)
        return template.format(
            node_id=input_data.get("node_id", "unknown"),
            experiment_status=input_data.get("experiment_status", "unknown"),
            experiment_metrics=self._format_metrics(
                input_data.get("experiment_metrics", {})
            ),
            feedback_outputs=self._format_feedback_outputs(
                input_data.get("feedback_outputs", {})
            ),
            existing_hypotheses=input_data.get(
                "existing_hypotheses", "No existing hypotheses."
            )
        )

    def _format_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format experiment metrics for the prompt."""
        if not metrics:
            return "No metrics available."

        lines = []
        for key, value in metrics.items():
            if isinstance(value, float):
                lines.append(f"- {key}: {value:.4f}")
            else:
                lines.append(f"- {key}: {value}")
        return "\n".join(lines) if lines else "No metrics available."

    def _format_feedback_outputs(self, feedback_outputs: Dict[str, Any]) -> str:
        """Format all feedback agent outputs for the prompt.

        Extracts hypothesis_updates, new_hypotheses, and reasoning from each agent.
        """
        if not feedback_outputs:
            return "No feedback outputs."

        sections = []
        for agent_name, output in feedback_outputs.items():
            if not isinstance(output, dict):
                continue

            lines = [f"### {agent_name.upper()}"]

            # Add reasoning
            reasoning = output.get("reasoning", "")
            if reasoning:
                lines.append(f"Reasoning: {reasoning}")

            # Add hypothesis updates
            updates = output.get("hypothesis_updates", output.get("evidence_updates", []))
            if updates:
                lines.append("Hypothesis Updates:")
                for u in updates:
                    hyp_id = u.get("hyp_id", "?")
                    etype = u.get("evidence_type", "?")
                    strength = u.get("strength", 0.5)
                    ureason = u.get("reasoning", "")
                    lines.append(f"  - {hyp_id}: {etype} (strength={strength:.2f}) — {ureason}")

            # Add new hypotheses
            new_hyps = output.get("new_hypotheses", [])
            if new_hyps:
                lines.append("New Hypothesis Candidates:")
                for nh in new_hyps:
                    text = nh.get("text", "")
                    tags = nh.get("tags", [])
                    nreason = nh.get("reasoning", "")
                    lines.append(f"  - \"{text}\"")
                    if tags:
                        lines.append(f"    Tags: {tags}")
                    if nreason:
                        lines.append(f"    Reasoning: {nreason}")

            # Add implementation notes (from diagnostic)
            impl_notes = output.get("implementation_notes", [])
            if impl_notes:
                lines.append("Implementation Notes:")
                for note in impl_notes:
                    hyp_id = note.get("hyp_id", "?")
                    failure = note.get("common_failure", "")
                    practice = note.get("recommended_practice", "")
                    lines.append(f"  - {hyp_id}: failure={failure}, practice={practice}")

            sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else "No feedback outputs."

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse the LLM response to extract synthesized outputs.

        Args:
            response: Raw LLM response

        Returns:
            Parsed result dict with hypothesis_updates, new_hypotheses, implementation_notes
        """
        # Try to extract JSON from response
        json_match = re.search(r'\{[\s\S]*\}', response)

        if json_match:
            try:
                parsed = json.loads(json_match.group())

                # Validate hypothesis_updates
                updates = parsed.get("hypothesis_updates", [])
                if not isinstance(updates, list):
                    updates = []
                validated_updates = []
                for u in updates:
                    if isinstance(u, dict) and u.get("hyp_id"):
                        validated_updates.append({
                            "hyp_id": u["hyp_id"],
                            "evidence_type": u.get("evidence_type", "neutral"),
                            "strength": max(0.0, min(1.0, float(u.get("strength", 0.5)))),
                            "reasoning": u.get("reasoning", "")
                        })

                # Validate new_hypotheses (max 2)
                new_hyps = parsed.get("new_hypotheses", [])
                if not isinstance(new_hyps, list):
                    new_hyps = []
                validated_new = []
                for nh in new_hyps[:self.max_new_hypotheses]:
                    if isinstance(nh, dict) and nh.get("text"):
                        validated_new.append({
                            "text": nh["text"],
                            "scope": nh.get("scope", ""),
                            "prediction": nh.get("prediction", ""),
                            "falsification_criteria": nh.get("falsification_criteria", ""),
                            "tags": nh.get("tags", []),
                            "initial_confidence": max(0.0, min(1.0, float(nh.get("initial_confidence", 0.5)))),
                            "reasoning": nh.get("reasoning", ""),
                            "connected_hypotheses": nh.get("connected_hypotheses", [])
                        })

                # Validate implementation_notes
                impl_notes = parsed.get("implementation_notes", [])
                if not isinstance(impl_notes, list):
                    impl_notes = []
                validated_impl = []
                for note in impl_notes:
                    if isinstance(note, dict) and note.get("hyp_id"):
                        validated_impl.append({
                            "hyp_id": note["hyp_id"],
                            "common_failure": note.get("common_failure", {}),
                            "recommended_practice": note.get("recommended_practice", "")
                        })

                return {
                    "hypothesis_updates": validated_updates,
                    "new_hypotheses": validated_new,
                    "implementation_notes": validated_impl
                }

            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON from synthesis response")

        # Fallback: return empty
        logger.warning("Could not parse synthesis response, returning empty result")
        return {
            "hypothesis_updates": [],
            "new_hypotheses": [],
            "implementation_notes": []
        }

    def _save_prompts(
        self,
        system_prompt: str,
        user_prompt: str,
        node_id: str = "unknown"
    ) -> Optional[Path]:
        """Save prompts to the workspace-level prompts_used directory."""
        if not self.workspace_dir:
            return None

        prompts_dir = self.workspace_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{timestamp}_hypothesis_synthesis_{node_id[:8] if node_id != 'unknown' else 'unknown'}.txt"

        prompt_file = prompts_dir / filename

        content_parts = [
            "=" * 80,
            "HYPOTHESIS SYNTHESIS AGENT PROMPTS",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Node ID: {node_id}",
            f"Model: {self.config.model if self.config else 'default'}",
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
        ]

        prompt_file.write_text("\n".join(content_parts))
        return prompt_file
