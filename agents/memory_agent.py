"""Memory Agent for intelligent hypothesis deduplication and connection."""

from __future__ import annotations

import json
import logging
import re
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


class MemoryAgent(BaseAgent):
    """Agent that decides whether to create new hypotheses or merge with existing ones.

    This agent replaces automatic semantic similarity-based deduplication with
    LLM-powered decision making. It receives a new hypothesis and the top-k
    similar existing hypotheses, then decides:

    1. Whether to create a new hypothesis or merge with an existing one
    2. Which existing hypothesis to merge with (if merging)
    3. Which related hypotheses should be connected (even if not duplicates)

    This provides more nuanced deduplication than pure embedding similarity,
    as the LLM can understand semantic differences that embeddings might miss.
    """

    def __init__(
        self,
        service,
        config: AgentConfig | None = None,
        prompt_config: Optional[Dict[str, str]] = None,
        workspace_dir: Optional[Path] = None
    ):
        """Initialize the MemoryAgent.

        Args:
            service: The text generation service (e.g., OpenAIService)
            config: Configuration for the agent (model, temperature, etc.)
            prompt_config: Optional custom prompt file names
            workspace_dir: Optional workspace directory for saving prompts
        """
        super().__init__(service, config)

        # Configurable prompt file names (without .txt extension)
        self.prompt_config = prompt_config or {}
        self.system_prompt_name = self.prompt_config.get(
            "system", "memory_agent_system_prompt"
        )
        self.user_prompt_name = self.prompt_config.get(
            "user", "memory_agent_user_prompt"
        )
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None

    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Decide whether to create a new hypothesis or merge with existing.

        Args:
            input_data: Should contain:
                - 'new_hypothesis': Dict with 'text', 'tags', 'source_node',
                                   'initial_confidence', 'initial_evidence', 'created_by'
                - 'similar_hypotheses': List of top-k similar existing hypotheses
                                       Each is a dict with 'id', 'text', 'confidence',
                                       'tags', 'evidence_count', 'similarity_score'
            memory: CausalMemory instance (not used directly, passed for interface consistency)

        Returns:
            Dictionary with:
                - 'decision': 'create_new' or 'merge'
                - 'merge_with': hypothesis ID if decision is 'merge', None otherwise
                - 'connect_to': List of hypothesis IDs to connect (related but not duplicates)
                - 'reasoning': Explanation of the decision
                - 'status': 'success' or 'error'
        """
        new_hypothesis = input_data.get("new_hypothesis", {})
        similar_hypotheses = input_data.get("similar_hypotheses", [])

        if not new_hypothesis.get("text"):
            return {
                "decision": "create_new",
                "merge_with": None,
                "connect_to": [],
                "reasoning": "No hypothesis text provided",
                "status": "error"
            }

        # If no similar hypotheses, always create new
        if not similar_hypotheses:
            return {
                "decision": "create_new",
                "merge_with": None,
                "connect_to": [],
                "reasoning": "No similar existing hypotheses found",
                "status": "success"
            }

        # Build prompts and call LLM
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(new_hypothesis, similar_hypotheses)

        # Save prompts for debugging and audit
        source_node = new_hypothesis.get("source_node", "unknown")
        self._save_prompts(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            source_node=source_node
        )

        try:
            response = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=self.config.model,
                temperature=self.config.temperature or 0.3,
                max_output_tokens=self.config.max_output_tokens,
                reasoning_effort=self.config.reasoning_effort,
            )

            # Parse the decision from response
            result = self._parse_decision(response, similar_hypotheses)
            result["status"] = "success"
            result["raw_response"] = response
            result["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt
            }

            decision = result['decision']
            merge_with = result.get('merge_with')
            connect_to = result.get('connect_to', [])
            merge_info = f" (merge with {merge_with})" if merge_with else ""
            connect_info = f", connect to {connect_to}" if connect_to else ""
            logger.info(f"MemoryAgent decision: {decision}{merge_info}{connect_info}")

            return result

        except Exception as e:
            logger.error(f"MemoryAgent error: {e}")
            return {
                "decision": "create_new",
                "merge_with": None,
                "connect_to": [],
                "reasoning": f"Error during decision: {str(e)}",
                "status": "error"
            }

    def _build_system_prompt(self) -> str:
        """Build the system prompt for the MemoryAgent."""
        return load_prompt_template(self.system_prompt_name)

    def _build_user_prompt(
        self,
        new_hypothesis: Dict[str, Any],
        similar_hypotheses: List[Dict[str, Any]]
    ) -> str:
        """Build the user prompt with the new and existing hypotheses."""
        template = load_prompt_template(self.user_prompt_name)
        return template.format(
            new_hypothesis_text=new_hypothesis.get("text", ""),
            new_hypothesis_tags=", ".join(new_hypothesis.get("tags", [])) or "None",
            new_hypothesis_source=new_hypothesis.get("source_node", "unknown"),
            new_hypothesis_created_by=new_hypothesis.get("created_by", "unknown"),
            similar_hypotheses_formatted=self._format_similar_hypotheses(similar_hypotheses)
        )

    def _format_similar_hypotheses(self, hypotheses: List[Dict[str, Any]]) -> str:
        """Format the list of similar hypotheses for the prompt.

        Args:
            hypotheses: List of similar hypothesis dicts

        Returns:
            Formatted string for prompt inclusion
        """
        if not hypotheses:
            return "No similar hypotheses found."

        lines = []
        for i, hyp in enumerate(hypotheses, 1):
            lines.append(f"### Candidate {i}: {hyp.get('id', 'unknown')}")
            lines.append(f"- **Text**: \"{hyp.get('text', '')}\"")
            lines.append(f"- **Confidence**: {hyp.get('confidence', 0.5):.2f}")
            lines.append(f"- **Tags**: {', '.join(hyp.get('tags', [])) or 'None'}")
            lines.append(f"- **Evidence count**: {hyp.get('evidence_count', 0)}")
            lines.append(f"- **Similarity score**: {hyp.get('similarity_score', 0.0):.3f}")
            lines.append("")

        return "\n".join(lines)

    def _parse_decision(
        self,
        response: str,
        similar_hypotheses: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Parse the LLM response to extract the decision.

        Args:
            response: Raw LLM response
            similar_hypotheses: List of similar hypotheses (for ID validation)

        Returns:
            Parsed decision dict
        """
        # Try to extract JSON from response
        json_match = re.search(r'\{[\s\S]*\}', response)

        if json_match:
            try:
                parsed = json.loads(json_match.group())

                # Validate and normalize the decision
                decision = parsed.get("decision", "create_new").lower()
                if decision not in ["create_new", "merge", "reject"]:
                    decision = "create_new"

                merge_with = None
                if decision == "merge":
                    merge_with = parsed.get("merge_with")
                    # Validate that merge_with is a valid hypothesis ID
                    valid_ids = {h.get("id") for h in similar_hypotheses}
                    if merge_with not in valid_ids:
                        logger.warning(
                            f"Invalid merge_with ID '{merge_with}', falling back to create_new"
                        )
                        decision = "create_new"
                        merge_with = None

                # Parse connect_to list
                connect_to = parsed.get("connect_to", [])
                if isinstance(connect_to, str):
                    connect_to = [connect_to] if connect_to else []
                elif not isinstance(connect_to, list):
                    connect_to = []

                # Filter out invalid IDs and the merge target
                valid_ids = {h.get("id") for h in similar_hypotheses}
                connect_to = [
                    cid for cid in connect_to
                    if cid in valid_ids and cid != merge_with
                ]

                reasoning = parsed.get("reasoning", "No reasoning provided")

                return {
                    "decision": decision,
                    "merge_with": merge_with,
                    "connect_to": connect_to,
                    "quality_issues": parsed.get("quality_issues", []),
                    "reasoning": reasoning
                }

            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON from response, using defaults")

        # Fallback: try to extract decision from text
        response_lower = response.lower()

        if "merge" in response_lower and "create" not in response_lower:
            # Try to find hypothesis ID to merge with
            for hyp in similar_hypotheses:
                hyp_id = hyp.get("id", "")
                if hyp_id and hyp_id in response:
                    return {
                        "decision": "merge",
                        "merge_with": hyp_id,
                        "connect_to": [],
                        "reasoning": "Extracted from text response"
                    }

        # Default to create_new
        return {
            "decision": "create_new",
            "merge_with": None,
            "connect_to": [],
            "reasoning": "Could not parse decision, defaulting to create_new"
        }

    def _save_prompts(
        self,
        system_prompt: str,
        user_prompt: str,
        source_node: str = "unknown"
    ) -> Optional[Path]:
        """Save prompts to the workspace-level prompts_used directory.

        Args:
            system_prompt: The system prompt that was used
            user_prompt: The user prompt that was used
            source_node: The source node ID for reference

        Returns:
            Path to the saved prompt file, or None if workspace not configured
        """
        if not self.workspace_dir:
            return None

        from datetime import datetime

        # Create prompts_used directory in workspace
        prompts_dir = self.workspace_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)

        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{timestamp}_memory_agent_{source_node[:8] if source_node != 'unknown' else 'unknown'}.txt"

        prompt_file = prompts_dir / filename

        # Format the content
        content_parts = [
            "=" * 80,
            "MEMORY AGENT PROMPTS",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Source Node: {source_node}",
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
