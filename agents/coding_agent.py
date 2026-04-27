"""Coding Agent for implementing research models."""

from __future__ import annotations

from typing import Any, Dict, Optional
import re
from pathlib import Path

from agents.base_agent import BaseAgent


class CodingAgent(BaseAgent):
    """Agent that implements the model based on research ideas.
    
    Efficiency is a key consideration. This agent runs ~4 times per idea.
    """
    
    def __init__(self, service, config=None, workspace_dir: Path = None, prompt_config: dict = None):
        """Initialize coding agent.
        
        Args:
            service: Text generation service (e.g., OpenAIService)
            config: Agent configuration
            workspace_dir: Directory for saving generated code
            prompt_config: Optional dict with prompt file names (without .txt)
                Keys: initial, fix_system, fix_user, refine_system, refine_user
        """
        super().__init__(service, config)
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None
        
        # Configurable prompt file names (without .txt extension)
        self.prompt_config = prompt_config or {}
        self.initial_system_prompt = self.prompt_config.get("system", None)  # Initial/default system prompt; None = use built-in
        self.initial_prompt = self.prompt_config.get("initial", "coding_agent_prompt")
        self.fix_system_prompt = self.prompt_config.get("fix_system", "coding_agent_fix_system_prompt")
        self.fix_user_prompt = self.prompt_config.get("fix_user", "coding_agent_fix_prompt")
        self.refine_system_prompt = self.prompt_config.get("refine_system", "coding_agent_refine_system_prompt")
        self.refine_user_prompt = self.prompt_config.get("refine_user", "coding_agent_refine_prompt")
    
    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Implement a model based on a research idea.

        Args:
            input_data: Should contain 'idea'
                - 'idea': Research idea dictionary (architecture_summary is built from this)
                - 'iteration': Current iteration number
                - 'node_id': Node ID in the tree
                - 'output_dir': Directory for saving code
            memory: Shared memory system

        Returns:
            Dictionary with 'code', 'model_path', and 'status'
        """
        idea = input_data.get("idea", {})
        iteration = input_data.get("iteration", 1)
        idea_title = idea.get("title", "")
        node_id = input_data.get("node_id")
        problem_spec = input_data.get("problem_spec", "")
        output_dir_value = input_data.get("output_dir")
        # Convert to Path if provided, ensuring it's a proper Path object
        if output_dir_value:
            output_dir = Path(output_dir_value) if not isinstance(output_dir_value, Path) else output_dir_value
        else:
            output_dir = None
        
        # Retrieve context from memory when available
        previous_code = input_data.get("previous_code")
        previous_feedback = input_data.get("previous_feedback")
        implementation_notes = input_data.get("implementation_notes", "")
        
        if iteration > 1:
            # Tree-based memory (IdeaNode)
            if node_id and hasattr(memory, "get_node"):
                node = memory.get_node(node_id)
                if node:
                    if not previous_code and getattr(node, "code_attempts", None):
                        previous_code = node.code_attempts[-1]
                    if not previous_feedback:
                        # Try to get feedback from memory
                        if getattr(node, "feedback", None):
                            previous_feedback = node.feedback[-1]
                        
                        # Also get experiment results which contain the actual error
                        if getattr(node, "experiments", None) and node.experiments:
                            last_experiment = node.experiments[-1]
                            # Merge experiment results into feedback if feedback doesn't have error info
                            if previous_feedback:
                                # Add experiment error info to feedback
                                if isinstance(previous_feedback, dict):
                                    previous_feedback = previous_feedback.copy()
                                    previous_feedback["error"] = last_experiment.get("error")
                                    previous_feedback["execution"] = last_experiment.get("execution", {})
                                    previous_feedback["stderr_log"] = last_experiment.get("execution", {}).get("stderr_log")
                            else:
                                # Use experiment as feedback if no feedback exists
                                previous_feedback = {
                                    "error": last_experiment.get("error"),
                                    "execution": last_experiment.get("execution", {}),
                                    "status": last_experiment.get("status", "failed"),
                                    "stderr_log": last_experiment.get("execution", {}).get("stderr_log")
                                }
            
            # Flat memory fallback
            if previous_code is None and hasattr(memory, "get_code_for_idea"):
                previous_code = memory.get_code_for_idea(idea_title)
            if previous_feedback is None and hasattr(memory, "get_feedback_for_idea"):
                previous_feedback = memory.get_feedback_for_idea(idea_title)
        
        is_refinement = isinstance(previous_feedback, dict) and previous_feedback.get("is_refinement", False)
        
        # Select appropriate system prompt mode
        if is_refinement:
            prompt_mode = "refine"
        elif iteration > 1:
            prompt_mode = "fix"
        else:
            prompt_mode = "default"
        
        system_prompt = self._build_system_prompt(mode=prompt_mode)
        # Build architecture summary from idea (same pattern as feedback agents)
        architecture_summary = self._build_architecture_summary(idea)

        # Append implementation notes from causal hypotheses (if available)
        if implementation_notes:
            architecture_summary += (
                "\n\n=== IMPLEMENTATION NOTES FROM PREVIOUS EXPERIMENTS ===\n"
                "The following failure patterns and recommendations were learned from "
                "prior attempts at implementing hypotheses this architecture tests. "
                "Avoid these known failure modes:\n\n"
                f"{implementation_notes}"
            )

        user_prompt = self._build_user_prompt(
            idea,
            architecture_summary,
            iteration,
            previous_code,
            previous_feedback,
            problem_spec,
        )
        
        # Save prompts to workspace
        self._save_prompts(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            idea_title=idea_title,
            iteration=iteration,
            node_id=node_id
        )
        
        # Generate code using LLM
        try:
            generated_code = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=self.config.model,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                reasoning_effort=self.config.reasoning_effort,
            )
            
            if is_refinement:
                # Refinement mode: only extract config, reuse previous model
                config_code = self._extract_config_only_from_response(generated_code)
                # Extract change summary for tracking
                change_summary = self._extract_change_summary(generated_code)
                # Reuse the previous model code
                if isinstance(previous_code, dict):
                    model_code = previous_code.get("model_code", "")
                else:
                    model_code = str(previous_code) if previous_code else ""
            elif iteration > 1:
                # Fix mode: extract model.py, reuse previous config
                model_code = self._extract_model_only_from_response(generated_code)
                # Reuse the previous config code
                if isinstance(previous_code, dict):
                    config_code = previous_code.get("config_code", "")
                else:
                    config_code = ""

                # Validate reused config — if broken, try extracting from response
                if not self._validate_syntax(config_code):
                    extracted_config, extracted_model = self._extract_two_files_from_response(generated_code)
                    if self._validate_syntax(extracted_config):
                        config_code = extracted_config
                    # If extracted model is also valid and fix-extracted model isn't, use it
                    if not self._validate_syntax(model_code) and self._validate_syntax(extracted_model):
                        model_code = extracted_model
            else:
                # First iteration: extract both config and model from response
                config_code, model_code = self._extract_two_files_from_response(generated_code)
            
            result = {
                "status": "success",
                "message": "Code generated successfully (config + model)",
                "idea_title": idea_title,
                "iteration": iteration,
                "config_code": config_code,
                "model_code": model_code,
                "raw_response": generated_code
            }
            # Include change summary for refinement tracking
            if is_refinement:
                result["change_summary"] = change_summary
        except Exception as e:
            # Handle errors gracefully
            result = {
                "status": "error",
                "message": f"Code generation failed: {str(e)}",
                "idea_title": idea_title,
                "iteration": iteration,
                "code": f"# Code generation failed\n# Error: {str(e)}\npass",
                "error": str(e)
            }
        
        # Save code files if workspace is configured
        if result.get("status") == "success":
            # Determine output directory
            # If provided in input_data, use it. Otherwise rely on iteration context?
            # Ideally the caller provides output_dir.
            save_dir = output_dir
            if not save_dir and self.workspace_dir:
                 # Fallback to general workspace if no specific iteration dir
                 save_dir = self.workspace_dir / "generated_code"

            if save_dir:
                config_path, model_path = self._save_two_files(
                    config_code=result.get("config_code", ""),
                    model_code=result.get("model_code", ""),
                    idea_title=idea_title,
                    iteration=iteration,
                    output_dir=save_dir
                )
                result["config_path"] = str(config_path)
                result["model_path"] = str(model_path)
                
                # Also save the raw LLM response (revision output) for debugging/analysis
                if iteration > 1:
                     response_file = save_dir / "llm_response_revision.txt"
                     response_file.write_text(generated_code, encoding="utf-8")
        
        # Store in memory when supported
        if hasattr(memory, "add_code_attempt"):
            memory.add_code_attempt(idea_title, result)
        
        return result
    
    def _build_system_prompt(self, mode: str = "default") -> str:
        """Build system prompt for code generation.

        Args:
            mode: Prompt mode ("default", "fix", or "refine")
        """
        if mode == "fix":
            name = self.fix_system_prompt
        elif mode == "refine":
            name = self.refine_system_prompt
        else:
            name = self.initial_system_prompt
        if not name:
            raise ValueError(f"No system prompt configured for coding agent mode '{mode}'")
        prompt_file = Path(__file__).parent.parent / "prompts" / f"{name}.txt"
        return prompt_file.read_text()
    
    def _build_user_prompt(
        self,
        idea: Dict,
        architecture_summary: str,
        iteration: int,
        previous_code: Any,
        previous_feedback: Any,
        problem_spec: str = "",
    ) -> str:
        """Build user prompt for code generation by loading from template.

        Args:
            idea: Research idea dictionary
            architecture_summary: Architecture summary built from idea
            iteration: Current iteration number
            previous_code: Previous code attempt (if any)
            previous_feedback: Previous feedback (if any)
            problem_spec: Problem specification for fix mode (error context)
        """
        # Determine which prompt file to use (using configurable names)
        # If previous_feedback has explicit refinement flag, use refine prompt
        is_refinement = isinstance(previous_feedback, dict) and previous_feedback.get("is_refinement", False)

        if is_refinement:
            prompt_name = self.refine_user_prompt
        elif iteration > 1:
            prompt_name = self.fix_user_prompt
        else:
            prompt_name = self.initial_prompt
            
        prompt_file = Path(__file__).parent.parent / "prompts" / f"{prompt_name}.txt"
        prompt_template = prompt_file.read_text()
        
        # Prepare content based on prompt type
        if is_refinement:
             # Refinement prompt logic - only pass config code
            if isinstance(previous_code, dict):
                config_code = previous_code.get("config_code", "# No config code available")
            else:
                config_code = str(previous_code) if previous_code else "# No config code available"

            # Extract logs and accuracy
            stdout_log_path = previous_feedback.get("stdout_log", "")
            # Read stdout_log from file if it's a path, otherwise use as-is
            if stdout_log_path and Path(stdout_log_path).exists():
                try:
                    stdout_log = Path(stdout_log_path).read_text(encoding="utf-8")
                except Exception:
                    stdout_log = "Could not read stdout log file."
            elif stdout_log_path:
                stdout_log = str(stdout_log_path)
            else:
                stdout_log = "No logs available."

            # For CUDA OOM errors, replace stdout with stderr (error details)
            error = previous_feedback.get("error", "")
            if error and ("cuda" in error.lower() or "out of memory" in error.lower() or "oom" in error.lower()):
                stderr_log_path = previous_feedback.get("stderr_log")
                if stderr_log_path and Path(stderr_log_path).exists():
                    try:
                        stderr_content = Path(stderr_log_path).read_text(encoding="utf-8")
                        if stderr_content.strip():
                            stdout_log = f"--- CUDA OOM ERROR ---\n{stderr_content}"
                    except Exception:
                        stdout_log = f"CUDA OOM Error: {error}"
                else:
                    stdout_log = f"CUDA OOM Error: {error}"

            best_accuracy = previous_feedback.get("best_accuracy", 0.0)
            feedback_text = str(previous_feedback.get("feedback_text", ""))

            # Include error information if available (e.g., for CUDA OOM errors)
            error = previous_feedback.get("error")
            stderr_excerpt = previous_feedback.get("stderr_excerpt")
            if error or stderr_excerpt:
                error_info = []
                if error:
                    error_info.append(f"Error: {error}")
                if stderr_excerpt:
                    error_info.append(f"\nStderr excerpt:\n{stderr_excerpt}")
                if error_info:
                    feedback_text = f"{feedback_text}\n\n{''.join(error_info)}"

            # Format refinement history
            refinement_history = previous_feedback.get("refinement_history", [])
            history_text = self._format_refinement_history(refinement_history)

            prompt = prompt_template.format(
                title=idea.get("title", ""),
                description=idea.get("description") or idea.get("summary", ""),
                iteration=iteration,
                best_accuracy=best_accuracy,
                config_code=config_code,
                feedback=feedback_text,
                stdout_log=stdout_log if isinstance(stdout_log, str) else "No logs available.",
                refinement_history=history_text
            )

        elif iteration > 1:
            # Format previous code - only Model file if dealing with error fix
            formatted_code = ""
            if isinstance(previous_code, dict):
                model_c = previous_code.get("model_code", "# No model code")
                formatted_code = f"# MODEL FILE\n{model_c}"
            elif previous_code:
                formatted_code = str(previous_code)
            else:
                formatted_code = "# No previous code available"
                
            # Format feedback
            formatted_feedback = ""
            if previous_feedback:
                if isinstance(previous_feedback, dict):
                    # Try to extract meaningful parts if it's a dict (e.g. error message)
                    error = previous_feedback.get("error") or previous_feedback.get("message")
                    
                    # Try multiple sources for stderr
                    stderr_excerpt = (
                        previous_feedback.get("stderr_excerpt") or 
                        previous_feedback.get("execution", {}).get("stderr_excerpt") or
                        previous_feedback.get("analyses", {}).get("general", {}).get("log_diagnostics", [{}])[0] if isinstance(previous_feedback.get("analyses", {}).get("general", {}).get("log_diagnostics"), list) else None
                    )
                    
                    # Also try reading from stderr_log path if available
                    stderr_path = (
                        previous_feedback.get("stderr_log") or
                        previous_feedback.get("execution", {}).get("stderr_log")
                    )
                    if stderr_path and Path(stderr_path).exists():
                        try:
                            stderr_content = Path(stderr_path).read_text()
                            if stderr_content and len(stderr_content) > len(stderr_excerpt or ""):
                                stderr_excerpt = stderr_content
                        except Exception:
                            pass
                    
                    if error:
                        # Include full error traceback if available
                        if stderr_excerpt:
                            formatted_feedback = f"Error: {error}\n\nFull stderr traceback:\n{stderr_excerpt}"
                        else:
                            formatted_feedback = f"Error: {error}"
                    else:
                        formatted_feedback = str(previous_feedback)

                    # Append curated feedback_text if available (e.g. OOM remediation guidance)
                    feedback_text = previous_feedback.get("feedback_text")
                    if feedback_text:
                        formatted_feedback = f"{formatted_feedback}\n\n=== DIAGNOSIS & REMEDIATION ===\n{feedback_text}"
                else:
                    formatted_feedback = str(previous_feedback)
            else:
                formatted_feedback = "No specific feedback available."
                
            # Fill fix prompt (uses architecture_summary which includes title/description)
            prompt = prompt_template.format(
                architecture_summary=architecture_summary,
                problem_spec=problem_spec,
                iteration=iteration,
                previous_code=formatted_code,
                feedback=formatted_feedback
            )
            
        else:
            # First iteration - usage of original prompt with iteration_info
            iteration_info = "This is the first implementation attempt."
            
            # Format the full research idea as a readable string
            research_idea_str = self._format_research_idea(idea)

            # Fill in the template
            prompt = prompt_template.format(
                research_idea=research_idea_str,
                architecture_summary=architecture_summary,
                iteration_info=iteration_info
            )
        
        return prompt

    def _format_refinement_history(self, history: list) -> str:
        """Format refinement history for the prompt.

        Args:
            history: List of dicts with step info (step, outcome, accuracy/error, summary)

        Returns:
            Formatted string describing previous refinement attempts
        """
        if not history:
            return "No previous refinement attempts."

        lines = []
        for entry in history:
            step = entry.get("step", "?")
            outcome = entry.get("outcome", "unknown")
            summary = entry.get("summary", "No details")

            if outcome == "success":
                acc = entry.get("accuracy", 0.0)
                improvement = entry.get("improvement", 0.0)
                lines.append(
                    f"Step {step}: {summary} → Accuracy: {acc:.4f} ({improvement:+.4f})"
                )
            else:
                error = entry.get("error", "Unknown error")
                lines.append(
                    f"Step {step}: {summary} → FAILED: {error}"
                )

        return "\n".join(lines)

    def _extract_change_summary(self, response: str) -> str:
        """Extract CHANGE_SUMMARY from LLM response.

        Args:
            response: Raw LLM response

        Returns:
            Extracted summary or default message
        """
        # Look for CHANGE_SUMMARY: pattern
        pattern = r'CHANGE_SUMMARY:\s*(.+?)(?:\n\n|```|$)'
        match = re.search(pattern, response, re.DOTALL)
        if match:
            return match.group(1).strip()
        return "Config adjustments"

    def _build_architecture_summary(self, idea: Dict) -> str:
        """Build architecture summary from idea dict with description and architecture_spec.

        Args:
            idea: The brainstormed idea dictionary

        Returns:
            Formatted architecture summary string
        """
        lines = []

        # Title
        title = idea.get("title", "N/A")
        lines.append(f"Title: {title}")

        # Description (hypothesis-aware) or Summary (standard)
        description = idea.get("description") or idea.get("summary", "")
        if description:
            lines.append(f"\nDescription:\n{description}")

        # Architecture Specification
        arch_spec = idea.get("architecture_spec", {})
        if arch_spec and isinstance(arch_spec, dict):
            lines.append("\n=== ARCHITECTURE SPECIFICATION ===")

            if arch_spec.get("representation"):
                lines.append(f"Representation: {arch_spec.get('representation')}")

            if arch_spec.get("core_ideas"):
                lines.append(f"\nCore Ideas: {arch_spec.get('core_ideas')}")

            core_blocks = arch_spec.get("core_blocks", [])
            if core_blocks:
                lines.append("\nCore Blocks:")
                for i, block in enumerate(core_blocks, 1):
                    lines.append(f"  {i}. {block}")

            if arch_spec.get("network_structure"):
                lines.append(f"\nNetwork Structure: {arch_spec.get('network_structure')}")

            tunable_aspects = arch_spec.get("tunable_aspects", [])
            if tunable_aspects:
                lines.append("\nTunable Aspects:")
                for aspect in tunable_aspects:
                    lines.append(f"  - {aspect}")

            invariants = arch_spec.get("invariants", [])
            if invariants:
                lines.append("\nInvariants:")
                for invariant in invariants:
                    lines.append(f"  - {invariant}")

        return "\n".join(lines)

    def _format_research_idea(self, idea: Dict) -> str:
        """Format research idea dictionary as a readable string.

        Args:
            idea: Research idea dictionary from brainstorming agent

        Returns:
            Formatted string representation of the idea
        """
        lines = []
        
        # Standard fields from brainstorming agent
        fields = [
            ('Title', 'title'),
            ('Summary', 'summary'),
            ('Hypothesis', 'hypothesis'),
            ('Novelty', 'novelty'),
            ('Target Improvement', 'target_improvement'),
            ('Impact', 'impact'),
            ('Next Steps', 'next_steps'),
        ]
        
        for label, key in fields:
            value = idea.get(key, '')
            if value:
                lines.append(f"{label}: {value}")
        
        # Add any additional fields not in the standard list
        standard_keys = {key for _, key in fields}
        for key, value in idea.items():
            if key not in standard_keys and not key.startswith('_'):
                # Format key nicely (e.g., 'evolution_rationale' -> 'Evolution Rationale')
                label = key.replace('_', ' ').title()
                lines.append(f"{label}: {value}")
        
        return '\n\n'.join(lines)
    
    def _extract_two_files_from_response(self, response: str) -> tuple[str, str]:
        """Extract configuration and model code from LLM response.
        
        Expects response to contain two Python code blocks:
        1. Configuration file (config_*.py)
        2. Model file (model.py)
        
        Args:
            response: Raw LLM response
            
        Returns:
            Tuple of (config_code, model_code)
        """
        # Pattern to extract code blocks
        code_block_pattern = r'```(?:python)?\n(.*?)```'
        matches = re.findall(code_block_pattern, response, re.DOTALL)
        
        if len(matches) >= 2:
            # Assume first block is config, second is model
            config_code = matches[0].strip()
            model_code = matches[1].strip()
            return config_code, model_code
        
        elif len(matches) == 1:
            # Only one code block found - try to split by file markers
            code = matches[0].strip()
            return self._split_combined_code(code)
        
        else:
            # No markdown blocks - try to find two sections
            return self._split_combined_code(response)
    
    def _extract_model_only_from_response(self, response: str) -> str:
        """Extract only the model code from LLM response.
        
        Used in fix mode where only model.py is expected.
        
        Args:
            response: Raw LLM response
            
        Returns:
            Model code string
        """
        # Pattern to extract code blocks
        code_block_pattern = r'```(?:python)?\n(.*?)```'
        matches = re.findall(code_block_pattern, response, re.DOTALL)
        
        if matches:
            # Return the first (and expected only) code block - the complete model
            return matches[0].strip()
        
        # No markdown blocks - try to find code starting from imports or class definition
        lines = response.split('\n')
        code_start = -1
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            # Look for typical Python file starts
            if stripped.startswith('import ') or stripped.startswith('from ') or stripped.startswith('class ') or stripped.startswith('def '):
                code_start = i
                break
        
        if code_start != -1:
            return '\n'.join(lines[code_start:]).strip()
        
        # Fallback: return the whole response stripped
        return response.strip()
    
    def _extract_config_only_from_response(self, response: str) -> str:
        """Extract only the configuration code from LLM response.
        
        Used in refinement mode where only config is expected.
        
        Args:
            response: Raw LLM response
            
        Returns:
            Configuration code string
        """
        # Pattern to extract code blocks
        code_block_pattern = r'```(?:python)?\n(.*?)```'
        matches = re.findall(code_block_pattern, response, re.DOTALL)
        
        if matches:
            # Return the first (and expected only) code block
            return matches[0].strip()
        
        # No markdown blocks - try to extract config dict directly
        lines = response.split('\n')
        config_lines = []
        in_config = False
        brace_count = 0
        
        for line in lines:
            if 'config = {' in line or 'config={' in line:
                in_config = True
            
            if in_config:
                config_lines.append(line)
                brace_count += line.count('{') - line.count('}')
                
                if brace_count <= 0:
                    break
        
        if config_lines:
            return '\n'.join(config_lines).strip()
        
        # Fallback: return the whole response stripped of obvious non-code
        return response.strip()
    
    def _split_combined_code(self, code: str) -> tuple[str, str]:
        """Split combined code into config and model parts.

        Uses brace-counting to correctly find the end of nested config dicts,
        then looks for model code after the config section.

        Args:
            code: Combined code string

        Returns:
            Tuple of (config_code, model_code)
        """
        lines = code.split('\n')

        # Try to find config section using brace-counting for nested dicts
        config_start = -1
        config_end = -1
        model_start = -1

        for i, line in enumerate(lines):
            if 'config = {' in line or 'config={' in line:
                config_start = i
                brace_count = 0
                for j in range(i, len(lines)):
                    brace_count += lines[j].count('{') - lines[j].count('}')
                    if brace_count <= 0 and j > i:
                        config_end = j + 1
                        break
                break

        # Find model section — look for 'class Model' or typical model-file markers
        for i, line in enumerate(lines):
            stripped = line.strip()
            if 'class Model' in line:
                model_start = i
                break
            # Also check for '# model.py' or '# MODEL' comment markers
            if stripped.lower() in ('# model.py', '# model'):
                # Model code starts at this marker; include it
                model_start = i
                break

        # If we didn't find 'class Model' marker, look for first import/from after config ends
        if model_start == -1 and config_end != -1:
            for i in range(config_end, len(lines)):
                stripped = lines[i].strip()
                if stripped.startswith('import ') or stripped.startswith('from '):
                    model_start = i
                    break

        if config_start != -1 and config_end != -1 and model_start != -1:
            config_code = '\n'.join(lines[:config_end]).strip()
            model_code = '\n'.join(lines[model_start:]).strip()
            return config_code, model_code

        # Fallback: look for comment markers like '# config.py' / '# model.py' to split
        for i, line in enumerate(lines):
            stripped = line.strip().lower()
            if stripped in ('# model.py', '# model') and i > 0:
                config_code = '\n'.join(lines[:i]).strip()
                model_code = '\n'.join(lines[i:]).strip()
                return config_code, model_code

        # Last resort: if config_start found but config_end not (malformed),
        # try to find model start and split there
        if config_start != -1 and model_start != -1:
            config_code = '\n'.join(lines[:model_start]).strip()
            model_code = '\n'.join(lines[model_start:]).strip()
            return config_code, model_code

        # Ultimate fallback: return everything as model code with empty config
        return "", code.strip()
    
    @staticmethod
    def _validate_syntax(code: str) -> bool:
        """Check if code string is valid Python syntax."""
        if not code or not code.strip():
            return False
        try:
            compile(code, '<string>', 'exec')
            return True
        except SyntaxError:
            return False

    def _save_two_files(
        self,
        config_code: str,
        model_code: str,
        idea_title: str,
        iteration: int,
        output_dir: Optional[Path] = None
    ) -> tuple[Path, Path]:
        """Save configuration and model code to separate files.
        
        Args:
            config_code: Configuration code string
            model_code: Model code string
            idea_title: Title of the idea (used in headers)
            iteration: Iteration number
            output_dir: Directory to persist the files (should be iteration-specific directory)
            
        Returns:
            Tuple of (config_path, model_path)
            
        Raises:
            ValueError: If output_dir is not provided (files must be saved to iteration directory)
        """
        if not output_dir:
            raise ValueError(
                f"output_dir must be provided (iteration directory). "
                f"Cannot save files without a specific iteration directory."
            )
        
        # Ensure output_dir is a Path object
        target_dir = Path(output_dir) if not isinstance(output_dir, Path) else output_dir
        
        # Ensure the directory exists
        target_dir.mkdir(parents=True, exist_ok=True)
        
        config_path = self._unique_path(target_dir, "config.py")
        model_path = self._unique_path(target_dir, "model.py")
        
        config_header = f"""'''
Configuration for: {idea_title}
Iteration: {iteration}
'''

"""
        config_path.write_text(config_header + config_code)
        
        model_header = f"""'''
Model Implementation for: {idea_title}
Iteration: {iteration}
'''

"""
        model_path.write_text(model_header + model_code)
        
        return config_path, model_path
    
    @staticmethod
    def _unique_path(directory: Path, base_name: str) -> Path:
        """Return a unique file path inside directory based on base_name."""
        candidate = directory / base_name
        if not candidate.exists():
            return candidate
        
        stem = candidate.stem
        suffix = candidate.suffix
        index = 1
        while True:
            candidate = directory / f"{stem}_{index}{suffix}"
            if not candidate.exists():
                return candidate
            index += 1
    
    def _save_prompts(
        self,
        system_prompt: str,
        user_prompt: str,
        idea_title: str,
        iteration: int,
        node_id: Optional[str] = None
    ) -> Optional[Path]:
        """Save the system and user prompts to the workspace.
        
        Args:
            system_prompt: The system prompt that was used
            user_prompt: The user prompt that was used
            idea_title: Title of the idea
            iteration: Iteration number
            node_id: Node ID (optional)
            
        Returns:
            Path to the saved prompt file, or None if workspace not configured
        """
        if not self.workspace_dir:
            return None
        
        from datetime import datetime
        
        # Create prompts directory in workspace
        prompts_dir = self.workspace_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_title = self._sanitize_for_filename(idea_title)
        if node_id:
            filename = f"{timestamp}_coding_iter{iteration}_{safe_title}_node{node_id[:8]}.txt"
        else:
            filename = f"{timestamp}_coding_iter{iteration}_{safe_title}.txt"
        
        prompt_file = prompts_dir / filename
        
        # Format the content
        content_parts = [
            "=" * 80,
            "CODING AGENT PROMPTS",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Idea Title: {idea_title}",
            f"Iteration: {iteration}",
        ]
        
        if node_id:
            content_parts.append(f"Node ID: {node_id}")
        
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

        # Also save to node-level directory if node_id is provided
        if node_id:
            self._save_prompts_to_node(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                idea_title=idea_title,
                iteration=iteration,
                node_id=node_id
            )

        return prompt_file

    def _save_prompts_to_node(
        self,
        system_prompt: str,
        user_prompt: str,
        idea_title: str,
        iteration: int,
        node_id: str
    ) -> Optional[Path]:
        """Save prompts to the node-level prompts_used directory.

        Args:
            system_prompt: The system prompt that was used
            user_prompt: The user prompt that was used
            idea_title: Title of the idea
            iteration: Iteration number
            node_id: Node ID

        Returns:
            Path to the saved prompt file, or None if workspace not configured
        """
        if not self.workspace_dir:
            return None

        from datetime import datetime

        # Create prompts_used directory under node
        node_dir = self.workspace_dir / "nodes" / node_id
        prompts_dir = node_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)

        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_title = self._sanitize_for_filename(idea_title)
        filename = f"{timestamp}_coding_iter{iteration}_{safe_title}.txt"

        prompt_file = prompts_dir / filename

        # Format the content
        content_parts = [
            "=" * 80,
            "CODING AGENT PROMPTS",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Node ID: {node_id}",
            f"Idea Title: {idea_title}",
            f"Iteration: {iteration}",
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

    @staticmethod
    def _sanitize_for_filename(value: str) -> str:
        """Create a filesystem-safe fragment from an arbitrary string."""
        safe = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in value.strip()
        )
        safe = safe.strip("_")
        return safe[:50]

