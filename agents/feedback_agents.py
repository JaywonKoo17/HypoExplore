"""Feedback analysis agents for evaluating experiment results.

Four feedback agents:
1. QuantitativeAgent - Analyzes metrics (accuracy, loss, FLOPs, per-class accuracy)
2. QualitativeAgent  - VLM-based qualitative error analysis on misclassified examples
3. CausalAgent       - Compares parent vs child to propose causal hypotheses
4. DiagnosticAgent   - Diagnoses failed / timed-out experiments

These run in parallel via the FeedbackOrchestrator and produce a structured
feedback report that drives downstream brainstorming.
"""

from __future__ import annotations

import difflib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from agents.base_agent import BaseAgent

if TYPE_CHECKING:
    from agents.experiment_runner import ExperimentRunner


# =============================================================================
# Prompt Loading Utilities
# =============================================================================

def load_prompt(prompt_name: str) -> str:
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


def _strip_duplicate_fields_from_llm_analysis(
    llm_analysis: Dict[str, Any],
    top_level_keys: List[str],
) -> Dict[str, Any]:
    """Strip fields from llm_analysis that are already at the top level.

    This avoids storing duplicate data in feedback JSON files.
    Only keeps prompts_used, reasoning, and any fields not in top_level_keys.

    Args:
        llm_analysis: The raw LLM response dict
        top_level_keys: Keys that are already stored at the top level of output

    Returns:
        Cleaned llm_analysis with only unique fields
    """
    if not isinstance(llm_analysis, dict):
        return llm_analysis

    # Fields to always keep even if duplicated (useful for debugging)
    always_keep = {"prompts_used", "reasoning"}

    return {
        k: v for k, v in llm_analysis.items()
        if k in always_keep or k not in top_level_keys
    }


# =============================================================================
# Base Feedback Agent
# =============================================================================

class BaseFeedbackAgent(BaseAgent):
    """Base class for all feedback agents with common utilities."""
    
    def __init__(
        self,
        service,
        config=None,
        workspace_dir: Optional[Path] = None,
        feedback_config: Optional[Dict[str, Any]] = None,
        prompt_config: Optional[Dict[str, str]] = None,
    ):
        super().__init__(service, config)
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None
        self.feedback_config = feedback_config or {}
        self.prompt_config = prompt_config or {}  # Agent-specific prompt names
    
    def _save_agent_output(
        self,
        output_dir: Path,
        agent_name: str,
        data: Dict[str, Any],
        prompts: Optional[Dict[str, str]] = None,
        node_id: Optional[str] = None,
        iteration: Optional[int] = None,
    ) -> Path:
        """Save agent output and prompts to the feedback directory.

        Args:
            output_dir: Directory to save output (iteration directory)
            agent_name: Name of the agent (e.g., 'quantitative')
            data: Output data to save
            prompts: Optional dict with 'system_prompt' and 'user_prompt'
            node_id: Optional node ID for prompt file naming
            iteration: Optional iteration number for prompt file naming

        Returns:
            Path to the saved output file
        """
        feedback_dir = output_dir / "feedback"
        feedback_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save output
        output_file = feedback_dir / f"{agent_name}_feedback.json"
        with open(output_file, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # Save prompts if provided
        if prompts:
            # Save to iteration-level feedback directory (existing behavior)
            prompts_file = feedback_dir / f"{agent_name}_prompts.txt"
            content_parts = [
                "=" * 80,
                f"{agent_name.upper()} AGENT PROMPTS",
                "=" * 80,
                f"Timestamp: {timestamp}",
                "=" * 80,
                "",
                "SYSTEM PROMPT:",
                "-" * 80,
                prompts.get("system_prompt", ""),
                "",
                "=" * 80,
                "",
                "USER PROMPT:",
                "-" * 80,
                prompts.get("user_prompt", ""),
                "",
                "=" * 80,
            ]
            prompts_file.write_text("\n".join(content_parts))

            # Also save to node-level prompts_used directory
            self._save_prompts_to_node(
                iteration_dir=output_dir,
                agent_name=agent_name,
                prompts=prompts,
                node_id=node_id,
                iteration=iteration,
            )

            # Also save to workspace-level prompts_used directory
            self._save_prompts_to_workspace(
                iteration_dir=output_dir,
                agent_name=agent_name,
                prompts=prompts,
                node_id=node_id,
                iteration=iteration,
            )

        return output_file

    def _save_prompts_to_node(
        self,
        iteration_dir: Path,
        agent_name: str,
        prompts: Dict[str, str],
        node_id: Optional[str] = None,
        iteration: Optional[int] = None,
    ) -> Optional[Path]:
        """Save prompts to the node-level prompts_used directory.

        Args:
            iteration_dir: The iteration directory (e.g., workspace/nodes/node_0/iter1)
            agent_name: Name of the agent (e.g., 'quantitative', 'qualitative')
            prompts: Dict with 'system_prompt' and 'user_prompt'
            node_id: Optional node ID for filename
            iteration: Optional iteration number for filename

        Returns:
            Path to the saved prompt file, or None if unable to save
        """
        # Derive node directory from iteration directory (parent)
        # iteration_dir is like: workspace/nodes/node_0/iter1
        # node_dir should be: workspace/nodes/node_0
        node_dir = iteration_dir.parent

        # Create prompts_used directory under node
        prompts_dir = node_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)

        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        # Build filename parts
        filename_parts = [timestamp, f"feedback_{agent_name}"]
        if iteration is not None:
            filename_parts.append(f"iter{iteration}")
        if node_id:
            filename_parts.append(f"node{node_id[:8]}")

        filename = "_".join(filename_parts) + ".txt"
        prompt_file = prompts_dir / filename

        # Format the content
        content_parts = [
            "=" * 80,
            f"FEEDBACK AGENT: {agent_name.upper()}",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Agent: {agent_name}",
        ]

        if iteration is not None:
            content_parts.append(f"Iteration: {iteration}")
        if node_id:
            content_parts.append(f"Node ID: {node_id}")

        content_parts.extend([
            "=" * 80,
            "",
            "SYSTEM PROMPT:",
            "-" * 80,
            prompts.get("system_prompt", ""),
            "",
            "=" * 80,
            "",
            "USER PROMPT:",
            "-" * 80,
            prompts.get("user_prompt", ""),
            "",
            "=" * 80,
        ])

        prompt_file.write_text("\n".join(content_parts))
        return prompt_file

    def _save_prompts_to_workspace(
        self,
        iteration_dir: Path,
        agent_name: str,
        prompts: Dict[str, str],
        node_id: Optional[str] = None,
        iteration: Optional[int] = None,
    ) -> Optional[Path]:
        """Save prompts to the workspace-level prompts_used directory.

        Args:
            iteration_dir: The iteration directory (e.g., workspace/nodes/node_0/iter1)
            agent_name: Name of the agent (e.g., 'quantitative', 'qualitative')
            prompts: Dict with 'system_prompt' and 'user_prompt'
            node_id: Optional node ID for filename
            iteration: Optional iteration number for filename

        Returns:
            Path to the saved prompt file, or None if unable to save
        """
        # Determine workspace directory
        # Primary: use self.workspace_dir (set during agent initialization)
        # Fallback: derive from iteration_dir path structure
        workspace_dir = None

        # First try self.workspace_dir (most reliable)
        if self.workspace_dir and self.workspace_dir.exists():
            workspace_dir = self.workspace_dir
        else:
            # Derive workspace directory from iteration directory
            # iteration_dir is like: workspace/nodes/node_0/iter1
            # workspace_dir should be: workspace
            try:
                # Go up from iter -> node -> nodes -> workspace
                derived_dir = iteration_dir.parent.parent.parent

                # Verify this looks like a workspace directory
                if (derived_dir / "nodes").exists():
                    workspace_dir = derived_dir
            except Exception:
                pass  # Fall through to None check below

        if workspace_dir is None:
            return None

        # Create prompts_used directory under workspace
        prompts_dir = workspace_dir / "prompts_used"
        prompts_dir.mkdir(parents=True, exist_ok=True)

        # Create filename with timestamp and metadata
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        # Build filename parts
        filename_parts = [timestamp, f"feedback_{agent_name}"]
        if iteration is not None:
            filename_parts.append(f"iter{iteration}")
        if node_id:
            filename_parts.append(f"node{node_id[:8]}")

        filename = "_".join(filename_parts) + ".txt"
        prompt_file = prompts_dir / filename

        # Format the content
        content_parts = [
            "=" * 80,
            f"FEEDBACK AGENT: {agent_name.upper()}",
            "=" * 80,
            f"Timestamp: {timestamp}",
            f"Agent: {agent_name}",
        ]

        if iteration is not None:
            content_parts.append(f"Iteration: {iteration}")
        if node_id:
            content_parts.append(f"Node ID: {node_id}")

        content_parts.extend([
            "=" * 80,
            "",
            "SYSTEM PROMPT:",
            "-" * 80,
            prompts.get("system_prompt", ""),
            "",
            "=" * 80,
            "",
            "USER PROMPT:",
            "-" * 80,
            prompts.get("user_prompt", ""),
            "",
            "=" * 80,
        ])

        prompt_file.write_text("\n".join(content_parts))
        return prompt_file

    def _parse_json_response(self, raw_text: str) -> Dict[str, Any]:
        """Parse JSON from LLM response with fallback handling."""
        raw_text = raw_text.strip()
        if not raw_text:
            return {}
        
        # Try direct parse
        try:
            data = json.loads(raw_text)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code blocks
        if "```json" in raw_text:
            start = raw_text.find("```json") + 7
            end = raw_text.find("```", start)
            if end > start:
                try:
                    return json.loads(raw_text[start:end].strip())
                except json.JSONDecodeError:
                    pass
        
        # Try to find JSON object
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(raw_text[start:end + 1])
            except json.JSONDecodeError:
                pass
        
        return {"raw_response": raw_text}
    
    @staticmethod
    def _read_file_safe(path: Union[str, Path], max_chars: Optional[int] = 10000) -> Optional[str]:
        """Safely read a file with optional size limit.

        Args:
            path: File path to read
            max_chars: Maximum characters to read. None for no limit.
        """
        try:
            file_path = Path(path)
            if not file_path.exists():
                return None
            content = file_path.read_text(encoding="utf-8", errors="replace")
            if max_chars is not None and len(content) > max_chars:
                return content[:max_chars] + f"\n... [truncated, {len(content)} total chars]"
            return content
        except Exception:
            return None


# =============================================================================
# Quantitative Agent
# =============================================================================

class QuantitativeAgent(BaseFeedbackAgent):
    """Analyzes quantitative metrics from experiments.
    
    Focuses on:
    - Top-1 and Top-5 accuracy
    - Per-class accuracy breakdown
    - Training curves (loss, accuracy over epochs)
    - Efficiency metrics (FLOPs, params, inference time)
    - Comparison to parent architecture
    """
    
    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Analyze quantitative metrics from experiment results."""
        results = input_data.get("experiment_results", {}) or {}
        idea = input_data.get("idea", {}) or {}
        model_id = input_data.get("model_id", "")
        iteration_dir = input_data.get("iteration_dir")
        iteration = input_data.get("iteration")
        
        # Load detailed evaluation if available
        detailed_eval = self._load_detailed_evaluation(results, iteration_dir)
        training_curves = self._load_training_curves(iteration_dir)
        
        # Get parent metrics for comparison
        parent_metrics = self._get_parent_metrics(memory, model_id)
        
        # Build context for LLM
        context = {
            "idea_title": idea.get("title"),
            "idea_hypothesis": idea.get("hypothesis"),
            "experiment_status": results.get("status"),
            "basic_metrics": results.get("metrics", {}),
            "detailed_evaluation": detailed_eval,
            "training_curves_summary": self._summarize_training_curves(training_curves),
            "parent_metrics": parent_metrics,
            "performance_delta": self._compute_performance_delta(detailed_eval, parent_metrics),
        }

        # Check if hypothesis mode should be used
        use_hypothesis_mode = self._should_use_hypothesis_mode(input_data)

        if use_hypothesis_mode:
            # Generate hypothesis-focused LLM analysis
            llm_analysis = self._generate_llm_analysis_with_hypothesis(
                context=context,
                input_data=input_data,
                training_curves=training_curves,
                parent_metrics=parent_metrics,
            )
            # Validate hypothesis outputs
            hypothesis_updates = self._validate_hypothesis_updates(
                llm_analysis.get("hypothesis_updates", []),
                input_data.get("tested_hypothesis_id")
            )
            new_hypotheses = self._validate_new_hypotheses(
                llm_analysis.get("new_hypotheses", [])
            )
        else:
            # Use existing analysis method (backward compatibility)
            llm_analysis = self._generate_llm_analysis(context)
            hypothesis_updates = []
            new_hypotheses = []
        
        # Build output
        metrics_dict = {
            "top1_accuracy": detailed_eval.get("top1_accuracy"),
            "top5_accuracy": detailed_eval.get("top5_accuracy"),
            "auc": detailed_eval.get("auc"),  # MedMNIST and other medical datasets
            "per_class_accuracy": detailed_eval.get("per_class_accuracy", {}),
            "model_parameters": detailed_eval.get("model_parameters"),
            "flops": detailed_eval.get("flops"),
            "training_time_seconds": detailed_eval.get("training_time_seconds"),
            "evaluation_time_seconds": detailed_eval.get("evaluation_time_seconds"),
        }
        
        parent_comparison_dict = {
            "parent_top1_accuracy": parent_metrics.get("top1_accuracy") if parent_metrics else None,
            "accuracy_delta": context["performance_delta"].get("top1_delta") if context["performance_delta"] else None,
            "efficiency_comparison": self._compare_efficiency(detailed_eval, parent_metrics),
        }
        
        class_analysis_dict = self._analyze_per_class_performance(detailed_eval)
        
        output = {
            "agent": "quantitative",
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "actionable_feedback": llm_analysis.get("actionable_feedback", ""),
            "overall_summary": llm_analysis.get("overall_summary", ""),
            "metrics": metrics_dict,
            "parent_comparison": parent_comparison_dict,
            "training_analysis": {
                "final_loss": training_curves.get("train_loss", [None])[-1] if training_curves.get("train_loss") else None,
                "loss_trend": self._analyze_loss_trend(training_curves),
                "overfitting_indicators": self._detect_overfitting(training_curves),
            },
            "class_analysis": class_analysis_dict,
            # Hypothesis evidence outputs (for CausalMemory integration)
            "hypothesis_updates": hypothesis_updates,
            "new_hypotheses": new_hypotheses,
            "llm_analysis": _strip_duplicate_fields_from_llm_analysis(
                llm_analysis,
                ["actionable_feedback", "overall_summary", "hypothesis_updates", "new_hypotheses"],
            ),
            "raw_context": context,
        }
        
        # Save output
        if iteration_dir:
            self._save_agent_output(
                Path(iteration_dir),
                "quantitative",
                output,
                prompts=llm_analysis.get("prompts_used"),
                node_id=model_id,
                iteration=iteration,
            )

        return output

    def _load_detailed_evaluation(
        self,
        results: Dict[str, Any],
        iteration_dir: Optional[str]
    ) -> Dict[str, Any]:
        """Load detailed evaluation JSON if available."""
        if iteration_dir:
            eval_path = Path(iteration_dir) / "detailed_evaluation.json"
            if eval_path.exists():
                try:
                    with open(eval_path) as f:
                        return json.load(f)
                except Exception:
                    pass
        
        # Fall back to basic metrics
        return results.get("metrics", {})
    
    def _load_training_curves(self, iteration_dir: Optional[str]) -> Dict[str, Any]:
        """Load training curves JSON if available."""
        if iteration_dir:
            curves_path = Path(iteration_dir) / "training_curves.json"
            if curves_path.exists():
                try:
                    with open(curves_path) as f:
                        return json.load(f)
                except Exception:
                    pass
        return {}

    def _load_stdout_log(
        self, iteration_dir: Optional[str], experiment_results: Dict[str, Any]
    ) -> str:
        """Load full stdout.log content from iteration directory.

        Args:
            iteration_dir: Path to iteration directory
            experiment_results: Experiment results dict containing execution info

        Returns:
            Full stdout log content, or placeholder if unavailable
        """
        if not iteration_dir:
            return "No stdout log available"

        execution = experiment_results.get("execution", {})
        stdout_log_path = execution.get("stdout_log")
        if stdout_log_path:
            content = self._read_file_safe(stdout_log_path, max_chars=None)
            if content:
                return content

        # Fallback to iteration_dir/stdout.log
        log_path = Path(iteration_dir) / "stdout.log"
        return self._read_file_safe(log_path, max_chars=None) or "No stdout available"

    def _get_parent_metrics(self, memory: Any, model_id: str) -> Optional[Dict[str, Any]]:
        """Get metrics from parent node for comparison."""
        if not hasattr(memory, "get_node"):
            return None
        
        node = memory.get_node(model_id)
        if not node or not node.parent_id:
            return None
        
        parent = memory.get_node(node.parent_id)
        if not parent or not parent.experiments:
            return None
        
        # Get best experiment from parent
        best_exp = None
        best_acc = -1
        for exp in parent.experiments:
            metrics = exp.get("metrics", {})
            acc = metrics.get("accuracy", metrics.get("top1_accuracy", 0))
            if acc > best_acc:
                best_acc = acc
                best_exp = exp
        
        if best_exp:
            return best_exp.get("metrics", {})
        return None
    
    def _compute_performance_delta(
        self,
        current: Dict[str, Any],
        parent: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Compute performance delta vs parent."""
        if not parent:
            return None
        
        delta = {}
        
        # Top-1 accuracy delta
        curr_top1 = current.get("top1_accuracy") or current.get("accuracy")
        parent_top1 = parent.get("top1_accuracy") or parent.get("accuracy")
        if curr_top1 is not None and parent_top1 is not None:
            delta["top1_delta"] = curr_top1 - parent_top1
            delta["top1_relative_change"] = (curr_top1 - parent_top1) / parent_top1 if parent_top1 > 0 else None
        
        # Top-5 accuracy delta
        curr_top5 = current.get("top5_accuracy")
        parent_top5 = parent.get("top5_accuracy")
        if curr_top5 is not None and parent_top5 is not None:
            delta["top5_delta"] = curr_top5 - parent_top5
        
        # Parameters delta
        curr_params = current.get("model_parameters")
        parent_params = parent.get("model_parameters")
        if curr_params is not None and parent_params is not None:
            delta["params_delta"] = curr_params - parent_params
            delta["params_relative_change"] = (curr_params - parent_params) / parent_params if parent_params > 0 else None
        
        return delta
    
    def _compare_efficiency(
        self,
        current: Dict[str, Any],
        parent: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compare efficiency metrics with parent."""
        comparison = {}
        
        curr_acc = current.get("top1_accuracy") or current.get("accuracy")
        curr_params = current.get("model_parameters")
        curr_flops = current.get("flops")
        
        if curr_acc and curr_params:
            comparison["accuracy_per_million_params"] = curr_acc / (curr_params / 1e6) if curr_params > 0 else None
        
        if curr_acc and curr_flops:
            comparison["accuracy_per_gflop"] = curr_acc / (curr_flops / 1e9) if curr_flops > 0 else None
        
        if parent:
            parent_acc = parent.get("top1_accuracy") or parent.get("accuracy")
            parent_params = parent.get("model_parameters")
            
            if parent_acc and parent_params and curr_acc and curr_params:
                # Check if Pareto efficient
                better_acc = curr_acc > parent_acc
                fewer_params = curr_params < parent_params
                comparison["pareto_improvement"] = better_acc and fewer_params
                comparison["pareto_dominated"] = not better_acc and not fewer_params and (parent_acc > curr_acc or parent_params < curr_params)
        
        return comparison
    
    def _summarize_training_curves(self, curves: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize training curves for LLM context."""
        summary = {}
        
        if curves.get("train_loss"):
            losses = curves["train_loss"]
            summary["loss_start"] = losses[0] if losses else None
            summary["loss_end"] = losses[-1] if losses else None
            summary["loss_min"] = min(losses) if losses else None
            summary["num_steps"] = len(losses)
        
        if curves.get("train_acc"):
            accs = curves["train_acc"]
            summary["train_acc_start"] = accs[0] if accs else None
            summary["train_acc_end"] = accs[-1] if accs else None
        
        if curves.get("test_acc"):
            summary["test_acc_history"] = curves["test_acc"]
        
        return summary
    
    def _analyze_loss_trend(self, curves: Dict[str, Any]) -> str:
        """Analyze the training loss trend."""
        losses = curves.get("train_loss", [])
        if len(losses) < 2:
            return "insufficient_data"
        
        # Check last 20% of training
        window = max(1, len(losses) // 5)
        recent = losses[-window:]
        
        if len(recent) < 2:
            return "insufficient_data"
        
        avg_recent = sum(recent) / len(recent)
        avg_early = sum(losses[:window]) / len(losses[:window]) if losses[:window] else avg_recent
        
        if avg_recent < avg_early * 0.5:
            return "strong_decrease"
        elif avg_recent < avg_early * 0.8:
            return "moderate_decrease"
        elif avg_recent > avg_early * 1.1:
            return "increasing"  # Potential divergence
        else:
            return "stable_plateau"
    
    def _detect_overfitting(self, curves: Dict[str, Any]) -> List[str]:
        """Detect potential overfitting indicators."""
        indicators = []
        
        train_accs = curves.get("train_acc", [])
        test_accs = curves.get("test_acc", [])
        
        if train_accs and test_accs and len(train_accs) > 0 and len(test_accs) > 0:
            # Compare final train vs test accuracy
            final_train = train_accs[-1]
            final_test = test_accs[-1]
            
            gap = final_train - final_test
            if gap > 0.2:
                indicators.append(f"Large train-test gap: {gap:.3f}")
            elif gap > 0.1:
                indicators.append(f"Moderate train-test gap: {gap:.3f}")
            
            # Check if test accuracy decreased while train increased
            if len(test_accs) >= 2:
                if test_accs[-1] < test_accs[-2] and final_train > 0.9:
                    indicators.append("Test accuracy declining with high train accuracy")
        
        losses = curves.get("train_loss", [])
        if losses and len(losses) > 10:
            if losses[-1] < 0.01 and (not test_accs or test_accs[-1] < 0.9):
                indicators.append("Very low loss with modest test accuracy")
        
        return indicators
    
    def _analyze_per_class_performance(self, detailed_eval: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze per-class performance patterns."""
        per_class = detailed_eval.get("per_class_accuracy", {})
        if not per_class:
            return {}
        
        accuracies = list(per_class.values())
        if not accuracies:
            return {}
        
        avg_acc = sum(accuracies) / len(accuracies)
        
        # Find best and worst classes
        sorted_classes = sorted(per_class.items(), key=lambda x: x[1])
        
        analysis = {
            "average_per_class_accuracy": avg_acc,
            "std_dev": (sum((a - avg_acc) ** 2 for a in accuracies) / len(accuracies)) ** 0.5,
            "best_classes": [{"class": c, "accuracy": a} for c, a in sorted_classes[-3:]],
            "worst_classes": [{"class": c, "accuracy": a} for c, a in sorted_classes[:3]],
            "high_variance_warning": any(a < avg_acc - 0.15 for a in accuracies),
        }
        
        return analysis
    
    def _generate_llm_analysis(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate LLM-based quantitative analysis."""
        if not hasattr(self, "service") or self.service is None:
            return {"error": "No LLM service available"}
        
        # Load prompts from files (using configurable names)
        system_prompt_name = self.prompt_config.get("system", "quantitative_agent_system_prompt")
        user_prompt_name = self.prompt_config.get("user", "quantitative_agent_user_prompt")
        system_prompt = load_prompt(system_prompt_name)
        user_template = load_prompt(user_prompt_name)
        user_prompt = user_template.format(context=json.dumps(context, indent=2, ensure_ascii=False))
        
        model_name = self.feedback_config.get("model", getattr(self.config, "model", "gpt-5-mini"))
        temperature = getattr(self.config, "temperature", 0.2)
        
        try:
            raw_text = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=model_name,
                temperature=temperature,
            )
            parsed = self._parse_json_response(raw_text)
            parsed["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return parsed
        except Exception as e:
            return {"error": str(e)}

    def _should_use_hypothesis_mode(self, input_data: Dict[str, Any]) -> bool:
        """Check if hypothesis-aware prompts should be used.

        Returns True if hypothesis context is available (tested hypothesis or existing hypotheses).
        """
        has_tested_hypothesis = bool(input_data.get("tested_hypothesis_id"))
        has_existing_hypotheses = bool(input_data.get("existing_hypotheses"))
        return has_tested_hypothesis or has_existing_hypotheses

    def _generate_llm_analysis_with_hypothesis(
        self,
        context: Dict[str, Any],
        input_data: Dict[str, Any],
        training_curves: Dict[str, Any],
        parent_metrics: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate LLM-based analysis with hypothesis evaluation support."""
        if not hasattr(self, "service") or self.service is None:
            return {"error": "No LLM service available"}

        # Load hypothesis-aware prompts
        system_prompt_name = self.prompt_config.get(
            "hypothesis_system", "quantitative_system_prompt"
        )
        user_prompt_name = self.prompt_config.get(
            "hypothesis_user", "quantitative_user_prompt"
        )

        system_prompt = load_prompt(system_prompt_name)
        user_template = load_prompt(user_prompt_name)

        # Build user prompt with hypothesis context
        user_prompt = self._build_hypothesis_user_prompt(
            template=user_template,
            context=context,
            input_data=input_data,
            training_curves=training_curves,
            parent_metrics=parent_metrics,
        )

        model_name = self.feedback_config.get("model", getattr(self.config, "model", "gpt-5-mini"))
        temperature = getattr(self.config, "temperature", 0.2)

        try:
            raw_text = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=model_name,
                temperature=temperature,
            )
            parsed = self._parse_json_response(raw_text)
            parsed["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return parsed
        except Exception as e:
            return {"error": str(e)}

    def _build_hypothesis_user_prompt(
        self,
        template: str,
        context: Dict[str, Any],
        input_data: Dict[str, Any],
        training_curves: Dict[str, Any],
        parent_metrics: Optional[Dict[str, Any]],
    ) -> str:
        """Build the user prompt with consolidated metrics, logs, and hypothesis context."""
        detailed_eval = context.get("detailed_evaluation", {})
        performance_delta = context.get("performance_delta", {})
        idea = input_data.get("idea", {})
        experiment_results = input_data.get("experiment_results", {})
        iteration_dir = input_data.get("iteration_dir")

        # Get research direction
        research_direction = input_data.get("research_direction", "N/A")

        # Build architecture summary from idea (no code)
        architecture_summary = self._build_architecture_summary(idea)

        # Build consolidated experiment metrics and logs
        experiment_metrics_and_logs = self._build_experiment_metrics_and_logs(
            detailed_eval=detailed_eval,
            training_curves=training_curves,
            performance_delta=performance_delta,
            parent_metrics=parent_metrics,
            experiment_results=experiment_results,
            iteration_dir=iteration_dir,
        )

        # Format hypothesis section (all hypotheses from brainstorming output)
        tested_hypothesis_section = self._format_tested_hypothesis(input_data)

        try:
            return template.format(
                research_direction=research_direction,
                architecture_summary=architecture_summary,
                experiment_metrics_and_logs=experiment_metrics_and_logs,
                tested_hypothesis_section=tested_hypothesis_section,
                existing_hypotheses_section="",  # Deprecated: kept for template compatibility
            )
        except KeyError as e:
            # Fallback: use context-based format if template has missing keys
            return f"Analyze metrics:\n{json.dumps(context, indent=2, ensure_ascii=False)}"

    def _build_architecture_summary(self, idea: Dict[str, Any]) -> str:
        """Build architecture summary from idea dict (no code).

        Args:
            idea: The brainstormed idea dictionary

        Returns:
            Formatted architecture summary string
        """
        title = idea.get("title", "N/A")
        # Use description (new) or summary (legacy)
        description = idea.get("description") or idea.get("summary", "")
        # Use intuition (new) or hypothesis (legacy)
        intuition = idea.get("intuition") or idea.get("hypothesis", "")

        lines = [f"Title: {title}"]

        if description:
            lines.append(f"\nDescription:\n{description}")

        if intuition:
            lines.append(f"\nIntuition:\n{intuition}")

        return "\n".join(lines)

    def _build_experiment_metrics_and_logs(
        self,
        detailed_eval: Dict[str, Any],
        training_curves: Dict[str, Any],
        performance_delta: Optional[Dict[str, Any]],
        parent_metrics: Optional[Dict[str, Any]],
        experiment_results: Dict[str, Any],
        iteration_dir: Optional[str],
    ) -> str:
        """Build consolidated experiment metrics and logs section.

        Args:
            detailed_eval: Detailed evaluation metrics
            training_curves: Training curves data
            performance_delta: Delta vs parent metrics
            parent_metrics: Parent node metrics
            experiment_results: Raw experiment results
            iteration_dir: Path to iteration directory

        Returns:
            Formatted metrics and logs string
        """
        # Helper function for formatting values
        def fmt(val, is_pct=False, is_count=False):
            if val is None:
                return "N/A"
            if isinstance(val, (int, float)):
                if is_pct:
                    return f"{val:.4f}"
                if is_count:
                    return f"{val:,}"
                return f"{val:.2f}"
            return str(val)

        def fmt_delta(val):
            if val is None:
                return "N/A"
            if isinstance(val, (int, float)):
                sign = "+" if val >= 0 else ""
                return f"{sign}{val:.4f}"
            return str(val)

        # Extract metrics
        top1_acc = detailed_eval.get("top1_accuracy") or detailed_eval.get("accuracy")
        top5_acc = detailed_eval.get("top5_accuracy")
        model_params = detailed_eval.get("model_parameters")
        flops = detailed_eval.get("flops")
        training_time = detailed_eval.get("training_time_seconds")

        # Parent comparison
        parent_accuracy = parent_metrics.get("top1_accuracy") if parent_metrics else None
        parent_params = parent_metrics.get("model_parameters") if parent_metrics else None

        # Training dynamics
        loss_trend = self._analyze_loss_trend(training_curves)
        final_loss = (
            training_curves.get("train_loss", [None])[-1]
            if training_curves.get("train_loss")
            else None
        )
        overfitting = self._detect_overfitting(training_curves)

        # Efficiency metrics
        efficiency = self._compare_efficiency(detailed_eval, parent_metrics)

        # Build metrics section
        lines = [
            "## Performance Metrics",
            f"Top-1 Accuracy: {fmt(top1_acc, is_pct=True)}",
            f"Top-5 Accuracy: {fmt(top5_acc, is_pct=True)}",
            f"Model Parameters: {fmt(model_params, is_count=True)}",
            f"FLOPs: {fmt(flops, is_count=True)}",
            f"Training Time: {fmt(training_time)} seconds",
            "",
            "## Parent Comparison",
            f"Parent Top-1 Accuracy: {fmt(parent_accuracy, is_pct=True)}",
            f"Accuracy Delta: {fmt_delta(performance_delta.get('top1_delta') if performance_delta else None)}",
            f"Parent Parameters: {fmt(parent_params, is_count=True)}",
            f"Parameters Delta: {fmt_delta(performance_delta.get('params_delta') if performance_delta else None)}",
            "",
            "## Training Dynamics",
            f"Loss Trend: {loss_trend}",
            f"Final Loss: {fmt(final_loss)}",
            f"Overfitting Indicators: {', '.join(overfitting) if overfitting else 'None detected'}",
            "",
            "## Efficiency",
            f"Accuracy per Million Params: {fmt(efficiency.get('accuracy_per_million_params'))}",
            f"Pareto Improvement: {efficiency.get('pareto_improvement', 'N/A')}",
        ]

        # Add stdout log
        stdout_log = self._load_stdout_log(iteration_dir, experiment_results)
        lines.extend([
            "",
            "## Training Log (stdout)",
            stdout_log,
        ])

        return "\n".join(lines)

    def _format_tested_hypothesis(self, input_data: Dict[str, Any]) -> str:
        """Format the tested hypothesis section.

        Shows ALL hypotheses from brainstorming output: both new_hypotheses and
        existing_hypotheses merged together as a simple text list (no metadata).

        existing_hypotheses from brainstorming can be either:
        - String IDs (e.g., ["hyp_X", "hyp_Y"]) - looked up from CausalMemory context
        - Dicts with "claim" field (legacy format)
        """
        idea = input_data.get("idea", {})
        hypothesis_texts = []

        # Build lookup map from CausalMemory context for resolving hypothesis IDs
        causal_hypotheses = input_data.get("existing_hypotheses", [])
        hyp_id_to_text = {}
        for hyp in causal_hypotheses:
            if isinstance(hyp, dict) and "id" in hyp and "text" in hyp:
                hyp_id_to_text[hyp["id"]] = hyp["text"]

        # Extract texts from new_hypotheses (use "text" field)
        for hyp in idea.get("new_hypotheses", []):
            if isinstance(hyp, dict):
                text = hyp.get("text", "")
                if text:
                    hypothesis_texts.append(text)

        # Extract texts from existing_hypotheses (preserve IDs for feedback agents)
        for hyp in idea.get("existing_hypotheses", []):
            if isinstance(hyp, str):
                # String ID - look up from CausalMemory context, preserve ID prefix
                text = hyp_id_to_text.get(hyp, "")
                if text:
                    hypothesis_texts.append(f"[{hyp}] {text}")
            elif isinstance(hyp, dict):
                # Legacy format with "claim" field
                text = hyp.get("claim", "")
                if text:
                    hypothesis_texts.append(text)

        if not hypothesis_texts:
            # Backward compatibility: fall back to old format
            hyp_text = input_data.get("tested_hypothesis_text")
            if hyp_text:
                return f'- "{hyp_text}"'
            return "No hypotheses were specified for this architecture."

        # Format as simple text list
        return "\n".join([f'- "{text}"' for text in hypothesis_texts])

    def _format_existing_hypotheses(self, input_data: Dict[str, Any]) -> str:
        """Format existing hypotheses for context, filtering for efficiency-related ones."""
        hypotheses = input_data.get("existing_hypotheses", [])

        if not hypotheses:
            return "No existing hypotheses in memory."

        # Filter to efficiency-related hypotheses if tags available
        efficiency_tags = {"efficiency", "parameters", "flops", "training_time", "scaling", "pareto"}
        efficiency_hyps = [
            h for h in hypotheses
            if any(tag in efficiency_tags for tag in h.get("tags", []))
        ]

        # Fallback to first 5 if no efficiency tags found
        if not efficiency_hyps:
            efficiency_hyps = hypotheses[:5]

        lines = []
        for h in efficiency_hyps[:10]:
            conf = h.get("confidence", 0.5)
            conf_str = f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf)
            tags_str = ", ".join(h.get("tags", [])[:3]) if h.get("tags") else "no tags"
            lines.append(
                f"- [{h.get('id', 'N/A')}] (conf: {conf_str}) [{tags_str}] \"{h.get('text', 'N/A')}\""
            )

        return "\n".join(lines) if lines else "No existing hypotheses in memory."

    def _validate_hypothesis_updates(
        self,
        updates: List[Any],
        tested_hyp_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Validate and clean hypothesis updates from QuantitativeAgent."""
        if not isinstance(updates, list):
            return []

        validated = []
        for update in updates:
            if not isinstance(update, dict):
                continue

            hyp_id = update.get("hyp_id")
            evidence_type = update.get("evidence_type", "").lower()
            strength = update.get("strength", 0.5)
            reasoning = update.get("reasoning", "")

            # Validate evidence type
            if evidence_type not in ("supports", "contradicts", "neutral"):
                continue

            # Validate strength
            try:
                strength = float(strength)
                strength = max(0.0, min(1.0, strength))
            except (ValueError, TypeError):
                strength = 0.5

            # If tested_hyp_id was provided but update has no hyp_id, use tested_hyp_id
            if tested_hyp_id and not hyp_id:
                hyp_id = tested_hyp_id

            if hyp_id:
                validated.append({
                    "hyp_id": hyp_id,
                    "evidence_type": evidence_type,
                    "strength": strength,
                    "reasoning": str(reasoning)[:500],
                })

        return validated

    def _validate_new_hypotheses(self, hypotheses: List[Any]) -> List[Dict[str, Any]]:
        """Validate and clean new hypotheses from QuantitativeAgent."""
        if not isinstance(hypotheses, list):
            return []

        validated = []
        for hyp in hypotheses[:3]:  # Limit to 3 new hypotheses
            if not isinstance(hyp, dict):
                continue

            text = hyp.get("text", "")
            if not text or len(text) < 10:
                continue

            tags = hyp.get("tags", [])
            if not isinstance(tags, list):
                tags = []

            # Ensure efficiency-related tag is present
            efficiency_tags = {"efficiency", "parameters", "flops", "training_time", "scaling", "pareto"}
            if not any(tag in efficiency_tags for tag in tags):
                tags.append("efficiency")

            tags = [str(t)[:30] for t in tags[:5]]

            initial_confidence = hyp.get("initial_confidence", 0.5)
            try:
                initial_confidence = float(initial_confidence)
                initial_confidence = max(0.1, min(0.9, initial_confidence))
            except (ValueError, TypeError):
                initial_confidence = 0.5

            validated.append({
                "text": str(text)[:500],
                "tags": tags,
                "initial_confidence": initial_confidence,
                "reasoning": str(hyp.get("reasoning", ""))[:300],
            })

        return validated

# =============================================================================
# Error Analysis Agent (VLM)
# =============================================================================

class QualitativeAgent(BaseFeedbackAgent):
    """VLM-based analysis of misclassified images.
    
    Focuses on:
    - Visual patterns in misclassified images
    - Systematic confusion patterns
    - Texture vs shape bias
    - Edge cases (occlusion, rotation)
    - Confidence calibration issues
    """
    
    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Analyze misclassified images using VLM."""
        results = input_data.get("experiment_results", {}) or {}
        idea = input_data.get("idea", {}) or {}
        iteration_dir = input_data.get("iteration_dir")
        model_id = input_data.get("model_id", "")
        iteration = input_data.get("iteration")

        # Load misclassified samples metadata
        misclassified = self._load_misclassified_metadata(iteration_dir)

        # Load model summary for architecture context
        model_summary = self._load_model_summary(iteration_dir)

        # Get confusion matrix for pattern analysis
        detailed_eval = self._load_detailed_evaluation(iteration_dir)
        confusion_matrix = detailed_eval.get("confusion_matrix", [])

        # Analyze confusion patterns heuristically
        confusion_patterns = self._analyze_confusion_patterns(confusion_matrix)

        # Load heatmap metadata (if available)
        heatmap_metadata = self._load_heatmap_metadata(iteration_dir)
        has_heatmaps = bool(heatmap_metadata.get("samples"))

        # Run VLM analysis if we have images and service
        vlm_analysis = {}
        hypothesis_updates = []
        new_hypotheses = []

        if misclassified and self._has_vlm_capability() and has_heatmaps:
            vlm_analysis = self._run_vlm_analysis_with_heatmaps_and_hypothesis(
                misclassified,
                idea,
                model_summary,
                confusion_patterns,
                input_data,
                heatmap_metadata,
            )
            hypothesis_updates = self._validate_hypothesis_updates(
                vlm_analysis.get("hypothesis_updates", [])
            )
            new_hypotheses = self._validate_new_hypotheses(
                vlm_analysis.get("new_hypotheses", [])
            )

        output = {
            "agent": "qualitative",
            "status": "success" if vlm_analysis and not vlm_analysis.get("error") else "error",
            "timestamp": datetime.now().isoformat(),
            "actionable_feedback": vlm_analysis.get("actionable_feedback", ""),
            "overall_summary": vlm_analysis.get("overall_summary", ""),
            "num_misclassified_samples": len(misclassified) if misclassified else 0,
            "confusion_patterns": confusion_patterns,
            "top_errors": misclassified[:10] if misclassified else [],
            "vlm_analysis": _strip_duplicate_fields_from_llm_analysis(
                vlm_analysis,
                ["actionable_feedback", "overall_summary", "hypothesis_updates", "new_hypotheses"],
            ),
            "architecture_context": model_summary[:500] if model_summary else None,
            # Hypothesis evidence outputs (for CausalMemory integration)
            "hypothesis_updates": hypothesis_updates,
            "new_hypotheses": new_hypotheses,
        }

        # Save output
        if iteration_dir:
            self._save_agent_output(
                Path(iteration_dir),
                "qualitative",
                output,
                prompts=vlm_analysis.get("prompts_used"),
                node_id=model_id,
                iteration=iteration,
            )

        return output

    def _load_misclassified_metadata(self, iteration_dir: Optional[str]) -> List[Dict[str, Any]]:
        """Load misclassified images metadata."""
        if not iteration_dir:
            return []
        
        metadata_path = Path(iteration_dir) / "misclassified_images" / "misclassified_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path) as f:
                    return json.load(f)
            except Exception:
                pass
        return []
    
    def _load_model_summary(self, iteration_dir: Optional[str]) -> Optional[str]:
        """Load model architecture summary."""
        if not iteration_dir:
            return None
        
        summary_path = Path(iteration_dir) / "model_summary.txt"
        return self._read_file_safe(summary_path, max_chars=3000)
    
    def _load_detailed_evaluation(self, iteration_dir: Optional[str]) -> Dict[str, Any]:
        """Load detailed evaluation JSON."""
        if not iteration_dir:
            return {}
        
        eval_path = Path(iteration_dir) / "detailed_evaluation.json"
        if eval_path.exists():
            try:
                with open(eval_path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}
    
    def _analyze_confusion_patterns(self, confusion_matrix: List[List[int]]) -> Dict[str, Any]:
        """Analyze confusion matrix for systematic patterns."""
        if not confusion_matrix or len(confusion_matrix) != 10:
            return {}
        
        cifar_classes = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        # Find most confused pairs
        confusions = []
        for i in range(10):
            for j in range(10):
                if i != j and confusion_matrix[i][j] > 0:
                    confusions.append({
                        "true_class": cifar_classes[i],
                        "predicted_class": cifar_classes[j],
                        "count": confusion_matrix[i][j],
                    })
        
        confusions.sort(key=lambda x: x["count"], reverse=True)
        
        # Known semantic similarity groups
        animals = {"bird", "cat", "deer", "dog", "frog", "horse"}
        vehicles = {"airplane", "automobile", "ship", "truck"}
        
        # Count inter-group vs intra-group confusions
        intra_animal = 0
        intra_vehicle = 0
        inter_group = 0
        
        for conf in confusions:
            true_in_animals = conf["true_class"] in animals
            pred_in_animals = conf["predicted_class"] in animals
            
            if true_in_animals and pred_in_animals:
                intra_animal += conf["count"]
            elif not true_in_animals and not pred_in_animals:
                intra_vehicle += conf["count"]
            else:
                inter_group += conf["count"]
        
        patterns = {
            "top_confusions": confusions[:10],
            "intra_animal_confusions": intra_animal,
            "intra_vehicle_confusions": intra_vehicle,
            "inter_group_confusions": inter_group,
            "semantic_similarity_dominant": intra_animal + intra_vehicle > inter_group * 2,
        }
        
        return patterns
    
    def _has_vlm_capability(self) -> bool:
        """Check if VLM is available."""
        return (
            hasattr(self, "service") and
            self.service is not None and
            hasattr(self.service, "generate_text_with_images")
        )
    
    def _load_heatmap_metadata(self, iteration_dir: Optional[str]) -> Dict[str, Any]:
        """Load heatmap metadata if available."""
        if not iteration_dir:
            return {}

        metadata_path = Path(iteration_dir) / "misclassified_images" / "heatmap_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _build_heatmap_image_ordering(self, heatmap_method: str) -> str:
        """Build a description of image ordering for the VLM prompt."""
        if heatmap_method == "attention_rollout":
            return (
                "For each misclassified sample, images are provided in this order:\n"
                "1. Original misclassified image\n"
                "2. Attention heatmap overlay (class-agnostic — shows where the model attends spatially)"
            )
        else:
            method_name = "GradCAM" if heatmap_method == "gradcam" else "Input Gradient Saliency"
            return (
                f"For each misclassified sample, images are provided in this order:\n"
                f"1. Original misclassified image\n"
                f"2. {method_name} heatmap for the PREDICTED (wrong) class — shows what the model focused on for its wrong prediction\n"
                f"3. {method_name} heatmap for the TRUE (correct) class — shows what the model should have focused on"
            )

    def _collect_heatmap_images(
        self,
        misclassified: List[Dict[str, Any]],
        heatmap_metadata: Dict[str, Any],
        num_samples: int,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Collect image paths (original + heatmaps) for VLM analysis.

        Returns:
            Tuple of (image_paths, samples_info)
        """
        heatmap_method = heatmap_metadata.get("method", "")
        heatmap_samples = heatmap_metadata.get("samples", [])

        # Build lookup from heatmap metadata by sample index
        heatmap_by_index = {}
        for hs in heatmap_samples:
            heatmap_by_index[hs.get("index")] = hs

        image_paths = []
        samples_info = []

        for sample in misclassified[:num_samples]:
            if "image_path" not in sample or not Path(sample["image_path"]).exists():
                continue

            image_paths.append(sample["image_path"])

            # Add heatmap images if available
            hm_data = heatmap_by_index.get(sample.get("index"))
            if hm_data:
                if heatmap_method == "attention_rollout":
                    hm_path = hm_data.get("heatmap_path", "")
                    if hm_path and Path(hm_path).exists():
                        image_paths.append(hm_path)
                else:
                    pred_path = hm_data.get("heatmap_predicted_path", "")
                    true_path = hm_data.get("heatmap_true_path", "")
                    if pred_path and Path(pred_path).exists():
                        image_paths.append(pred_path)
                    if true_path and Path(true_path).exists():
                        image_paths.append(true_path)

            samples_info.append({
                "true_class": sample.get("true_class"),
                "predicted_class": sample.get("predicted_class"),
                "confidence": sample.get("confidence"),
                "true_class_confidence": sample.get("true_class_confidence"),
                "top3_predictions": sample.get("top3_predictions"),
            })

        return image_paths, samples_info

    def _run_vlm_analysis_with_heatmaps_and_hypothesis(
        self,
        misclassified: List[Dict[str, Any]],
        idea: Dict[str, Any],
        model_summary: Optional[str],
        confusion_patterns: Dict[str, Any],
        input_data: Dict[str, Any],
        heatmap_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run VLM analysis with heatmap overlays and hypothesis evaluation."""
        num_samples = self.feedback_config.get("num_error_samples", 5)
        vlm_model = self.feedback_config.get("vlm_model", "gpt-5-mini")
        heatmap_method = heatmap_metadata.get("method", "unknown")

        image_paths, samples_info = self._collect_heatmap_images(
            misclassified, heatmap_metadata, num_samples
        )

        if not image_paths:
            return {"error": "No misclassified images available"}

        system_prompt_name = self.prompt_config.get(
            "heatmap_hypothesis_system", "qualitative_system_prompt"
        )
        user_prompt_name = self.prompt_config.get(
            "heatmap_hypothesis_user", "qualitative_user_prompt"
        )
        system_prompt = load_prompt(system_prompt_name)
        user_template = load_prompt(user_prompt_name)

        research_direction = input_data.get("research_direction", "N/A")
        architecture_summary = self._build_architecture_summary(idea)
        samples_context = json.dumps(samples_info, indent=2)
        confusion_context = json.dumps(confusion_patterns.get("top_confusions", [])[:5])
        tested_hypothesis_section = self._format_tested_hypothesis(input_data)
        image_ordering = self._build_heatmap_image_ordering(heatmap_method)

        try:
            user_prompt = user_template.format(
                research_direction=research_direction,
                architecture_summary=architecture_summary,
                samples_context=samples_context,
                confusion_context=confusion_context,
                tested_hypothesis_section=tested_hypothesis_section,
                heatmap_method=heatmap_method,
                image_ordering=image_ordering,
            )
        except KeyError:
            user_prompt = (
                f"Analyze misclassified images with {heatmap_method} heatmaps.\n"
                f"Research: {research_direction}\n"
                f"Architecture: {architecture_summary}\n"
                f"Samples: {samples_context}\n"
                f"Hypotheses: {tested_hypothesis_section}\n"
                f"{image_ordering}"
            )

        try:
            raw_text = self.service.generate_text_with_images(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                images=image_paths,
                model=vlm_model,
                temperature=0.3,
            )
            parsed = self._parse_json_response(raw_text)
            parsed["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            parsed["images_analyzed"] = len(image_paths)
            parsed["heatmap_method"] = heatmap_method
            return parsed
        except Exception as e:
            return {"error": str(e)}

    def _build_architecture_summary(self, idea: Dict[str, Any]) -> str:
        """Build architecture summary from idea dict (no code)."""
        title = idea.get("title", "N/A")
        description = idea.get("description") or idea.get("summary", "")
        intuition = idea.get("intuition") or idea.get("hypothesis", "")

        lines = [f"Title: {title}"]
        if description:
            lines.append(f"\nDescription:\n{description}")
        if intuition:
            lines.append(f"\nIntuition:\n{intuition}")
        return "\n".join(lines)

    def _format_tested_hypothesis(self, input_data: Dict[str, Any]) -> str:
        """Format the tested hypothesis section.

        Shows ALL hypotheses from brainstorming output: both new_hypotheses and
        existing_hypotheses merged together as a simple text list.

        existing_hypotheses from brainstorming can be either:
        - String IDs (e.g., ["hyp_X", "hyp_Y"]) - looked up from CausalMemory context
        - Dicts with "claim" field (legacy format)
        """
        idea = input_data.get("idea", {}) or {}
        hypothesis_texts = []

        # Build lookup map from CausalMemory context for resolving hypothesis IDs
        causal_hypotheses = input_data.get("existing_hypotheses", [])
        hyp_id_to_text = {}
        for hyp in causal_hypotheses:
            if isinstance(hyp, dict) and "id" in hyp and "text" in hyp:
                hyp_id_to_text[hyp["id"]] = hyp["text"]

        # Extract texts from new_hypotheses (use "text" field)
        for hyp in idea.get("new_hypotheses", []):
            if isinstance(hyp, dict):
                text = hyp.get("text", "")
                if text:
                    hypothesis_texts.append(text)

        # Extract texts from existing_hypotheses (preserve IDs for feedback agents)
        for hyp in idea.get("existing_hypotheses", []):
            if isinstance(hyp, str):
                # String ID - look up from CausalMemory context, preserve ID prefix
                text = hyp_id_to_text.get(hyp, "")
                if text:
                    hypothesis_texts.append(f"[{hyp}] {text}")
            elif isinstance(hyp, dict):
                # Legacy format with "claim" field
                text = hyp.get("claim", "")
                if text:
                    hypothesis_texts.append(text)

        if not hypothesis_texts:
            # Backward compatibility: fall back to old format
            hyp_text = input_data.get("tested_hypothesis_text")
            if hyp_text:
                return f'- "{hyp_text}"'
            return "No hypotheses were specified for this architecture."

        # Format as simple text list
        return "\n".join([f'- "{text}"' for text in hypothesis_texts])

    def _validate_hypothesis_updates(self, updates: List[Any]) -> List[Dict[str, Any]]:
        """Validate and clean hypothesis updates from QualitativeAgent."""
        if not isinstance(updates, list):
            return []

        validated = []
        for update in updates:
            if not isinstance(update, dict):
                continue

            hyp_id = update.get("hyp_id")
            evidence_type = update.get("evidence_type", "").lower()
            strength = update.get("strength", 0.5)
            reasoning = update.get("reasoning", "")

            # Validate evidence type
            if evidence_type not in ("supports", "contradicts", "neutral"):
                continue

            # Validate strength
            try:
                strength = float(strength)
                strength = max(0.0, min(1.0, strength))
            except (ValueError, TypeError):
                strength = 0.5

            if hyp_id:
                validated.append({
                    "hyp_id": hyp_id,
                    "evidence_type": evidence_type,
                    "strength": strength,
                    "reasoning": str(reasoning)[:500],
                })

        return validated

    def _validate_new_hypotheses(self, hypotheses: List[Any]) -> List[Dict[str, Any]]:
        """Validate and clean new hypotheses from QualitativeAgent."""
        if not isinstance(hypotheses, list):
            return []

        validated = []
        for hyp in hypotheses[:3]:  # Limit to 3 new hypotheses
            if not isinstance(hyp, dict):
                continue

            text = hyp.get("text", "")
            if not text or len(text) < 10:
                continue

            tags = hyp.get("tags", [])
            if not isinstance(tags, list):
                tags = []

            # Ensure error_pattern tag is present
            if "error_pattern" not in tags:
                tags.append("error_pattern")

            tags = [str(t)[:30] for t in tags[:5]]

            initial_confidence = hyp.get("initial_confidence", 0.5)
            try:
                initial_confidence = float(initial_confidence)
                initial_confidence = max(0.1, min(0.9, initial_confidence))
            except (ValueError, TypeError):
                initial_confidence = 0.5

            validated.append({
                "text": str(text)[:500],
                "tags": tags,
                "initial_confidence": initial_confidence,
                "reasoning": str(hyp.get("reasoning", ""))[:300],
            })

        return validated

# =============================================================================
# Causal Insight Agent
# =============================================================================

class CausalAgent(BaseFeedbackAgent):
    """Analyzes causal relationships between architecture changes and performance.
    
    Focuses on:
    - Parent-child architecture differences
    - Correlation between changes and performance deltas
    - Historical patterns in evolutionary lineage
    - Testable hypotheses generation
    - Hypothesis evaluation (supports/contradicts/neutral)
    - New hypothesis discovery
    
    Outputs structured hypothesis updates compatible with CausalMemory.
    """
    
    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Analyze causal relationships and evaluate hypotheses.
        
        Args:
            input_data: Dictionary containing:
                # Existing fields:
                - experiment_results: dict with status, metrics, etc.
                - idea: dict with title, hypothesis, etc.
                - model_id: str identifying the current node
                - iteration_dir: str path to iteration directory
                
                # NEW fields for hypothesis tracking:
                - tested_hypothesis_id: Optional[str] - which hypothesis was being tested
                - tested_hypothesis_text: Optional[str] - the hypothesis statement
                - hypothesis_prediction: Optional[dict] - {"if_supports": "...", "if_contradicts": "..."}
                - existing_hypotheses: Optional[List[dict]] - list of current hypotheses from CausalMemory
                    Each hypothesis dict has: id, text, confidence, supporting_count, contradicting_count
            
            memory: TreeMemory or similar memory object
            
        Returns:
            Dictionary with:
            - status: "success" or "error"
            - causal_analysis: str - Free-form text analysis
            - hypothesis_updates: List[dict] - Updates to tested hypotheses
            - new_hypotheses: List[dict] - New hypotheses discovered
            - actionable_feedback: str - Summary for brainstorming
            - llm_analysis: dict - Raw LLM response
        """
        try:
            results = input_data.get("experiment_results", {}) or {}
            idea = input_data.get("idea", {}) or {}
            model_id = input_data.get("model_id", "")
            iteration_dir = input_data.get("iteration_dir")
            iteration = input_data.get("iteration")

            # Get parent and child code
            node = memory.get_node(model_id) if hasattr(memory, "get_node") else None
            
            parent_code = None
            parent_idea = None
            parent_results = {}
            child_code = self._get_current_code(node, iteration_dir)
            
            if node and node.parent_id:
                parent_node = memory.get_node(node.parent_id)
                if parent_node:
                    parent_code = self._get_best_code(parent_node)
                    parent_idea = parent_node.idea
                    parent_results = self._get_parent_results(parent_node)
            
            # Generate code diff
            code_diff = self._generate_code_diff(parent_code, child_code) if parent_code and child_code else None
            
            # Get performance delta
            performance_delta = self._get_performance_delta(node, memory)
            
            # Get evolutionary history
            lineage_depth = self.feedback_config.get("lineage_depth", 1)
            history = self._collect_evolutionary_history(memory, model_id, lineage_depth)
            
            # Compute changes for the prompt
            child_results = results.get("metrics", {})
            changes = self._compute_changes(parent_results, child_results)
            
            # Build user prompt with hypothesis context
            user_prompt = self._build_user_prompt(
                input_data=input_data,
                parent_idea=parent_idea,
                child_idea=idea,
                parent_results=parent_results,
                child_results=child_results,
                changes=changes,
            )
            
            # Generate LLM analysis with hypothesis-aware prompts
            llm_analysis = self._generate_llm_analysis_with_hypothesis(user_prompt)
            
            # Extract structured outputs
            hypothesis_updates = self._validate_hypothesis_updates(
                llm_analysis.get("hypothesis_updates", []),
                input_data.get("tested_hypothesis_id")
            )
            new_hypotheses = self._validate_new_hypotheses(
                llm_analysis.get("new_hypotheses", [])
            )
            
            # Store causal insights if enabled (legacy support)
            if llm_analysis.get("causal_patterns"):
                self._store_causal_insights(memory, model_id, llm_analysis.get("causal_patterns", []))
            
            output = {
                "agent": "causal",
                "status": "success",
                "timestamp": datetime.now().isoformat(),
                
                # New structured outputs for CausalMemory integration
                "causal_analysis": llm_analysis.get("causal_analysis", ""),
                "hypothesis_updates": hypothesis_updates,
                "new_hypotheses": new_hypotheses,
                
                # Existing outputs (backward compatible)
                "actionable_feedback": llm_analysis.get("actionable_feedback", ""),
                "overall_summary": llm_analysis.get("overall_summary", ""),
                "parent_id": node.parent_id if node else None,
                "has_parent_code": parent_code is not None,
                "has_child_code": child_code is not None,
                "code_diff_available": code_diff is not None,
                "performance_delta": performance_delta,
                "evolutionary_history_depth": len(history) if history else 0,
                "llm_analysis": _strip_duplicate_fields_from_llm_analysis(
                    llm_analysis,
                    ["causal_analysis", "hypothesis_updates", "new_hypotheses", "actionable_feedback", "overall_summary"],
                ),
            }
            
            # Save output
            if iteration_dir:
                # Also save the full diff
                if code_diff:
                    diff_path = Path(iteration_dir) / "feedback" / "parent_child_diff.txt"
                    diff_path.parent.mkdir(parents=True, exist_ok=True)
                    diff_path.write_text(code_diff)

                self._save_agent_output(
                    Path(iteration_dir),
                    "causal",
                    output,
                    prompts=llm_analysis.get("prompts_used"),
                    node_id=model_id,
                    iteration=iteration,
                )

            return output
            
        except Exception as e:
            import logging
            logging.error(f"CausalAgent error: {e}")
            return {
                "agent": "causal",
                "status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "causal_analysis": "",
                "hypothesis_updates": [],
                "new_hypotheses": [],
                "actionable_feedback": "",
            }

    def _build_architecture_summary(self, idea: Dict[str, Any]) -> str:
        """Build architecture summary from idea dict (no code).

        Args:
            idea: The brainstormed idea dictionary

        Returns:
            Formatted architecture summary string
        """
        title = idea.get("title", "N/A")
        # Use description (new) or summary (legacy)
        description = idea.get("description") or idea.get("summary", "")
        # Use intuition (new) or hypothesis (legacy)
        intuition = idea.get("intuition") or idea.get("hypothesis", "")

        lines = [f"Title: {title}"]

        if description:
            lines.append(f"\nDescription:\n{description}")

        if intuition:
            lines.append(f"\nIntuition:\n{intuition}")

        return "\n".join(lines)

    def _build_performance_comparison_table(
        self,
        parent_results: Dict[str, Any],
        child_results: Dict[str, Any],
        changes: Dict[str, str],
    ) -> str:
        """Build markdown performance comparison table.

        Args:
            parent_results: Parent experiment metrics
            child_results: Child experiment metrics
            changes: Pre-computed change strings

        Returns:
            Markdown formatted table string
        """
        def fmt_metric(val, is_pct=False):
            if val is None:
                return "N/A"
            if isinstance(val, (int, float)):
                return f"{val:.4f}" if is_pct else f"{val:,}"
            return str(val)

        parent_accuracy = fmt_metric(
            parent_results.get("accuracy", parent_results.get("top1_accuracy")), True
        )
        parent_params = fmt_metric(
            parent_results.get("model_parameters", parent_results.get("params"))
        )
        parent_flops = fmt_metric(parent_results.get("flops"))

        child_accuracy = fmt_metric(
            child_results.get("accuracy", child_results.get("top1_accuracy")), True
        )
        child_params = fmt_metric(
            child_results.get("model_parameters", child_results.get("params"))
        )
        child_flops = fmt_metric(child_results.get("flops"))

        return f"""## Performance Comparison

| Metric | Parent | Child | Change |
|--------|--------|-------|--------|
| Accuracy | {parent_accuracy} | {child_accuracy} | {changes.get("accuracy_change", "N/A")} |
| Parameters | {parent_params} | {child_params} | {changes.get("params_change", "N/A")} |
| FLOPs | {parent_flops} | {child_flops} | {changes.get("flops_change", "N/A")} |"""

    def _get_parent_results(self, parent_node: Any) -> Dict[str, Any]:
        """Get best experiment results from parent node."""
        if not parent_node or not parent_node.experiments:
            return {}
        
        best_exp = None
        best_acc = -1
        for exp in parent_node.experiments:
            metrics = exp.get("metrics", {})
            acc = metrics.get("accuracy", metrics.get("top1_accuracy", 0))
            if acc > best_acc:
                best_acc = acc
                best_exp = exp
        
        if best_exp:
            return best_exp.get("metrics", {})
        return {}
    
    def _compute_changes(
        self,
        parent_results: Dict[str, Any],
        child_results: Dict[str, Any]
    ) -> Dict[str, str]:
        """Compute change values for the prompt."""
        def format_change(parent_val, child_val):
            if parent_val is None or child_val is None:
                return "N/A"
            try:
                diff = float(child_val) - float(parent_val)
                sign = "+" if diff >= 0 else ""
                return f"{sign}{diff:.4f}"
            except (ValueError, TypeError):
                return "N/A"
        
        return {
            "accuracy_change": format_change(
                parent_results.get("accuracy", parent_results.get("top1_accuracy")),
                child_results.get("accuracy", child_results.get("top1_accuracy"))
            ),
            "params_change": format_change(
                parent_results.get("model_parameters", parent_results.get("params")),
                child_results.get("model_parameters", child_results.get("params"))
            ),
            "flops_change": format_change(
                parent_results.get("flops"),
                child_results.get("flops")
            ),
        }
    
    def _build_user_prompt(
        self,
        input_data: Dict[str, Any],
        parent_idea: Optional[Dict[str, Any]],
        child_idea: Dict[str, Any],
        parent_results: Dict[str, Any],
        child_results: Dict[str, Any],
        changes: Dict[str, str],
    ) -> str:
        """Build user prompt with hypothesis context.

        Args:
            input_data: Full input data dict (for research_direction, hypothesis context)
            parent_idea: Parent node's idea dict (or None if root node)
            child_idea: Current node's idea dict
            parent_results: Parent experiment metrics
            child_results: Child experiment metrics
            changes: Pre-computed change strings

        Returns:
            Formatted user prompt string
        """
        # Load template using configurable prompt name
        user_prompt_name = self.prompt_config.get("user", "causal_user_prompt")
        user_template = load_prompt(user_prompt_name)

        # Build architecture summaries using the same format as QuantitativeAgent
        parent_architecture = (
            self._build_architecture_summary(parent_idea)
            if parent_idea else "No parent (root node)"
        )
        proposed_architecture = self._build_architecture_summary(child_idea)

        # Build performance comparison table
        performance_comparison = self._build_performance_comparison_table(
            parent_results, child_results, changes
        )

        # Format tested hypothesis section
        tested_hypothesis_section = self._format_tested_hypothesis(input_data)

        # Get research direction
        research_direction = input_data.get("research_direction", "N/A")

        # Fill template
        try:
            return user_template.format(
                research_direction=research_direction,
                parent_architecture=parent_architecture,
                proposed_architecture=proposed_architecture,
                performance_comparison=performance_comparison,
                tested_hypothesis_section=tested_hypothesis_section,
            )
        except KeyError as e:
            # Fallback: if template has different placeholders (legacy support)
            import logging
            logging.warning(f"CausalAgent: Template key error {e}, using fallback format")
            return f"""Research Direction: {research_direction}

Parent Architecture:
{parent_architecture}

Proposed Architecture:
{proposed_architecture}

{performance_comparison}

Hypotheses Being Tested:
{tested_hypothesis_section}"""
    
    def _format_tested_hypothesis(self, input_data: Dict[str, Any]) -> str:
        """Format the tested hypothesis section.

        Shows ALL hypotheses from brainstorming output: both new_hypotheses and
        existing_hypotheses merged together as a simple text list (no metadata).
        Consistent with QuantitativeAgent and QualitativeAgent.

        existing_hypotheses from brainstorming can be either:
        - String IDs (e.g., ["hyp_X", "hyp_Y"]) - looked up from CausalMemory context
        - Dicts with "claim" field (legacy format)
        """
        idea = input_data.get("idea", {}) or {}
        hypothesis_texts = []

        # Build lookup map from CausalMemory context for resolving hypothesis IDs
        causal_hypotheses = input_data.get("existing_hypotheses", [])
        hyp_id_to_text = {}
        for hyp in causal_hypotheses:
            if isinstance(hyp, dict) and "id" in hyp and "text" in hyp:
                hyp_id_to_text[hyp["id"]] = hyp["text"]

        # Extract texts from new_hypotheses (use "text" field)
        for hyp in idea.get("new_hypotheses", []):
            if isinstance(hyp, dict):
                text = hyp.get("text", "")
                if text:
                    hypothesis_texts.append(text)

        # Extract texts from existing_hypotheses (preserve IDs for feedback agents)
        for hyp in idea.get("existing_hypotheses", []):
            if isinstance(hyp, str):
                # String ID - look up from CausalMemory context, preserve ID prefix
                text = hyp_id_to_text.get(hyp, "")
                if text:
                    hypothesis_texts.append(f"[{hyp}] {text}")
            elif isinstance(hyp, dict):
                # Legacy format with "claim" field
                text = hyp.get("claim", "")
                if text:
                    hypothesis_texts.append(text)

        if not hypothesis_texts:
            # Backward compatibility: fall back to old format
            hyp_text = input_data.get("tested_hypothesis_text")
            if hyp_text:
                return f'- "{hyp_text}"'
            return "No hypotheses were specified for this architecture."

        # Format as simple text list
        return "\n".join([f'- "{text}"' for text in hypothesis_texts])

    def _format_existing_hypotheses(self, input_data: Dict[str, Any]) -> str:
        """Format existing hypotheses for context."""
        hypotheses = input_data.get("existing_hypotheses", [])
        
        if not hypotheses:
            return "No existing hypotheses in memory."
        
        lines = []
        for h in hypotheses[:10]:  # Limit to 10 for context length
            conf = h.get("confidence", 0.5)
            conf_str = f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf)
            lines.append(
                f"- [{h.get('id', 'N/A')}] (conf: {conf_str}) \"{h.get('text', 'N/A')}\""
            )
        
        return "\n".join(lines)
    
    def _generate_llm_analysis_with_hypothesis(self, user_prompt: str) -> Dict[str, Any]:
        """Generate LLM-based causal analysis with hypothesis evaluation."""
        if not hasattr(self, "service") or self.service is None:
            return {"error": "No LLM service available"}
        
        # Load system prompt (using configurable name)
        system_prompt_name = self.prompt_config.get("system", "causal_system_prompt")
        system_prompt = load_prompt(system_prompt_name)
        
        model_name = self.feedback_config.get("model", getattr(self.config, "model", "gpt-5-mini"))
        temperature = getattr(self.config, "temperature", 0.3)
        
        try:
            raw_text = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=model_name,
                temperature=temperature,
            )
            parsed = self._parse_json_response(raw_text)
            parsed["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return parsed
        except Exception as e:
            return {"error": str(e)}
    
    def _validate_hypothesis_updates(
        self,
        updates: List[Any],
        tested_hyp_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Validate and clean hypothesis updates."""
        if not isinstance(updates, list):
            return []
        
        validated = []
        for update in updates:
            if not isinstance(update, dict):
                continue
            
            # Ensure required fields
            hyp_id = update.get("hyp_id")
            evidence_type = update.get("evidence_type", "").lower()
            strength = update.get("strength", 0.5)
            reasoning = update.get("reasoning", "")
            
            # Validate evidence type
            if evidence_type not in ("supports", "contradicts", "neutral"):
                continue
            
            # Validate strength
            try:
                strength = float(strength)
                strength = max(0.0, min(1.0, strength))
            except (ValueError, TypeError):
                strength = 0.5
            
            # If tested_hyp_id was provided, ensure update matches
            if tested_hyp_id and hyp_id != tested_hyp_id:
                hyp_id = tested_hyp_id
            
            if hyp_id:
                validated.append({
                    "hyp_id": hyp_id,
                    "evidence_type": evidence_type,
                    "strength": strength,
                    "reasoning": str(reasoning)[:500],  # Limit length
                })
        
        return validated
    
    def _validate_new_hypotheses(self, hypotheses: List[Any]) -> List[Dict[str, Any]]:
        """Validate and clean new hypotheses from CausalAgent.

        Consistent with QuantitativeAgent (adds 'efficiency' tag) and
        QualitativeAgent (adds 'error_pattern' tag).
        """
        if not isinstance(hypotheses, list):
            return []

        validated = []
        for hyp in hypotheses[:3]:  # Limit to 3 new hypotheses
            if not isinstance(hyp, dict):
                continue

            text = hyp.get("text", "")
            if not text or len(text) < 10:
                continue

            tags = hyp.get("tags", [])
            if not isinstance(tags, list):
                tags = []

            # Ensure causal-related tag is present (matches pattern of other agents)
            causal_tags = {"causal", "architecture", "structural", "mechanism", "pattern"}
            if not any(tag in causal_tags for tag in tags):
                tags.append("causal")

            tags = [str(t)[:30] for t in tags[:5]]  # Limit tags

            initial_confidence = hyp.get("initial_confidence", 0.5)
            try:
                initial_confidence = float(initial_confidence)
                initial_confidence = max(0.1, min(0.9, initial_confidence))
            except (ValueError, TypeError):
                initial_confidence = 0.5

            validated.append({
                "text": str(text)[:500],  # Limit length
                "tags": tags,
                "initial_confidence": initial_confidence,
                "reasoning": str(hyp.get("reasoning", ""))[:300],
            })

        return validated
    
    def _get_current_code(self, node: Any, iteration_dir: Optional[str]) -> Optional[str]:
        """Get current iteration's model code."""
        if iteration_dir:
            model_path = Path(iteration_dir) / "model.py"
            if model_path.exists():
                return self._read_file_safe(model_path, max_chars=15000)
        
        if node and node.code_attempts:
            # Get best code attempt
            for attempt in reversed(node.code_attempts):
                code = attempt.get("code") or attempt.get("model_code")
                if code:
                    return code
        
        return None
    
    def _get_best_code(self, node: Any) -> Optional[str]:
        """Get best performing code from a node."""
        if not node:
            return None
        
        # Try to find code from best experiment
        best_acc = -1
        best_code_path = None
        
        for exp in node.experiments or []:
            metrics = exp.get("metrics", {})
            acc = metrics.get("accuracy", metrics.get("top1_accuracy", 0))
            if acc > best_acc:
                best_acc = acc
                # Try to get model path from experiment
                execution = exp.get("execution", {})
                stdout_log = execution.get("stdout_log")
                if stdout_log:
                    model_path = Path(stdout_log).parent / "model.py"
                    if model_path.exists():
                        best_code_path = model_path
        
        if best_code_path:
            return self._read_file_safe(best_code_path, max_chars=15000)
        
        # Fall back to last code attempt
        if node.code_attempts:
            for attempt in reversed(node.code_attempts):
                code = attempt.get("code") or attempt.get("model_code")
                if code:
                    return code
        
        return None
    
    def _generate_code_diff(self, parent_code: str, child_code: str) -> str:
        """Generate unified diff between parent and child code."""
        parent_lines = parent_code.splitlines(keepends=True)
        child_lines = child_code.splitlines(keepends=True)
        
        diff = difflib.unified_diff(
            parent_lines,
            child_lines,
            fromfile="parent/model.py",
            tofile="child/model.py",
            lineterm="",
        )
        
        return "".join(diff)
    
    def _get_performance_delta(self, node: Any, memory: Any) -> Optional[Dict[str, Any]]:
        """Get performance delta between this node and parent."""
        if not node or not node.parent_id:
            return None

        parent = memory.get_node(node.parent_id) if hasattr(memory, "get_node") else None
        if not parent:
            return None

        # Get best accuracy from current node
        curr_best = node.best_accuracy if hasattr(node, "best_accuracy") else 0
        parent_best = parent.best_accuracy if hasattr(parent, "best_accuracy") else 0

        return {
            "current_best_accuracy": curr_best,
            "parent_best_accuracy": parent_best,
            "accuracy_delta": curr_best - parent_best,
            "improved": curr_best > parent_best,
        }
    
    def _collect_evolutionary_history(
        self,
        memory: Any,
        model_id: str,
        depth: int
    ) -> List[Dict[str, Any]]:
        """Collect evolutionary history up to specified depth."""
        if not hasattr(memory, "get_node"):
            return []
        
        history = []
        current_id = model_id
        steps = 0
        
        # -1 means full lineage
        max_steps = depth if depth > 0 else 100
        
        while current_id and steps < max_steps:
            node = memory.get_node(current_id)
            if not node:
                break
            
            history.append({
                "node_id": current_id,
                "idea_title": node.idea.get("title") if node.idea else None,
                "best_accuracy": node.best_accuracy if hasattr(node, "best_accuracy") else None,
                "generation": node.generation if hasattr(node, "generation") else None,
            })
            
            current_id = node.parent_id
            steps += 1
        
        return list(reversed(history))  # Oldest first
    
    def _store_causal_insights(
        self,
        memory: Any,
        model_id: str,
        patterns: List[str]
    ) -> None:
        """Store discovered causal patterns in memory."""
        if not hasattr(memory, "add_causal_insight"):
            # Add method dynamically if not present
            if hasattr(memory, "__dict__"):
                if "causal_insights" not in memory.__dict__:
                    memory.causal_insights = []
                memory.causal_insights.extend([
                    {"model_id": model_id, "pattern": p, "timestamp": datetime.now().isoformat()}
                    for p in patterns
                ])
    
    def _generate_llm_analysis(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate LLM-based causal analysis."""
        if not hasattr(self, "service") or self.service is None:
            return {"error": "No LLM service available"}
        
        # Load prompts from files (using configurable names)
        system_prompt_name = self.prompt_config.get("system", "causal_system_prompt")
        user_prompt_name = self.prompt_config.get("user", "causal_user_prompt")
        system_prompt = load_prompt(system_prompt_name)
        user_template = load_prompt(user_prompt_name)
        user_prompt = user_template.format(context=json.dumps(context, indent=2, ensure_ascii=False))
        
        model_name = self.feedback_config.get("model", getattr(self.config, "model", "gpt-5-mini"))
        temperature = getattr(self.config, "temperature", 0.3)
        
        try:
            raw_text = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=model_name,
                temperature=temperature,
            )
            parsed = self._parse_json_response(raw_text)
            parsed["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return parsed
        except Exception as e:
            return {"error": str(e)}
    
# =============================================================================
# Diagnostic Agent (for timeout and failed experiments)
# =============================================================================

class DiagnosticAgent(BaseFeedbackAgent):
    """Analyzes failed or timed-out experiments to identify root causes.

    Only activated when status is "timeout" or "failed".
    Focuses on:
    - Parsing error messages and logs
    - Identifying problematic architectural components
    - Analyzing computational bottlenecks for timeouts
    - Providing actionable fix recommendations
    """

    def _build_architecture_summary(self, idea: Dict[str, Any]) -> str:
        """Build architecture summary from idea dict (no code).

        Args:
            idea: The brainstormed idea dictionary

        Returns:
            Formatted architecture summary string
        """
        title = idea.get("title", "N/A")
        # Use description (new) or summary (legacy)
        description = idea.get("description") or idea.get("summary", "")
        # Use intuition (new) or hypothesis (legacy)
        intuition = idea.get("intuition") or idea.get("hypothesis", "")

        lines = [f"Title: {title}"]

        if description:
            lines.append(f"\nDescription:\n{description}")

        if intuition:
            lines.append(f"\nIntuition:\n{intuition}")

        return "\n".join(lines)

    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Analyze failed or timed-out experiment to identify root cause."""
        results = input_data.get("experiment_results", {}) or {}
        idea = input_data.get("idea", {}) or {}
        iteration_dir = input_data.get("iteration_dir")
        model_id = input_data.get("model_id", "")
        iteration = input_data.get("iteration")

        status = (results.get("status") or "").lower()
        
        # Only run for timeout or failed experiments
        if status not in ("timeout", "failed"):
            return {
                "agent": "diagnostic",
                "timestamp": datetime.now().isoformat(),
                "skipped": True,
                "reason": f"Diagnostic agent only runs for timeout/failed experiments, got '{status}'",
            }
        
        # Extract execution information
        execution = results.get("execution", {})
        error_message = results.get("error", results.get("message", "No error message available"))
        
        # Load model code
        model_code = None
        if iteration_dir:
            model_code = self._read_file_safe(Path(iteration_dir) / "model.py", max_chars=15000)
        
        # Load full stdout and stderr logs from files
        stdout_full = "No stdout available"
        stderr_full = "No stderr available"
        if iteration_dir:
            stdout_log_path = execution.get("stdout_log")
            stderr_log_path = execution.get("stderr_log")
            if stdout_log_path:
                stdout_full = self._read_file_safe(stdout_log_path, max_chars=50000) or "No stdout available"
            if stderr_log_path:
                stderr_full = self._read_file_safe(stderr_log_path, max_chars=50000) or "No stderr available"
        
        # Build context for LLM
        research_direction = input_data.get("research_direction", "N/A")
        architecture_summary = self._build_architecture_summary(idea)

        context = {
            "status": status,
            "error_message": error_message,
            "started_at": execution.get("started_at", "N/A"),
            "ended_at": execution.get("ended_at", "N/A"),
            "timeout_seconds": execution.get("timeout_seconds", "N/A"),
            "timed_out": execution.get("timed_out", False),
            "research_direction": research_direction,
            "architecture_summary": architecture_summary,
            "model_code": model_code or "Model code not available",
            "stdout_full": stdout_full,
            "stderr_full": stderr_full,
        }

        # The released pipeline always runs with causal_memory enabled, so the
        # hypothesis-aware diagnostic prompts are always used.
        tested_hyp_id = input_data.get("tested_hypothesis_id")
        llm_analysis = self._generate_llm_analysis_with_hypothesis(context, input_data)

        evidence_updates = self._validate_evidence_updates(
            llm_analysis.get("evidence_updates", []),
            tested_hyp_id
        )
        implementation_notes = self._validate_implementation_notes(
            llm_analysis.get("implementation_notes", []),
            tested_hyp_id
        )
        # Validate new hypotheses (only for timeout, not code bugs)
        new_hypotheses = self._validate_new_hypotheses(
            llm_analysis.get("new_hypotheses", []),
            status
        )

        # Extract summary for quick reference
        summary = llm_analysis.get("summary", "")
        if not summary and isinstance(llm_analysis.get("root_cause"), str):
            # Truncate root_cause to create summary
            root_cause = llm_analysis.get("root_cause", "")
            summary = root_cause[:200] + "..." if len(root_cause) > 200 else root_cause

        output = {
            "agent": "diagnostic",
            "timestamp": datetime.now().isoformat(),
            "status_analyzed": status,
            "summary": summary,
            "actionable_feedback": summary,  # For consistency with other agents
            "root_cause": llm_analysis.get("root_cause", ""),
            "problematic_component": llm_analysis.get("problematic_component", ""),
            "contributing_factors": llm_analysis.get("contributing_factors", []),
            "recommended_fixes": llm_analysis.get("recommended_fixes", []),
            "estimated_impact": llm_analysis.get("estimated_impact", ""),
            # Hypothesis evidence outputs
            "evidence_updates": evidence_updates,
            "implementation_notes": implementation_notes,
            "new_hypotheses": new_hypotheses,
            "execution_info": {
                "started_at": context["started_at"],
                "ended_at": context["ended_at"],
                "timeout_seconds": context["timeout_seconds"],
                "timed_out": context["timed_out"],
            },
            "llm_analysis": _strip_duplicate_fields_from_llm_analysis(
                llm_analysis,
                [
                    "actionable_feedback", "summary", "root_cause", "problematic_component",
                    "contributing_factors", "recommended_fixes", "estimated_impact",
                    "evidence_updates", "implementation_notes", "new_hypotheses",
                ],
            ),
        }
        
        # Save output to iteration directory
        if iteration_dir:
            self._save_agent_output(
                Path(iteration_dir),
                "diagnostic",
                output,
                prompts=llm_analysis.get("prompts_used"),
                node_id=model_id,
                iteration=iteration,
            )

        return output

    def _build_tested_hypothesis_section(self, input_data: Dict[str, Any]) -> str:
        """Build the tested hypothesis context section for the prompt.

        Args:
            input_data: Input data containing tested_hypothesis_id and related context

        Returns:
            Formatted string describing the hypothesis being tested
        """
        tested_hyp_id = input_data.get("tested_hypothesis_id")
        tested_hyp_text = input_data.get("tested_hypothesis_text", "")
        hypothesis_prediction = input_data.get("hypothesis_prediction", {})

        if not tested_hyp_id:
            return "No specific hypothesis was being tested in this experiment."

        lines = [
            f"Hypothesis ID: {tested_hyp_id}",
            f"Hypothesis: {tested_hyp_text}",
        ]

        if hypothesis_prediction:
            lines.append(f"Prediction: {hypothesis_prediction}")

        return "\n".join(lines)

    def _generate_llm_analysis_with_hypothesis(
        self,
        context: Dict[str, Any],
        input_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate LLM-based diagnostic analysis with hypothesis evaluation support."""
        if not hasattr(self, "service") or self.service is None:
            return {"error": "No LLM service available"}

        # Build tested hypothesis section
        tested_hypothesis_section = self._build_tested_hypothesis_section(input_data)

        # Select system prompt based on status (timeout vs failed have different outputs)
        status = context["status"]
        if status == "timeout":
            system_prompt_name = self.prompt_config.get(
                "hypothesis_timeout_system", "diagnostic_timeout_system_prompt"
            )
        else:
            system_prompt_name = self.prompt_config.get(
                "hypothesis_failed_system", "diagnostic_failed_system_prompt"
            )
        system_prompt = load_prompt(system_prompt_name)

        # Use different user prompts based on status
        if status == "timeout":
            user_prompt_name = self.prompt_config.get(
                "hypothesis_timeout_user", "diagnostic_timeout_user_prompt"
            )
            user_template = load_prompt(user_prompt_name)
            user_prompt = user_template.format(
                timeout_seconds=context["timeout_seconds"],
                research_direction=context["research_direction"],
                architecture_summary=context["architecture_summary"],
                model_code=context["model_code"],
                stdout_full=context["stdout_full"],
                tested_hypothesis_section=tested_hypothesis_section,
            )
        else:  # status == "failed"
            user_prompt_name = self.prompt_config.get(
                "hypothesis_failed_user", "diagnostic_failed_user_prompt"
            )
            user_template = load_prompt(user_prompt_name)
            user_prompt = user_template.format(
                error_message=context["error_message"],
                research_direction=context["research_direction"],
                architecture_summary=context["architecture_summary"],
                model_code=context["model_code"],
                stdout_full=context["stdout_full"],
                stderr_full=context["stderr_full"],
                tested_hypothesis_section=tested_hypothesis_section,
            )

        model_name = self.feedback_config.get("model", getattr(self.config, "model", "gpt-5-mini"))
        temperature = getattr(self.config, "temperature", 0.2)

        try:
            raw_text = self.service.generate_text(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model=model_name,
                temperature=temperature,
            )
            parsed = self._parse_json_response(raw_text)
            parsed["prompts_used"] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            return parsed
        except Exception as e:
            return {"error": str(e)}

    def _validate_evidence_updates(
        self,
        updates: List[Any],
        tested_hyp_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Validate and clean evidence updates from DiagnosticAgent.

        Unlike other agents, DiagnosticAgent only supports 'not_testable' and 'contradicts'.
        """
        if not isinstance(updates, list):
            return []

        validated = []
        for update in updates:
            if not isinstance(update, dict):
                continue

            hyp_id = update.get("hyp_id")
            evidence_type = update.get("evidence_type", "").lower()
            strength = update.get("strength", 0.5)
            reasoning = update.get("reasoning", "")

            # DiagnosticAgent only allows not_testable or contradicts
            if evidence_type not in ("not_testable", "contradicts"):
                continue

            # Validate strength
            try:
                strength = float(strength)
                strength = max(0.0, min(1.0, strength))
            except (ValueError, TypeError):
                strength = 0.5

            # Use tested_hyp_id if hyp_id not provided
            if tested_hyp_id and not hyp_id:
                hyp_id = tested_hyp_id

            if hyp_id:
                validated.append({
                    "hyp_id": hyp_id,
                    "evidence_type": evidence_type,
                    "strength": strength,
                    "reasoning": str(reasoning)[:500],
                })

        return validated

    def _validate_implementation_notes(
        self,
        notes: List[Any],
        tested_hyp_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Validate and clean implementation notes from DiagnosticAgent."""
        if not isinstance(notes, list):
            return []

        validated = []
        for note in notes:
            if not isinstance(note, dict):
                continue

            hyp_id = note.get("hyp_id")
            common_failure = note.get("common_failure", {})
            recommended_practice = note.get("recommended_practice", "")

            # Use tested_hyp_id if hyp_id not provided
            if tested_hyp_id and not hyp_id:
                hyp_id = tested_hyp_id

            if not hyp_id:
                continue

            # Validate common_failure structure
            issue = ""
            frequency = 1
            if isinstance(common_failure, dict):
                issue = str(common_failure.get("issue", ""))[:300]
                try:
                    frequency = int(common_failure.get("frequency", 1))
                    frequency = max(1, frequency)
                except (ValueError, TypeError):
                    frequency = 1
            elif isinstance(common_failure, str):
                issue = common_failure[:300]

            if issue or recommended_practice:
                validated.append({
                    "hyp_id": hyp_id,
                    "common_failure": {"issue": issue, "frequency": frequency} if issue else None,
                    "recommended_practice": str(recommended_practice)[:300] if recommended_practice else None,
                })

        return validated

    def _validate_new_hypotheses(
        self,
        hypotheses: List[Any],
        status: str
    ) -> List[Dict[str, Any]]:
        """Validate new hypotheses from diagnostic analysis.

        Only allows hypotheses for timeout failures (efficiency-related),
        not for code bugs or shape mismatches.

        Args:
            hypotheses: List of hypothesis dicts from LLM response
            status: Experiment status ("timeout" or "failed")

        Returns:
            List of validated hypothesis dictionaries
        """
        # Only generate new hypotheses for timeout (efficiency insights)
        # Code bugs don't provide generalizable architectural insights
        if status != "timeout":
            return []

        if not isinstance(hypotheses, list):
            return []

        validated = []
        for hyp in hypotheses[:3]:  # Max 3 hypotheses
            if not isinstance(hyp, dict):
                continue

            text = hyp.get("text", "")
            if not text or len(text) < 10 or len(text) > 500:
                continue

            # Ensure failure_pattern tag is present
            tags = hyp.get("tags", [])
            if not isinstance(tags, list):
                tags = []
            if "failure_pattern" not in tags:
                tags = ["failure_pattern"] + tags[:4]

            # Cap initial confidence at 0.4 for failure-based hypotheses
            try:
                initial_confidence = float(hyp.get("initial_confidence", 0.35))
                initial_confidence = min(0.4, max(0.1, initial_confidence))
            except (ValueError, TypeError):
                initial_confidence = 0.35

            validated.append({
                "text": text,
                "tags": tags[:5],
                "initial_confidence": initial_confidence,
                "reasoning": str(hyp.get("reasoning", ""))[:300]
            })

        return validated


# =============================================================================
# Multi-Agent Feedback Orchestrator
# =============================================================================

class FeedbackOrchestrator(BaseAgent):
    """Multi-agent feedback orchestrator

    Runs the four specialized feedback agents in parallel:

      - QuantitativeAgent (success runs)
      - QualitativeAgent  (success runs, qualitative error analysis)
      - CausalAgent       (success runs, hypothesis bookkeeping)
      - DiagnosticAgent   (timeout / failed runs only)

    Each agent can be individually toggled via ``feedback_config["agents"]``.
    """

    def __init__(
        self,
        service,
        config: Any = None,
        workspace_dir: Optional[Path] = None,
        feedback_config: Optional[Dict[str, Any]] = None,
        prompt_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(service, config)
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None
        self.feedback_config = feedback_config or {}
        self.prompt_config = prompt_config or {}

        agent_toggles = self.feedback_config.get("agents", {})

        self.quantitative_agent = QuantitativeAgent(
            service, config, workspace_dir, feedback_config,
            prompt_config=self.prompt_config.get("quantitative"),
        ) if agent_toggles.get("quantitative", True) else None

        self.qualitative_agent = QualitativeAgent(
            service, config, workspace_dir, feedback_config,
            prompt_config=self.prompt_config.get("qualitative"),
        ) if agent_toggles.get("qualitative", True) else None

        self.causal_agent = CausalAgent(
            service, config, workspace_dir, feedback_config,
            prompt_config=self.prompt_config.get("causal"),
        ) if agent_toggles.get("causal", True) else None

        # DiagnosticAgent only runs for timeout/failed experiments
        self.diagnostic_agent = DiagnosticAgent(
            service, config, workspace_dir, feedback_config,
            prompt_config=self.prompt_config.get("diagnostic"),
        ) if agent_toggles.get("diagnostic", True) else None

    def run(self, input_data: Dict[str, Any], memory: Any) -> Dict[str, Any]:
        """Analyze experiment results with the four-agent feedback loop."""
        results = input_data.get("experiment_results", {}) or {}
        iteration = input_data.get("iteration", 1)
        model_id = input_data.get("model_id")
        status = (results.get("status") or "").lower()

        analyses: Dict[str, Any] = {}

        # Pick which agents to run based on experiment status.
        agents_to_run: List[Tuple[str, Any]] = []
        if status == "success":
            if self.quantitative_agent:
                agents_to_run.append(("quantitative", self.quantitative_agent))
            if self.qualitative_agent:
                agents_to_run.append(("qualitative", self.qualitative_agent))
            if self.causal_agent:
                agents_to_run.append(("causal", self.causal_agent))
        else:
            if self.diagnostic_agent and status in ("timeout", "failed"):
                agents_to_run.append(("diagnostic", self.diagnostic_agent))

        if agents_to_run:
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {
                    executor.submit(agent.run, input_data, memory): name
                    for name, agent in agents_to_run
                }
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        analyses[name] = future.result()
                    except Exception as e: 
                        analyses[name] = {"error": str(e)}

        overall_recommendation = self._synthesize_recommendation(analyses)

        feedback = {
            "mode": "multi_agent",
            "iteration": iteration,
            "model_id": model_id,
            "status": status,
            "analyses": analyses,
            "overall_recommendation": overall_recommendation,
            "agents_run": list(analyses.keys()),
        }
        # The TreeResearchOrchestrator handles persisting feedback onto the node.
        return feedback

    def _synthesize_recommendation(self, analyses: Dict[str, Any]) -> str:
        """Pick a single overall recommendation from the per-agent outputs."""
        recommendations: List[str] = []
        for analysis in analyses.values():
            if not isinstance(analysis, dict):
                continue
            llm_analysis = analysis.get("llm_analysis", {})
            if isinstance(llm_analysis, dict):
                recs = llm_analysis.get("recommendations", [])
                if recs:
                    recommendations.extend(recs[:1])
            direct_recs = analysis.get("recommendations", [])
            if direct_recs:
                recommendations.extend(direct_recs[:1])

        if recommendations:
            return recommendations[0]
        return "No actionable recommendation generated."
