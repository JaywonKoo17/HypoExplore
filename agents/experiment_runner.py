"""Experiment runner for executing model training and evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
from copy import deepcopy
import subprocess
import json
import os
import re
import shlex
from datetime import datetime


class ExperimentRunner:
    """Runs experiments and collects results.
    
    For every first run, runs 5 epochs. Subsequent runs may vary.
    Training is stopped if it exceeds the timeout (default: 10 minutes).
    """
    
    def __init__(
        self,
        workspace_dir: Path,
        training_script: Optional[Path] = None,
        conda_env_name: str = "AIAgent",
        timeout_seconds: int = 900,  
    ):
        """Initialize experiment runner.

        Args:
            workspace_dir: Directory for storing experiment outputs
            training_script: Path to the training script (default: CIFAR-10)
            conda_env_name: Name of the conda environment to use
            timeout_seconds: Maximum training time in seconds (default: 900 = 15 min)
        """
        self.workspace_dir = workspace_dir
        repo_root = Path(__file__).resolve().parent.parent
        default_script = repo_root / "problems" / "cifar10-classification" / "train.py"
        self.training_script = Path(training_script) if training_script else default_script
        self.conda_env_name = conda_env_name
        self.timeout_seconds = timeout_seconds
        self._python_executable: Optional[Path] = None
    
    def run_experiment(
        self, 
        model_path: Path,
        config_path: Optional[Path],
        hyperparameters: Dict[str, Any],
        iteration: int,
        model_id: str,
        iteration_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """Run an experiment with given hyperparameters.
        
        Args:
            model_path: Path to model.py file
            config_path: Path to config.py file
            hyperparameters: Hyperparameters dict
            iteration: Iteration number
            model_id: Model/node ID
            iteration_dir: Optional directory to save experiment files (if None, uses experiments_dir)
        """
        model_path = Path(model_path) if model_path else None
        config_path = Path(config_path) if config_path else None
        training_script = self.training_script
        exp_id = f"{model_id}_iter{iteration}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Use iteration_dir if provided (should always be provided)
        # If not provided, raise an error since we no longer save to top-level experiment_runs
        if iteration_dir:
            exp_dir = Path(iteration_dir)
            exp_dir.mkdir(parents=True, exist_ok=True)
        else:
            raise ValueError(
                f"iteration_dir must be provided (node iteration directory). "
                f"Cannot save experiment files without a specific iteration directory."
            )

        prepared_hparams, prep_meta = self._prepare_hyperparameters(hyperparameters, iteration)
        config_file = exp_dir / "config.json"
        with open(config_file, "w") as f:
            json.dump(prepared_hparams, f, indent=2)

        if not training_script or not training_script.exists():
            results = self._build_failure_result(
                exp_id=exp_id,
                exp_dir=exp_dir,
                model_id=model_id,
                iteration=iteration,
                hyperparameters=prepared_hparams,
                message=f"Training script not found: {training_script}",
                execution_metadata={
                    "command": None,
                    "return_code": None,
                    "stdout_log": None,
                    "stderr_log": None,
                    "original_epochs": prep_meta.get("original_epochs"),
                    "enforced_epochs": prep_meta.get("forced_epochs"),
                },
            )
            return results

        if not model_path or not model_path.exists():
            results = self._build_failure_result(
                exp_id=exp_id,
                exp_dir=exp_dir,
                model_id=model_id,
                iteration=iteration,
                hyperparameters=prepared_hparams,
                message=f"Model file not found: {model_path}",
                execution_metadata={
                    "command": None,
                    "return_code": None,
                    "stdout_log": None,
                    "stderr_log": None,
                    "original_epochs": prep_meta.get("original_epochs"),
                    "enforced_epochs": prep_meta.get("forced_epochs"),
                },
            )
            return results

        if not config_path or not config_path.exists():
            results = self._build_failure_result(
                exp_id=exp_id,
                exp_dir=exp_dir,
                model_id=model_id,
                iteration=iteration,
                hyperparameters=prepared_hparams,
                message=f"Configuration file not found: {config_path}",
                execution_metadata={
                    "command": None,
                    "return_code": None,
                    "stdout_log": None,
                    "stderr_log": None,
                    "original_epochs": prep_meta.get("original_epochs"),
                    "enforced_epochs": prep_meta.get("forced_epochs"),
                },
            )
            return results

        command = self._build_command(training_script, config_path, model_path)
        env = self._build_environment(training_script, config_file, exp_dir, prepared_hparams)
        started_at = datetime.now().isoformat()

        # Open log files for real-time output capture
        stdout_path = exp_dir / "stdout.log"
        stderr_path = exp_dir / "stderr.log"
        
        timed_out = False
        return_code = None
        
        try:
            # Use Popen with file redirection to capture output even during timeout
            with open(stdout_path, "w", encoding="utf-8") as stdout_file, \
                 open(stderr_path, "w", encoding="utf-8") as stderr_file:
                
                process = subprocess.Popen(
                    command,
                    cwd=str(training_script.parent),
                    stdout=stdout_file,
                    stderr=stderr_file,
                    text=True,
                    env=env,
                    bufsize=1,  # Line buffered for real-time output
                )
                
                try:
                    # Wait for process with timeout
                    process.wait(timeout=self.timeout_seconds)
                    return_code = process.returncode
                    timed_out = False
                except subprocess.TimeoutExpired:
                    # Process exceeded timeout - kill it
                    process.kill()
                    process.wait()  # Wait for process to actually terminate
                    return_code = None
                    timed_out = True
                    
        except FileNotFoundError as exc:
            results = self._build_failure_result(
                exp_id=exp_id,
                exp_dir=exp_dir,
                model_id=model_id,
                iteration=iteration,
                hyperparameters=prepared_hparams,
                message=f"Failed to execute training command: {exc}",
                execution_metadata={
                    "command": shlex.join(command),
                    "return_code": None,
                    "stdout_log": str(stdout_path) if stdout_path.exists() else None,
                    "stderr_log": str(stderr_path) if stderr_path.exists() else None,
                    "original_epochs": prep_meta.get("original_epochs"),
                    "enforced_epochs": prep_meta.get("forced_epochs"),
                },
            )
            return results

        # Read the captured output from files
        try:
            stdout_content = stdout_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            stdout_content = ""
            
        try:
            stderr_content = stderr_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            stderr_content = ""

        # Handle timeout case
        if timed_out:
            # Try to collect any partial metrics from output
            partial_metrics, metrics_source = self._collect_metrics(exp_dir, stdout_content)
            
            results = self._build_timeout_result(
                exp_id=exp_id,
                exp_dir=exp_dir,
                model_id=model_id,
                iteration=iteration,
                hyperparameters=prepared_hparams,
                timeout_seconds=self.timeout_seconds,
                partial_metrics=partial_metrics,
                metrics_source=metrics_source,
                execution_metadata={
                    "command": shlex.join(command),
                    "return_code": None,
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                    "stdout_excerpt": self._extract_log_excerpt(stdout_content),
                    "stderr_excerpt": self._extract_log_excerpt(stderr_content),
                    "started_at": started_at,
                    "original_epochs": prep_meta.get("original_epochs"),
                    "enforced_epochs": prep_meta.get("forced_epochs"),
                },
            )
            return results

        # Process completed (success or failure)
        metrics, metrics_source = self._collect_metrics(exp_dir, stdout_content)
        status = "success" if return_code == 0 else "failed"
        ended_at = datetime.now().isoformat()

        stdout_excerpt = self._extract_log_excerpt(stdout_content)
        stderr_excerpt = self._extract_log_excerpt(stderr_content)

        execution = {
            "command": shlex.join(command),
            "return_code": return_code,
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "stdout_excerpt": stdout_excerpt,
            "stderr_excerpt": stderr_excerpt,
            "started_at": started_at,
            "ended_at": ended_at,
            "original_epochs": prep_meta.get("original_epochs"),
            "enforced_epochs": prep_meta.get("forced_epochs"),
        }

        results = {
            "experiment_id": exp_id,
            "model_id": model_id,
            "iteration": iteration,
            "hyperparameters": prepared_hparams,
            "used_hyperparameters": prepared_hparams,
            "status": status,
            "message": "Experiment completed successfully." if status == "success" else "Training script exited with a non-zero status.",
            "metrics": metrics,
            "metrics_source": metrics_source,
            "execution": execution,
        }

        if status == "failed":
            results["error"] = (
                stderr_excerpt
                or stderr_content.strip()
                or "Unknown training failure."
            )

        results_file = exp_dir / "results.json"
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        return results
    
    def _prepare_hyperparameters(
        self,
        hyperparameters: Dict[str, Any],
        iteration: int
    ) -> Tuple[Dict[str, Any], Dict[str, Optional[int]]]:
        params = deepcopy(hyperparameters or {})
        original_epochs = params.get("epochs")
        forced_epochs: Optional[int] = None

        if iteration == 1:
            forced_epochs = 5
            params["epochs"] = 5

        params.setdefault("epochs", 50)

        for key in ("epochs", "batch_size", "warmup_epochs"):
            if key in params and params[key] is not None:
                try:
                    params[key] = int(params[key])
                except (TypeError, ValueError):
                    pass

        for key in ("learning_rate", "weight_decay"):
            if key in params and params[key] is not None:
                try:
                    params[key] = float(params[key])
                except (TypeError, ValueError):
                    pass

        return params, {
            "original_epochs": original_epochs,
            "forced_epochs": forced_epochs,
        }

    def _build_command(
        self,
        training_script: Path,
        config_path: Path,
        model_path: Path
    ) -> List[str]:
        python_exec = self._get_python_executable()
        if python_exec:
            return [
                str(python_exec),
                "-u",  # Unbuffered output for real-time logging
                str(training_script),
                "--config",
                str(config_path),
                "--model",
                str(model_path),
            ]
        return [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            self.conda_env_name,
            "python",
            "-u",  # Unbuffered output for real-time logging
            str(training_script),
            "--config",
            str(config_path),
            "--model",
            str(model_path),
        ]

    def _build_environment(
        self,
        script_path: Path,
        config_file: Path,
        output_dir: Path,
        hyperparameters: Dict[str, Any]
    ) -> Dict[str, str]:
        env = os.environ.copy()
        gpu_id = hyperparameters.get("gpu_id", hyperparameters.get("gpu", 0))
        # Force set CUDA_VISIBLE_DEVICES to ensure the specified GPU is used
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env["HP_CONFIG_PATH"] = str(config_file)
        env["EXPERIMENT_OUTPUT_DIR"] = str(output_dir)

        # Pass dataset for MedMNIST (dermamnist, tissuemnist)
        dataset = hyperparameters.get("dataset")
        if dataset and dataset.lower() in ("dermamnist", "tissuemnist", "organsmnist"):
            env["EXPERIMENT_DATASET"] = dataset.lower()

        # Pass model visualization flag
        if hyperparameters.get("save_model_graph", False):
            env["SAVE_MODEL_GRAPH"] = "1"

        # Pass MedMNIST image size
        medmnist_size = hyperparameters.get("medmnist_size")
        if medmnist_size:
            env["MEDMNIST_SIZE"] = str(int(medmnist_size))

        # Pass heatmap generation flag
        if hyperparameters.get("generate_heatmaps", False):
            env["GENERATE_HEATMAPS"] = "1"
            env["NUM_HEATMAP_SAMPLES"] = str(hyperparameters.get("num_heatmap_samples", 5))

        existing_pythonpath = env.get("PYTHONPATH")
        if existing_pythonpath:
            env["PYTHONPATH"] = existing_pythonpath
        else:
            env.pop("PYTHONPATH", None)

        env.pop("PYTHONHOME", None)
        env.pop("VIRTUAL_ENV", None)

        return env

    def _get_python_executable(self) -> Optional[Path]:
        if self._python_executable:
            return self._python_executable

        override = os.environ.get("EXPERIMENT_RUNNER_PYTHON")
        if override:
            candidate = Path(override)
            if candidate.exists():
                self._python_executable = candidate
                return candidate

        try:
            result = subprocess.run(
                ["conda", "env", "list", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception:
            self._python_executable = None
            return None

        try:
            env_data = json.loads(result.stdout)
        except json.JSONDecodeError:
            self._python_executable = None
            return None

        env_paths = env_data.get("envs", [])
        for prefix in env_paths:
            prefix_path = Path(prefix)
            if prefix_path.name == self.conda_env_name or prefix_path.as_posix().endswith(f"/{self.conda_env_name}"):
                python_name = "python.exe" if os.name == "nt" else "bin/python"
                candidate = prefix_path / python_name
                if candidate.exists():
                    self._python_executable = candidate
                    return candidate

        self._python_executable = None
        return None

    def _collect_metrics(
        self,
        exp_dir: Path,
        stdout: str
    ) -> Tuple[Dict[str, Any], str]:
        candidate_files = [
            exp_dir / "metrics.json",
            exp_dir / "results.json",
            exp_dir / "evaluation.json",
            exp_dir / "metrics" / "latest.json",
        ]

        for path in candidate_files:
            if path.exists():
                try:
                    with open(path, "r") as f:
                        data = json.load(f)
                except Exception:
                    continue

                if isinstance(data, dict):
                    metrics = data.get("metrics")
                    if isinstance(metrics, dict):
                        # Ensure accuracy/top1_accuracy for selection (MedMNIST may use auc)
                        if "accuracy" not in metrics and "top1_accuracy" in metrics:
                            metrics["accuracy"] = metrics["top1_accuracy"]
                        if "top1_accuracy" not in metrics and "accuracy" in metrics:
                            metrics["top1_accuracy"] = metrics["accuracy"]
                        return metrics, f"file:{path.name}"
                    return data, f"file:{path.name}"

        # Check for incrementally-written training curves (array format)
        curves_path = exp_dir / "training_curves.json"
        if curves_path.exists():
            try:
                with open(curves_path, "r") as f:
                    curves_data = json.load(f)
                test_accs = curves_data.get("test_acc", [])
                if test_accs:
                    best_acc = max(float(a) for a in test_accs)
                    if best_acc > 0:
                        return {
                            "accuracy": best_acc,
                            "top1_accuracy": best_acc,
                            "best_test_accuracy": best_acc,
                            "epochs_completed": len(test_accs),
                            "is_partial": True,
                        }, "file:training_curves.json"
            except Exception:
                pass

        match = re.search(r"RESULTS_JSON\s*:\s*(\{.*\})", stdout, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                if isinstance(data, dict):
                    metrics = data.get("metrics", data)
                    if isinstance(metrics, dict):
                        return metrics, "stdout:RESULTS_JSON"
            except json.JSONDecodeError:
                pass

        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if not line or not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                metrics = data.get("metrics", data)
                if isinstance(metrics, dict):
                    return metrics, "stdout:last_json_object"

        summary_metrics = self._parse_summary_from_stdout(stdout)
        if summary_metrics:
            return summary_metrics, "stdout:summary"

        epoch_metrics = self._parse_epoch_metrics_from_stdout(stdout)
        if epoch_metrics:
            return epoch_metrics, "stdout:epoch_best"

        return {}, "unavailable"

    def _parse_summary_from_stdout(self, stdout: str) -> Dict[str, Any]:
        """Extract key metrics from human-readable stdout summaries."""
        if not stdout:
            return {}

        metrics: Dict[str, Any] = {}

        def _find_numeric(pattern: str, cast=float) -> Optional[float]:
            matches = re.findall(pattern, stdout)
            if not matches:
                return None
            raw_value = matches[-1]
            cleaned = raw_value.replace(",", "")
            try:
                return cast(cleaned)
            except (ValueError, TypeError):
                return None

        # Top-1 accuracy (backward compatible with old format)
        accuracy = (
            _find_numeric(r"Final Test Accuracy:\s*([0-9]*\.?[0-9]+)")
            or _find_numeric(r"Top-1 Accuracy:\s*([0-9]*\.?[0-9]+)")
            or _find_numeric(r"Test Accuracy:\s*([0-9]*\.?[0-9]+)")
        )
        if accuracy is not None:
            metrics["accuracy"] = float(accuracy)
            metrics["top1_accuracy"] = float(accuracy)

        # Top-5 accuracy
        top5_accuracy = _find_numeric(r"Top-5 Accuracy:\s*([0-9]*\.?[0-9]+)")
        if top5_accuracy is not None:
            metrics["top5_accuracy"] = float(top5_accuracy)

        # AUC (MedMNIST and other medical datasets)
        auc = _find_numeric(r"AUC:\s*([0-9]*\.?[0-9]+)")
        if auc is not None:
            metrics["auc"] = float(auc)

        training_time = _find_numeric(r"Training Time:\s*([0-9]*\.?[0-9]+)\s*seconds")
        if training_time is not None:
            metrics["training_time_seconds"] = float(training_time)

        evaluation_time = _find_numeric(r"Evaluation Time:\s*([0-9]*\.?[0-9]+)\s*seconds")
        if evaluation_time is not None:
            metrics["evaluation_time_seconds"] = float(evaluation_time)

        total_time = _find_numeric(r"Total Time:\s*([0-9]*\.?[0-9]+)\s*seconds")
        if total_time is not None:
            metrics["total_time_seconds"] = float(total_time)

        params = _find_numeric(r"Model Parameters:\s*([\d,]+)", cast=int)
        if params is not None:
            metrics["model_parameters"] = int(params)

        # FLOPs
        flops = _find_numeric(r"FLOPs \(MACs\):\s*([\d,]+)", cast=int)
        if flops is not None:
            metrics["flops"] = int(flops)

        return metrics

    def _parse_epoch_metrics_from_stdout(self, stdout: str) -> Dict[str, Any]:
        """Extract best test accuracy from per-epoch training logs.

        Parses lines like:
            Epoch  34/200 | Loss: 1.2676 | Train Acc: 0.6592 | Test Acc: 0.6144 | ...
        and returns the best (maximum) test accuracy seen across all epochs.
        Useful for timeout scenarios where the final summary was never printed.
        """
        if not stdout:
            return {}

        test_accs = re.findall(r"Test Acc:\s*([0-9]*\.?[0-9]+)", stdout)
        if not test_accs:
            return {}

        try:
            float_accs = [float(a) for a in test_accs]
            best_acc = max(float_accs)
        except (ValueError, TypeError):
            return {}

        if best_acc <= 0:
            return {}

        metrics: Dict[str, Any] = {
            "accuracy": best_acc,
            "top1_accuracy": best_acc,
            "best_test_accuracy": best_acc,
            "epochs_completed": len(float_accs),
            "is_partial": True,
        }

        train_accs = re.findall(r"Train Acc:\s*([0-9]*\.?[0-9]+)", stdout)
        if train_accs:
            try:
                metrics["last_train_accuracy"] = float(train_accs[-1])
            except (ValueError, TypeError):
                pass

        return metrics

    def _build_failure_result(
        self,
        exp_id: str,
        exp_dir: Path,
        model_id: str,
        iteration: int,
        hyperparameters: Dict[str, Any],
        message: str,
        execution_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        execution = {
            "command": execution_metadata.get("command"),
            "return_code": execution_metadata.get("return_code"),
            "stdout_log": execution_metadata.get("stdout_log"),
            "stderr_log": execution_metadata.get("stderr_log"),
            "stdout_excerpt": execution_metadata.get("stdout_excerpt"),
            "stderr_excerpt": execution_metadata.get("stderr_excerpt"),
            "started_at": datetime.now().isoformat(),
            "ended_at": datetime.now().isoformat(),
            "original_epochs": execution_metadata.get("original_epochs"),
            "enforced_epochs": execution_metadata.get("enforced_epochs"),
        }

        results = {
            "experiment_id": exp_id,
            "model_id": model_id,
            "iteration": iteration,
            "hyperparameters": hyperparameters,
            "used_hyperparameters": hyperparameters,
            "status": "failed",
            "message": message,
            "metrics": {},
            "metrics_source": "unavailable",
            "execution": execution,
        }

        results_file = exp_dir / "results.json"
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        return results

    def _build_timeout_result(
        self,
        exp_id: str,
        exp_dir: Path,
        model_id: str,
        iteration: int,
        hyperparameters: Dict[str, Any],
        timeout_seconds: int,
        partial_metrics: Dict[str, Any],
        metrics_source: str,
        execution_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build result for experiments that exceeded the timeout.
        
        Args:
            exp_id: Experiment ID
            exp_dir: Experiment directory
            model_id: Model/node ID
            iteration: Iteration number
            hyperparameters: Used hyperparameters
            timeout_seconds: Timeout that was exceeded
            partial_metrics: Any metrics collected before timeout
            metrics_source: Source of the partial metrics
            execution_metadata: Execution metadata dict
            
        Returns:
            Results dict with status "timeout"
        """
        timeout_minutes = timeout_seconds / 60
        
        execution = {
            "command": execution_metadata.get("command"),
            "return_code": None,  # Process was killed
            "stdout_log": execution_metadata.get("stdout_log"),
            "stderr_log": execution_metadata.get("stderr_log"),
            "stdout_excerpt": execution_metadata.get("stdout_excerpt"),
            "stderr_excerpt": execution_metadata.get("stderr_excerpt"),
            "started_at": execution_metadata.get("started_at"),
            "ended_at": datetime.now().isoformat(),
            "original_epochs": execution_metadata.get("original_epochs"),
            "enforced_epochs": execution_metadata.get("enforced_epochs"),
            "timeout_seconds": timeout_seconds,
            "timed_out": True,
        }

        results = {
            "experiment_id": exp_id,
            "model_id": model_id,
            "iteration": iteration,
            "hyperparameters": hyperparameters,
            "used_hyperparameters": hyperparameters,
            "status": "timeout",
            "message": (
                f"Training exceeded the {timeout_minutes:.0f} minute timeout limit. "
                f"The model is too slow to train efficiently. Consider simplifying the "
                f"architecture, reducing model size, or optimizing the training loop."
            ),
            "error": (
                f"Training timeout after {timeout_minutes:.0f} minutes. "
                f"The architecture is not efficient enough for practical training."
            ),
            "metrics": partial_metrics,
            "metrics_source": metrics_source if partial_metrics else "timeout",
            "execution": execution,
        }

        results_file = exp_dir / "results.json"
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        return results

    @staticmethod
    def _extract_log_excerpt(content: Optional[str], max_chars: int = 2000) -> Optional[str]:
        """Return a trimmed excerpt from stdout/stderr for quick inspection."""
        if not content:
            return None
        text = content.strip()
        if not text:
            return None
        if len(text) <= max_chars:
            return text
        return text[-max_chars:]

