#!/usr/bin/env python3
"""Main entry point for running the evolutionary research agent system with tree-based memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, TextIO, List

try:
    import yaml
except ImportError:
    print("PyYAML not found. Install with: pip install pyyaml")
    sys.exit(1)

from genai.service_factory import create_service
from agents import TreeResearchOrchestrator, AgentConfig
from memory.tree_memory import SelectionConfig
from utils import env


class Tee:
    """Write to both stdout and a file simultaneously."""
    
    def __init__(self, file_path: Path, mode: str = 'w'):
        """Initialize Tee with a file path.
        
        Args:
            file_path: Path to log file
            mode: File open mode ('w' for write, 'a' for append)
        """
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.file: Optional[TextIO] = None
        self.mode = mode
        self.original_stdout = sys.stdout
    
    def __enter__(self):
        """Enter context manager."""
        self.file = open(self.file_path, self.mode, encoding='utf-8')
        sys.stdout = self
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager."""
        sys.stdout = self.original_stdout
        if self.file:
            self.file.close()
    
    def write(self, data: str):
        """Write data to both stdout and file."""
        self.original_stdout.write(data)
        self.original_stdout.flush()
        if self.file:
            self.file.write(data)
            self.file.flush()
    
    def flush(self):
        """Flush both stdout and file."""
        self.original_stdout.flush()
        if self.file:
            self.file.flush()


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def load_root_ideas_from_file(file_path: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """Load root ideas from a JSON file.
    
    Args:
        file_path: Path to JSON file containing root ideas
        
    Returns:
        List of idea dictionaries, or None if file_path is None or file doesn't exist
    """
    if not file_path:
        return None
    
    ideas_path = Path(file_path)
    if not ideas_path.exists():
        print(f"Warning: Root ideas file not found: {ideas_path}")
        return None
    
    try:
        with open(ideas_path, 'r') as f:
            content = f.read()
            # Try to parse as JSON
            try:
                data = json.loads(content)
                # If it's a list, return it directly
                if isinstance(data, list):
                    return data
                # If it's a dict with 'ideas' key, return that
                elif isinstance(data, dict) and 'ideas' in data:
                    return data['ideas']
                # Otherwise, wrap in a list
                else:
                    return [data]
            except json.JSONDecodeError:
                # If JSON parsing fails, try to parse as a text file with one idea per line
                # or as a single idea in text format
                print(f"Warning: Could not parse {ideas_path} as JSON. Attempting text parsing...")
                # For now, return None if JSON parsing fails
                return None
    except Exception as e:
        print(f"Error loading root ideas from {ideas_path}: {e}")
        return None


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the evolutionary research agent system with tree-based memory.",
        epilog="Example: python run_evolutionary_research.py --config configs/default.yaml"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML configuration file (recommended)"
    )
    parser.add_argument(
        "research_direction",
        nargs="?",
        help="Research direction or problem to explore (required if no config file)"
    )
    parser.add_argument(
        "--num-root-ideas",
        type=int,
        help="Number of root ideas to generate (defaults to config or 3)"
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        help="Number of evolutionary generations (defaults to config or 3)"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model to use (overrides config)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Temperature for model (overrides config)"
    )
    parser.add_argument(
        "--workspace",
        type=str,
        help="Workspace directory for outputs (overrides config)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show tree visualization after completion (overrides config)"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Don't show tree visualization (overrides config)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "gemini"],
        help="LLM provider to use (overrides config, default: openai)"
    )
    parser.add_argument(
        "--log-file",
        type=str,
        help="Path to log file. Output will be written to both terminal and log file."
    )
    return parser.parse_args()


def merge_config_and_args(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Merge configuration file with command-line arguments.
    
    Command-line arguments take precedence over config file values.
    
    Args:
        config: Configuration from YAML file
        args: Parsed command-line arguments
        
    Returns:
        Merged configuration dictionary
    """
    # Start with config file or defaults
    merged = {
        "research_direction": config.get("research", {}).get("direction", ""),
        "num_root_ideas": config.get("generation", {}).get("num_root_ideas", 5),
        "num_generations": config.get("generation", {}).get("num_generations", 50),
        "max_recovery_attempts": config.get("refinement", {}).get("max_recovery_attempts", 10),
        "max_refinement_steps": config.get("refinement", {}).get("max_refinement_steps", 5),
        "provider": config.get("model", {}).get("provider", "openai"),
        "model": config.get("model", {}).get("name", "gpt-5-mini"),
        "temperature": config.get("model", {}).get("temperature", 0.7),
        "max_output_tokens": config.get("model", {}).get("max_output_tokens"),
        "reasoning_effort": config.get("model", {}).get("reasoning_effort"),
        "workspace": config.get("output", {}).get("workspace"),
        "visualize": config.get("output", {}).get("visualize", True),
        "save_summary": config.get("output", {}).get("save_summary", True),
        "save_model_graph": config.get("output", {}).get("save_model_graph", False),
        # GPU configuration
        "gpu_id": config.get("gpu_id", 0),
        # Prompts configuration
        "prompts": config.get("prompts", {}),
        # Selection configuration
        "selection": config.get("selection", {}),
        # Feedback configuration
        "feedback": config.get("feedback", {}),
        # Root ideas file configuration
        "root_ideas_file": config.get("root_ideas", {}).get("file"),
        "use_root_ideas_file": config.get("root_ideas", {}).get("enabled", False),
        # Code skipping configuration
        "skip_code_generation": config.get("code", {}).get("skip_generation", False),
        "code_path": config.get("code", {}).get("path"),
    }

    # Override with command-line arguments if provided
    if args.research_direction:
        merged["research_direction"] = args.research_direction
    if args.num_root_ideas is not None:
        merged["num_root_ideas"] = args.num_root_ideas
    if args.num_generations is not None:
        merged["num_generations"] = args.num_generations
    if args.provider:
        merged["provider"] = args.provider
    if args.model:
        merged["model"] = args.model
    if args.temperature is not None:
        merged["temperature"] = args.temperature
    if args.workspace:
        merged["workspace"] = args.workspace
    if args.visualize:
        merged["visualize"] = True
    if args.no_visualize:
        merged["visualize"] = False

    return merged


def main() -> None:
    """Main entry point."""
    args = parse_args()
    
    # Setup logging to file if requested
    log_file = None
    if args.log_file:
        log_file = Path(args.log_file)
    
    # Use Tee context manager if log file specified
    if log_file:
        with Tee(log_file):
            print(f"Logging output to: {log_file}")
            sys.stdout.flush()
            _run_main(args)
    else:
        _run_main(args)


def _run_main(args: argparse.Namespace) -> None:
    """Main execution logic (separated to work with/without Tee)."""
    # Load configuration
    if args.config:
        # Load from config file
        config_path = Path(args.config)
        print(f"Loading configuration from: {config_path}")
        sys.stdout.flush()  # Ensure message appears before any API calls
        try:
            file_config = load_config(config_path)
            # Output raw config file contents to log
            print("\n" + "=" * 80)
            print("CONFIG FILE CONTENTS:")
            print("=" * 80)
            with open(config_path, 'r') as f:
                print(f.read())
            print("=" * 80 + "\n")
        except Exception as e:
            print(f"Error loading config file: {e}")
            sys.exit(1)
    else:
        # No config file, use defaults
        file_config = {}
        # Research direction is required if no config file
        if not args.research_direction:
            print("Error: Either --config or research_direction is required")
            print("\nUsage:")
            print("  python run_evolutionary_research.py --config configs/default.yaml")
            print("  python run_evolutionary_research.py 'Your research direction'")
            sys.exit(1)
    
    # Merge config file with command-line arguments
    merged_config = merge_config_and_args(file_config, args)
    
    # Validate research direction
    if not merged_config["research_direction"]:
        print("Error: Research direction not specified in config or command line")
        sys.exit(1)
    
    # Load environment variables - use test.env
    repo_root = Path(__file__).resolve().parent
    env.load_environment(paths=[repo_root / "test.env", repo_root / ".env", Path.cwd() / ".env"])
    provider = merged_config["provider"]
    env.ensure_api_key(provider=provider)
    
    # Setup workspace
    if merged_config["workspace"]:
        workspace_dir = Path(merged_config["workspace"])
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        workspace_dir = repo_root / "research_workspace" / f"evolutionary_{timestamp}"
    
    workspace_dir.mkdir(parents=True, exist_ok=True)

    print(f"Workspace: {workspace_dir}")
    
    # Print configuration - show ALL keys in merged_config
    def print_config_value(key: str, value: Any, indent: int = 0) -> None:
        """Recursively print configuration values with proper formatting."""
        prefix = "  " * indent
        if isinstance(value, dict):
            print(f"{prefix}{key}:")
            for sub_key, sub_value in sorted(value.items()):
                print_config_value(sub_key, sub_value, indent + 1)
        elif isinstance(value, list):
            print(f"{prefix}{key}:")
            for item in value:
                print(f"{prefix}  - {item}")
        else:
            print(f"{prefix}{key}: {value}")
    
    print("\nConfiguration:")
    print("-" * 80)
    
    # Print main configuration sections in order
    main_sections = [
        ('research_direction', 'Research Direction'),
        ('num_root_ideas', 'Number of Root Ideas'),
        ('num_generations', 'Number of Generations'),
        ('max_recovery_attempts', 'Max Recovery Attempts'),
        ('max_refinement_steps', 'Max Refinement Steps'),
        ('provider', 'Provider'),
        ('model', 'Model'),
        ('temperature', 'Temperature'),
        ('max_output_tokens', 'Max Output Tokens'),
        ('reasoning_effort', 'Reasoning Effort'),
        ('gpu_id', 'GPU ID'),
        ('workspace', 'Workspace'),
        ('visualize', 'Visualize'),
        ('save_summary', 'Save Summary'),
        ('save_model_graph', 'Save Model Graph'),
    ]
    
    for key, label in main_sections:
        if key in merged_config:
            value = merged_config[key]
            # Truncate long research directions
            if key == 'research_direction' and isinstance(value, str) and len(value) > 80:
                value = value[:77] + "..."
            print_config_value(label, value)
    
    # Print prompts configuration
    if merged_config.get("prompts"):
        print("\n  Prompts Configuration:")
        prompts = merged_config["prompts"]
        for prompt_key in ['root_system', 'root_user', 'evolution_system', 'evolution_user']:
            if prompt_key in prompts:
                print(f"    {prompt_key}: {prompts[prompt_key]}")
    
    # Print selection configuration (hypothesis_availability strategy)
    if merged_config.get("selection"):
        selection = merged_config["selection"]
        ha = selection.get("hypothesis_availability", {})
        print("\n  Selection Scoring Configuration (hypothesis_availability):")
        print(f"    accuracy_weight: {selection.get('accuracy_weight', 0.8)}")
        print(f"    training_time_weight: {selection.get('training_time_weight', 0.2)}")
        print(f"    ha.quality_weight: {ha.get('quality_weight', 0.6)}")
        print(f"    ha.availability_weight: {ha.get('availability_weight', 0.4)}")
        print(f"    ha.stochastic: {ha.get('stochastic', True)}")

    # Print feedback configuration (four feedback agents)
    feedback_config = merged_config.get("feedback", {})
    if feedback_config:
        print("\n  Feedback Configuration:")
        agents_config = feedback_config.get("agents", {})
        if agents_config:
            print(f"    agents:")
            for agent_name in ['quantitative', 'qualitative', 'causal', 'diagnostic']:
                if agent_name in agents_config:
                    print(f"      {agent_name}: {agents_config[agent_name]}")
        print(f"    vlm_model: {feedback_config.get('vlm_model', 'gpt-5-mini')}")
        print(f"    num_error_samples: {feedback_config.get('num_error_samples', 5)}")
        print(f"    lineage_depth: {feedback_config.get('lineage_depth', 1)}")

    print()
    
    # Initialize service and orchestrator
    service = create_service(provider=provider)
    agent_config = AgentConfig(
        model=merged_config["model"],
        temperature=merged_config["temperature"],
        max_output_tokens=merged_config.get("max_output_tokens"),
        reasoning_effort=merged_config.get("reasoning_effort"),
    )
    # Set GPU ID if specified in config
    if "gpu_id" in merged_config:
        agent_config.gpu_id = merged_config["gpu_id"]

    # Set model graph visualization flag
    agent_config.save_model_graph = merged_config.get("save_model_graph", False)
    
    # Get causal memory config (orchestrator will handle initialization)
    causal_memory_config = file_config.get("causal_memory", {})
    if causal_memory_config.get("enabled", False):
        print(f"\n  CausalMemory: enabled (learning_rate={causal_memory_config.get('learning_rate', 0.15)})")
    
    # Get prompt config for all agents
    prompt_config = file_config.get("prompts", {})
    
    # Initialize SelectionConfig (hypothesis_availability strategy only)
    selection_dict = merged_config.get("selection", {})
    ha_dict = selection_dict.get("hypothesis_availability", {})
    selection_config = SelectionConfig(
        accuracy_weight=selection_dict.get("accuracy_weight", 0.8),
        training_time_weight=selection_dict.get("training_time_weight", 0.2),
        ha_accuracy_weight=ha_dict.get("accuracy_weight", 0.85),
        ha_efficiency_weight=ha_dict.get("efficiency_weight", 0.15),
        ha_quality_weight=ha_dict.get("quality_weight", 0.6),
        ha_availability_weight=ha_dict.get("availability_weight", 0.4),
        ha_stochastic=ha_dict.get("stochastic", True),
        ha_child_penalty_enabled=ha_dict.get("child_penalty_enabled", False),
        ha_child_penalty_min_children=ha_dict.get("child_penalty_min_children", 3),
    )

    # Get experiment config (for timeout settings)
    experiment_config = file_config.get("experiment", {})

    # Get novelty config (LLM-as-a-Judge redundancy filter)
    novelty_config = file_config.get("novelty", {})
    if novelty_config.get("enabled", True):
        judge_cfg = novelty_config.get("llm_judge", {})
        print(f"\n  Novelty (LLM-as-a-Judge): model={judge_cfg.get('model', 'gpt-5-mini')}, "
              f"top_k={judge_cfg.get('top_k', 3)}, "
              f"max_retries={judge_cfg.get('max_duplicate_retries', 2)}")

    # Get search config (for web search in brainstorming)
    search_config = file_config.get("search", {})

    # Load curated papers if configured
    curated_papers_config = search_config.get("curated_papers", {})
    if curated_papers_config.get("enabled", False):
        papers_file = curated_papers_config.get("file")
        if papers_file:
            papers_path = Path(papers_file)
            if not papers_path.is_absolute():
                papers_path = Path(__file__).parent / papers_path
            if papers_path.exists():
                with open(papers_path, "r") as f:
                    curated_papers = json.load(f)
                if isinstance(curated_papers, list):
                    search_config["_curated_papers"] = curated_papers
                    print(f"\n  Curated Papers: loaded {len(curated_papers)} paper(s) from {papers_path}")
                else:
                    print(f"\n  Warning: Curated papers file must contain a JSON array")
            else:
                print(f"\n  Warning: Curated papers file not found: {papers_path}")
        else:
            print(f"\n  Warning: curated_papers.enabled is true but no file specified")

    # Web search mode is not part of the released pipeline.
    search_config["enabled"] = False

    orchestrator = TreeResearchOrchestrator(
        service=service,
        workspace_dir=workspace_dir,
        config=agent_config,
        feedback_config=feedback_config,
        causal_memory_config=causal_memory_config,
        selection_config=selection_config,
        prompt_config=prompt_config,
        novelty_config=novelty_config,
        experiment_config=experiment_config,
        search_config=search_config
    )
    
    # Load root ideas from file if specified
    root_ideas = None
    if merged_config.get("use_root_ideas_file", False):
        root_ideas_file = merged_config.get("root_ideas_file")
        if root_ideas_file:
            print(f"\nLoading root ideas from: {root_ideas_file}")
            root_ideas = load_root_ideas_from_file(root_ideas_file)
            if root_ideas:
                print(f"✓ Loaded {len(root_ideas)} root idea(s) from file")
            else:
                print(f"⚠ Failed to load root ideas from file, will generate instead")
        else:
            print("⚠ use_root_ideas_file is enabled but root_ideas_file is not specified")
    
    # Store code skipping config in orchestrator
    orchestrator.skip_code_generation = merged_config.get("skip_code_generation", False)
    orchestrator.code_path = merged_config.get("code_path")
    
    # Run evolutionary research
    try:
        summary = orchestrator.run_evolutionary_research(
            research_direction=merged_config["research_direction"],
            num_root_ideas=merged_config["num_root_ideas"],
            num_generations=merged_config["num_generations"],
            max_recovery_attempts=merged_config["max_recovery_attempts"],
            max_refinement_steps=merged_config["max_refinement_steps"],
            root_ideas=root_ideas,
        )
        
        # Save summary
        summary_file = workspace_dir / "summary.txt"
        with open(summary_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("EVOLUTIONARY RESEARCH SUMMARY\n")
            f.write("="*80 + "\n\n")
            f.write(f"Research Direction: {args.research_direction}\n")
            f.write(f"Timestamp: {summary['timestamp']}\n\n")
            
            stats = summary.get("statistics", {})
            f.write(f"Total Nodes: {stats.get('total_nodes', 0)}\n")
            f.write(f"Max Generation: {stats.get('max_generation', 0)}\n")
            f.write(f"Total Experiments: {stats.get('total_experiments', 0)}\n\n")
            
            f.write("Tree Structure:\n")
            f.write("="*80 + "\n")
            f.write(summary.get("tree_visualization", "") + "\n")
        
        print(f"\nSummary saved to: {summary_file}")
        
        # Visualize if requested
        if merged_config["visualize"]:
            print("\n" + "="*80)
            print("TREE VISUALIZATION")
            print("="*80)
            print(summary.get("tree_visualization", ""))
        
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise SystemExit(f"Evolutionary research failed: {exc}") from exc


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted by user.")

