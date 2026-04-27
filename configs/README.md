# Configuration Files

This directory contains the two YAML configurations shipped with HypoExplore.
Each file is a self-contained setup for one of the two main experimental
settings.

## Available configurations

### `cifar10.yaml`
Main CIFAR-10 architecture-discovery experiment.
- Hypothesis-driven brainstorming with curated paper grounding
  (`papers/basicPytorch_papers.json`)
- 5 root ideas, 50 evolutionary generations
- Hypothesis-availability parent selection
- All four feedback agents (Quantitative, Qualitative, Causal, Diagnostic)
  plus the Hypothesis Synthesis Agent
- LLM-as-a-Judge redundancy filter

### `medmnist.yaml`
Main MedMNIST experiment. Identical pipeline to `cifar10.yaml`, retargeted
to medical imaging at 224x224 resolution.

To switch which MedMNIST dataset is used, edit `experiment.dataset` to one of:
`dermamnist`, `tissuemnist`, `breastmnist`, `organsmnist`.

## Usage

```bash
# CIFAR-10
python run_evolutionary_research.py --config configs/cifar10.yaml

# MedMNIST (default: DermaMNIST)
python run_evolutionary_research.py --config configs/medmnist.yaml
```

## Customizing

Copy one of the two configs and edit it in place; both files are heavily
commented and group settings by component (research direction, generation
budget, evolution strategy, agent prompts, causal memory, selection scoring,
redundancy filter, feedback agents).
