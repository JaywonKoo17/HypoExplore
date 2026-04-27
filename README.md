# HypoExplore

**Agentic Discovery with Active Hypothesis Exploration for Visual Recognition** [`Paper`](2604.12999v1.pdf)

Jaywon Koo, Jefferson Hernandez, Ruozhen He, Hanjie Chen, Chen Wei, Vicente Ordonez
&nbsp;·&nbsp; Rice University

HypoExplore is a multi-agent framework that turns neural-architecture
discovery into hypothesis-driven scientific inquiry. Starting from a single
human-specified research direction, it ideates, implements, evaluates, and
refines architectures through evolutionary branching, while accumulating
empirical evidence in a structured hypothesis memory that guides future
exploration.

## Method at a glance

HypoExplore maintains two complementary memory structures:

1. **Trajectory tree** — records the full lineage of every proposed
   architecture, its code, training results, and feedback.
2. **Causal hypothesis bank** — accumulates structured architectural
   hypotheses with confidence updates and per-hypothesis
   evidence logs.

Each iteration runs a per-node research cycle of specialized agents:

| Agent | Role |
|---|---|
| Idea Agent              | Proposes architectures (root or hypothesis-aware evolution) |
| Coding Agent            | Generates `model.py` + `config.py`, with fix and refine modes |
| Redundancy Filter (LLM-as-a-Judge) | Rejects duplicate concepts before training |
| Experiment Runner       | Trains the candidate within a wall-clock budget |
| Quantitative Agent      | Analyses metrics and convergence curves |
| Qualitative Agent (VLM) | Inspects misclassified images and attention heatmaps |
| Causal Agent            | Compares parent and child to attribute performance changes |
| Diagnostic Agent        | Roots-causes timeouts and code failures |
| Hypothesis Synthesis Agent | Consolidates per-agent feedback into deduplicated hypothesis updates |

A two-stage selection strategy then picks both the next node to expand
(parent node selection) and the hypotheses to test under it
(Thompson-sampled exploit + epistemic-value explore).

## Repository layout

```
HypoExplore/
├── agents/                # All agents (brainstorming, coding, feedback, ...)
├── memory/                # TreeMemory (trajectory) + CausalMemory (hypotheses)
├── novelty/               # LLM-as-a-Judge redundancy filter
├── genai/                 # OpenAI / Gemini service abstractions
├── prompts/               # Prompt templates loaded by agents
├── configs/               # cifar10.yaml and medmnist.yaml
├── problems/              # Per-dataset training scripts
│   ├── cifar10-classification/
│   └── medmnist-classification/
├── papers/                # Curated paper grounding (basic-PyTorch, medical)
├── utils/                 # Utility helpers
└── run_evolutionary_research.py   # CLI entry point
```

Run artifacts are written to `results/` (or whatever `output.workspace`
points to).

## Installation

```bash
pip install -r requirements.txt
```

API keys are read from environment variables or a local `.env` file:

```
OPENAI_API_KEY=sk-...
GEMINI_API_KEY_1=...      # required for the LLM-judge embeddings
GEMINI_API_KEY_2=...      # optional rotating keys (...3, ...4, etc.)
```


## Datasets

Datasets are not bundled with this repository. Both download automatically
on the first run, but you can also fetch them ahead of time.

**CIFAR-10** is downloaded by `torchvision` into
`problems/cifar10-classification/cifar10/`. Manual mirror:
[https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
(extract `cifar-10-batches-py/` into the directory above).

**MedMNIST** is downloaded by the `medmnist` Python package into
`problems/medmnist-classification/data/`. Manual mirror:
[https://medmnist.com/](https://medmnist.com/) (the 224-resolution
`*_224.npz` files for `dermamnist`, `tissuemnist`, `breastmnist`,
`organsmnist`).


## Quick start

CIFAR-10:

```bash
python run_evolutionary_research.py --config configs/cifar10.yaml
```

MedMNIST (default DermaMNIST; switch `experiment.dataset` to
`tissuemnist`, `breastmnist`, or `organsmnist` for the other three
datasets):

```bash
python run_evolutionary_research.py --config configs/medmnist.yaml
```


## Specifying a research direction

Every run is conditioned on a single human-written **research direction** —
the high-level prompt that anchors the entire discovery process. It lives
under `research.direction` in the YAML, e.g.

```yaml
research:
  direction: >-
    Design a novel neural architecture composed purely of basic PyTorch
    tensor operations (e.g. Linear, ReLU, BatchNorm, Conv2d) for CIFAR-10
    image classification.
```

The Idea Agent reads this string at every iteration and uses it to
constrain root-idea generation, evolution mode, and the new hypotheses it
proposes. A few practical tips:

- **Be specific about the search space.** "Use only basic PyTorch ops" or
  "design a sparse-attention block for medical images" gives the system
  much sharper guidance than "make a good model".
- **State the target task explicitly.** Naming the dataset (e.g.
  "CIFAR-10 classification") helps the Coding Agent set the right input
  shape and number of classes.
- **Leave room for novelty.** Avoid prescribing a particular architecture
  family — the system works best when the direction names the *goal* and
  *constraints*, not the solution.


## Applying HypoExplore to a new task

To run discovery on a new task:

1. **Add a training script.** Create
   `problems/<your-task>/train.py` that:
   - reads `model.py` (provided by the Coding Agent at runtime),
   - reads `config.py` (hyperparameters; also Coding-Agent-generated),
   - trains, evaluates, and prints a JSON metrics blob on stdout
     (accuracy, training time, loss curves, optional misclassified
     examples for the Qualitative Agent).
   Use `problems/cifar10-classification/train.py` or
   `problems/medmnist-classification/train.py` as templates — the runner
   only assumes the script accepts `--model-dir` / `--output-dir` and
   produces a metrics file at the end.

2. **Route the orchestrator to your script.** In
   `agents/tree_orchestrator.py`, extend the `dataset` switch
   (look for `if dataset and dataset.lower() in (...)`) so that your
   dataset name maps to your new training script.

3. **Write a config.** Copy `configs/cifar10.yaml`, then update:
   - `research.direction` for your task,
   - `experiment.dataset` to your dataset key,
   - `search.curated_papers.file` to a JSON list of seed references for
     your domain (or set `search.curated_papers.enabled: false` to skip),
   - `prompts.coding.{system,fix_system,refine_system}` if your task
     needs domain-specific coding guidance (the medical variants under
     `prompts/*_medical.txt` are a working example).

4. **Run** the same entry point with your new config:
   `python run_evolutionary_research.py --config configs/<your-task>.yaml`.

The agent pipeline, memory systems, hypothesis bank, redundancy filter,
and feedback loop are reused unchanged — only the training script and
the research direction need to be task-specific.

## Configuration

Both YAMLs are organised by component:

| Section | Purpose |
|---|---|
| `research`, `generation`, `evolution`, `refinement` | search budget |
| `model`, `search` | LLM backbone and curated-paper grounding |
| `prompts` | per-agent prompt files (resolved against `prompts/<name>.txt`) |
| `experiment` | dataset, image size, training timeout |
| `causal_memory` | hypothesis bank + synthesis-agent settings |
| `selection` | hypothesis-availability parent scoring |
| `novelty` | LLM-as-a-Judge redundancy filter |
| `feedback` | four-agent feedback loop |

See [`configs/README.md`](configs/README.md) for a per-section walkthrough.

## Outputs

Each run creates a workspace containing:

```
<workspace>/
├── memory/
│   ├── tree_memory.json        # full trajectory tree state
│   └── causal_memory.json      # causal hypothesis bank
├── experiment_runs/<exp_id>/   # configs, logs, metrics per training run
├── models/<model_id>/          # generated PyTorch implementations
├── tree_visualization.txt      # ASCII tree of the search trajectory
└── summary.txt                 # human-readable summary
```

## Citation

If you find this work useful, please cite the accompanying paper:

```bibtex
@article{koo2025hypoexplore,
  title  = {Agentic Discovery with Active Hypothesis Exploration for Visual Recognition},
  author = {Koo, Jaywon and Hernandez, Jefferson and He, Ruozhen and
            Chen, Hanjie and Wei, Chen and Ordonez, Vicente},
  year   = {2025},
}
```
