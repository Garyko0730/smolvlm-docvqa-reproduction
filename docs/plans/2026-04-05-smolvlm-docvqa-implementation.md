# SmolVLM-DocVQA Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible SmolVLM-500M DocVQA coursework project with a clean repository structure, WSL2 + Miniconda environment, baseline inference, QLoRA fine-tuning, evaluation outputs, and a CVPR-style paper workspace.

**Architecture:** The project uses a research-repo layout with scripts as reproducible entrypoints and notebooks limited to exploration and analysis. Model training and evaluation run inside WSL2 using a Miniconda environment, while paper writing stays under a copied CVPR template inside the same repository.

**Tech Stack:** Python 3.10, WSL2, Miniconda, PyTorch, Transformers, Datasets, Accelerate, PEFT, TRL, bitsandbytes, Jupyter, LaTeX

---

## Planned File Structure

- `README.md`: project overview and workflow
- `environment.yml`: reproducible environment definition
- `docs/specs/2026-04-05-smolvlm-docvqa-design.md`: approved design summary
- `docs/plans/2026-04-05-smolvlm-docvqa-implementation.md`: implementation plan
- `configs/model/`: model config files
- `configs/data/`: dataset config files
- `configs/train/`: training config files
- `src/data/`: dataset loading and formatting utilities
- `src/training/`: training helpers and QLoRA setup
- `src/evaluation/`: metric and evaluation helpers
- `src/inference/`: baseline inference helpers
- `scripts/setup/`: environment and data setup commands
- `scripts/train/`: train entrypoints
- `scripts/eval/`: evaluation entrypoints
- `scripts/export/`: table and figure export entrypoints
- `notebooks/`: data exploration and analysis notebooks
- `paper/cvpr_template/`: copied CVPR template

### Task 1: Finalize repository skeleton

**Files:**
- Create: `README.md`
- Create: `.gitignore`
- Create: `environment.yml`
- Create: `docs/specs/2026-04-05-smolvlm-docvqa-design.md`
- Create: `docs/plans/2026-04-05-smolvlm-docvqa-implementation.md`

- [ ] **Step 1: Confirm the repository root and required directories**

Run: `pwd` and `find . -maxdepth 2 -type d | sort`
Expected: the project root contains `configs`, `data`, `docs`, `experiments`, `outputs`, `paper`, `scripts`, `src`, and `notebooks`

- [ ] **Step 2: Review the starter documentation files**

Run: `sed -n '1,200p' README.md` and `sed -n '1,200p' environment.yml`
Expected: the files describe the WSL2 + Miniconda workflow and the SmolVLM-DocVQA project goal

- [ ] **Step 3: Commit the project skeleton**

```bash
git add README.md .gitignore environment.yml docs/specs/2026-04-05-smolvlm-docvqa-design.md docs/plans/2026-04-05-smolvlm-docvqa-implementation.md
git commit -m "chore: scaffold SmolVLM DocVQA project"
```

### Task 2: Create the environment and data setup workflow

**Files:**
- Create: `scripts/setup/create_env.sh`
- Create: `scripts/setup/verify_gpu.sh`
- Create: `scripts/setup/fetch_docvqa.py`
- Create: `configs/data/docvqa.yaml`
- Test: manual shell verification in WSL2

- [ ] **Step 1: Write the environment creation script**

```bash
#!/usr/bin/env bash
set -euo pipefail
conda env create -f environment.yml || conda env update -f environment.yml
conda run -n smolvlm-docvqa python -c "import torch; print(torch.__version__)"
```

- [ ] **Step 2: Write the GPU verification script**

```bash
#!/usr/bin/env bash
set -euo pipefail
conda run -n smolvlm-docvqa python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"
```

- [ ] **Step 3: Write the dataset fetch helper**

```python
from datasets import load_dataset

ds = load_dataset("pixparse/docvqa-single-page-questions")
print(ds)
```

- [ ] **Step 4: Run the setup verification**

Run: `bash scripts/setup/create_env.sh` and `bash scripts/setup/verify_gpu.sh`
Expected: the environment is created and CUDA is detected inside WSL2

- [ ] **Step 5: Commit**

```bash
git add scripts/setup/create_env.sh scripts/setup/verify_gpu.sh scripts/setup/fetch_docvqa.py configs/data/docvqa.yaml
git commit -m "build: add environment and dataset setup scripts"
```

### Task 3: Add baseline inference support

**Files:**
- Create: `src/inference/run_baseline.py`
- Create: `scripts/eval/run_baseline.sh`
- Create: `configs/model/smolvlm_500m.yaml`
- Create: `experiments/baseline/README.md`
- Test: baseline generation on a small validation subset

- [ ] **Step 1: Write a small baseline inference entrypoint**

```python
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForVision2Seq

model_id = "HuggingFaceTB/SmolVLM-500M-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(model_id)

ds = load_dataset("pixparse/docvqa-single-page-questions", split="validation[:8]")
print(len(ds))
```

- [ ] **Step 2: Run a smoke test**

Run: `python src/inference/run_baseline.py`
Expected: the script loads the model and a small validation slice without crashing

- [ ] **Step 3: Commit**

```bash
git add src/inference/run_baseline.py scripts/eval/run_baseline.sh configs/model/smolvlm_500m.yaml experiments/baseline/README.md
git commit -m "feat: add baseline inference scaffold"
```

### Task 4: Add QLoRA training scaffold

**Files:**
- Create: `src/training/train_qlora.py`
- Create: `src/data/docvqa_dataset.py`
- Create: `scripts/train/run_qlora.sh`
- Create: `configs/train/qlora.yaml`
- Test: single-batch smoke run on a small subset

- [ ] **Step 1: Write a dataset formatting module**

```python
def format_docvqa_example(example):
    return {
        "question": example["question"],
        "answers": example["answers"],
        "image": example["image"],
    }
```

- [ ] **Step 2: Write the QLoRA training scaffold**

```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
print(lora_config)
```

- [ ] **Step 3: Run the smoke test**

Run: `python src/training/train_qlora.py --max_train_samples 8 --max_steps 1`
Expected: the script builds the training objects and completes one short step

- [ ] **Step 4: Commit**

```bash
git add src/training/train_qlora.py src/data/docvqa_dataset.py scripts/train/run_qlora.sh configs/train/qlora.yaml
git commit -m "feat: add QLoRA training scaffold"
```

### Task 5: Add evaluation and export workflow

**Files:**
- Create: `src/evaluation/evaluate_docvqa.py`
- Create: `scripts/eval/evaluate_docvqa.sh`
- Create: `scripts/export/export_tables.py`
- Create: `scripts/export/export_figures.py`
- Test: evaluation on saved baseline predictions

- [ ] **Step 1: Write the evaluation entrypoint**

```python
import json
from pathlib import Path

pred_path = Path("outputs/predictions/baseline.json")
print(pred_path)
```

- [ ] **Step 2: Write table and figure export placeholders with real outputs**

```python
from pathlib import Path

Path("outputs/tables").mkdir(parents=True, exist_ok=True)
Path("outputs/figures").mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 3: Run the export workflow**

Run: `python scripts/export/export_tables.py` and `python scripts/export/export_figures.py`
Expected: output directories exist and generated artifacts can be referenced by the paper

- [ ] **Step 4: Commit**

```bash
git add src/evaluation/evaluate_docvqa.py scripts/eval/evaluate_docvqa.sh scripts/export/export_tables.py scripts/export/export_figures.py
git commit -m "feat: add evaluation and export workflow"
```

### Task 6: Connect the paper workspace

**Files:**
- Modify: `paper/cvpr_template/main.tex`
- Create: `paper/draft/outline.md`
- Create: `paper/assets/README.md`
- Test: LaTeX compile

- [ ] **Step 1: Update the title and section placeholders in the paper**

Edit `paper/cvpr_template/main.tex` so the title, abstract placeholder, and section headings match the SmolVLM DocVQA project.

- [ ] **Step 2: Add a draft outline**

```markdown
# Paper Outline

- Introduction
- Related Work
- Method
- Experiments
- Results
- Conclusion
```

- [ ] **Step 3: Compile the template**

Run: `latexmk -pdf main.tex`
Expected: the template compiles without missing-file errors

- [ ] **Step 4: Commit**

```bash
git add paper/cvpr_template/main.tex paper/draft/outline.md paper/assets/README.md
git commit -m "docs: connect CVPR paper workspace"
```

## Self-Review

- Spec coverage: the plan covers repository scaffolding, environment setup, baseline inference, QLoRA training, evaluation, export, and paper integration.
- Placeholder scan: there are no `TBD` or `TODO` placeholders in the action steps.
- Type consistency: file names and task responsibilities use a consistent project structure.
