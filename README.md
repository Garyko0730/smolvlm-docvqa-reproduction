# SmolVLM DocVQA Reproduction

This repository contains the coursework project for reproducing and parameter-efficient fine-tuning of `SmolVLM-500M-Instruct` on `DocVQA`.

## Project Goal

Build a clean, reproducible workflow for:
- baseline evaluation of `SmolVLM-500M-Instruct` on DocVQA
- QLoRA fine-tuning on DocVQA
- evaluation, error analysis, and paper writing with a CVPR-style template

## Directory Overview

- `configs/`: model, data, and training configuration files
- `data/`: raw, intermediate, and processed datasets
- `docs/`: project specs, plans, notes, references, and meeting records
- `experiments/`: experiment-specific working notes and artifacts
- `notebooks/`: exploratory analysis and qualitative inspection
- `outputs/`: checkpoints, predictions, figures, tables, and logs
- `paper/`: CVPR template and draft assets
- `scripts/`: environment setup, training, evaluation, and export entrypoints
- `src/`: reusable project code

## Recommended Environment

- OS: `WSL2`
- Environment manager: `Miniconda`
- Python: `3.10`
- GPU target: `GTX 1080 Ti 11GB`
- Verified experiment env: `smolvlm-docvqa-exp`

## Current Status

- Baseline inference is runnable end to end with `SmolVLM-500M-Instruct`.
- Tuned zero-shot baseline reaches `0.6523` exact-match accuracy on `DocVQA validation[:256]` (`167/256`).
- The `validation[:128]` checkpoint reaches `0.6484` (`83/128`), so the `[:256]` result is the current paper baseline.
- QLoRA smoke training now runs through the real `SmolVLM-500M-Instruct` path in WSL2 (`processor + SmolVLM + LoRA + Trainer`, `max_steps=1`, `max_train_samples=4`) without crashing.
- The next formal experiment step is a longer real training run and evaluation in the same environment.
- The next formal training target is a dedicated `100-step` short run defined in `configs/train/qlora_short_run.yaml`.

## Main Workflow

1. Create the Conda environment from `environment.yml`.
2. Download and inspect DocVQA data.
3. Run baseline inference with the pretrained model.
4. Run QLoRA fine-tuning.
5. Evaluate predictions and export figures/tables.
6. Write the final paper in `paper/cvpr_template/`.

For experiment details and reproduction commands:
- Baseline checkpoint: `experiments/baseline/README.md`
- QLoRA short-run plan: `experiments/qlora/README.md`
