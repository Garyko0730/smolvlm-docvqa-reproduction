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

## Main Workflow

1. Create the Conda environment from `environment.yml`.
2. Download and inspect DocVQA data.
3. Run baseline inference with the pretrained model.
4. Run QLoRA fine-tuning.
5. Evaluate predictions and export figures/tables.
6. Write the final paper in `paper/cvpr_template/`.
