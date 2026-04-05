# SmolVLM-500M DocVQA Reproduction Design

**Date:** 2026-04-05

## Goal

Build a clean coursework project for reproducing baseline and QLoRA fine-tuning results of `SmolVLM-500M-Instruct` on the `DocVQA` task, with reproducible experiments and a CVPR-style paper workspace.

## Scope

The project covers:
- project structure for code, data, experiments, outputs, and paper assets
- a WSL2 + Miniconda workflow for training and evaluation
- baseline inference on DocVQA using the pretrained model
- QLoRA fine-tuning on DocVQA with a GTX 1080 Ti target constraint
- evaluation, error analysis, and paper artifact generation

The project does not include:
- full-parameter fine-tuning
- larger SmolVLM variants
- multiple datasets in the first phase
- broad multi-model benchmarking

## Model and Task

- Model: `HuggingFaceTB/SmolVLM-500M-Instruct`
- Task: `Document Visual Question Answering`
- Dataset: `DocVQA`, with a preference for the single-page Hugging Face packaging for initial experiments
- Fine-tuning method: `QLoRA`

## Environment Strategy

- Primary runtime: `WSL2`
- Environment manager: `Miniconda`
- Primary development flow: code and paper files stored on `F:` and accessed from WSL through `/mnt/f/...`
- Notebook role: exploration, visualization, and error analysis only
- Script role: training, evaluation, and reproducible experiment execution

## Repository Layout

The repository uses a research-project layout with separate folders for `src`, `scripts`, `configs`, `experiments`, `outputs`, `docs`, `notebooks`, and `paper`.

The CVPR template is kept under `paper/cvpr_template`.

## Experiment Design

Phase 1:
- run baseline inference with the pretrained model
- inspect predictions on a small validation subset
- confirm data formatting and evaluation logic

Phase 2:
- run QLoRA fine-tuning on DocVQA
- compare tuned checkpoints against baseline
- capture qualitative examples and failure cases

Phase 3:
- export tables and figures for the paper
- write the final report in the CVPR template

## Deliverables

- reproducible project repository
- environment specification
- baseline and fine-tuned experiment records
- predictions, tables, figures, and logs
- final paper draft based on the CVPR template
