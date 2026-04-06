# QLoRA Short-Run Evaluation Design

## Goal

Turn the existing `100-step` SmolVLM QLoRA short run into a reproducible experiment-evaluation-export loop that can answer whether short-run fine-tuning improves over the current baseline on `DocVQA validation[:256]`.

## Scope

This design covers:

- re-running the `100-step` short-run training with the existing QLoRA setup
- evaluating `checkpoint-50` and `checkpoint-100`
- exporting predictions, metrics, tables, and figures
- recording the experiment outcome in a dedicated QLoRA experiment note

This design does not cover:

- changing model architecture
- changing LoRA target modules or optimization strategy
- jumping directly to `300-step` or longer training
- adding qualitative case-study analysis
- changing the baseline pipeline itself

## Research Question

For the current project setup, does the `100-step` SmolVLM QLoRA short run produce `checkpoint-50` and `checkpoint-100` results that outperform the current baseline exact-match score of `0.6523` on `DocVQA validation[:256]`?

## Fixed Comparison Target

The comparison target for this experiment is fixed:

- baseline split: `validation[:256]`
- baseline score: `0.6523`

The short-run experiment should be judged only against this reference in this iteration.

## Experiment Boundary

This experiment should stay intentionally narrow:

- reuse `configs/train/qlora_short_run.yaml`
- rerun the same `100-step` training budget
- evaluate only `checkpoint-50` and `checkpoint-100`
- evaluate only on `validation[:256]`
- reuse existing evaluation and export code where possible

The purpose is to close the shortest defensible loop from training to paper-ready result, not to explore a larger hyperparameter space.

## Architecture

The workflow should be split into three layers:

### 1. Training Layer

The training wrapper remains responsible only for producing checkpoints:

- entrypoint: `scripts/train/run_qlora.sh`
- config: `configs/train/qlora_short_run.yaml`
- outputs: `outputs/checkpoints/qlora_short_run/`

Training should not absorb evaluation or export logic.

### 2. QLoRA Checkpoint Evaluation Layer

A new evaluation entrypoint should load:

- the base model `HuggingFaceTB/SmolVLM-500M-Instruct`
- one selected adapter checkpoint
- the existing DocVQA validation inference path

This layer should emit prediction files for each evaluated checkpoint.

### 3. Metrics and Export Layer

Existing evaluation/export tools should be reused to transform predictions into:

- metrics JSON
- comparison table assets
- comparison figure assets

This keeps result formatting consistent with the baseline workflow and avoids duplicating reporting logic.

## Files and Responsibilities

The implementation is expected to touch these responsibility areas:

- training config and wrapper usage:
  - `configs/train/qlora_short_run.yaml`
  - `scripts/train/run_qlora.sh`
- new QLoRA checkpoint evaluation entrypoint:
  - likely under `src/inference/` and `scripts/eval/`
- existing metrics/export pipeline reuse:
  - `src/evaluation/evaluate_docvqa.py`
  - `scripts/export/export_tables.py`
  - `scripts/export/export_figures.py`
- experiment record update:
  - `experiments/qlora/README.md`

## Output Contract

The outputs should use stable, explicit names:

- `outputs/predictions/qlora_short_run_ckpt50_val256.json`
- `outputs/predictions/qlora_short_run_ckpt100_val256.json`
- `outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json`
- `outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json`
- `outputs/tables/qlora_short_run_comparison/`
- `outputs/figures/qlora_short_run_comparison/`

This naming scheme should be treated as part of the interface, because later experiments can extend it without breaking the paper workflow.

## Required Flow

The end-to-end flow should be:

1. rerun the `100-step` short-run training
2. confirm `checkpoint-50` and `checkpoint-100` exist
3. run inference for each checkpoint on `validation[:256]`
4. compute metrics for each prediction file
5. export a comparison table and a comparison figure
6. record the outcome in the QLoRA experiment note

## Paper-Facing Result Format

The table and figure should answer a single question cleanly:

- baseline vs `checkpoint-50` vs `checkpoint-100`

At minimum, the exported comparison should make exact-match performance directly visible across these three conditions.

## Expected Conclusion Shape

The experiment note should make it possible to state one of the following without ambiguity:

- `checkpoint-50` does not beat baseline, and `checkpoint-100` does not beat baseline
- `checkpoint-50` beats baseline but `checkpoint-100` does not improve further
- both checkpoints beat baseline, with `checkpoint-100` performing best

The experiment should end with a concrete decision about whether scaling beyond `100-step` is justified.

## Validation Requirements

The implementation should be considered complete only when all of the following are true:

- the `100-step` run completes without crashing
- both target checkpoints are present
- both checkpoints produce prediction files on `validation[:256]`
- both prediction files are scored into metrics JSON
- comparison tables and figures are generated
- experiment documentation records the observed result

## Risks

The main risks in this experiment are:

- rerun instability from resource pressure on the host
- adapter checkpoint evaluation path missing from the current codebase
- export scripts expecting baseline-only metric shapes

The design response is to keep the experiment small, reuse as much of the existing baseline reporting stack as possible, and validate the evaluation path before expanding training budget.
