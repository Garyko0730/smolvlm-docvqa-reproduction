# DocVQA Evaluation Pack Design

## Goal

Extend the current DocVQA evaluation workflow so the project can report more paper-usable evidence than a single exact-match score.

The new evaluation pack should combine:

- richer answer-quality metrics for DocVQA predictions
- lightweight training-curve artifacts from the completed `100-step` QLoRA run
- README updates that connect numeric results, visual artifacts, and the experiment conclusion

## Scope

This design covers:

- extending `src/evaluation/evaluate_docvqa.py` beyond exact match
- adding `normalized_exact_match`
- adding `anls`
- exporting lightweight training-curve artifacts from `trainer_state.json`
- updating experiment documentation so the new metrics and curve artifacts are referenced clearly

This design does not cover:

- adding token-level F1 in this iteration
- adding qualitative error-analysis labels in this iteration
- introducing plotting libraries such as `matplotlib`
- changing the training configuration or rerunning training
- changing the comparison exporter interface added in the previous task

## Research Purpose

The current short-run result already shows that QLoRA checkpoints underperform the baseline on `validation[:256]`.

This evaluation pack should answer two additional questions:

1. do softer text-similarity metrics change the interpretation of checkpoint quality relative to exact match?
2. does the training trajectory suggest optimization progress even though validation performance remains weak?

The purpose is not to overturn the current conclusion, but to make that conclusion better supported and easier to present in a course paper.

## Evaluation Metrics

The evaluator should emit three metrics in one JSON file:

### 1. Exact Match Accuracy

Keep the current metric unchanged:

- normalized by lowercase + collapsed whitespace
- scored as correct if prediction matches any reference answer exactly after that normalization

### 2. Normalized Exact Match

Add a stronger normalization layer intended for OCR-heavy document answers.

The normalization should:

- lowercase text
- collapse internal whitespace
- strip surrounding whitespace
- remove punctuation that commonly differs across OCR or formatting
- normalize currency and separator noise such as commas in numbers where possible

This metric should still remain binary per sample:

- `1` if normalized prediction matches any normalized reference
- `0` otherwise

### 3. ANLS

Add `anls` using normalized edit similarity against the best reference answer.

Expected behavior:

- compare prediction against each answer candidate
- compute normalized similarity from edit distance
- use the best answer match for the sample
- apply the standard low-similarity cutoff so poor matches contribute `0`
- average across the dataset

This metric is especially useful when answers are almost correct but differ by a few OCR characters.

## Metrics Output Contract

The evaluator should continue writing one JSON metrics file, but with a richer schema.

Expected fields:

- `metric`: keep the existing primary label for backward compatibility
- `total`
- `correct`
- `accuracy`
- `normalized_correct`
- `normalized_accuracy`
- `anls`

The existing export scripts for the old baseline-only workflow should remain compatible with the original fields they already consume.

## Training-Curve Artifacts

The completed short run already produced `trainer_state.json` under the checkpoint directory.

This design adds a dedicated export script that reads:

- `outputs/checkpoints/qlora_short_run/checkpoint-100/trainer_state.json`

and emits lightweight artifacts under:

- `outputs/figures/qlora_short_run_training/`

Expected artifacts:

- `loss_curve.csv`
- `loss_curve.md`
- `loss_curve.txt`

The artifacts should at minimum expose:

- `step`
- `loss`
- `learning_rate`
- `grad_norm`
- `epoch`

The text artifact should provide a simple readable trend summary suitable for terminal inspection and repository browsing without depending on external plotting libraries.

## Architecture

The evaluation pack should stay split into three layers:

### 1. Prediction Scoring Layer

- file: `src/evaluation/evaluate_docvqa.py`
- responsibility: load predictions, validate schema, compute all answer-quality metrics

### 2. Training-Curve Export Layer

- new script under `scripts/export/`
- responsibility: read `trainer_state.json` and format training dynamics into lightweight artifacts

### 3. Reporting Layer

- existing experiment README under `experiments/qlora/README.md`
- responsibility: summarize exact match, softer metrics, and training-curve takeaways in one place

This separation keeps metric computation independent from artifact formatting.

## Files and Responsibilities

The implementation is expected to touch:

- `src/evaluation/evaluate_docvqa.py`
  - add normalization helpers
  - add ANLS computation
  - extend metrics JSON output
- `scripts/export/export_training_curves.py`
  - read `trainer_state.json`
  - export CSV / Markdown / text training summaries
- `tests/test_task5_workflow.py`
  - add evaluator tests for new metrics
  - add export tests for training-curve artifacts
- `experiments/qlora/README.md`
  - document the new metrics
  - document training-curve artifacts
  - connect these artifacts to the short-run interpretation

## Validation Requirements

The implementation should be considered complete only when all of the following are true:

- evaluator still supports the current prediction schema
- evaluator writes the original exact-match fields unchanged
- evaluator also writes `normalized_accuracy` and `anls`
- tests show normalized exact match is more tolerant to formatting noise than plain exact match
- tests show ANLS gives partial credit for near-miss OCR-like answers
- training-curve export reads the real `trainer_state.json` shape and writes all three artifact types
- README references the new metrics and the training-curve outputs without contradicting the existing short-run conclusion

## Paper-Facing Result Shape

After this work, the project should be able to present:

- one checkpoint-comparison table with exact-match style results
- one training-dynamics artifact showing loss descent over `100` steps
- one paragraph explaining that optimization loss decreased while validation performance still failed to beat the baseline

That combination is stronger for a course paper than reporting exact match alone.

## Risks

The main risks in this iteration are:

- overcomplicating text normalization and making the metric hard to interpret
- drifting away from a standard ANLS definition
- breaking existing export scripts that still expect the old metrics schema
- adding visual artifacts that depend on heavyweight plotting libraries or unstable environments

The design response is:

- keep exact match unchanged
- add new metrics alongside it rather than replacing it
- keep training visualization lightweight and text-friendly
- test backward compatibility around the existing baseline workflow
