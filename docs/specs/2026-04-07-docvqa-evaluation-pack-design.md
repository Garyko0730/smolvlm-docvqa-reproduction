# DocVQA Evaluation Pack Design

## Goal

Extend the current DocVQA evaluation workflow so the project can report more paper-usable evidence than a single exact-match score.

The new evaluation pack should combine:

- richer answer-quality metrics for DocVQA predictions
- lightweight training-curve artifacts from the completed `100-step` QLoRA run
- paper-usable PNG figures for training dynamics and checkpoint comparison
- README updates that connect numeric results, visual artifacts, and the experiment conclusion

## Scope

This design covers:

- extending `src/evaluation/evaluate_docvqa.py` beyond exact match
- adding `normalized_exact_match`
- adding `anls`
- exporting lightweight training-curve artifacts from `trainer_state.json`
- exporting real PNG figures for training curves and checkpoint comparison
- updating experiment documentation so the new metrics and curve artifacts are referenced clearly

This design does not cover:

- adding token-level F1 in this iteration
- adding qualitative error-analysis labels in this iteration
- changing the training configuration or rerunning training
- changing the comparison exporter interface added in the previous task

## Research Purpose

The current short-run result already shows that QLoRA checkpoints underperform the baseline on `validation[:256]`.

This evaluation pack should answer two additional questions:

1. do softer text-similarity metrics change the interpretation of checkpoint quality relative to exact match?
2. does the training trajectory suggest optimization progress even though validation performance remains weak?

The purpose is not to overturn the current conclusion, but to make that conclusion better supported and easier to present in a course paper.

The outputs should serve both repository browsing and paper writing:

- text and CSV artifacts for auditability
- real figures for direct insertion into the paper draft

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
- `loss_curve.png`

The artifacts should at minimum expose:

- `step`
- `loss`
- `learning_rate`
- `grad_norm`
- `epoch`

The text artifact should provide a simple readable trend summary suitable for terminal inspection and repository browsing.

The PNG artifact should provide a real loss-vs-step figure:

- x-axis: training step
- y-axis: training loss
- sized and labeled so it can be dropped into the paper with minimal cleanup

## Checkpoint Comparison Figure

The project already has markdown/text comparison artifacts, but that is not enough for paper-ready presentation.

This design therefore also requires a real figure under:

- `outputs/figures/qlora_short_run_comparison/`

Expected additional artifact:

- `checkpoint_comparison.png`

The simplest acceptable form is a bar chart comparing:

- baseline
- `checkpoint-50`
- `checkpoint-100`

## Architecture

The evaluation pack should stay split into three layers:

### 1. Prediction Scoring Layer

- file: `src/evaluation/evaluate_docvqa.py`
- responsibility: load predictions, validate schema, compute all answer-quality metrics

### 2. Training-Curve Export Layer

- new script under `scripts/export/`
- responsibility: read `trainer_state.json` and format training dynamics into lightweight artifacts plus a PNG figure

### 3. Comparison Figure Export Layer

- extend the comparison export path so the same metrics inputs also generate a PNG comparison figure

### 4. Reporting Layer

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
  - export `loss_curve.png`
- `scripts/export/export_comparison_figures.py`
  - continue exporting text/CSV comparison artifacts
  - additionally export `checkpoint_comparison.png`
- `tests/test_task5_workflow.py`
  - add evaluator tests for new metrics
  - add export tests for training-curve artifacts
  - add export tests for PNG figure generation
- `experiments/qlora/README.md`
  - document the new metrics
  - document training-curve artifacts
  - document the new PNG figures
  - connect these artifacts to the short-run interpretation

## Validation Requirements

The implementation should be considered complete only when all of the following are true:

- evaluator still supports the current prediction schema
- evaluator writes the original exact-match fields unchanged
- evaluator also writes `normalized_accuracy` and `anls`
- tests show normalized exact match is more tolerant to formatting noise than plain exact match
- tests show ANLS gives partial credit for near-miss OCR-like answers
- training-curve export reads the real `trainer_state.json` shape and writes CSV / Markdown / text / PNG artifacts
- checkpoint comparison export writes a real PNG figure in addition to text-friendly artifacts
- README references the new metrics and the training-curve outputs without contradicting the existing short-run conclusion

## Paper-Facing Result Shape

After this work, the project should be able to present:

- one checkpoint-comparison table with exact-match style results
- one training-loss figure showing loss descent over `100` steps
- one checkpoint comparison figure for `baseline` vs `checkpoint-50` vs `checkpoint-100`
- one paragraph explaining that optimization loss decreased while validation performance still failed to beat the baseline

That combination is stronger for a course paper than reporting exact match alone.

## Risks

The main risks in this iteration are:

- overcomplicating text normalization and making the metric hard to interpret
- drifting away from a standard ANLS definition
- breaking existing export scripts that still expect the old metrics schema
- adding plotting dependencies that are too heavy or brittle for the current environment

The design response is:

- keep exact match unchanged
- add new metrics alongside it rather than replacing it
- keep text and CSV artifacts for auditability, but also produce real PNG figures for paper use
- test backward compatibility around the existing baseline workflow
