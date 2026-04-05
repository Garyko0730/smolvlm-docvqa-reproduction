# Paper Assets

Use this directory for paper-facing copies of figures and tables that are referenced by the CVPR draft.

## Source of truth

- Generate canonical artifacts from `outputs/tables/` and `outputs/figures/` first.
- Copy only the finalized paper versions here when the draft needs stable filenames.
- Keep filenames descriptive, for example `docvqa_baseline_accuracy.pdf` or `baseline_metrics_table.tex`.

## Expected contents

- Evaluation tables derived from `scripts/export/export_tables.py`
- Lightweight figures derived from `scripts/export/export_figures.py`
- Any manually prepared overview diagram that explains the SmolVLM-DocVQA workflow

## Workflow note

When a paper asset is updated, record in the draft or commit message which generated artifact it came from so the paper stays traceable to the experiment outputs.
