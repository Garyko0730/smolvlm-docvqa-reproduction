# Baseline Inference Scaffold

This folder tracks the baseline run setup for `SmolVLM-500M-Instruct` on DocVQA.

## What this task includes

- `src/inference/run_baseline.py`: minimal baseline entrypoint
- `scripts/eval/run_baseline.sh`: shell wrapper for the baseline script
- `configs/model/smolvlm_500m.yaml`: baseline model and dataset defaults

## Smoke test

From repository root:

```bash
python src/inference/run_baseline.py
```

Expected result: model + processor + `validation[:8]` split load, one sample is generated, and `generated_text=...` is printed.
