# QLoRA Experiments

## First Formal Short Run

- Config: `configs/train/qlora_short_run.yaml`
- Target: first stable real training run on GTX 1080 Ti
- Budget: `100` steps
- Output directory: `outputs/checkpoints/qlora_short_run`

## Reproduction Command

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml"
```

## Observed Result

- Command completed without crashing in `smolvlm-docvqa-exp`
- Output directory was created at `outputs/checkpoints/qlora_short_run`
- Core scaffold, baseline workflow, and task-5 workflow tests passed after the run
- This run is the evidence gate before scaling from `100` to `300` steps

## Checkpoint Evaluation

- Baseline reference: `0.6523` exact match on `validation[:256]`
- Evaluated checkpoints: `checkpoint-50`, `checkpoint-100`
- Prediction files:
  - `outputs/predictions/qlora_short_run_ckpt50_val256.json`
  - `outputs/predictions/qlora_short_run_ckpt100_val256.json`
- Metrics files:
  - `outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json`
  - `outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json`
- Comparison exports:
  - `outputs/tables/qlora_short_run_comparison/`
  - `outputs/figures/qlora_short_run_comparison/`

## Observed Comparison

- Baseline exact match: `0.6523` (`167/256`)
- `checkpoint-50` exact match: `0.2421875` (`62/256`)
- `checkpoint-100` exact match: `0.3984375` (`102/256`)
- Decision: `checkpoint-100` improves over `checkpoint-50` but remains far below baseline, so scaling beyond `100-step` is not justified under the current setup.
