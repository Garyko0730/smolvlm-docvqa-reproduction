# QLoRA Experiments

## First Formal Short Run

- Config: `configs/train/qlora_short_run.yaml`
- Target: first stable real training run on GTX 1080 Ti
- Budget: `100` steps
- Output directory: `outputs/checkpoints/qlora_short_run`

## Reproduction Command

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run && bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml"
```
