# Baseline Checkpoint

This folder records the current zero-shot baseline status for `SmolVLM-500M-Instruct` on `DocVQA`.

## Baseline Setup

- Entrypoint: `src/inference/run_baseline.py`
- Shell wrapper: `scripts/eval/run_baseline.sh`
- Model config: `configs/model/smolvlm_500m.yaml`
- Runtime: `WSL2` + `Miniconda` env `smolvlm-docvqa-exp`
- Hardware target: single `GTX 1080 Ti 11GB`

## Tuned Defaults

The current baseline uses the following settings because they improved early validation behavior over the original smoke setup:

- image preprocessing: convert each document page to `RGB`
- image longest edge: `1536`
- prompt: `Answer the question with the shortest exact text span copied from the document. Reply with answer only.`
- runtime: `AutoModelForVision2Seq` with CUDA `float16` and eager attention

## Checkpoint Results

- `validation[:8]`: `0.6250` exact match (`5/8`)
- `validation[:128]`: `0.6484` exact match (`83/128`)
- `validation[:256]`: `0.6523` exact match (`167/256`)

The `validation[:256]` score is the current baseline figure to carry into the paper draft and to use as the reference point for upcoming QLoRA runs.

## Reproduction Commands

Run the baseline on `validation[:256]`:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/task-2-setup && python src/inference/run_baseline.py --split 'validation[:256]' --output outputs/predictions/baseline_val256.json"
```

Evaluate and export paper assets:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/task-2-setup && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/baseline_val256.json --output outputs/metrics/baseline_val256_metrics.json && python scripts/export/export_tables.py --metrics outputs/metrics/baseline_val256_metrics.json --output-dir outputs/tables/baseline_val256 && python scripts/export/export_figures.py --metrics outputs/metrics/baseline_val256_metrics.json --output-dir outputs/figures/baseline_val256"
```

## Next Step

QLoRA smoke validation has now run through the real `SmolVLM-500M-Instruct` training path (`processor + model + LoRA + Trainer`) in `smolvlm-docvqa-exp` without crashing. The next formal experiment is a longer real training run and evaluation against this `0.6523` baseline.
