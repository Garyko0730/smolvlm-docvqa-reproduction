# QLoRA Experiments

## First Formal Short Run

- Config: `configs/train/qlora_short_run.yaml`
- Target: first stable real training run on GTX 1080 Ti
- Budget: `100` steps
- Output directory: `outputs/checkpoints/qlora_short_run`

## Reproduction Commands

Run the following from the repository root inside `Ubuntu-24.04` with the `smolvlm-docvqa-exp` conda environment activated.

```bash
bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml
python scripts/export/export_training_curves.py --trainer-state outputs/checkpoints/qlora_short_run/checkpoint-100/trainer_state.json --output-dir outputs/figures/qlora_short_run_training
```

```bash
python src/inference/run_baseline.py --split 'validation[:256]' --output outputs/predictions/baseline_val256.json
python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/baseline_val256.json --output outputs/metrics/baseline_val256_metrics.json
python src/inference/run_qlora_checkpoint.py --checkpoint outputs/checkpoints/qlora_short_run/checkpoint-50 --split 'validation[:256]' --output outputs/predictions/qlora_short_run_ckpt50_val256.json
python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/qlora_short_run_ckpt50_val256.json --output outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json
python src/inference/run_qlora_checkpoint.py --checkpoint outputs/checkpoints/qlora_short_run/checkpoint-100 --split 'validation[:256]' --output outputs/predictions/qlora_short_run_ckpt100_val256.json
python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/qlora_short_run_ckpt100_val256.json --output outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json
```

```bash
python scripts/export/export_comparison_tables.py --run baseline=outputs/metrics/baseline_val256_metrics.json --run ckpt50=outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json --run ckpt100=outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json --output-dir outputs/tables/qlora_short_run_comparison
python scripts/export/export_comparison_figures.py --run baseline=outputs/metrics/baseline_val256_metrics.json --run ckpt50=outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json --run ckpt100=outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json --output-dir outputs/figures/qlora_short_run_comparison
```

## Observed Result

- Command completed without crashing in `smolvlm-docvqa-exp`
- Output directory was created at `outputs/checkpoints/qlora_short_run`
- Core scaffold, baseline workflow, and task-5 workflow tests passed after the run
- This run does not justify scaling beyond `100` steps under the current setup because both evaluated checkpoints remain below the baseline.

## Checkpoint Evaluation

- Baseline reference: `0.6523` exact match on `validation[:256]`
- Evaluated checkpoints: `checkpoint-50`, `checkpoint-100`
- Baseline artifacts:
  - `outputs/predictions/baseline_val256.json`
  - `outputs/metrics/baseline_val256_metrics.json`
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

## Extended Metrics

- Baseline: `normalized_accuracy=0.68359375`, `anls=0.7993154420828136`
- `checkpoint-50`: `normalized_accuracy=0.25`, `anls=0.39985293186694826`
- `checkpoint-100`: `normalized_accuracy=0.40625`, `anls=0.5268434219052613`

## Figure Artifacts

- Training curve artifacts:
  - `outputs/figures/qlora_short_run_training/loss_curve.png`
  - `outputs/figures/qlora_short_run_training/loss_curve.csv`
  - `outputs/figures/qlora_short_run_training/loss_curve.md`
  - `outputs/figures/qlora_short_run_training/loss_curve.txt`
- Checkpoint comparison artifacts:
  - `outputs/figures/qlora_short_run_comparison/checkpoint_comparison.png`
  - `outputs/figures/qlora_short_run_comparison/comparison_accuracy.csv`
  - `outputs/figures/qlora_short_run_comparison/comparison_accuracy.txt`

## Interpretation

The `100`-step short run shows a clear training loss drop, from `16.7338` at step `10` to `0.1121` at step `100`. However, validation metrics remain below baseline: baseline `normalized_accuracy/anls` is `0.6836/0.7993`, while `checkpoint-100` is `0.4063/0.5268`. Under the current setup, these real results do not support scaling the run beyond `100` steps.
