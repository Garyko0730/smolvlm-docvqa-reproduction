# DocVQA Evaluation Pack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add paper-usable DocVQA evaluation metrics and PNG figures so the repository can report `exact_match_accuracy`, `normalized_exact_match`, `anls`, a training loss curve, and a checkpoint comparison figure from the completed short run.

**Architecture:** Extend the existing evaluator without breaking the current exact-match contract, then add two export paths: one for training curves from `trainer_state.json`, and one for PNG checkpoint comparison output aligned with the existing comparison artifacts. Finally, update the QLoRA experiment README to reference the richer metrics and generated figures using the real short-run artifacts already present in `outputs/`.

**Tech Stack:** Python 3.10, `unittest`, `json`, `csv`, `matplotlib`, WSL2 + Miniconda

---

## File Structure

- Modify: `src/evaluation/evaluate_docvqa.py`
  - Keep current exact-match behavior, add stronger normalization and ANLS, and write richer metrics JSON.
- Create: `scripts/export/export_training_curves.py`
  - Read `trainer_state.json` and export CSV / Markdown / text / PNG training-curve artifacts.
- Modify: `scripts/export/export_comparison_figures.py`
  - Keep text and CSV exports, and additionally emit `checkpoint_comparison.png`.
- Modify: `tests/test_task5_workflow.py`
  - Add evaluator tests for normalized EM + ANLS and export tests for PNG generation.
- Modify: `experiments/qlora/README.md`
  - Document the new metrics and PNG figures using the already-generated short-run artifacts.

### Task 1: Extend DocVQA Evaluation Metrics

**Files:**
- Modify: `tests/test_task5_workflow.py`
- Modify: `src/evaluation/evaluate_docvqa.py`

- [ ] **Step 1: Write the failing tests for richer metrics**

Add these test methods inside `class Task5WorkflowTests(unittest.TestCase):` in `tests/test_task5_workflow.py`:

```python
    def test_evaluator_cli_writes_normalized_exact_match_and_anls(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "predictions.json"
            metrics_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps(
                    [
                        {"question_id": "q1", "prediction": "$117,047", "answers": ["117047"]},
                        {"question_id": "q2", "prediction": "Vanderbilt Universty", "answers": ["Vanderbilt University"]},
                        {"question_id": "q3", "prediction": "pear", "answers": ["orange"]},
                    ]
                ),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "src" / "evaluation" / "evaluate_docvqa.py"),
                    "--predictions",
                    str(predictions_path),
                    "--output",
                    str(metrics_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(completed.returncode, 0, msg=f"evaluator failed:\nstdout={completed.stdout}\nstderr={completed.stderr}")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["correct"], 0)
            self.assertAlmostEqual(metrics["accuracy"], 0.0)
            self.assertEqual(metrics["normalized_correct"], 1)
            self.assertAlmostEqual(metrics["normalized_accuracy"], 1.0 / 3.0)
            self.assertGreater(metrics["anls"], metrics["normalized_accuracy"])
            self.assertLess(metrics["anls"], 1.0)

    def test_evaluator_rejects_non_string_prediction_answers_under_extended_metrics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "bad_predictions.json"
            metrics_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps([{"question_id": "q1", "prediction": "apple", "answers": ["apple", 1]}]),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "src" / "evaluation" / "evaluate_docvqa.py"),
                    "--predictions",
                    str(predictions_path),
                    "--output",
                    str(metrics_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("contains non-string answers", completed.stderr)
```

- [ ] **Step 2: Run the evaluator tests to verify they fail**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v"
```

Expected: FAIL because `evaluate_docvqa.py` does not yet write `normalized_correct`, `normalized_accuracy`, or `anls`.

- [ ] **Step 3: Write the minimal evaluator implementation**

Update `src/evaluation/evaluate_docvqa.py` so it adds stronger normalization and ANLS while preserving the current exact-match fields:

```python
import string
from difflib import SequenceMatcher


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _normalize_for_docvqa(text: str) -> str:
    lowered = _normalize_text(text)
    translation = str.maketrans("", "", string.punctuation)
    compact = lowered.translate(translation)
    compact = compact.replace("$", "").replace("€", "").replace("£", "")
    compact = compact.replace(",", "")
    return " ".join(compact.split())


def _is_normalized_exact_match(prediction: str, answers: list[str]) -> bool:
    normalized_prediction = _normalize_for_docvqa(prediction)
    return any(normalized_prediction == _normalize_for_docvqa(answer) for answer in answers)


def _anls_score(prediction: str, answers: list[str], threshold: float = 0.5) -> float:
    normalized_prediction = _normalize_for_docvqa(prediction)
    best = 0.0
    for answer in answers:
        normalized_answer = _normalize_for_docvqa(answer)
        if not normalized_prediction and not normalized_answer:
            similarity = 1.0
        else:
            similarity = SequenceMatcher(None, normalized_prediction, normalized_answer).ratio()
        best = max(best, similarity)
    return best if best >= threshold else 0.0


def compute_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0
    normalized_correct = 0
    anls_total = 0.0

    for row in predictions:
        prediction = row["prediction"]
        answers = row["answers"]

        total += 1
        if _is_exact_match(prediction, answers):
            correct += 1
        if _is_normalized_exact_match(prediction, answers):
            normalized_correct += 1
        anls_total += _anls_score(prediction, answers)

    accuracy = float(correct / total) if total else 0.0
    normalized_accuracy = float(normalized_correct / total) if total else 0.0
    anls = float(anls_total / total) if total else 0.0
    return {
        "metric": "exact_match_accuracy",
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "normalized_correct": normalized_correct,
        "normalized_accuracy": normalized_accuracy,
        "anls": anls,
    }
```

- [ ] **Step 4: Run the evaluator tests to verify they pass**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v"
```

Expected: PASS for the new evaluator tests and no regressions in the existing task-5 suite.

- [ ] **Step 5: Commit**

```bash
git add tests/test_task5_workflow.py src/evaluation/evaluate_docvqa.py
git commit -m "feat: add normalized docvqa metrics"
```

### Task 2: Export Training Curves and PNG Comparison Figures

**Files:**
- Modify: `tests/test_task5_workflow.py`
- Create: `scripts/export/export_training_curves.py`
- Modify: `scripts/export/export_comparison_figures.py`

- [ ] **Step 1: Write the failing tests for figure generation**

Add these tests inside `class Task5WorkflowTests(unittest.TestCase):`

```python
    def test_training_curve_export_generates_csv_markdown_text_and_png(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            trainer_state_path = temp_path / "trainer_state.json"
            output_dir = temp_path / "training_figures"
            trainer_state_path.write_text(
                json.dumps(
                    {
                        "log_history": [
                            {"step": 10, "loss": 2.5, "learning_rate": 2e-4, "grad_norm": 8.0, "epoch": 0.5},
                            {"step": 20, "loss": 1.2, "learning_rate": 1e-4, "grad_norm": 4.0, "epoch": 1.0},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_training_curves.py"),
                    "--trainer-state",
                    str(trainer_state_path),
                    "--output-dir",
                    str(output_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(completed.returncode, 0, msg=f"training curve export failed:\nstdout={completed.stdout}\nstderr={completed.stderr}")
            self.assertTrue((output_dir / "loss_curve.csv").exists())
            self.assertTrue((output_dir / "loss_curve.md").exists())
            self.assertTrue((output_dir / "loss_curve.txt").exists())
            self.assertTrue((output_dir / "loss_curve.png").exists())

    def test_comparison_figure_export_generates_png(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            figure_dir = temp_path / "figures"
            baseline = temp_path / "baseline.json"
            ckpt50 = temp_path / "ckpt50.json"
            ckpt100 = temp_path / "ckpt100.json"
            for path, correct, accuracy in [
                (baseline, 167, 0.65234375),
                (ckpt50, 62, 0.2421875),
                (ckpt100, 102, 0.3984375),
            ]:
                path.write_text(
                    json.dumps(
                        {
                            "metric": "exact_match_accuracy",
                            "total": 256,
                            "correct": correct,
                            "accuracy": accuracy,
                        }
                    ),
                    encoding="utf-8",
                )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                    "--run",
                    f"baseline={baseline}",
                    "--run",
                    f"ckpt50={ckpt50}",
                    "--run",
                    f"ckpt100={ckpt100}",
                    "--output-dir",
                    str(figure_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(completed.returncode, 0, msg=f"comparison figure export failed:\nstdout={completed.stdout}\nstderr={completed.stderr}")
            self.assertTrue((figure_dir / "checkpoint_comparison.png").exists())
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v"
```

Expected: FAIL because `export_training_curves.py` does not exist and `export_comparison_figures.py` does not yet emit a PNG.

- [ ] **Step 3: Write the minimal export implementations**

Create `scripts/export/export_training_curves.py`:

```python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export training curve artifacts from trainer_state.json.")
    parser.add_argument("--trainer-state", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_log_history(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    history = [row for row in data.get("log_history", []) if "step" in row and "loss" in row]
    if not history:
        raise ValueError("trainer_state.json must contain loss-bearing log_history rows.")
    return history


def main() -> None:
    args = parse_args()
    trainer_state_path = Path(args.trainer_state)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = load_log_history(trainer_state_path)

    csv_path = output_dir / "loss_curve.csv"
    md_path = output_dir / "loss_curve.md"
    txt_path = output_dir / "loss_curve.txt"
    png_path = output_dir / "loss_curve.png"

    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "loss", "learning_rate", "grad_norm", "epoch"])
        for row in history:
            writer.writerow([row.get("step"), row.get("loss"), row.get("learning_rate"), row.get("grad_norm"), row.get("epoch")])

    md_lines = ["| step | loss | learning_rate | grad_norm | epoch |", "| ---: | ---: | ---: | ---: | ---: |"]
    txt_lines = []
    for row in history:
        md_lines.append(
            f"| {row.get('step')} | {row.get('loss'):.4f} | {row.get('learning_rate'):.6f} | {row.get('grad_norm'):.4f} | {row.get('epoch'):.4f} |"
        )
        txt_lines.append(
            f"step={row.get('step')} loss={row.get('loss'):.4f} lr={row.get('learning_rate'):.6f} grad_norm={row.get('grad_norm'):.4f} epoch={row.get('epoch'):.4f}"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    plt.figure(figsize=(6, 4))
    plt.plot([row["step"] for row in history], [row["loss"] for row in history], marker="o")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("QLoRA Short-Run Training Loss")
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()

    print(f"loss_curve_csv={csv_path}")
    print(f"loss_curve_markdown={md_path}")
    print(f"loss_curve_text={txt_path}")
    print(f"loss_curve_png={png_path}")


if __name__ == "__main__":
    main()
```

Update `scripts/export/export_comparison_figures.py` so it also writes `checkpoint_comparison.png`:

```python
import matplotlib.pyplot as plt


def export_png(rows: list[tuple[str, dict[str, Any]]], output_path: Path) -> None:
    labels = [label for label, _ in rows]
    values = [float(metrics["accuracy"]) for _, metrics in rows]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("DocVQA Checkpoint Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    try:
        rows = parse_and_load_comparison_runs(args.run)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    output_dir = normalize_runtime_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text_path = output_dir / "comparison_accuracy.txt"
    csv_path = output_dir / "comparison_accuracy.csv"
    png_path = output_dir / "checkpoint_comparison.png"
    export_text_figure(rows, text_path)
    export_csv(rows, csv_path)
    export_png(rows, png_path)

    print(f"figure_text={text_path}")
    print(f"figure_csv={csv_path}")
    print(f"figure_png={png_path}")
```

- [ ] **Step 4: Run the export tests to verify they pass**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v"
```

Expected: PASS for the new figure-related tests and no regressions in the existing task-5 workflow suite.

- [ ] **Step 5: Commit**

```bash
git add tests/test_task5_workflow.py scripts/export/export_training_curves.py scripts/export/export_comparison_figures.py
git commit -m "feat: add docvqa metric figures"
```

### Task 3: Export Real Short-Run Metrics and Update Experiment Notes

**Files:**
- Modify: `experiments/qlora/README.md`
- Use: `outputs/checkpoints/qlora_short_run/checkpoint-100/trainer_state.json`
- Use: `outputs/metrics/baseline_val256_metrics.json`
- Use: `outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json`
- Use: `outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json`

- [ ] **Step 1: Recompute the baseline and checkpoint metrics with the richer evaluator**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/baseline_val256.json --output outputs/metrics/baseline_val256_metrics.json && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/qlora_short_run_ckpt50_val256.json --output outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/qlora_short_run_ckpt100_val256.json --output outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json"
```

Expected: the three metrics JSON files now include `normalized_correct`, `normalized_accuracy`, and `anls`.

- [ ] **Step 2: Export the training curve artifacts from the real trainer state**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python scripts/export/export_training_curves.py --trainer-state outputs/checkpoints/qlora_short_run/checkpoint-100/trainer_state.json --output-dir outputs/figures/qlora_short_run_training"
```

Expected: `loss_curve.csv`, `loss_curve.md`, `loss_curve.txt`, and `loss_curve.png` are created.

- [ ] **Step 3: Re-export the checkpoint comparison figure so the PNG is created**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python scripts/export/export_comparison_figures.py --run baseline=outputs/metrics/baseline_val256_metrics.json --run ckpt50=outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json --run ckpt100=outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json --output-dir outputs/figures/qlora_short_run_comparison"
```

Expected: `checkpoint_comparison.png` is created alongside the text and CSV artifacts.

- [ ] **Step 4: Update the QLoRA experiment README with the new metrics and figures**

Update `experiments/qlora/README.md` so it includes:

```markdown
## Extended Metrics

- Baseline normalized exact match: copy from `outputs/metrics/baseline_val256_metrics.json`
- Baseline ANLS: copy from `outputs/metrics/baseline_val256_metrics.json`
- `checkpoint-50` normalized exact match: copy from `outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json`
- `checkpoint-50` ANLS: copy from `outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json`
- `checkpoint-100` normalized exact match: copy from `outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json`
- `checkpoint-100` ANLS: copy from `outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json`

## Figure Artifacts

- Training curve:
  - `outputs/figures/qlora_short_run_training/loss_curve.png`
  - `outputs/figures/qlora_short_run_training/loss_curve.csv`
- Checkpoint comparison:
  - `outputs/figures/qlora_short_run_comparison/checkpoint_comparison.png`
  - `outputs/figures/qlora_short_run_comparison/comparison_accuracy.txt`

## Interpretation

- State in 2-3 sentences that training loss decreases strongly across the `100-step` short run, but the validation metrics still remain below the baseline.
```

- [ ] **Step 5: Run the verification suite**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run-eval && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v && python -m unittest discover -s tests -p 'test_task7_qlora_eval_workflow.py' -v && python -m unittest discover -s tests -p 'test_task4_scaffold.py' -v && python -m unittest discover -s tests -p 'test_task3_baseline_workflow.py' -v"
```

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add experiments/qlora/README.md
git commit -m "docs: add docvqa evaluation pack results"
```
