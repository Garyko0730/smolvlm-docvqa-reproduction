# QLoRA Short-Run Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-run the `100-step` SmolVLM QLoRA short run, evaluate `checkpoint-50` and `checkpoint-100` on `DocVQA validation[:256]`, and export paper-ready comparison artifacts against the `0.6523` baseline.

**Architecture:** Keep training, checkpoint inference, and reporting separated. Add a dedicated QLoRA checkpoint inference entrypoint plus comparison exporters, then use the existing baseline/evaluation workflow to generate the baseline reference artifacts needed for a clean three-way comparison (`baseline`, `ckpt50`, `ckpt100`).

**Tech Stack:** Python 3.10, `transformers`, `peft`, `datasets`, Bash wrappers, `unittest`, WSL2 + Miniconda

---

## File Structure

- Create: `src/inference/run_qlora_checkpoint.py`
  - Load the base SmolVLM model, attach one LoRA checkpoint, run DocVQA inference, and save predictions.
- Create: `scripts/eval/run_qlora_checkpoint.sh`
  - Thin shell wrapper for the QLoRA checkpoint inference entrypoint.
- Create: `scripts/export/export_comparison_tables.py`
  - Export a three-way comparison table from multiple metrics JSON files.
- Create: `scripts/export/export_comparison_figures.py`
  - Export a lightweight comparison figure artifact from multiple metrics JSON files.
- Create: `tests/test_task7_qlora_eval_workflow.py`
  - Verify checkpoint inference wiring and comparison exporter behavior.
- Modify: `experiments/qlora/README.md`
  - Record commands, artifact locations, and observed checkpoint results after the real run.

### Task 1: Add a QLoRA Checkpoint Inference Entrypoint

**Files:**
- Create: `src/inference/run_qlora_checkpoint.py`
- Create: `scripts/eval/run_qlora_checkpoint.sh`
- Create: `tests/test_task7_qlora_eval_workflow.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_task7_qlora_eval_workflow.py` with this initial content:

```python
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import torch

from src.inference import run_qlora_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]


class Task7QLoRAEvalWorkflowTests(unittest.TestCase):
    def test_resolve_path_anchors_relative_paths_to_repo_root(self) -> None:
        resolved = run_qlora_checkpoint.resolve_path("outputs/predictions/demo.json")
        self.assertEqual(resolved, REPO_ROOT / "outputs" / "predictions" / "demo.json")

    def test_load_model_and_processor_wraps_base_model_with_adapter(self) -> None:
        fake_auto_model_cls = mock.Mock()
        fake_auto_processor_cls = mock.Mock()
        fake_peft_model_cls = mock.Mock()
        fake_load_dataset = mock.Mock()

        base_model = mock.Mock()
        adapted_model = mock.Mock()
        fake_auto_model_cls.from_pretrained.return_value = base_model
        fake_peft_model_cls.from_pretrained.return_value = adapted_model
        fake_auto_processor_cls.from_pretrained.return_value = object()

        with mock.patch.object(
            run_qlora_checkpoint,
            "_load_dependencies",
            return_value=(fake_auto_model_cls, fake_auto_processor_cls, fake_peft_model_cls, fake_load_dataset),
        ), mock.patch.object(run_qlora_checkpoint, "get_device", return_value=("cpu", torch.float32)):
            model, processor = run_qlora_checkpoint.load_model_and_processor(
                model_id="HuggingFaceTB/SmolVLM-500M-Instruct",
                checkpoint_path=REPO_ROOT / "outputs" / "checkpoints" / "qlora_short_run" / "checkpoint-50",
                image_longest_edge=1536,
            )

        fake_auto_processor_cls.from_pretrained.assert_called_once_with(
            "HuggingFaceTB/SmolVLM-500M-Instruct",
            size={"longest_edge": 1536},
        )
        fake_auto_model_cls.from_pretrained.assert_called_once_with(
            "HuggingFaceTB/SmolVLM-500M-Instruct",
            torch_dtype=torch.float32,
            _attn_implementation="eager",
        )
        fake_peft_model_cls.from_pretrained.assert_called_once_with(
            base_model,
            str(REPO_ROOT / "outputs" / "checkpoints" / "qlora_short_run" / "checkpoint-50"),
        )
        self.assertIs(model, adapted_model)
        self.assertIsNotNone(processor)

    def test_checkpoint_eval_wrapper_points_to_entrypoint(self) -> None:
        wrapper_path = REPO_ROOT / "scripts" / "eval" / "run_qlora_checkpoint.sh"
        wrapper_text = wrapper_path.read_text(encoding="utf-8")
        self.assertIn("src/inference/run_qlora_checkpoint.py", wrapper_text)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task7_qlora_eval_workflow.py' -v"
```

Expected: FAIL because `src/inference/run_qlora_checkpoint.py` and `scripts/eval/run_qlora_checkpoint.sh` do not exist yet.

- [ ] **Step 3: Write minimal implementation**

Create `src/inference/run_qlora_checkpoint.py`:

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.inference.run_baseline import generate_predictions, get_device

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dependencies() -> tuple[Any, Any, Any, Any]:
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    return AutoModelForVision2Seq, AutoProcessor, PeftModel, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DocVQA inference from a SmolVLM QLoRA checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to the adapter checkpoint directory.")
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--dataset-name", default="pixparse/docvqa-single-page-questions")
    parser.add_argument("--split", default="validation[:256]")
    parser.add_argument("--output", required=True, help="Path to predictions JSON.")
    parser.add_argument("--image-longest-edge", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_model_and_processor(model_id: str, checkpoint_path: Path, image_longest_edge: int) -> tuple[Any, Any]:
    AutoModelForVision2Seq, AutoProcessor, PeftModel, _ = _load_dependencies()
    device, torch_dtype = get_device()

    processor = AutoProcessor.from_pretrained(model_id, size={"longest_edge": image_longest_edge})
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        _attn_implementation="eager",
    ).to(device)
    adapted_model = PeftModel.from_pretrained(base_model, str(checkpoint_path))
    if hasattr(adapted_model, "eval"):
        adapted_model.eval()
    return adapted_model, processor


def main() -> None:
    args = parse_args()
    checkpoint_path = resolve_path(args.checkpoint)
    output_path = resolve_path(args.output)
    _, _, _, load_dataset = _load_dependencies()
    device, _ = get_device()

    model, processor = load_model_and_processor(
        model_id=args.model_id,
        checkpoint_path=checkpoint_path,
        image_longest_edge=args.image_longest_edge,
    )
    dataset = load_dataset(args.dataset_name, split=args.split)
    predictions = generate_predictions(
        dataset=dataset,
        processor=processor,
        model=model,
        device=device,
        max_new_tokens=args.max_new_tokens,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"checkpoint={checkpoint_path}")
    print(f"saved_predictions={output_path}")


if __name__ == "__main__":
    main()
```

Create `scripts/eval/run_qlora_checkpoint.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
python "${REPO_ROOT}/src/inference/run_qlora_checkpoint.py" "$@"
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task7_qlora_eval_workflow.py' -v"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/inference/run_qlora_checkpoint.py scripts/eval/run_qlora_checkpoint.sh tests/test_task7_qlora_eval_workflow.py
git commit -m "feat: add qlora checkpoint eval entrypoint"
```

### Task 2: Add Comparison Exporters for Baseline vs QLoRA Checkpoints

**Files:**
- Create: `scripts/export/export_comparison_tables.py`
- Create: `scripts/export/export_comparison_figures.py`
- Modify: `tests/test_task7_qlora_eval_workflow.py`

- [ ] **Step 1: Write the failing tests**

Add these imports near the top of `tests/test_task7_qlora_eval_workflow.py`:

```python
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
```

Then add these methods inside `class Task7QLoRAEvalWorkflowTests(unittest.TestCase):`:

```python

    def test_comparison_export_scripts_generate_artifacts(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_paths = {
                "baseline": temp_path / "baseline_metrics.json",
                "ckpt50": temp_path / "ckpt50_metrics.json",
                "ckpt100": temp_path / "ckpt100_metrics.json",
            }
            metrics_payloads = {
                "baseline": {"metric": "exact_match_accuracy", "total": 256, "correct": 167, "accuracy": 0.6523},
                "ckpt50": {"metric": "exact_match_accuracy", "total": 256, "correct": 170, "accuracy": 0.6641},
                "ckpt100": {"metric": "exact_match_accuracy", "total": 256, "correct": 172, "accuracy": 0.6719},
            }
            for label, path in metrics_paths.items():
                path.write_text(json.dumps(metrics_payloads[label]), encoding="utf-8")

            table_dir = temp_path / "tables"
            figure_dir = temp_path / "figures"
            table_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "export" / "export_comparison_tables.py"),
                "--run", f"baseline={metrics_paths['baseline']}",
                "--run", f"ckpt50={metrics_paths['ckpt50']}",
                "--run", f"ckpt100={metrics_paths['ckpt100']}",
                "--output-dir", str(table_dir),
            ]
            figure_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                "--run", f"baseline={metrics_paths['baseline']}",
                "--run", f"ckpt50={metrics_paths['ckpt50']}",
                "--run", f"ckpt100={metrics_paths['ckpt100']}",
                "--output-dir", str(figure_dir),
            ]

            table_result = subprocess.run(table_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            figure_result = subprocess.run(figure_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

            self.assertEqual(table_result.returncode, 0, msg=table_result.stderr)
            self.assertEqual(figure_result.returncode, 0, msg=figure_result.stderr)
            self.assertTrue((table_dir / "comparison_metrics.md").exists())
            self.assertTrue((table_dir / "comparison_metrics.csv").exists())
            self.assertTrue((figure_dir / "comparison_accuracy.txt").exists())
            self.assertTrue((figure_dir / "comparison_accuracy.csv").exists())
            self.assertIn("| baseline |", (table_dir / "comparison_metrics.md").read_text(encoding="utf-8"))
            self.assertIn("| ckpt50 |", (table_dir / "comparison_metrics.md").read_text(encoding="utf-8"))
            self.assertIn("| ckpt100 |", (table_dir / "comparison_metrics.md").read_text(encoding="utf-8"))

    def test_comparison_export_scripts_reject_malformed_run_spec(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_tables.py"),
                    "--run", "baseline",
                    "--output-dir", str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("label=path", completed.stderr)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task7_qlora_eval_workflow.py' -v"
```

Expected: FAIL because the comparison export scripts do not exist yet.

- [ ] **Step 3: Write minimal implementation**

Create `scripts/export/export_comparison_tables.py`:

```python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export comparison tables from multiple metrics files.")
    parser.add_argument("--run", action="append", required=True, help="Metrics spec in label=path form.")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def parse_run_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("Each --run value must use label=path syntax.")
    label, path_str = spec.split("=", 1)
    if not label or not path_str:
        raise ValueError("Each --run value must use label=path syntax.")
    return label, Path(path_str)


def load_metrics(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"metric", "total", "correct", "accuracy"}
    missing = required.difference(data)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Missing required metrics fields: {missing_text}")
    return data


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.run:
        label, path = parse_run_spec(spec)
        metrics = load_metrics(path)
        rows.append((label, metrics))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "comparison_metrics.md"
    csv_path = output_dir / "comparison_metrics.csv"

    markdown_lines = [
        "| model | metric | total | correct | accuracy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "metric", "total", "correct", "accuracy"])
        for label, metrics in rows:
            accuracy = f"{float(metrics['accuracy']):.4f}"
            markdown_lines.append(
                f"| {label} | {metrics['metric']} | {metrics['total']} | {metrics['correct']} | {accuracy} |"
            )
            writer.writerow([label, metrics["metric"], metrics["total"], metrics["correct"], accuracy])

    markdown_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    print(f"table_markdown={markdown_path}")
    print(f"table_csv={csv_path}")


if __name__ == "__main__":
    main()
```

Create `scripts/export/export_comparison_figures.py`:

```python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export comparison figure artifacts from multiple metrics files.")
    parser.add_argument("--run", action="append", required=True, help="Metrics spec in label=path form.")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def parse_run_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("Each --run value must use label=path syntax.")
    label, path_str = spec.split("=", 1)
    if not label or not path_str:
        raise ValueError("Each --run value must use label=path syntax.")
    return label, Path(path_str)


def load_metrics(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"metric", "total", "correct", "accuracy"}
    missing = required.difference(data)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Missing required metrics fields: {missing_text}")
    return data


def render_bar(accuracy: float) -> str:
    width = 20
    filled = max(0, min(width, round(accuracy * width)))
    return "#" * filled + "-" * (width - filled)


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.run:
        label, path = parse_run_spec(spec)
        metrics = load_metrics(path)
        rows.append((label, metrics))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text_path = output_dir / "comparison_accuracy.txt"
    csv_path = output_dir / "comparison_accuracy.csv"

    lines = []
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "accuracy"])
        for label, metrics in rows:
            accuracy = float(metrics["accuracy"])
            writer.writerow([label, f"{accuracy:.4f}"])
            lines.append(f"{label}: {accuracy:.4f} [{render_bar(accuracy)}]")

    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"figure_text={text_path}")
    print(f"figure_csv={csv_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task7_qlora_eval_workflow.py' -v"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/export/export_comparison_tables.py scripts/export/export_comparison_figures.py tests/test_task7_qlora_eval_workflow.py
git commit -m "feat: add qlora comparison exporters"
```

### Task 3: Run the Short-Run Evaluation Loop and Record Results

**Files:**
- Modify: `experiments/qlora/README.md`
- Test: `configs/train/qlora_short_run.yaml`
- Test: `src/inference/run_qlora_checkpoint.py`
- Test: `scripts/export/export_comparison_tables.py`
- Test: `scripts/export/export_comparison_figures.py`

- [ ] **Step 1: Re-run the `100-step` short-run training**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && mkdir -p outputs/logs && bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml 2>&1 | tee outputs/logs/qlora_short_run_eval_loop.log"
```

Expected: the run completes and writes `checkpoint-50` and `checkpoint-100` under `outputs/checkpoints/qlora_short_run/`.

- [ ] **Step 2: Verify both target checkpoints exist**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && test -d outputs/checkpoints/qlora_short_run/checkpoint-50 && test -d outputs/checkpoints/qlora_short_run/checkpoint-100"
```

Expected: exit code `0`

- [ ] **Step 3: Refresh baseline reference artifacts if missing**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && if [ ! -f outputs/metrics/baseline_val256_metrics.json ]; then python src/inference/run_baseline.py --split 'validation[:256]' --output outputs/predictions/baseline_val256.json && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/baseline_val256.json --output outputs/metrics/baseline_val256_metrics.json; fi"
```

Expected: `outputs/metrics/baseline_val256_metrics.json` exists after the command.

- [ ] **Step 4: Evaluate `checkpoint-50`**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python src/inference/run_qlora_checkpoint.py --checkpoint outputs/checkpoints/qlora_short_run/checkpoint-50 --split 'validation[:256]' --output outputs/predictions/qlora_short_run_ckpt50_val256.json && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/qlora_short_run_ckpt50_val256.json --output outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json"
```

Expected: both prediction and metrics files are created.

- [ ] **Step 5: Evaluate `checkpoint-100`**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python src/inference/run_qlora_checkpoint.py --checkpoint outputs/checkpoints/qlora_short_run/checkpoint-100 --split 'validation[:256]' --output outputs/predictions/qlora_short_run_ckpt100_val256.json && python src/evaluation/evaluate_docvqa.py --predictions outputs/predictions/qlora_short_run_ckpt100_val256.json --output outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json"
```

Expected: both prediction and metrics files are created.

- [ ] **Step 6: Export comparison table and figure artifacts**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python scripts/export/export_comparison_tables.py --run baseline=outputs/metrics/baseline_val256_metrics.json --run ckpt50=outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json --run ckpt100=outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json --output-dir outputs/tables/qlora_short_run_comparison && python scripts/export/export_comparison_figures.py --run baseline=outputs/metrics/baseline_val256_metrics.json --run ckpt50=outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json --run ckpt100=outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json --output-dir outputs/figures/qlora_short_run_comparison"
```

Expected: the comparison output directory contains table and figure artifacts for all three runs.

- [ ] **Step 7: Re-run the full verification suite**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task7_qlora_eval_workflow.py' -v && python -m unittest discover -s tests -p 'test_task4_scaffold.py' -v && python -m unittest discover -s tests -p 'test_task3_baseline_workflow.py' -v && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v"
```

Expected: PASS

- [ ] **Step 8: Record the observed result**

Update `experiments/qlora/README.md` so it includes these exact headings and bullet labels, with the numeric values copied from the generated metrics JSON files:

```markdown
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

- Baseline exact match: `0.6523` (`167/256`) if the refreshed baseline artifact matches the current reference, otherwise copy the refreshed baseline metric exactly
- `checkpoint-50` exact match: copy the exact `accuracy` and `correct/total` values from `outputs/metrics/qlora_short_run_ckpt50_val256_metrics.json`
- `checkpoint-100` exact match: copy the exact `accuracy` and `correct/total` values from `outputs/metrics/qlora_short_run_ckpt100_val256_metrics.json`
- Decision: state in one sentence whether `checkpoint-100` justifies scaling beyond `100-step`
```

- [ ] **Step 9: Commit**

```bash
git add experiments/qlora/README.md
git commit -m "docs: record qlora checkpoint evaluation loop"
```
