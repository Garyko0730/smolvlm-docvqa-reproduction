from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import run_qlora_checkpoint
FAKE_TORCH = """
from contextlib import contextmanager

float16 = "float16"
float32 = "float32"


class cuda:
    @staticmethod
    def is_available():
        return False


@contextmanager
def inference_mode():
    yield
"""


FAKE_DATASETS = """
class _Image:
    mode = "L"

    def convert(self, mode):
        converted = _Image()
        converted.mode = mode
        return converted


def load_dataset(name, split):
    return [
        {
            "question_id": 7,
            "question": "what is the page no or page mentioned ?",
            "answers": ["2", "page 2"],
            "image": _Image(),
        }
    ]
"""


FAKE_TRANSFORMERS = """
class FakeTensor:
    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        if self.data and isinstance(self.data[0], list):
            return (len(self.data), len(self.data[0]))
        return (len(self.data),)

    def to(self, device):
        return self

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, cols = key
            if isinstance(rows, slice):
                selected_rows = self.data[rows]
            else:
                selected_rows = [self.data[rows]]
            trimmed = []
            for row in selected_rows:
                trimmed.append(row[cols])
            return FakeTensor(trimmed)
        return self.data[key]


class _Processor:
    def __init__(self, size=None):
        self.size = size

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(size=kwargs.get("size"))

    def apply_chat_template(self, messages, add_generation_prompt=True):
        return messages[0]["content"][1]["text"]

    def __call__(self, text, images, return_tensors="pt"):
        expected_prompt = "Answer the question with the shortest exact text span copied from the document."
        if expected_prompt not in text:
            raise ValueError("baseline prompt must request the shortest exact document span")
        if self.size != {"longest_edge": 1536}:
            raise ValueError(f"unexpected processor size: {self.size!r}")
        image = images[0]
        if getattr(image, "mode", None) != "RGB":
            raise ValueError("image must be converted to RGB before processing")
        return {"input_ids": FakeTensor([[10, 11, 12]]), "pixel_values": FakeTensor([[1]])}

    def batch_decode(self, generated_ids, skip_special_tokens=True):
        if generated_ids.data == [[20, 21]]:
            return ["page 2"]
        return ["PROMPT page 2"]


class AutoProcessor:
    from_pretrained = _Processor.from_pretrained


class _Model:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        return FakeTensor([[10, 11, 12, 20, 21]])


class AutoModelForVision2Seq:
    from_pretrained = _Model.from_pretrained
"""


FAKE_PEFT = """
class PeftModel:
    @staticmethod
    def from_pretrained(base_model, checkpoint_path):
        return base_model
"""


class Task7QLoRAEvalWorkflowTests(unittest.TestCase):
    def test_resolve_path_anchors_relative_paths_to_repo_root(self) -> None:
        resolved = run_qlora_checkpoint.resolve_path("outputs/predictions/demo.json")
        self.assertEqual(resolved, REPO_ROOT / "outputs" / "predictions" / "demo.json")

    def test_resolve_path_normalizes_windows_absolute_paths_under_wsl(self) -> None:
        with mock.patch.object(run_qlora_checkpoint, "IS_WSL", True), mock.patch.object(
            run_qlora_checkpoint.os, "name", "posix"
        ):
            resolved = run_qlora_checkpoint.resolve_path(r"F:\demo\checkpoint-50")

        self.assertEqual(str(resolved), "/mnt/f/demo/checkpoint-50")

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

    def test_module_import_does_not_require_optional_runtime_dependencies(self) -> None:
        script = (
            "import builtins\n"
            "import pathlib\n"
            "import sys\n"
            "repo_root = pathlib.Path(r'" + str(REPO_ROOT).replace("\\", "\\\\") + "')\n"
            "sys.path.insert(0, str(repo_root))\n"
            "blocked = {'datasets', 'transformers', 'peft'}\n"
            "real_import = builtins.__import__\n"
            "def guarding_import(name, *args, **kwargs):\n"
            "    root = name.split('.', 1)[0]\n"
            "    if root in blocked:\n"
            "        raise RuntimeError(f'blocked import: {root}')\n"
            "    return real_import(name, *args, **kwargs)\n"
            "builtins.__import__ = guarding_import\n"
            "import src.inference.run_qlora_checkpoint\n"
            "print('import-ok')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path.home(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"module import should not load optional deps:\nstdout={completed.stdout}\nstderr={completed.stderr}",
        )
        self.assertIn("import-ok", completed.stdout)

    def test_cli_smoke_runs_from_outside_repo_with_fake_modules(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_modules = temp_path / "fake_modules"
            fake_modules.mkdir()
            (fake_modules / "torch.py").write_text(FAKE_TORCH, encoding="utf-8")
            (fake_modules / "datasets.py").write_text(FAKE_DATASETS, encoding="utf-8")
            (fake_modules / "transformers.py").write_text(FAKE_TRANSFORMERS, encoding="utf-8")
            (fake_modules / "peft.py").write_text(FAKE_PEFT, encoding="utf-8")

            output_path = temp_path / "qlora_predictions.json"
            checkpoint_dir = temp_path / "checkpoint-50"
            checkpoint_dir.mkdir()

            env = os.environ.copy()
            env["PYTHONPATH"] = str(fake_modules)

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "src" / "inference" / "run_qlora_checkpoint.py"),
                    "--checkpoint",
                    str(checkpoint_dir),
                    "--split",
                    "validation[:1]",
                    "--output",
                    str(output_path),
                ],
                cwd=temp_path,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"qlora checkpoint eval failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(
                output_path.exists(),
                msg=f"missing predictions file:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )

            predictions = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                predictions,
                [
                    {
                        "question_id": "7",
                        "prediction": "page 2",
                        "answers": ["2", "page 2"],
                    }
                ],
            )

    def test_wrapper_smoke_runs_from_outside_repo(self) -> None:
        if os.name == "nt":
            self.skipTest("wrapper smoke requires bash")

        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_modules = temp_path / "fake_modules"
            fake_modules.mkdir()
            (fake_modules / "torch.py").write_text(FAKE_TORCH, encoding="utf-8")
            (fake_modules / "datasets.py").write_text(FAKE_DATASETS, encoding="utf-8")
            (fake_modules / "transformers.py").write_text(FAKE_TRANSFORMERS, encoding="utf-8")
            (fake_modules / "peft.py").write_text(FAKE_PEFT, encoding="utf-8")

            output_path = temp_path / "wrapper_predictions.json"
            checkpoint_dir = temp_path / "checkpoint-50"
            checkpoint_dir.mkdir()

            env = os.environ.copy()
            env["PYTHONPATH"] = str(fake_modules)

            completed = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "scripts" / "eval" / "run_qlora_checkpoint.sh"),
                    "--checkpoint",
                    str(checkpoint_dir),
                    "--split",
                    "validation[:1]",
                    "--output",
                    str(output_path),
                ],
                cwd=temp_path,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"wrapper checkpoint eval failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(
                output_path.exists(),
                msg=f"missing wrapper predictions file:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )

            predictions = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                predictions,
                [
                    {
                        "question_id": "7",
                        "prediction": "page 2",
                        "answers": ["2", "page 2"],
                    }
                ],
            )

    def test_comparison_export_scripts_generate_artifacts(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_paths = {
                "baseline": temp_path / "baseline_metrics.json",
                "ckpt50": temp_path / "ckpt50_metrics.json",
                "ckpt100": temp_path / "ckpt100_metrics.json",
            }
            metrics_payloads = {
                "baseline": {"metric": "exact_match_accuracy", "total": 256, "correct": 167, "accuracy": 0.65234375},
                "ckpt50": {"metric": "exact_match_accuracy", "total": 256, "correct": 170, "accuracy": 0.6640625},
                "ckpt100": {"metric": "exact_match_accuracy", "total": 256, "correct": 172, "accuracy": 0.671875},
            }
            for label, path in metrics_paths.items():
                path.write_text(json.dumps(metrics_payloads[label]), encoding="utf-8")

            table_dir = temp_path / "tables"
            figure_dir = temp_path / "figures"
            table_result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_tables.py"),
                    "--run",
                    f"baseline={metrics_paths['baseline']}",
                    "--run",
                    f"ckpt50={metrics_paths['ckpt50']}",
                    "--run",
                    f"ckpt100={metrics_paths['ckpt100']}",
                    "--output-dir",
                    str(table_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            figure_result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                    "--run",
                    f"baseline={metrics_paths['baseline']}",
                    "--run",
                    f"ckpt50={metrics_paths['ckpt50']}",
                    "--run",
                    f"ckpt100={metrics_paths['ckpt100']}",
                    "--output-dir",
                    str(figure_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(
                table_result.returncode,
                0,
                msg=f"comparison table export failed:\nstdout={table_result.stdout}\nstderr={table_result.stderr}",
            )
            self.assertEqual(
                figure_result.returncode,
                0,
                msg=f"comparison figure export failed:\nstdout={figure_result.stdout}\nstderr={figure_result.stderr}",
            )

            markdown_path = table_dir / "comparison_metrics.md"
            csv_table_path = table_dir / "comparison_metrics.csv"
            text_path = figure_dir / "comparison_accuracy.txt"
            csv_figure_path = figure_dir / "comparison_accuracy.csv"
            self.assertTrue(markdown_path.exists())
            self.assertTrue(csv_table_path.exists())
            self.assertTrue(text_path.exists())
            self.assertTrue(csv_figure_path.exists())

            markdown_content = markdown_path.read_text(encoding="utf-8")
            self.assertEqual(
                markdown_content.splitlines(),
                [
                    "| model | metric | total | correct | accuracy |",
                    "| --- | --- | ---: | ---: | ---: |",
                    "| baseline | exact_match_accuracy | 256 | 167 | 0.6523 |",
                    "| ckpt50 | exact_match_accuracy | 256 | 170 | 0.6641 |",
                    "| ckpt100 | exact_match_accuracy | 256 | 172 | 0.6719 |",
                ],
            )

            with open(csv_table_path, "r", encoding="utf-8", newline="") as handle:
                table_rows = list(csv.reader(handle))
            self.assertEqual(
                table_rows,
                [
                    ["model", "metric", "total", "correct", "accuracy"],
                    ["baseline", "exact_match_accuracy", "256", "167", "0.6523"],
                    ["ckpt50", "exact_match_accuracy", "256", "170", "0.6641"],
                    ["ckpt100", "exact_match_accuracy", "256", "172", "0.6719"],
                ],
            )

            text_content = text_path.read_text(encoding="utf-8")
            self.assertEqual(
                text_content.splitlines(),
                [
                    "baseline: 0.6523 (167/256) [#############-------]",
                    "ckpt50: 0.6641 (170/256) [#############-------]",
                    "ckpt100: 0.6719 (172/256) [#############-------]",
                ],
            )

            with open(csv_figure_path, "r", encoding="utf-8", newline="") as handle:
                figure_rows = list(csv.reader(handle))
            self.assertEqual(
                figure_rows,
                [
                    ["model", "accuracy"],
                    ["baseline", "0.6523"],
                    ["ckpt50", "0.6641"],
                    ["ckpt100", "0.6719"],
                ],
            )

    def test_comparison_export_scripts_reject_malformed_run_spec(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            table_result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_tables.py"),
                    "--run",
                    "baseline",
                    "--output-dir",
                    str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            figure_result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                    "--run",
                    "baseline",
                    "--output-dir",
                    str(temp_path / "figures"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertNotEqual(table_result.returncode, 0)
            self.assertIn("label=path", table_result.stderr)
            self.assertNotEqual(figure_result.returncode, 0)
            self.assertIn("label=path", figure_result.stderr)

    def test_comparison_export_scripts_require_two_or_more_runs_and_unique_labels(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "metrics.json"
            metrics_path.write_text(
                json.dumps({"metric": "exact_match_accuracy", "total": 256, "correct": 167, "accuracy": 0.65234375}),
                encoding="utf-8",
            )

            table_one_run = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_tables.py"),
                    "--run",
                    f"baseline={metrics_path}",
                    "--output-dir",
                    str(temp_path / "tables_one"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            figure_one_run = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                    "--run",
                    f"baseline={metrics_path}",
                    "--output-dir",
                    str(temp_path / "figures_one"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            table_duplicate_labels = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_tables.py"),
                    "--run",
                    f"baseline={metrics_path}",
                    "--run",
                    f"baseline={metrics_path}",
                    "--output-dir",
                    str(temp_path / "tables_dup"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            figure_duplicate_labels = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                    "--run",
                    f"baseline={metrics_path}",
                    "--run",
                    f"baseline={metrics_path}",
                    "--output-dir",
                    str(temp_path / "figures_dup"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertNotEqual(table_one_run.returncode, 0)
            self.assertIn("at least 2", table_one_run.stderr)
            self.assertNotEqual(figure_one_run.returncode, 0)
            self.assertIn("at least 2", figure_one_run.stderr)
            self.assertNotEqual(table_duplicate_labels.returncode, 0)
            self.assertIn("Duplicate run labels", table_duplicate_labels.stderr)
            self.assertNotEqual(figure_duplicate_labels.returncode, 0)
            self.assertIn("Duplicate run labels", figure_duplicate_labels.stderr)


if __name__ == "__main__":
    unittest.main()
