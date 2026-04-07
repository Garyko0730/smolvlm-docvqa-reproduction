from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
TASK5_RUNTIME_FILES = [
    Path("src/evaluation/evaluate_docvqa.py"),
    Path("scripts/eval/evaluate_docvqa.sh"),
    Path("scripts/export/export_tables.py"),
    Path("scripts/export/export_figures.py"),
]


def _to_windows_style_path(path: Path) -> str:
    path_text = str(path).replace("\\", "/")
    if len(path_text) >= 3 and path_text[1] == ":" and path_text[2] == "/":
        return path_text
    if path_text.startswith("/mnt/") and len(path_text) > 6 and path_text[6] == "/":
        drive_letter = path_text[5].upper()
        remainder = path_text[6:]
        return f"{drive_letter}:{remainder}"
    raise ValueError(f"Path is not on a WSL-mounted Windows drive: {path}")


def _copy_task5_runtime_tree(destination_root: Path) -> None:
    for relative_path in TASK5_RUNTIME_FILES:
        source_path = REPO_ROOT / relative_path
        destination_path = destination_root / relative_path
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)


class Task5WorkflowTests(unittest.TestCase):
    def test_evaluator_cli_writes_normalized_exact_match_and_anls(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "predictions.json"
            metrics_path = temp_path / "metrics" / "baseline_metrics.json"
            predictions_path.write_text(
                json.dumps(
                    [
                        {"question_id": "q1", "prediction": "$117,047", "answers": ["117047"]},
                        {
                            "question_id": "q2",
                            "prediction": "Vanderbilt Universty",
                            "answers": ["Vanderbilt University"],
                        },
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

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"evaluator failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(metrics_path.exists())

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["correct"], 0)
            self.assertEqual(metrics["accuracy"], 0.0)
            self.assertEqual(metrics["normalized_correct"], 1)
            self.assertAlmostEqual(metrics["normalized_accuracy"], 1.0 / 3.0)
            self.assertGreater(metrics["anls"], 0.6)
            self.assertLess(metrics["anls"], 0.7)

    def test_evaluator_cli_preserves_decimal_semantics_under_normalized_metrics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "predictions.json"
            metrics_path = temp_path / "metrics" / "baseline_metrics.json"
            predictions_path.write_text(
                json.dumps(
                    [
                        {"question_id": "q1", "prediction": "1.5", "answers": ["15"]},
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

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"evaluator failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(metrics_path.exists())

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["correct"], 0)
            self.assertEqual(metrics["accuracy"], 0.0)
            self.assertEqual(metrics["normalized_correct"], 0)
            self.assertEqual(metrics["normalized_accuracy"], 0.0)
            self.assertLess(metrics["anls"], 1.0)

    def test_evaluator_cli_writes_exact_match_metrics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "predictions.json"
            metrics_path = temp_path / "metrics" / "baseline_metrics.json"
            predictions_path.write_text(
                json.dumps(
                    [
                        {"question_id": "q1", "prediction": "apple", "answers": ["apple", "an apple"]},
                        {"question_id": "q2", "prediction": "BANANA", "answers": ["banana"]},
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

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"evaluator failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(metrics_path.exists())

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["total"], 3)
            self.assertEqual(metrics["correct"], 2)
            self.assertAlmostEqual(metrics["accuracy"], 2.0 / 3.0)

    def test_export_scripts_generate_table_and_figure_artifacts(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "baseline_metrics.json"
            table_dir = temp_path / "tables"
            figure_dir = temp_path / "figures"

            metrics_path.write_text(
                json.dumps(
                    {
                        "metric": "exact_match_accuracy",
                        "total": 4,
                        "correct": 3,
                        "accuracy": 0.75,
                    }
                ),
                encoding="utf-8",
            )

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_tables.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(table_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(
                export_tables.returncode,
                0,
                msg=f"export_tables failed:\nstdout={export_tables.stdout}\nstderr={export_tables.stderr}",
            )

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_figures.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(figure_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(
                export_figures.returncode,
                0,
                msg=f"export_figures failed:\nstdout={export_figures.stdout}\nstderr={export_figures.stderr}",
            )

            markdown_table = table_dir / "baseline_metrics.md"
            csv_table = table_dir / "baseline_metrics.csv"
            text_figure = figure_dir / "baseline_accuracy.txt"
            csv_figure = figure_dir / "baseline_accuracy.csv"

            self.assertTrue(markdown_table.exists())
            self.assertTrue(csv_table.exists())
            self.assertTrue(text_figure.exists())
            self.assertTrue(csv_figure.exists())
            self.assertIn("exact_match_accuracy", markdown_table.read_text(encoding="utf-8"))
            self.assertIn("0.7500", markdown_table.read_text(encoding="utf-8"))
            self.assertIn("0.7500", text_figure.read_text(encoding="utf-8"))

    def test_training_curve_export_generates_csv_markdown_text_and_png(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            trainer_state_path = temp_path / "trainer_state.json"
            output_dir = temp_path / "curves"

            trainer_state_path.write_text(
                json.dumps(
                    {
                        "log_history": [
                            {
                                "step": 1,
                                "loss": 2.5,
                                "learning_rate": 0.0002,
                                "grad_norm": 1.1,
                                "epoch": 0.1,
                            },
                            {
                                "step": 2,
                                "loss": 2.1,
                                "learning_rate": 0.00019,
                                "grad_norm": 1.0,
                                "epoch": 0.2,
                            },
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

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"export_training_curves failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            csv_path = output_dir / "loss_curve.csv"
            markdown_path = output_dir / "loss_curve.md"
            text_path = output_dir / "loss_curve.txt"

            self.assertTrue(csv_path.exists())
            self.assertTrue(markdown_path.exists())
            self.assertTrue(text_path.exists())
            self.assertTrue((output_dir / "loss_curve.png").exists())

            csv_content = csv_path.read_text(encoding="utf-8")
            markdown_content = markdown_path.read_text(encoding="utf-8")
            text_content = text_path.read_text(encoding="utf-8")
            for token in ["step", "loss", "learning_rate", "grad_norm", "epoch"]:
                self.assertIn(token, csv_content)
                self.assertIn(token, markdown_content)
                self.assertIn(token, text_content)
            self.assertIn("2.500000", csv_content)
            self.assertIn("2.100000", csv_content)

    def test_training_curve_export_cli_defaults_match_qlora_short_run_contract(self) -> None:
        module_path = REPO_ROOT / "scripts" / "export" / "export_training_curves.py"
        spec = importlib.util.spec_from_file_location("export_training_curves_under_test", module_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with mock.patch.object(sys, "argv", [str(module_path)]):
            args = module.parse_args()

        self.assertEqual(
            Path(args.trainer_state),
            REPO_ROOT / "outputs" / "checkpoints" / "qlora_short_run" / "checkpoint-100" / "trainer_state.json",
        )
        self.assertEqual(
            Path(args.output_dir),
            REPO_ROOT / "outputs" / "figures" / "qlora_short_run_training",
        )

    def test_training_curve_export_rejects_missing_valid_step_loss_entries(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            trainer_state_path = temp_path / "trainer_state.json"
            output_dir = temp_path / "curves"

            trainer_state_path.write_text(
                json.dumps(
                    {
                        "log_history": [
                            {"step": 1, "learning_rate": 0.0002, "grad_norm": 1.1, "epoch": 0.1},
                            {"loss": 2.1, "learning_rate": 0.00019, "grad_norm": 1.0, "epoch": 0.2},
                            {"epoch": 0.3, "learning_rate": 0.00018, "grad_norm": 0.9},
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

            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("No valid log_history entries with numeric step and loss were found.", completed.stderr)

    def test_training_curve_export_rejects_non_integer_step_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            trainer_state_path = temp_path / "trainer_state.json"
            output_dir = temp_path / "curves"

            trainer_state_path.write_text(
                json.dumps(
                    {
                        "log_history": [
                            {
                                "step": 1.9,
                                "loss": 2.3,
                                "learning_rate": 0.0002,
                                "grad_norm": 1.1,
                                "epoch": 0.1,
                            }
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

            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("field 'step' must be an integer value", completed.stderr)

    def test_training_curve_export_rejects_non_numeric_optional_fields(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            trainer_state_path = temp_path / "trainer_state.json"
            output_dir = temp_path / "curves"

            trainer_state_path.write_text(
                json.dumps(
                    {
                        "log_history": [
                            {
                                "step": 1,
                                "loss": 2.3,
                                "learning_rate": "bad",
                                "grad_norm": 1.1,
                                "epoch": 0.1,
                            }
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

            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("field 'learning_rate' must be a finite number", completed.stderr)

    def test_comparison_figure_export_generates_png(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            output_dir = temp_path / "figures"

            baseline_metrics = temp_path / "baseline_metrics.json"
            ckpt50_metrics = temp_path / "ckpt50_metrics.json"
            ckpt100_metrics = temp_path / "ckpt100_metrics.json"

            baseline_metrics.write_text(
                json.dumps({"metric": "exact_match_accuracy", "total": 10, "correct": 5, "accuracy": 0.5}),
                encoding="utf-8",
            )
            ckpt50_metrics.write_text(
                json.dumps({"metric": "exact_match_accuracy", "total": 10, "correct": 6, "accuracy": 0.6}),
                encoding="utf-8",
            )
            ckpt100_metrics.write_text(
                json.dumps({"metric": "exact_match_accuracy", "total": 10, "correct": 7, "accuracy": 0.7}),
                encoding="utf-8",
            )

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_comparison_figures.py"),
                    "--run",
                    f"baseline={baseline_metrics}",
                    "--run",
                    f"ckpt50={ckpt50_metrics}",
                    "--run",
                    f"ckpt100={ckpt100_metrics}",
                    "--output-dir",
                    str(output_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"export_comparison_figures failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue((output_dir / "checkpoint_comparison.png").exists())
            self.assertTrue((output_dir / "comparison_accuracy.txt").exists())
            self.assertTrue((output_dir / "comparison_accuracy.csv").exists())

    def test_evaluator_rejects_missing_required_prediction_fields(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "bad_predictions.json"
            metrics_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps([{"question_id": "q1", "prediction": "yes"}]),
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
            self.assertIn("answers", completed.stderr)
            self.assertFalse(metrics_path.exists())

    def test_evaluator_rejects_non_string_prediction_answers_under_extended_metrics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "bad_non_string_answers.json"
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
            self.assertFalse(metrics_path.exists())

    def test_evaluator_rejects_invalid_prediction_value_types(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "bad_predictions_types.json"
            metrics_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps([{"question_id": 123, "prediction": ["apple"], "answers": [1, True]}]),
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
            self.assertIn("invalid 'question_id' type", completed.stderr)
            self.assertFalse(metrics_path.exists())

    def test_evaluator_rejects_string_answers_type(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "bad_answers_type.json"
            metrics_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps([{"question_id": "q1", "prediction": "apple", "answers": "apple"}]),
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
            self.assertIn("invalid 'answers' type", completed.stderr)
            self.assertFalse(metrics_path.exists())

    def test_export_scripts_reject_incomplete_metrics_schema(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "bad_metrics.json"
            metrics_path.write_text(
                json.dumps({"metric": "exact_match_accuracy"}),
                encoding="utf-8",
            )

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_tables.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_tables.returncode, 0)
            self.assertIn("Missing required metrics fields", export_tables.stderr)

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_figures.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "figures"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_figures.returncode, 0)
            self.assertIn("Missing required metrics fields", export_figures.stderr)

    def test_export_scripts_reject_invalid_metric_value_types(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "bad_metric_types.json"
            metrics_path.write_text(
                json.dumps({"metric": 123, "total": "2", "correct": True, "accuracy": "0.5"}),
                encoding="utf-8",
            )

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_tables.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_tables.returncode, 0)
            self.assertIn("Metrics field 'metric' must be a string.", export_tables.stderr)

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_figures.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "figures"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_figures.returncode, 0)
            self.assertIn("Metrics field 'metric' must be a string.", export_figures.stderr)

    def test_default_saved_baseline_predictions_workflow_accepts_utf8_bom(self) -> None:
        if shutil.which("bash") is None:
            self.skipTest("bash is required to validate the wrapper-based default workflow.")

        with TemporaryDirectory() as temp_dir:
            temp_repo_root = Path(temp_dir)
            _copy_task5_runtime_tree(temp_repo_root)

            predictions_path = temp_repo_root / "outputs" / "predictions" / "baseline.json"
            metrics_path = temp_repo_root / "outputs" / "metrics" / "baseline_metrics.json"
            table_dir = temp_repo_root / "outputs" / "tables"
            figure_dir = temp_repo_root / "outputs" / "figures"
            predictions_path.parent.mkdir(parents=True, exist_ok=True)
            predictions_path.write_text(
                "\ufeff"
                + json.dumps(
                    [
                        {"question_id": "q1", "prediction": "apple", "answers": ["apple"]},
                        {"question_id": "q2", "prediction": "orange", "answers": ["banana"]},
                    ]
                ),
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["PYTHON_BIN"] = sys.executable
            evaluate = subprocess.run(
                [
                    "bash",
                    "scripts/eval/evaluate_docvqa.sh",
                ],
                cwd=temp_repo_root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(evaluate.returncode, 0, msg=f"evaluate failed:\nstdout={evaluate.stdout}\nstderr={evaluate.stderr}")

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(temp_repo_root / "scripts" / "export" / "export_tables.py"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(export_tables.returncode, 0, msg=f"export_tables failed:\nstdout={export_tables.stdout}\nstderr={export_tables.stderr}")

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(temp_repo_root / "scripts" / "export" / "export_figures.py"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(export_figures.returncode, 0, msg=f"export_figures failed:\nstdout={export_figures.stdout}\nstderr={export_figures.stderr}")
            self.assertTrue(metrics_path.exists())
            self.assertTrue((table_dir / "baseline_metrics.md").exists())
            self.assertTrue((figure_dir / "baseline_accuracy.txt").exists())
            self.assertIn("exact_match_accuracy=0.5000 (1/2)", evaluate.stdout)

    def test_export_scripts_accept_utf8_bom_metrics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "bom_metrics.json"
            metrics_path.write_text(
                "\ufeff"
                + json.dumps(
                    {
                        "metric": "exact_match_accuracy",
                        "total": 4,
                        "correct": 3,
                        "accuracy": 0.75,
                    }
                ),
                encoding="utf-8",
            )

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_tables.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(export_tables.returncode, 0, msg=f"export_tables failed:\nstdout={export_tables.stdout}\nstderr={export_tables.stderr}")

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_figures.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "figures"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(export_figures.returncode, 0, msg=f"export_figures failed:\nstdout={export_figures.stdout}\nstderr={export_figures.stderr}")
            self.assertTrue((temp_path / "tables" / "baseline_metrics.md").exists())
            self.assertTrue((temp_path / "figures" / "baseline_accuracy.txt").exists())

    def test_wrapper_accepts_windows_style_absolute_paths(self) -> None:
        if shutil.which("bash") is None:
            self.skipTest("bash is required to validate wrapper path handling.")

        with TemporaryDirectory(dir=REPO_ROOT) as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "predictions.json"
            output_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps(
                    [
                        {"question_id": "q1", "prediction": "apple", "answers": ["apple"]},
                        {"question_id": "q2", "prediction": "orange", "answers": ["banana"]},
                    ]
                ),
                encoding="utf-8",
            )

            try:
                predictions_arg = _to_windows_style_path(predictions_path)
                output_arg = _to_windows_style_path(output_path)
            except ValueError as exc:
                self.skipTest(str(exc))

            env = os.environ.copy()
            env["PYTHON_BIN"] = sys.executable

            completed = subprocess.run(
                [
                    "bash",
                    "scripts/eval/evaluate_docvqa.sh",
                    "--predictions",
                    predictions_arg,
                    "--output",
                    output_arg,
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"wrapper failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(output_path.exists())
            metrics = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(metrics["accuracy"], 0.5)

    def test_evaluator_rejects_empty_answers_list(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            predictions_path = temp_path / "empty_answers.json"
            metrics_path = temp_path / "metrics.json"
            predictions_path.write_text(
                json.dumps([{"question_id": "q1", "prediction": "apple", "answers": []}]),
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
            self.assertIn("must contain at least one answer", completed.stderr)
            self.assertFalse(metrics_path.exists())

    def test_export_scripts_reject_invalid_metric_semantics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "bad_metric_semantics.json"
            metrics_path.write_text(
                json.dumps({"metric": "exact_match_accuracy", "total": 1, "correct": 5, "accuracy": 2.0}),
                encoding="utf-8",
            )

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_tables.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_tables.returncode, 0)
            self.assertIn("invalid metric values", export_tables.stderr)

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_figures.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "figures"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_figures.returncode, 0)
            self.assertIn("invalid metric values", export_figures.stderr)

    def test_export_scripts_reject_inconsistent_accuracy_values(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            metrics_path = temp_path / "inconsistent_accuracy.json"
            metrics_path.write_text(
                json.dumps({"metric": "exact_match_accuracy", "total": 4, "correct": 1, "accuracy": 0.75}),
                encoding="utf-8",
            )

            export_tables = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_tables.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "tables"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_tables.returncode, 0)
            self.assertIn("does not match", export_tables.stderr)

            export_figures = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "export" / "export_figures.py"),
                    "--metrics",
                    str(metrics_path),
                    "--output-dir",
                    str(temp_path / "figures"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertNotEqual(export_figures.returncode, 0)
            self.assertIn("does not match", export_figures.stderr)


if __name__ == "__main__":
    unittest.main()
