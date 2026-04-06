from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
IS_WSL = os.name != "nt" and "microsoft" in platform.release().lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DocVQA comparison metrics into table artifacts.")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Metrics spec in label=path form. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "tables"),
        help="Directory for generated comparison table artifacts.",
    )
    return parser.parse_args()


def normalize_runtime_path(path_str: str) -> Path:
    if os.name == "nt" or not IS_WSL:
        return Path(path_str)
    windows_abs = re.match(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$", path_str)
    if windows_abs:
        drive = windows_abs.group("drive").lower()
        rest = windows_abs.group("rest").replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(path_str)


def parse_run_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError("Each --run value must use label=path syntax.")
    label, path = spec.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise ValueError("Each --run value must use label=path syntax.")
    return label, normalize_runtime_path(path)


def load_metrics(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Metrics file must be a JSON object.")
    required_fields = {"metric", "total", "correct", "accuracy"}
    missing_fields = sorted(required_fields.difference(data))
    if missing_fields:
        missing_text = ", ".join(missing_fields)
        raise ValueError(f"Missing required metrics fields: {missing_text}")
    if not isinstance(data["metric"], str):
        raise ValueError("Metrics field 'metric' must be a string.")
    if isinstance(data["total"], bool) or not isinstance(data["total"], int):
        raise ValueError("Metrics field 'total' must be an integer.")
    if isinstance(data["correct"], bool) or not isinstance(data["correct"], int):
        raise ValueError("Metrics field 'correct' must be an integer.")
    if isinstance(data["accuracy"], bool) or not isinstance(data["accuracy"], (int, float)):
        raise ValueError("Metrics field 'accuracy' must be numeric.")
    if data["metric"] != "exact_match_accuracy":
        raise ValueError("Metrics field 'metric' must be 'exact_match_accuracy'.")
    if data["total"] < 0 or data["correct"] < 0:
        raise ValueError("Metrics field values must be non-negative.")
    if data["correct"] > data["total"] or not 0.0 <= float(data["accuracy"]) <= 1.0:
        raise ValueError("Metrics file contains invalid metric values.")
    expected_accuracy = 0.0 if data["total"] == 0 else data["correct"] / data["total"]
    if not math.isclose(float(data["accuracy"]), expected_accuracy, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Metrics field 'accuracy' does not match correct/total.")
    return data


def export_csv(rows: list[tuple[str, dict[str, Any]]], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "metric", "total", "correct", "accuracy"])
        for label, metrics in rows:
            writer.writerow(
                [
                    label,
                    metrics["metric"],
                    metrics["total"],
                    metrics["correct"],
                    f"{float(metrics['accuracy']):.4f}",
                ]
            )


def export_markdown(rows: list[tuple[str, dict[str, Any]]], output_path: Path) -> None:
    lines = [
        "| model | metric | total | correct | accuracy |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for label, metrics in rows:
        lines.append(
            f"| {label} | {metrics['metric']} | {metrics['total']} | {metrics['correct']} | {float(metrics['accuracy']):.4f} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: list[tuple[str, dict[str, Any]]] = []
    for run_spec in args.run:
        label, metrics_path = parse_run_spec(run_spec)
        rows.append((label, load_metrics(metrics_path)))

    output_dir = normalize_runtime_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    markdown_path = output_dir / "comparison_metrics.md"
    csv_path = output_dir / "comparison_metrics.csv"
    export_markdown(rows, markdown_path)
    export_csv(rows, csv_path)

    print(f"table_markdown={markdown_path}")
    print(f"table_csv={csv_path}")


if __name__ == "__main__":
    main()
