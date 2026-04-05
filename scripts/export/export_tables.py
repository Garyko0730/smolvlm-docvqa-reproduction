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
    parser = argparse.ArgumentParser(description="Export DocVQA metrics into table artifacts.")
    parser.add_argument(
        "--metrics",
        default=str(REPO_ROOT / "outputs" / "metrics" / "baseline_metrics.json"),
        help="Path to metrics JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "tables"),
        help="Directory for generated table artifacts.",
    )
    return parser.parse_args()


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


def normalize_runtime_path(path_str: str) -> Path:
    if os.name == "nt" or not IS_WSL:
        return Path(path_str)
    windows_abs = re.match(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$", path_str)
    if windows_abs:
        drive = windows_abs.group("drive").lower()
        rest = windows_abs.group("rest").replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(path_str)


def export_csv(metrics: dict[str, Any], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "metric", "total", "correct", "accuracy"])
        writer.writerow(
            [
                "baseline",
                metrics["metric"],
                metrics["total"],
                metrics["correct"],
                f"{float(metrics['accuracy']):.4f}",
            ]
        )


def export_markdown(metrics: dict[str, Any], output_path: Path) -> None:
    accuracy = f"{float(metrics['accuracy']):.4f}"
    markdown = (
        "| model | metric | total | correct | accuracy |\n"
        "| --- | --- | ---: | ---: | ---: |\n"
        f"| baseline | {metrics['metric']} | "
        f"{metrics['total']} | {metrics['correct']} | {accuracy} |\n"
    )
    output_path.write_text(markdown, encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics = load_metrics(normalize_runtime_path(args.metrics))
    output_dir = normalize_runtime_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    markdown_path = output_dir / "baseline_metrics.md"
    csv_path = output_dir / "baseline_metrics.csv"

    export_markdown(metrics, markdown_path)
    export_csv(metrics, csv_path)

    print(f"table_markdown={markdown_path}")
    print(f"table_csv={csv_path}")


if __name__ == "__main__":
    main()
