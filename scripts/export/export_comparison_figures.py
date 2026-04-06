from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

try:
    from scripts.export.comparison_export_common import normalize_runtime_path, parse_and_load_comparison_runs
except ModuleNotFoundError:
    from comparison_export_common import normalize_runtime_path, parse_and_load_comparison_runs

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DocVQA comparison metrics into lightweight figure artifacts.")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Metrics spec in label=path form. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "figures"),
        help="Directory for generated comparison figure artifacts.",
    )
    return parser.parse_args()


def render_bar(accuracy: float) -> str:
    bar_width = 20
    filled = max(0, min(bar_width, round(accuracy * bar_width)))
    return "#" * filled + "-" * (bar_width - filled)


def export_csv(rows: list[tuple[str, dict[str, Any]]], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "accuracy"])
        for label, metrics in rows:
            writer.writerow([label, f"{float(metrics['accuracy']):.4f}"])


def export_text_figure(rows: list[tuple[str, dict[str, Any]]], output_path: Path) -> None:
    lines = []
    for label, metrics in rows:
        accuracy = float(metrics["accuracy"])
        total = metrics["total"]
        correct = metrics["correct"]
        lines.append(f"{label}: {accuracy:.4f} ({correct}/{total}) [{render_bar(accuracy)}]")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    export_text_figure(rows, text_path)
    export_csv(rows, csv_path)

    print(f"figure_text={text_path}")
    print(f"figure_csv={csv_path}")


if __name__ == "__main__":
    main()
