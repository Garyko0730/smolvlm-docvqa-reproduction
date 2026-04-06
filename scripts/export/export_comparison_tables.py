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
    try:
        rows = parse_and_load_comparison_runs(args.run)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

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
