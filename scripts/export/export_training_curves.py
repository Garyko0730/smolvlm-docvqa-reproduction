from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scripts.export.comparison_export_common import normalize_runtime_path
except ModuleNotFoundError:
    from comparison_export_common import normalize_runtime_path

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export training loss curves from trainer_state.json.")
    parser.add_argument(
        "--trainer-state",
        default=str(REPO_ROOT / "outputs" / "checkpoints" / "qlora_short_run" / "checkpoint-100" / "trainer_state.json"),
        help="Path to trainer_state.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "outputs" / "figures" / "qlora_short_run_training"),
        help="Directory for generated curve artifacts.",
    )
    return parser.parse_args()


def load_curve_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("trainer_state.json must be a JSON object.")
    history = data.get("log_history")
    if not isinstance(history, list):
        raise ValueError("trainer_state.json must contain a list field 'log_history'.")

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            continue
        for field_name in ("learning_rate", "grad_norm", "epoch"):
            if field_name not in item or item[field_name] is None:
                continue
            optional_value = item[field_name]
            if isinstance(optional_value, bool) or not isinstance(optional_value, (int, float)) or not math.isfinite(float(optional_value)):
                raise ValueError(
                    f"log_history[{index}] field '{field_name}' must be a finite number when provided."
                )
        if "step" not in item or "loss" not in item:
            continue
        step = item["step"]
        loss = item["loss"]
        if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(float(step)):
            raise ValueError(f"log_history[{index}] field 'step' must be an integer value.")
        if not float(step).is_integer():
            raise ValueError(f"log_history[{index}] field 'step' must be an integer value.")
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(float(loss)):
            raise ValueError(f"log_history[{index}] field 'loss' must be a finite number.")
        rows.append(
            {
                "step": int(step),
                "loss": float(loss),
                "learning_rate": item.get("learning_rate"),
                "grad_norm": item.get("grad_norm"),
                "epoch": item.get("epoch"),
            }
        )
    if not rows:
        raise ValueError("No valid log_history entries with numeric step and loss were found.")
    rows.sort(key=lambda row: row["step"])
    return rows


def _format_optional_number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    return f"{float(value):.6g}"


def export_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "loss", "learning_rate", "grad_norm", "epoch"])
        for row in rows:
            writer.writerow(
                [
                    row["step"],
                    f"{float(row['loss']):.6f}",
                    _format_optional_number(row["learning_rate"]),
                    _format_optional_number(row["grad_norm"]),
                    _format_optional_number(row["epoch"]),
                ]
            )


def export_markdown(rows: list[dict[str, Any]], output_path: Path) -> None:
    lines = [
        "| step | loss | learning_rate | grad_norm | epoch |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['step']} | {float(row['loss']):.6f} | "
            f"{_format_optional_number(row['learning_rate'])} | "
            f"{_format_optional_number(row['grad_norm'])} | "
            f"{_format_optional_number(row['epoch'])} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_text(rows: list[dict[str, Any]], output_path: Path) -> None:
    lines = []
    for row in rows:
        lines.append(
            "step={step} loss={loss:.6f} learning_rate={lr} grad_norm={gn} epoch={ep}".format(
                step=row["step"],
                loss=float(row["loss"]),
                lr=_format_optional_number(row["learning_rate"]),
                gn=_format_optional_number(row["grad_norm"]),
                ep=_format_optional_number(row["epoch"]),
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_png(rows: list[dict[str, Any]], output_path: Path) -> None:
    steps = [row["step"] for row in rows]
    losses = [float(row["loss"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, losses, marker="o", color="#ef4444")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curve")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    trainer_state_path = normalize_runtime_path(args.trainer_state)
    output_dir = normalize_runtime_path(args.output_dir)
    rows = load_curve_rows(trainer_state_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "loss_curve.csv"
    markdown_path = output_dir / "loss_curve.md"
    text_path = output_dir / "loss_curve.txt"
    png_path = output_dir / "loss_curve.png"

    export_csv(rows, csv_path)
    export_markdown(rows, markdown_path)
    export_text(rows, text_path)
    export_png(rows, png_path)

    print(f"curve_csv={csv_path}")
    print(f"curve_markdown={markdown_path}")
    print(f"curve_text={text_path}")
    print(f"curve_png={png_path}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
