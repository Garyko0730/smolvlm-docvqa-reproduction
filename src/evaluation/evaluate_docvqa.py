from __future__ import annotations

import argparse
import json
import os
import platform
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
IS_WSL = os.name != "nt" and "microsoft" in platform.release().lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DocVQA predictions with exact match accuracy.")
    parser.add_argument(
        "--predictions",
        default=str(REPO_ROOT / "outputs" / "predictions" / "baseline.json"),
        help="Path to predictions JSON file.",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "outputs" / "metrics" / "baseline_metrics.json"),
        help="Path to output metrics JSON file.",
    )
    return parser.parse_args()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _is_exact_match(prediction: str, answers: list[str]) -> bool:
    normalized_prediction = _normalize_text(prediction)
    return any(normalized_prediction == _normalize_text(answer) for answer in answers)


def normalize_runtime_path(path_str: str) -> Path:
    if os.name == "nt" or not IS_WSL:
        return Path(path_str)
    windows_abs = re.match(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$", path_str)
    if windows_abs:
        drive = windows_abs.group("drive").lower()
        rest = windows_abs.group("rest").replace("\\", "/")
        return Path(f"/mnt/{drive}/{rest}")
    return Path(path_str)


def load_predictions(predictions_path: Path) -> list[dict[str, Any]]:
    data = json.loads(predictions_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("Predictions file must be a JSON list.")
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Prediction record at index {index} must be a JSON object.")
        missing_fields = [field for field in ("question_id", "prediction", "answers") if field not in row]
        if missing_fields:
            missing_text = ", ".join(missing_fields)
            raise ValueError(f"Prediction record at index {index} is missing required fields: {missing_text}")
        if not isinstance(row["question_id"], str):
            raise ValueError(f"Prediction record at index {index} has invalid 'question_id' type: {type(row['question_id']).__name__}")
        if not isinstance(row["prediction"], str):
            raise ValueError(f"Prediction record at index {index} has invalid 'prediction' type: {type(row['prediction']).__name__}")
        answers = row["answers"]
        if not isinstance(answers, list):
            raise ValueError(f"Prediction record at index {index} has invalid 'answers' type: {type(answers).__name__}")
        if not all(isinstance(answer, str) for answer in answers):
            raise ValueError(f"Prediction record at index {index} contains non-string answers.")
        if not answers:
            raise ValueError(f"Prediction record at index {index} must contain at least one answer.")
    return data


def compute_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0

    for row in predictions:
        prediction = row["prediction"]
        answers = row["answers"]

        total += 1
        if _is_exact_match(prediction, answers):
            correct += 1

    accuracy = float(correct / total) if total else 0.0
    return {
        "metric": "exact_match_accuracy",
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
    }


def evaluate(predictions_path: Path, output_path: Path) -> dict[str, Any]:
    predictions = load_predictions(predictions_path)
    metrics = compute_metrics(predictions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    args = parse_args()
    predictions_path = normalize_runtime_path(args.predictions)
    output_path = normalize_runtime_path(args.output)

    metrics = evaluate(predictions_path, output_path)

    print(f"predictions={predictions_path}")
    print(f"metrics={output_path}")
    print(f"exact_match_accuracy={metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")


if __name__ == "__main__":
    main()
