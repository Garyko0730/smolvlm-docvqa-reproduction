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


def _normalize_text_for_ocr(text: str) -> str:
    normalized = _normalize_text(text)
    normalized = re.sub(r"[\$\u20ac\u00a3\u00a5]", " ", normalized)
    normalized = re.sub(r"(?<=\d)[,_](?=\d)", "", normalized)
    normalized = re.sub(r"(?<=\d)\.(?=\d)", "__DECIMAL_DOT__", normalized)
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = normalized.replace("__DECIMAL_DOT__", ".")
    return " ".join(normalized.split())


def _is_exact_match(prediction: str, answers: list[str]) -> bool:
    normalized_prediction = _normalize_text(prediction)
    return any(normalized_prediction == _normalize_text(answer) for answer in answers)


def _is_normalized_exact_match(prediction: str, answers: list[str]) -> bool:
    normalized_prediction = _normalize_text_for_ocr(prediction)
    return any(normalized_prediction == _normalize_text_for_ocr(answer) for answer in answers)


def _levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous_row = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current_row = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            substitution_cost = 0 if left_char == right_char else 1
            current_row.append(
                min(
                    previous_row[right_index] + 1,
                    current_row[right_index - 1] + 1,
                    previous_row[right_index - 1] + substitution_cost,
                )
            )
        previous_row = current_row
    return previous_row[-1]


def _normalized_levenshtein_similarity(left: str, right: str) -> float:
    max_len = max(len(left), len(right))
    if max_len == 0:
        return 1.0
    distance = _levenshtein_distance(left, right)
    return 1.0 - float(distance / max_len)


def _sample_anls(prediction: str, answers: list[str], threshold: float = 0.5) -> float:
    normalized_prediction = _normalize_text_for_ocr(prediction)
    best_similarity = 0.0
    for answer in answers:
        normalized_answer = _normalize_text_for_ocr(answer)
        similarity = _normalized_levenshtein_similarity(normalized_prediction, normalized_answer)
        if similarity > best_similarity:
            best_similarity = similarity
    return best_similarity if best_similarity >= threshold else 0.0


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
    normalized_correct = 0
    anls_sum = 0.0

    for row in predictions:
        prediction = row["prediction"]
        answers = row["answers"]

        total += 1
        if _is_exact_match(prediction, answers):
            correct += 1
        if _is_normalized_exact_match(prediction, answers):
            normalized_correct += 1
        anls_sum += _sample_anls(prediction, answers)

    accuracy = float(correct / total) if total else 0.0
    normalized_accuracy = float(normalized_correct / total) if total else 0.0
    anls = float(anls_sum / total) if total else 0.0
    return {
        "metric": "exact_match_accuracy",
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "normalized_correct": normalized_correct,
        "normalized_accuracy": normalized_accuracy,
        "anls": anls,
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
