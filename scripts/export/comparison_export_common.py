from __future__ import annotations

import json
import math
import os
import platform
import re
from pathlib import Path
from typing import Any, Sequence

IS_WSL = os.name != "nt" and "microsoft" in platform.release().lower()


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


def parse_and_load_comparison_runs(run_specs: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
    labels: list[str] = []
    specs: list[tuple[str, Path]] = []
    for run_spec in run_specs:
        label, metrics_path = parse_run_spec(run_spec)
        labels.append(label)
        specs.append((label, metrics_path))

    if len(specs) < 2:
        raise ValueError("Comparison export requires at least 2 --run values.")

    seen_labels: set[str] = set()
    duplicate_labels: set[str] = set()
    for label in labels:
        if label in seen_labels:
            duplicate_labels.add(label)
        else:
            seen_labels.add(label)
    duplicate_labels_sorted = sorted(duplicate_labels)
    if duplicate_labels_sorted:
        raise ValueError(f"Duplicate run labels: {', '.join(duplicate_labels_sorted)}")

    return [(label, load_metrics(metrics_path)) for label, metrics_path in specs]
