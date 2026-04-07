from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
IS_WSL = os.name != "nt" and "microsoft" in platform.release().lower()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_dependencies() -> tuple[Any, Any, Any, Any]:
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    return AutoModelForVision2Seq, AutoProcessor, PeftModel, load_dataset


def _load_baseline_runtime() -> tuple[Any, Any]:
    from src.inference.run_baseline import generate_predictions, get_device as baseline_get_device

    return generate_predictions, baseline_get_device


def get_device() -> tuple[Any, Any]:
    _, baseline_get_device = _load_baseline_runtime()
    return baseline_get_device()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DocVQA inference from a SmolVLM QLoRA checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to the adapter checkpoint directory.")
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--dataset-name", default="pixparse/docvqa-single-page-questions")
    parser.add_argument("--split", default="validation[:256]")
    parser.add_argument("--output", required=True, help="Path to predictions JSON.")
    parser.add_argument("--image-longest-edge", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=32)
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


def resolve_path(path_str: str) -> Path:
    path = normalize_runtime_path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_model_and_processor(model_id: str, checkpoint_path: Path, image_longest_edge: int) -> tuple[Any, Any]:
    AutoModelForVision2Seq, AutoProcessor, PeftModel, _ = _load_dependencies()
    device, torch_dtype = get_device()

    processor = AutoProcessor.from_pretrained(model_id, size={"longest_edge": image_longest_edge})
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        _attn_implementation="eager",
    )
    if hasattr(base_model, "to"):
        base_model.to(device)

    adapted_model = PeftModel.from_pretrained(base_model, str(checkpoint_path))
    if hasattr(adapted_model, "eval"):
        adapted_model.eval()
    return adapted_model, processor


def main() -> None:
    args = parse_args()
    checkpoint_path = resolve_path(args.checkpoint)
    output_path = resolve_path(args.output)
    generate_predictions, _ = _load_baseline_runtime()
    _, _, _, load_dataset = _load_dependencies()
    device, _ = get_device()

    model, processor = load_model_and_processor(
        model_id=args.model_id,
        checkpoint_path=checkpoint_path,
        image_longest_edge=args.image_longest_edge,
    )
    dataset = load_dataset(args.dataset_name, split=args.split)
    predictions = generate_predictions(
        dataset=dataset,
        processor=processor,
        model=model,
        device=device,
        max_new_tokens=args.max_new_tokens,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"checkpoint={checkpoint_path}")
    print(f"saved_predictions={output_path}")


if __name__ == "__main__":
    main()
