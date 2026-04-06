from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForVision2Seq, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline inference scaffold for SmolVLM DocVQA.")
    parser.add_argument(
        "--model-id",
        default="HuggingFaceTB/SmolVLM-500M-Instruct",
        help="Model identifier from Hugging Face Hub.",
    )
    parser.add_argument(
        "--dataset-name",
        default="pixparse/docvqa-single-page-questions",
        help="Dataset identifier from Hugging Face Hub.",
    )
    parser.add_argument(
        "--split",
        default="validation[:8]",
        help="Dataset split expression to load for smoke checks.",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "outputs" / "predictions" / "baseline.json"),
        help="Path to saved baseline predictions JSON file.",
    )
    parser.add_argument(
        "--image-longest-edge",
        type=int,
        default=1536,
        help="Longest image edge used by the processor.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum generated answer length.",
    )
    return parser.parse_args()


def resolve_output_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def get_device() -> tuple[str, Any]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def prepare_image(image: Any) -> Any:
    if hasattr(image, "convert"):
        return image.convert("RGB")
    return image


def build_prompt_text(question: str) -> str:
    return (
        "Answer the question with the shortest exact text span copied from the document. "
        "Reply with answer only. "
        f"Question: {question}"
    )


def move_to_device(inputs: dict[str, Any], device: str) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if hasattr(value, "to") else value
    return moved


def generate_predictions(
    dataset: Any,
    processor: Any,
    model: Any,
    device: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []

    for index, row in enumerate(dataset, 1):
        image = prepare_image(row["image"])
        question = row["question"]
        user_text = build_prompt_text(question)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            }
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        inputs = move_to_device(inputs, device)

        with torch.inference_mode():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

        input_length = inputs["input_ids"].shape[1]
        continuation_ids = generated_ids[:, input_length:]
        prediction = processor.batch_decode(continuation_ids, skip_special_tokens=True)[0].strip()
        record = {
            "question_id": str(row["question_id"]),
            "prediction": prediction,
            "answers": list(row["answers"]),
        }
        predictions.append(record)
        print(f"[{index}/{len(dataset)}] question_id={record['question_id']} prediction={prediction!r}")

    return predictions


def main() -> None:
    args = parse_args()
    output_path = resolve_output_path(args.output)
    device, torch_dtype = get_device()

    print(f"Loading processor: {args.model_id}")
    processor = AutoProcessor.from_pretrained(args.model_id, size={"longest_edge": args.image_longest_edge})

    print(f"Loading model: {args.model_id}")
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
        _attn_implementation="eager",
    ).to(device)
    if hasattr(model, "eval"):
        model.eval()

    print(f"Loading dataset split: {args.dataset_name} ({args.split})")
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

    print(f"device={device}")
    print(f"num_examples={len(dataset)}")
    print(f"processor_class={processor.__class__.__name__}")
    print(f"model_class={model.__class__.__name__}")
    print(f"saved_predictions={output_path}")


if __name__ == "__main__":
    main()
