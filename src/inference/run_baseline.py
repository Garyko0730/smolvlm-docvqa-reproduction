from __future__ import annotations

import argparse

from datasets import load_dataset
from transformers import AutoModelForVision2Seq, AutoProcessor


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading processor: {args.model_id}")
    processor = AutoProcessor.from_pretrained(args.model_id)

    print(f"Loading model: {args.model_id}")
    model = AutoModelForVision2Seq.from_pretrained(args.model_id)

    print(f"Loading dataset split: {args.dataset_name} ({args.split})")
    dataset = load_dataset(args.dataset_name, split=args.split)

    print("Baseline scaffold loaded successfully.")
    print(f"num_examples={len(dataset)}")
    print(f"processor_class={processor.__class__.__name__}")
    print(f"model_class={model.__class__.__name__}")


if __name__ == "__main__":
    main()
