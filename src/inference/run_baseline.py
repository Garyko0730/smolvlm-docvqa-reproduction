from __future__ import annotations

import argparse

from datasets import load_dataset
import torch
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
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Index of the sample inside the loaded split used for generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum number of new tokens generated for the baseline answer.",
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
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"sample-index must be in [0, {len(dataset) - 1}], got {args.sample_index}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    sample = dataset[args.sample_index]
    question = sample.get("question") or sample.get("query")
    if question is None:
        raise KeyError("Expected a 'question' (or 'query') field in the dataset sample.")
    if "image" not in sample:
        raise KeyError("Expected an 'image' field in the dataset sample.")

    prompt = (
        "Answer the question using the document image.\n"
        f"Question: {question}\n"
        "Answer:"
    )
    inputs = processor(images=sample["image"], text=prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    generated_ids = output_ids[:, inputs["input_ids"].shape[-1] :]
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    print("Baseline scaffold loaded successfully.")
    print(f"num_examples={len(dataset)}")
    print(f"processor_class={processor.__class__.__name__}")
    print(f"model_class={model.__class__.__name__}")
    print(f"sample_index={args.sample_index}")
    print(f"question={question}")
    print(f"generated_text={generated_text}")


if __name__ == "__main__":
    main()
