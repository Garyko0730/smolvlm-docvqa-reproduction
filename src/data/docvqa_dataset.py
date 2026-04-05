from __future__ import annotations

from typing import Any


def format_docvqa_example(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "question": example["question"],
        "answers": example["answers"],
        "image": example["image"],
    }


def load_formatted_docvqa_dataset(
    dataset_name: str,
    split: str,
    max_train_samples: int | None = None,
    allow_synthetic_fallback: bool = False,
) -> Any:
    try:
        from datasets import Dataset, load_dataset
    except ImportError as exc:  # pragma: no cover - environment dependent.
        raise ImportError(
            "Missing optional dependency 'datasets'. Install it to load DocVQA data."
        ) from exc

    try:
        dataset = load_dataset(dataset_name, split=split)
    except Exception as exc:  # pragma: no cover - depends on environment/network.
        if not allow_synthetic_fallback:
            raise
        print(
            f"Warning: failed to load '{dataset_name}' ({exc}). "
            "Using a tiny synthetic fallback dataset for scaffold smoke testing."
        )
        synthetic_examples = [
            {
                "question": f"Synthetic question {idx}?",
                "answers": [f"answer-{idx}"],
                "image": None,
            }
            for idx in range(16)
        ]
        dataset = Dataset.from_list(synthetic_examples)

    dataset = dataset.map(format_docvqa_example)

    if max_train_samples is not None:
        dataset = dataset.select(range(min(max_train_samples, len(dataset))))

    return dataset
