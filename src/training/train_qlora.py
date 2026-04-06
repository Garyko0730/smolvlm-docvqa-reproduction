from __future__ import annotations

import argparse
import sys
from pathlib import Path, PureWindowsPath
from typing import Any

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.docvqa_dataset import load_formatted_docvqa_dataset
from src.training.smolvlm_qlora import prepare_training_example


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA training scaffold for SmolVLM DocVQA.")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "train" / "qlora.yaml"),
        help="Path to training configuration YAML.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=positive_int,
        default=None,
        help="Optional cap on the number of training samples.",
    )
    parser.add_argument(
        "--max_steps",
        type=positive_int,
        default=None,
        help="Maximum number of optimizer steps for smoke runs.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict[str, Any]:
    resolved_path = Path(config_path)

    with open(resolved_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_output_dir(output_dir: str) -> str:
    windows_path = PureWindowsPath(output_dir)
    if windows_path.drive and not windows_path.root:
        raise ValueError(
            "Drive-relative output_dir values are unsupported. Use a repo-relative path or an absolute path."
        )
    if windows_path.drive and windows_path.root:
        return output_dir

    resolved_path = Path(output_dir)
    if resolved_path.is_absolute():
        return str(resolved_path)
    return str(REPO_ROOT / resolved_path)


def build_lora_config(raw_config: dict[str, Any]) -> Any:
    try:
        from peft import LoraConfig
    except ImportError as exc:  # pragma: no cover - environment dependent.
        raise ImportError(
            "Missing optional dependency 'peft'. Install it to run QLoRA scaffold training."
        ) from exc

    lora_cfg = raw_config["lora"]
    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg.get("target_modules"),
    )
    print(lora_config)
    return lora_config


def get_device_and_dtype(dtype_name: str) -> tuple[str, torch.dtype]:
    dtype_lookup = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    normalized_dtype = dtype_name.strip().lower()
    if normalized_dtype not in dtype_lookup:
        supported = ", ".join(sorted(dtype_lookup))
        raise ValueError(f"Unsupported torch dtype '{dtype_name}'. Supported values: {supported}.")

    requested_dtype = dtype_lookup[normalized_dtype]
    if torch.cuda.is_available():
        return "cuda", requested_dtype
    if requested_dtype in (torch.float16, torch.bfloat16):
        return "cpu", torch.float32
    return "cpu", requested_dtype


def build_model_kwargs(torch_dtype: torch.dtype, attn_implementation: str | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    return kwargs


def get_training_precision_kwargs(device: str, torch_dtype: torch.dtype) -> dict[str, bool]:
    is_cuda = device == "cuda"
    return {
        "fp16": is_cuda and torch_dtype == torch.float16,
        "bf16": is_cuda and torch_dtype == torch.bfloat16,
    }


def collate_batch(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    input_tensors = [torch.as_tensor(item["input_ids"], dtype=torch.long) for item in examples]
    attention_tensors = [torch.as_tensor(item["attention_mask"], dtype=torch.long) for item in examples]
    label_tensors = [torch.as_tensor(item["labels"], dtype=torch.long) for item in examples]
    pixel_tensors = [torch.as_tensor(item["pixel_values"]) for item in examples]

    input_ids = pad_sequence(input_tensors, batch_first=True, padding_value=0)
    attention_mask = pad_sequence(attention_tensors, batch_first=True, padding_value=0)
    labels = pad_sequence(label_tensors, batch_first=True, padding_value=-100)
    pixel_values = torch.stack(pixel_tensors, dim=0)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": pixel_values,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    lora_config = build_lora_config(cfg)

    try:
        from peft import get_peft_model
        from transformers import AutoModelForVision2Seq, AutoProcessor, Trainer, TrainingArguments
    except ImportError as exc:  # pragma: no cover - environment dependent.
        raise ImportError(
            "Missing training dependencies. Install 'transformers' and 'peft' to run this script."
        ) from exc

    dataset_cfg = cfg["dataset"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

    max_train_samples = (
        args.max_train_samples if args.max_train_samples is not None else train_cfg.get("max_train_samples")
    )
    max_steps = args.max_steps if args.max_steps is not None else train_cfg["max_steps"]
    device, torch_dtype = get_device_and_dtype(str(model_cfg.get("torch_dtype", "float16")))

    raw_dataset = load_formatted_docvqa_dataset(
        dataset_name=dataset_cfg["name"],
        split=dataset_cfg["split"],
        max_train_samples=max_train_samples,
        allow_synthetic_fallback=bool(dataset_cfg.get("allow_synthetic_fallback", False)),
    )

    processor = AutoProcessor.from_pretrained(
        model_cfg["id"],
        size={"longest_edge": dataset_cfg["image_longest_edge"]},
    )

    tokenized_dataset = raw_dataset.map(
        lambda row: prepare_training_example(
            row,
            processor=processor,
            prompt_template=dataset_cfg["prompt_template"],
        ),
        remove_columns=raw_dataset.column_names,
    )

    model_kwargs = build_model_kwargs(torch_dtype, model_cfg.get("attn_implementation"))
    base_model = AutoModelForVision2Seq.from_pretrained(model_cfg["id"], **model_kwargs)
    model = get_peft_model(base_model, lora_config)
    if device == "cuda":
        model = model.to(device)

    training_args = TrainingArguments(
        output_dir=resolve_output_dir(train_cfg["output_dir"]),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["num_train_epochs"],
        max_steps=max_steps,
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        learning_rate=train_cfg["learning_rate"],
        report_to=[],
        remove_unused_columns=False,
        **get_training_precision_kwargs(device, torch_dtype),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=collate_batch,
    )

    print("Starting SmolVLM QLoRA smoke training...")
    trainer.train()
    print("SmolVLM QLoRA smoke run finished.")


if __name__ == "__main__":
    main()
