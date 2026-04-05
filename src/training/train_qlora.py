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


def build_training_text(example: dict[str, Any]) -> str:
    first_answer = example["answers"][0] if example["answers"] else ""
    return f"Question: {example['question']}\nAnswer: {first_answer}"


def encode_text(example: dict[str, Any], max_length: int) -> dict[str, Any]:
    token_ids = list(build_training_text(example).encode("utf-8", errors="ignore"))
    token_ids = token_ids[: max(1, max_length)]
    return {"input_ids": token_ids, "labels": token_ids.copy()}


def collate_batch(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    input_tensors = [torch.tensor(item["input_ids"], dtype=torch.long) for item in examples]
    label_tensors = [torch.tensor(item["labels"], dtype=torch.long) for item in examples]

    input_ids = pad_sequence(input_tensors, batch_first=True, padding_value=0)
    labels = pad_sequence(label_tensors, batch_first=True, padding_value=-100)
    attention_mask = input_ids.ne(0).long()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    lora_config = build_lora_config(cfg)

    try:
        from peft import get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments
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
    max_length = train_cfg.get("max_length", 128)

    raw_dataset = load_formatted_docvqa_dataset(
        dataset_name=dataset_cfg["name"],
        split=dataset_cfg["split"],
        max_train_samples=max_train_samples,
        allow_synthetic_fallback=bool(dataset_cfg.get("allow_synthetic_fallback", False)),
    )
    tokenized_dataset = raw_dataset.map(
        lambda row: encode_text(row, max_length=max_length),
        remove_columns=raw_dataset.column_names,
    )

    gpt2_config = GPT2Config(
        vocab_size=model_cfg["vocab_size"],
        n_positions=max_length,
        n_ctx=max_length,
        n_embd=model_cfg["hidden_size"],
        n_layer=model_cfg["num_hidden_layers"],
        n_head=model_cfg["num_attention_heads"],
        bos_token_id=0,
        eos_token_id=0,
    )
    base_model = GPT2LMHeadModel(gpt2_config)
    model = get_peft_model(base_model, lora_config)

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
        fp16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=collate_batch,
    )

    print("Starting QLoRA scaffold smoke training...")
    trainer.train()
    print("QLoRA scaffold run finished.")


if __name__ == "__main__":
    main()
