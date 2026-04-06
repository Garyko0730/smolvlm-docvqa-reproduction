# SmolVLM QLoRA Training Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the synthetic GPT-2 QLoRA scaffold with a real `SmolVLM-500M-Instruct` DocVQA training entrypoint that can complete a one-step smoke run in the clean WSL2 environment.

**Architecture:** Keep `src/training/train_qlora.py` as the public entrypoint, but move multimodal training preparation into a focused helper module so the training script only coordinates config loading, model loading, LoRA attachment, and trainer startup. Keep the dataset loader simple and reusable, then format DocVQA rows into SmolVLM chat messages and processor-ready tensors in the training layer.

**Tech Stack:** Python 3.10, `transformers`, `peft`, `datasets`, `torch`, `unittest`, WSL2 + Miniconda

---

### Task 1: Add Real SmolVLM Training Preparation Helpers

**Files:**
- Create: `src/training/smolvlm_qlora.py`
- Modify: `tests/test_task4_scaffold.py`
- Modify: `configs/train/qlora.yaml`

- [ ] **Step 1: Write the failing tests**

Add these tests to `tests/test_task4_scaffold.py`:

```python
from src.training import smolvlm_qlora


class _FakeProcessor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, add_generation_prompt):
        self.calls.append(("apply_chat_template", messages, add_generation_prompt))
        return "PROMPT"

    def __call__(self, *, text, images, return_tensors, padding):
        self.calls.append(("processor_call", text, images, return_tensors, padding))
        return {
            "input_ids": torch.tensor([[11, 12, 13]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "pixel_values": torch.ones(1, 3, 2, 2),
        }


class Task4ScaffoldTests(unittest.TestCase):
    def test_build_training_messages_uses_first_answer(self) -> None:
        example = {
            "question": "What is the invoice number?",
            "answers": ["INV-7", "invoice seven"],
            "image": object(),
        }

        messages = smolvlm_qlora.build_training_messages(
            example,
            prompt_template=(
                "Answer the question with the shortest exact text span copied from the document. "
                "Reply with answer only. Question: {question}"
            ),
        )

        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["content"][0]["text"], "INV-7")

    def test_prepare_training_example_returns_labels(self) -> None:
        processor = _FakeProcessor()
        example = {
            "question": "What is the total?",
            "answers": ["$42.00"],
            "image": Image.new("RGB", (4, 4), color="white"),
        }

        batch = smolvlm_qlora.prepare_training_example(
            example,
            processor=processor,
            prompt_template="Question: {question}",
        )

        self.assertEqual(tuple(batch["input_ids"].shape), (3,))
        self.assertEqual(tuple(batch["labels"].shape), (3,))
        self.assertTrue(torch.equal(batch["labels"], batch["input_ids"]))
        self.assertEqual(processor.calls[0][0], "apply_chat_template")

    def test_train_config_includes_real_smolvlm_model_id(self) -> None:
        config = train_qlora.load_config(str(REPO_ROOT / "configs" / "train" / "qlora.yaml"))
        self.assertEqual(config["model"]["id"], "HuggingFaceTB/SmolVLM-500M-Instruct")
        self.assertEqual(config["model"]["attn_implementation"], "eager")
        self.assertEqual(config["dataset"]["image_longest_edge"], 1536)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_build_training_messages_uses_first_answer tests.test_task4_scaffold.Task4ScaffoldTests.test_prepare_training_example_returns_labels tests.test_task4_scaffold.Task4ScaffoldTests.test_train_config_includes_real_smolvlm_model_id -v
```

Expected: FAIL because `src.training.smolvlm_qlora` does not exist yet and `configs/train/qlora.yaml` does not contain the new real-model fields.

- [ ] **Step 3: Write minimal implementation**

Create `src/training/smolvlm_qlora.py` with the real training-prep helpers:

```python
from __future__ import annotations

from typing import Any

import torch


def build_training_prompt(question: str, prompt_template: str) -> str:
    return prompt_template.format(question=question)


def select_training_answer(example: dict[str, Any]) -> str:
    answers = example.get("answers") or []
    return str(answers[0]) if answers else ""


def build_training_messages(example: dict[str, Any], prompt_template: str) -> list[dict[str, Any]]:
    user_text = build_training_prompt(example["question"], prompt_template)
    answer_text = select_training_answer(example)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": answer_text},
            ],
        },
    ]


def prepare_image(image: Any) -> Any:
    if hasattr(image, "convert"):
        return image.convert("RGB")
    return image


def prepare_training_example(
    example: dict[str, Any],
    *,
    processor: Any,
    prompt_template: str,
) -> dict[str, torch.Tensor]:
    image = prepare_image(example["image"])
    messages = build_training_messages(example, prompt_template=prompt_template)
    prompt = processor.apply_chat_template(messages, add_generation_prompt=False)
    encoded = processor(
        text=prompt,
        images=[image],
        return_tensors="pt",
        padding=False,
    )

    batch = {}
    for key, value in encoded.items():
        batch[key] = value.squeeze(0) if hasattr(value, "squeeze") else value
    batch["labels"] = batch["input_ids"].clone()
    return batch
```

Replace `configs/train/qlora.yaml` with:

```yaml
model:
  id: HuggingFaceTB/SmolVLM-500M-Instruct
  attn_implementation: eager
  torch_dtype: float16

dataset:
  name: pixparse/docvqa-single-page-questions
  split: train[:32]
  image_longest_edge: 1536
  prompt_template: "Answer the question with the shortest exact text span copied from the document. Reply with answer only. Question: {question}"

lora:
  r: 8
  lora_alpha: 16
  lora_dropout: 0.05
  bias: none
  task_type: CAUSAL_LM
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

training:
  output_dir: outputs/checkpoints/qlora_smolvlm_smoke
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 1
  num_train_epochs: 1
  learning_rate: 0.0002
  logging_steps: 1
  save_steps: 1000
  max_steps: 1
  max_train_samples: 4
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_build_training_messages_uses_first_answer tests.test_task4_scaffold.Task4ScaffoldTests.test_prepare_training_example_returns_labels tests.test_task4_scaffold.Task4ScaffoldTests.test_train_config_includes_real_smolvlm_model_id -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_task4_scaffold.py src/training/smolvlm_qlora.py configs/train/qlora.yaml
git commit -m "feat: add smolvlm qlora training prep helpers"
```

### Task 2: Replace the Synthetic Trainer Path with Real SmolVLM + LoRA

**Files:**
- Modify: `src/training/train_qlora.py`
- Modify: `tests/test_task4_scaffold.py`
- Test: `tests/test_task4_scaffold.py`

- [ ] **Step 1: Write the failing test**

Add these tests to `tests/test_task4_scaffold.py`:

```python
    def test_get_device_prefers_cuda_fp16(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=True):
            device, dtype = train_qlora.get_device_and_dtype("float16")
        self.assertEqual(device, "cuda")
        self.assertEqual(dtype, torch.float16)

    def test_collate_batch_pads_labels_to_minus_100(self) -> None:
        batch = train_qlora.collate_batch(
            [
                {
                    "input_ids": torch.tensor([1, 2, 3]),
                    "attention_mask": torch.tensor([1, 1, 1]),
                    "labels": torch.tensor([1, 2, 3]),
                    "pixel_values": torch.ones(3, 2, 2),
                },
                {
                    "input_ids": torch.tensor([4, 5]),
                    "attention_mask": torch.tensor([1, 1]),
                    "labels": torch.tensor([4, 5]),
                    "pixel_values": torch.zeros(3, 2, 2),
                },
            ]
        )

        self.assertEqual(tuple(batch["input_ids"].shape), (2, 3))
        self.assertEqual(tuple(batch["labels"].shape), (2, 3))
        self.assertEqual(int(batch["labels"][1, 2]), -100)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_get_device_prefers_cuda_fp16 tests.test_task4_scaffold.Task4ScaffoldTests.test_collate_batch_pads_labels_to_minus_100 -v
```

Expected: FAIL because `train_qlora.py` still exposes the synthetic GPT-2 training path and does not yet have the new helper behavior.

- [ ] **Step 3: Write minimal implementation**

Replace `src/training/train_qlora.py` with a real SmolVLM training entry that uses the new helper module:

```python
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
    parser = argparse.ArgumentParser(description="QLoRA training entrypoint for SmolVLM DocVQA.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "train" / "qlora.yaml"))
    parser.add_argument("--max_train_samples", type=positive_int, default=None)
    parser.add_argument("--max_steps", type=positive_int, default=None)
    return parser.parse_args()


def load_config(config_path: str) -> dict[str, Any]:
    with open(Path(config_path), "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_output_dir(output_dir: str) -> str:
    windows_path = PureWindowsPath(output_dir)
    if windows_path.drive and not windows_path.root:
        raise ValueError("Drive-relative output_dir values are unsupported. Use a repo-relative path or an absolute path.")
    resolved_path = Path(output_dir)
    if resolved_path.is_absolute() or (windows_path.drive and windows_path.root):
        return output_dir
    return str(REPO_ROOT / resolved_path)


def get_device_and_dtype(dtype_name: str) -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", getattr(torch, dtype_name)
    return "cpu", torch.float32


def move_to_device(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def collate_batch(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    input_ids = pad_sequence([row["input_ids"] for row in examples], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([row["attention_mask"] for row in examples], batch_first=True, padding_value=0)
    labels = pad_sequence([row["labels"] for row in examples], batch_first=True, padding_value=-100)
    pixel_values = torch.stack([row["pixel_values"] for row in examples])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": pixel_values,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    try:
        from peft import get_peft_model
        from transformers import AutoModelForVision2Seq, AutoProcessor, Trainer, TrainingArguments
    except ImportError as exc:
        raise ImportError("Missing training dependencies. Install 'transformers' and 'peft' to run this script.") from exc

    from peft import LoraConfig

    device, torch_dtype = get_device_and_dtype(cfg["model"]["torch_dtype"])
    processor = AutoProcessor.from_pretrained(
        cfg["model"]["id"],
        size={"longest_edge": cfg["dataset"]["image_longest_edge"]},
    )
    model = AutoModelForVision2Seq.from_pretrained(
        cfg["model"]["id"],
        torch_dtype=torch_dtype,
        _attn_implementation=cfg["model"]["attn_implementation"],
    )
    lora_config = LoraConfig(**cfg["lora"])
    model = get_peft_model(model, lora_config)
    model = model.to(device)

    dataset = load_formatted_docvqa_dataset(
        dataset_name=cfg["dataset"]["name"],
        split=cfg["dataset"]["split"],
        max_train_samples=args.max_train_samples or cfg["training"]["max_train_samples"],
    )
    tokenized_dataset = dataset.map(
        lambda row: prepare_training_example(
            row,
            processor=processor,
            prompt_template=cfg["dataset"]["prompt_template"],
        ),
        remove_columns=dataset.column_names,
    )
    tokenized_dataset.set_format("torch")

    training_args = TrainingArguments(
        output_dir=resolve_output_dir(cfg["training"]["output_dir"]),
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        max_steps=args.max_steps or cfg["training"]["max_steps"],
        logging_steps=cfg["training"]["logging_steps"],
        save_steps=cfg["training"]["save_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        report_to=[],
        remove_unused_columns=False,
        fp16=(device == "cuda"),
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m unittest tests.test_task4_scaffold -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/training/train_qlora.py tests/test_task4_scaffold.py
git commit -m "feat: switch qlora scaffold to smolvlm smoke path"
```

### Task 3: Verify the Real Smoke Run in WSL2

**Files:**
- Modify: `experiments/baseline/README.md`
- Modify: `README.md`
- Test: `src/training/train_qlora.py`

- [ ] **Step 1: Run the real training smoke command**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/task-2-setup && python src/training/train_qlora.py --max_steps 1 --max_train_samples 4"
```

Expected: the processor and `SmolVLM-500M-Instruct` load, LoRA attaches, the trainer starts, and one step completes without crashing.

- [ ] **Step 2: Record the fresh verification result**

Update `README.md` and `experiments/baseline/README.md` to replace the old "training scaffold" wording with "real SmolVLM QLoRA smoke path verified".

Use edits like:

```markdown
- QLoRA training now runs through the real `SmolVLM-500M-Instruct` path for smoke validation.
- The next experiment step is to tune a longer real training run, not to replace a synthetic scaffold.
```

- [ ] **Step 3: Re-run the repository tests**

Run:

```bash
python -m unittest tests.test_task4_scaffold tests.test_task3_baseline_workflow tests.test_task5_workflow -v
```

Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add README.md experiments/baseline/README.md
git commit -m "docs: record real smolvlm qlora smoke validation"
```
