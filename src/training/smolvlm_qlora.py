from __future__ import annotations

from typing import Any


def build_training_prompt(question: str, prompt_template: str) -> str:
    return prompt_template.format(question=question)


def select_training_answer(example: dict[str, Any]) -> str:
    answers = example.get("answers")
    if not answers:
        raise ValueError("example must include a non-empty answers field")
    return str(answers[0])


def build_training_messages(example: dict[str, Any], prompt_template: str) -> list[dict[str, Any]]:
    prompt = build_training_prompt(str(example["question"]), prompt_template)
    answer = select_training_answer(example)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        },
    ]


def prepare_image(image: Any) -> Any:
    if image is None:
        return None
    if getattr(image, "mode", None) == "RGB":
        return image
    if not hasattr(image, "convert"):
        return image
    if not callable(image.convert):
        return image
    try:
        return image.convert("RGB")
    except Exception:
        return image
    return image


def prepare_training_example(
    example: dict[str, Any],
    processor: Any,
    prompt_template: str,
) -> dict[str, Any]:
    image = prepare_image(example["image"])
    messages = build_training_messages(example, prompt_template)
    text = processor.apply_chat_template(messages, add_generation_prompt=False)
    model_inputs = processor(
        text=text,
        images=[image],
        return_tensors="pt",
        padding=False,
    )
    batch = {key: value.squeeze(0) for key, value in model_inputs.items()}
    batch["labels"] = batch["input_ids"].clone()
    return batch
