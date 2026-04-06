from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import torch

from src.inference import run_qlora_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]


class Task7QLoRAEvalWorkflowTests(unittest.TestCase):
    def test_resolve_path_anchors_relative_paths_to_repo_root(self) -> None:
        resolved = run_qlora_checkpoint.resolve_path("outputs/predictions/demo.json")
        self.assertEqual(resolved, REPO_ROOT / "outputs" / "predictions" / "demo.json")

    def test_load_model_and_processor_wraps_base_model_with_adapter(self) -> None:
        fake_auto_model_cls = mock.Mock()
        fake_auto_processor_cls = mock.Mock()
        fake_peft_model_cls = mock.Mock()
        fake_load_dataset = mock.Mock()

        base_model = mock.Mock()
        adapted_model = mock.Mock()
        fake_auto_model_cls.from_pretrained.return_value = base_model
        fake_peft_model_cls.from_pretrained.return_value = adapted_model
        fake_auto_processor_cls.from_pretrained.return_value = object()

        with mock.patch.object(
            run_qlora_checkpoint,
            "_load_dependencies",
            return_value=(fake_auto_model_cls, fake_auto_processor_cls, fake_peft_model_cls, fake_load_dataset),
        ), mock.patch.object(run_qlora_checkpoint, "get_device", return_value=("cpu", torch.float32)):
            model, processor = run_qlora_checkpoint.load_model_and_processor(
                model_id="HuggingFaceTB/SmolVLM-500M-Instruct",
                checkpoint_path=REPO_ROOT / "outputs" / "checkpoints" / "qlora_short_run" / "checkpoint-50",
                image_longest_edge=1536,
            )

        fake_auto_processor_cls.from_pretrained.assert_called_once_with(
            "HuggingFaceTB/SmolVLM-500M-Instruct",
            size={"longest_edge": 1536},
        )
        fake_auto_model_cls.from_pretrained.assert_called_once_with(
            "HuggingFaceTB/SmolVLM-500M-Instruct",
            torch_dtype=torch.float32,
            _attn_implementation="eager",
        )
        fake_peft_model_cls.from_pretrained.assert_called_once_with(
            base_model,
            str(REPO_ROOT / "outputs" / "checkpoints" / "qlora_short_run" / "checkpoint-50"),
        )
        self.assertIs(model, adapted_model)
        self.assertIsNotNone(processor)

    def test_checkpoint_eval_wrapper_points_to_entrypoint(self) -> None:
        wrapper_path = REPO_ROOT / "scripts" / "eval" / "run_qlora_checkpoint.sh"
        wrapper_text = wrapper_path.read_text(encoding="utf-8")
        self.assertIn("src/inference/run_qlora_checkpoint.py", wrapper_text)


if __name__ == "__main__":
    unittest.main()
