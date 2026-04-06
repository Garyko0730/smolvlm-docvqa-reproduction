from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.docvqa_dataset import load_formatted_docvqa_dataset
from src.training import train_qlora


class _FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    @classmethod
    def from_list(cls, rows):
        return cls(rows)

    def map(self, fn):
        return _FakeDataset([fn(row) for row in self.rows])

    def select(self, indices):
        return _FakeDataset([self.rows[index] for index in indices])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _build_fake_datasets_module(load_dataset_impl):
    fake_module = types.ModuleType("datasets")
    fake_module.Dataset = _FakeDataset
    fake_module.load_dataset = load_dataset_impl
    return fake_module


class Task4ScaffoldTests(unittest.TestCase):
    class _FakeImage:
        def __init__(self, mode: str = "L") -> None:
            self.mode = mode

        def convert(self, mode: str) -> "Task4ScaffoldTests._FakeImage":
            return Task4ScaffoldTests._FakeImage(mode=mode)

    class _FakeProcessor:
        def __init__(self) -> None:
            self.last_messages = None
            self.last_add_generation_prompt = None
            self.last_call = None

        def apply_chat_template(self, messages, add_generation_prompt=False):
            self.last_messages = messages
            self.last_add_generation_prompt = add_generation_prompt
            return "serialized-prompt"

        def __call__(self, text, images, return_tensors, padding):
            self.last_call = {
                "text": text,
                "images": images,
                "return_tensors": return_tensors,
                "padding": padding,
            }
            return {
                "input_ids": torch.tensor([[101, 102, 103]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }

    def test_build_training_messages_uses_first_answer(self) -> None:
        from src.training.smolvlm_qlora import build_training_messages

        example = {
            "question": "What is the invoice number?",
            "answers": ["INV-001", "INV-002"],
        }

        messages = build_training_messages(example, "Question: {question}")

        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["content"][0]["text"], "INV-001")

    def test_prepare_training_example_returns_labels(self) -> None:
        from src.training.smolvlm_qlora import prepare_training_example

        processor = self._FakeProcessor()
        example = {
            "question": "What is the total?",
            "answers": ["$120.00", "$130.00"],
            "image": self._FakeImage(mode="L"),
        }

        prepared = prepare_training_example(
            example,
            processor,
            "Answer only. Question: {question}",
        )

        self.assertEqual(prepared["input_ids"].dim(), 1)
        self.assertEqual(prepared["attention_mask"].dim(), 1)
        self.assertEqual(prepared["labels"].dim(), 1)
        self.assertTrue(torch.equal(prepared["labels"], prepared["input_ids"]))
        self.assertIsNot(prepared["labels"], prepared["input_ids"])
        self.assertEqual(processor.last_add_generation_prompt, False)
        self.assertEqual(processor.last_call["return_tensors"], "pt")
        self.assertEqual(processor.last_call["padding"], False)
        self.assertEqual(processor.last_call["images"][0].mode, "RGB")

    def test_prepare_image_safely_passthroughs_none_and_non_convertible(self) -> None:
        from src.training.smolvlm_qlora import prepare_image

        class _NoConvertImage:
            mode = "L"

        self.assertIsNone(prepare_image(None))
        sentinel = _NoConvertImage()
        self.assertIs(prepare_image(sentinel), sentinel)

    def test_train_config_includes_real_smolvlm_model_id(self) -> None:
        config = train_qlora.load_config(str(REPO_ROOT / "configs" / "train" / "qlora.yaml"))

        self.assertEqual(config["model"]["id"], "HuggingFaceTB/SmolVLM-500M-Instruct")
        self.assertEqual(config["model"]["attn_implementation"], "eager")
        self.assertEqual(config["dataset"]["image_longest_edge"], 1536)
        self.assertEqual(
            config["dataset"]["prompt_template"],
            "Answer the question with the shortest exact text span copied from the document. Reply with answer only. Question: {question}",
        )
        self.assertEqual(
            config["lora"]["target_modules"],
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    def test_short_run_config_is_distinct_from_smoke_config(self) -> None:
        smoke = train_qlora.load_config(str(REPO_ROOT / "configs" / "train" / "qlora.yaml"))
        short_run = train_qlora.load_config(
            str(REPO_ROOT / "configs" / "train" / "qlora_short_run.yaml")
        )

        self.assertEqual(short_run["model"]["id"], smoke["model"]["id"])
        self.assertEqual(short_run["dataset"]["name"], smoke["dataset"]["name"])
        self.assertEqual(short_run["training"]["max_steps"], 100)
        self.assertEqual(short_run["training"]["per_device_train_batch_size"], 1)
        self.assertEqual(short_run["training"]["output_dir"], "outputs/checkpoints/qlora_short_run")
        self.assertNotEqual(short_run["training"]["output_dir"], smoke["training"]["output_dir"])

    def test_short_run_config_command_is_repo_relative(self) -> None:
        config_path = Path("configs/train/qlora_short_run.yaml")

        self.assertEqual(config_path.parts[:2], ("configs", "train"))
        self.assertEqual(config_path.suffix, ".yaml")
        qlora_readme = (REPO_ROOT / "experiments" / "qlora" / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("--config configs/train/qlora_short_run.yaml", qlora_readme)

    def test_load_dataset_error_raises_by_default(self) -> None:
        def _raise_error(*args, **kwargs):
            raise RuntimeError("bad auth token")

        fake_module = _build_fake_datasets_module(_raise_error)

        with mock.patch.dict(sys.modules, {"datasets": fake_module}):
            with self.assertRaisesRegex(RuntimeError, "bad auth token"):
                load_formatted_docvqa_dataset("fake/docvqa", "train")

    def test_allow_synthetic_fallback_returns_synthetic_dataset(self) -> None:
        def _raise_error(*args, **kwargs):
            raise RuntimeError("network down")

        fake_module = _build_fake_datasets_module(_raise_error)

        with mock.patch.dict(sys.modules, {"datasets": fake_module}):
            dataset = load_formatted_docvqa_dataset(
                "fake/docvqa",
                "train",
                allow_synthetic_fallback=True,
            )

        self.assertEqual(len(dataset), 16)
        self.assertEqual(dataset[0]["question"], "Synthetic question 0?")

    def test_parse_args_default_config_points_to_repo_file_from_any_cwd(self) -> None:
        original_cwd = Path.cwd()
        with TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                with mock.patch.object(sys, "argv", ["train_qlora.py"]):
                    args = train_qlora.parse_args()
            finally:
                os.chdir(original_cwd)

        config = train_qlora.load_config(args.config)
        self.assertEqual(config["dataset"]["name"], "pixparse/docvqa-single-page-questions")

    def test_explicit_relative_config_path_resolves_from_caller_cwd(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config_path = temp_path / "local_config.yaml"
            config_path.write_text("marker: caller-cwd\n", encoding="utf-8")

            original_cwd = Path.cwd()
            os.chdir(temp_path)
            try:
                with mock.patch.object(sys, "argv", ["train_qlora.py", "--config", "local_config.yaml"]):
                    args = train_qlora.parse_args()
                config = train_qlora.load_config(args.config)
            finally:
                os.chdir(original_cwd)

        self.assertEqual(config["marker"], "caller-cwd")

    def test_resolve_output_dir_anchors_relative_path_to_repo_root(self) -> None:
        resolved = train_qlora.resolve_output_dir("outputs/checkpoints/qlora_scaffold")
        self.assertEqual(
            Path(resolved),
            REPO_ROOT / "outputs" / "checkpoints" / "qlora_scaffold",
        )

    def test_resolve_output_dir_rejects_drive_relative_windows_path(self) -> None:
        with self.assertRaisesRegex(ValueError, "Drive-relative output_dir values are unsupported"):
            train_qlora.resolve_output_dir(r"C:foo")

    def test_explicit_relative_config_keeps_caller_path_and_repo_output_anchor(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            config_path = temp_path / "local_config.yaml"
            config_path.write_text(
                "training:\n"
                "  output_dir: outputs/from-custom-config\n",
                encoding="utf-8",
            )

            original_cwd = Path.cwd()
            os.chdir(temp_path)
            try:
                with mock.patch.object(sys, "argv", ["train_qlora.py", "--config", "local_config.yaml"]):
                    args = train_qlora.parse_args()
                config = train_qlora.load_config(args.config)
            finally:
                os.chdir(original_cwd)

        self.assertEqual(args.config, "local_config.yaml")
        self.assertEqual(
            Path(train_qlora.resolve_output_dir(config["training"]["output_dir"])),
            REPO_ROOT / "outputs" / "from-custom-config",
        )

    def test_run_wrapper_from_outside_repo_preserves_caller_cwd_for_relative_config(self) -> None:
        bash_path = shutil.which("bash")
        if bash_path is None:
            self.skipTest("bash is required to execute scripts/train/run_qlora.sh")

        wrapper = REPO_ROOT / "scripts" / "train" / "run_qlora.sh"
        with TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            fake_bin = temp_root / "fake-bin"
            outside_dir = temp_root / "outside"
            fake_bin.mkdir()
            outside_dir.mkdir()
            (outside_dir / "local_config.yaml").write_text(
                "marker: caller-cwd\n"
                "training:\n"
                "  output_dir: outputs/from-wrapper\n",
                encoding="utf-8",
                newline="\n",
            )

            fake_python = fake_bin / "python"
            fake_python.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "printf 'CWD=%s\\n' \"$(pwd)\"\n"
                "printf 'ARG=%s\\n' \"$@\"\n",
                encoding="utf-8",
                newline="\n",
            )
            fake_python.chmod(0o755)

            def to_bash_path(path: Path) -> str:
                if bash_path.lower().endswith("system32\\bash.exe"):
                    wsl_path = shutil.which("wsl.exe") or shutil.which("wsl")
                    if wsl_path is None:
                        self.skipTest("wsl.exe is required to translate paths for WSL bash")
                    return subprocess.run(
                        [wsl_path, "wslpath", "-a", str(path).replace("\\", "/")],
                        capture_output=True,
                        check=True,
                    ).stdout.decode("utf-8", errors="strict").strip()
                return str(path)

            wrapper_path = to_bash_path(wrapper)
            fake_bin_path = to_bash_path(fake_bin)
            outside_dir_path = to_bash_path(outside_dir)

            bash_script = (
                "set -euo pipefail\n"
                f"export PATH={shlex.quote(fake_bin_path)}:/usr/bin:/bin\n"
                f"cd {shlex.quote(outside_dir_path)}\n"
                f"{shlex.quote(wrapper_path)} --config local_config.yaml\n"
            )
            completed = subprocess.run([bash_path, "-lc", bash_script], capture_output=True)

            original_cwd = Path.cwd()
            os.chdir(outside_dir)
            try:
                config = train_qlora.load_config("local_config.yaml")
            finally:
                os.chdir(original_cwd)

        stdout = completed.stdout.decode("utf-8", errors="replace")
        stderr = completed.stderr.decode("utf-8", errors="replace")
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"wrapper failed:\nstdout={stdout}\nstderr={stderr}",
        )
        stdout_lines = stdout.splitlines()
        cwd_lines = [line for line in stdout_lines if line.startswith("CWD=")]
        arg_lines = [line.removeprefix("ARG=") for line in stdout_lines if line.startswith("ARG=")]
        self.assertEqual(
            cwd_lines[-1].removeprefix("CWD=").replace("\\", "/"),
            outside_dir_path.replace("\\", "/"),
            msg=f"expected wrapper to preserve caller cwd, got {stdout_lines}",
        )
        self.assertEqual(
            arg_lines[-2:],
            ["--config", "local_config.yaml"],
            msg=f"expected wrapper to preserve relative config argument, got {stdout_lines}",
        )
        self.assertEqual(
            Path(train_qlora.resolve_output_dir(config["training"]["output_dir"])),
            REPO_ROOT / "outputs" / "from-wrapper",
        )

    def test_parse_args_rejects_non_positive_values(self) -> None:
        cases = [
            ("--max_train_samples", "0"),
            ("--max_train_samples", "-1"),
            ("--max_steps", "0"),
            ("--max_steps", "-3"),
        ]
        for flag, value in cases:
            with self.subTest(flag=flag, value=value):
                with mock.patch.object(sys, "argv", ["train_qlora.py", flag, value]):
                    with self.assertRaises(SystemExit):
                        train_qlora.parse_args()

    def test_get_device_prefers_cuda_fp16(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=True):
            device, dtype = train_qlora.get_device_and_dtype("float16")

        self.assertEqual(device, "cuda")
        self.assertEqual(dtype, torch.float16)

    def test_collate_batch_pads_labels_to_minus_100(self) -> None:
        examples = [
            {
                "input_ids": torch.tensor([101, 102], dtype=torch.long),
                "attention_mask": torch.tensor([1, 1], dtype=torch.long),
                "labels": torch.tensor([101, 102], dtype=torch.long),
                "pixel_values": torch.ones((3, 2, 2), dtype=torch.float32),
            },
            {
                "input_ids": torch.tensor([201], dtype=torch.long),
                "attention_mask": torch.tensor([1], dtype=torch.long),
                "labels": torch.tensor([201], dtype=torch.long),
                "pixel_values": torch.zeros((3, 2, 2), dtype=torch.float32),
            },
        ]

        batch = train_qlora.collate_batch(examples)

        self.assertTrue(torch.equal(batch["input_ids"], torch.tensor([[101, 102], [201, 0]], dtype=torch.long)))
        self.assertTrue(torch.equal(batch["attention_mask"], torch.tensor([[1, 1], [1, 0]], dtype=torch.long)))
        self.assertTrue(
            torch.equal(batch["labels"], torch.tensor([[101, 102], [201, -100]], dtype=torch.long))
        )
        self.assertEqual(batch["pixel_values"].shape, (2, 3, 2, 2))

    def test_build_model_kwargs_uses_public_attn_implementation_key(self) -> None:
        kwargs = train_qlora.build_model_kwargs(torch.float16, "eager")

        self.assertEqual(kwargs["torch_dtype"], torch.float16)
        self.assertEqual(kwargs["attn_implementation"], "eager")
        self.assertNotIn("_attn_implementation", kwargs)

    def test_get_training_precision_kwargs_aligns_with_dtype(self) -> None:
        fp16_kwargs = train_qlora.get_training_precision_kwargs("cuda", torch.float16)
        self.assertEqual(fp16_kwargs, {"fp16": True, "bf16": False})

        bf16_kwargs = train_qlora.get_training_precision_kwargs("cuda", torch.bfloat16)
        self.assertEqual(bf16_kwargs, {"fp16": False, "bf16": True})

        cpu_kwargs = train_qlora.get_training_precision_kwargs("cpu", torch.float32)
        self.assertEqual(cpu_kwargs, {"fp16": False, "bf16": False})


if __name__ == "__main__":
    unittest.main()
