from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


FAKE_TORCH = """
from contextlib import contextmanager

float16 = "float16"
float32 = "float32"


class cuda:
    @staticmethod
    def is_available():
        return False


@contextmanager
def inference_mode():
    yield
"""


FAKE_DATASETS = """
from PIL import Image


def load_dataset(name, split):
    return [
        {
            "question_id": 1,
            "question": "what is the page no or page mentioned ?",
            "answers": ["2", "page 2"],
            "image": Image.new("L", (4, 4), color=128),
        }
    ]
"""


FAKE_TRANSFORMERS = """
class FakeTensor:
    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        if self.data and isinstance(self.data[0], list):
            return (len(self.data), len(self.data[0]))
        return (len(self.data),)

    def to(self, device):
        return self

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, cols = key
            if isinstance(rows, slice):
                selected_rows = self.data[rows]
            else:
                selected_rows = [self.data[rows]]
            trimmed = []
            for row in selected_rows:
                trimmed.append(row[cols])
            return FakeTensor(trimmed)
        return self.data[key]


class _Processor:
    def __init__(self, size=None):
        self.size = size

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(size=kwargs.get("size"))

    def apply_chat_template(self, messages, add_generation_prompt=True):
        return messages[0]["content"][1]["text"]

    def __call__(self, text, images, return_tensors="pt"):
        expected_prompt = "Answer the question with the shortest exact text span copied from the document."
        if expected_prompt not in text:
            raise ValueError("baseline prompt must request the shortest exact document span")
        if self.size != {"longest_edge": 1536}:
            raise ValueError(f"unexpected processor size: {self.size!r}")
        image = images[0]
        if getattr(image, "mode", None) != "RGB":
            raise ValueError("image must be converted to RGB before processing")
        return {"input_ids": FakeTensor([[10, 11, 12]]), "pixel_values": FakeTensor([[1]])}

    def batch_decode(self, generated_ids, skip_special_tokens=True):
        if generated_ids.data == [[20, 21]]:
            return ["page 2"]
        return ["PROMPT page 2"]


class AutoProcessor:
    from_pretrained = _Processor.from_pretrained


class _Model:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        return FakeTensor([[10, 11, 12, 20, 21]])


class AutoModelForVision2Seq:
    from_pretrained = _Model.from_pretrained
"""


class Task3BaselineWorkflowTests(unittest.TestCase):
    def test_cli_generates_prediction_file_with_expected_schema(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_modules = temp_path / "fake_modules"
            fake_modules.mkdir()
            (fake_modules / "torch.py").write_text(FAKE_TORCH, encoding="utf-8")
            (fake_modules / "datasets.py").write_text(FAKE_DATASETS, encoding="utf-8")
            (fake_modules / "transformers.py").write_text(FAKE_TRANSFORMERS, encoding="utf-8")

            output_path = temp_path / "predictions.json"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(fake_modules)

            completed = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "src" / "inference" / "run_baseline.py"),
                    "--split",
                    "validation[:1]",
                    "--output",
                    str(output_path),
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            self.assertEqual(
                completed.returncode,
                0,
                msg=f"baseline failed:\nstdout={completed.stdout}\nstderr={completed.stderr}",
            )
            self.assertTrue(output_path.exists(), msg=f"missing predictions file:\nstdout={completed.stdout}\nstderr={completed.stderr}")

            predictions = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                predictions,
                [
                    {
                        "question_id": "1",
                        "prediction": "page 2",
                        "answers": ["2", "page 2"],
                    }
                ],
            )


if __name__ == "__main__":
    unittest.main()
