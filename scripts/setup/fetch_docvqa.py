from pathlib import Path

from datasets import load_dataset
from yaml import safe_load

config_path = Path(__file__).resolve().parents[2] / "configs" / "data" / "docvqa.yaml"
with config_path.open(encoding="utf-8") as fh:
    dataset_cfg = safe_load(fh)["dataset"]

name = dataset_cfg["name"]
cache_dir = dataset_cfg.get("cache_dir")

load_kwargs = {}
if cache_dir:
    load_kwargs["cache_dir"] = cache_dir

ds = load_dataset(name, **load_kwargs)
print(ds)
