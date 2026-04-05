# Task 2 Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adjust the Task 2 setup scripts so CUDA failures trigger non-zero exits, the dataset loader respects the YAML config, and the env creation script detects existing environments explicitly.

**Architecture:** Keep each script focused: `create_env.sh` now checks for `smolvlm-docvqa` before choosing create vs. update, `verify_gpu.sh` runs a short Python guard that exits 1 when CUDA is missing, and `fetch_docvqa.py` centralizes its dataset name/cache source in `configs/data/docvqa.yaml`.

**Tech Stack:** Bash shell script, Python (`pyyaml`, `datasets`), Conda + torch for runtime verification.

---

### Task 1: create_env guard

**Files:**
- Modify: `scripts/setup/create_env.sh`
- Test: none (script-level check)

- [ ] **Step 1: Detect if `smolvlm-docvqa` already exists**

```bash
if conda env list | awk '{print $1}' | grep -q '^smolvlm-docvqa$'; then
  ACTION="update"
else
  ACTION="create"
fi
```

- [ ] **Step 2: Run the chosen action**

```bash
if [[ "$ACTION" == "create" ]]; then
  conda env create -f environment.yml
else
  conda env update -f environment.yml
fi
```

- [ ] **Step 3: Confirm Torch import**

```bash
conda run -n smolvlm-docvqa python -c "import torch; print(torch.__version__)"
```

- [ ] **Step 4: Run the script to verify it executes (even if WSL is not fully available)**

Run: `bash scripts/setup/create_env.sh`
Expected: script reaches the Torch check or fails quickly if Conda/WSL access is blocked.

### Task 2: GPU failure propagation

**Files:**
- Modify: `scripts/setup/verify_gpu.sh`
- Test: none (script exit behavior)

- [ ] **Step 1: Replace inline Python with a guard that exits 1 on missing CUDA**

```bash
conda run -n smolvlm-docvqa python -c "import torch, sys; ok = torch.cuda.is_available(); print(ok); print(torch.cuda.get_device_name(0) if ok else 'no-gpu'); sys.exit(0 if ok else 1)"
```

- [ ] **Step 2: Run the updated script to ensure it now reports failure when CUDA is unavailable**

Run: `bash scripts/setup/verify_gpu.sh`
Expected: script exits with non-zero status when CUDA is missing (e.g., within this WSL-limited environment).

### Task 3: Fetch script follows YAML config

**Files:**
- Modify: `scripts/setup/fetch_docvqa.py`
- Modify: `configs/data/docvqa.yaml` (if necessary to expose cache_dir)
- Test: `scripts/setup/fetch_docvqa.py`

- [ ] **Step 1: Load `configs/data/docvqa.yaml` and select `dataset.name` plus optional `cache_dir`**

```python
from pathlib import Path
from yaml import safe_load

cfg = safe_load(Path("configs/data/docvqa.yaml").read_text())
dataset_cfg = cfg["dataset"]
name = dataset_cfg["name"]
cache_dir = dataset_cfg.get("cache_dir")
```

- [ ] **Step 2: Feed the config values into `load_dataset`**

```python
load_params = {"name": name}
if cache_dir:
    load_params["cache_dir"] = cache_dir
ds = load_dataset(**load_params)
print(ds)
```

- [ ] **Step 3: Run the script to ensure it reads the YAML file and attempts to download**

Run: `python scripts/setup/fetch_docvqa.py`
Expected: script outputs a `DatasetDict` or fails due to offline download, but at least proves configuration loading works.

### Task 4: Commit

- [ ] **Step 1: Stage updated files**

```bash
git add scripts/setup/create_env.sh scripts/setup/verify_gpu.sh scripts/setup/fetch_docvqa.py configs/data/docvqa.yaml
```

- [ ] **Step 2: Commit with updated message**

```bash
git commit -m "build: harden setup scripts"
```
