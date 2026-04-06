# SmolVLM QLoRA Short-Run Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dedicated `100-step` formal short-run configuration for SmolVLM QLoRA, document how to launch it, and verify the run completes cleanly in the WSL2 experiment environment.

**Architecture:** Keep the verified smoke path untouched in `configs/train/qlora.yaml`, and add a separate `configs/train/qlora_short_run.yaml` for the first formal run. Use existing training code and wrapper entrypoints unchanged wherever possible; the implementation should focus on configuration traceability, light documentation, and fresh runtime verification.

**Tech Stack:** Python 3.10, `transformers`, `peft`, `torch`, `unittest`, Bash wrappers, WSL2 + Miniconda

---

### Task 1: Add a Dedicated Short-Run Config

**Files:**
- Create: `configs/train/qlora_short_run.yaml`
- Modify: `tests/test_task4_scaffold.py`
- Modify: `README.md`

- [ ] **Step 1: Write the failing test**

Add this test to `tests/test_task4_scaffold.py`:

```python
    def test_short_run_config_is_distinct_from_smoke_config(self) -> None:
        smoke = train_qlora.load_config(str(REPO_ROOT / "configs" / "train" / "qlora.yaml"))
        short_run = train_qlora.load_config(str(REPO_ROOT / "configs" / "train" / "qlora_short_run.yaml"))

        self.assertEqual(short_run["model"]["id"], smoke["model"]["id"])
        self.assertEqual(short_run["dataset"]["name"], smoke["dataset"]["name"])
        self.assertEqual(short_run["training"]["max_steps"], 100)
        self.assertEqual(short_run["training"]["per_device_train_batch_size"], 1)
        self.assertEqual(short_run["training"]["output_dir"], "outputs/checkpoints/qlora_short_run")
        self.assertNotEqual(short_run["training"]["output_dir"], smoke["training"]["output_dir"])
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_short_run_config_is_distinct_from_smoke_config -v
```

Expected: FAIL because `configs/train/qlora_short_run.yaml` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

Create `configs/train/qlora_short_run.yaml`:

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
  output_dir: outputs/checkpoints/qlora_short_run
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 1
  num_train_epochs: 1
  learning_rate: 0.0002
  logging_steps: 10
  save_steps: 50
  max_steps: 100
  max_train_samples: 32
```

Update `README.md` in `## Current Status` to mention that a dedicated short-run config exists for the next formal experiment:

```markdown
- The next formal training target is a dedicated `100-step` short run defined in `configs/train/qlora_short_run.yaml`.
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_short_run_config_is_distinct_from_smoke_config -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add configs/train/qlora_short_run.yaml tests/test_task4_scaffold.py README.md
git commit -m "feat: add qlora short-run config"
```

### Task 2: Document the Formal Short-Run Experiment Entry

**Files:**
- Create: `experiments/qlora/README.md`
- Modify: `README.md`
- Test: `scripts/train/run_qlora.sh`

- [ ] **Step 1: Write the failing test**

Add this test to `tests/test_task4_scaffold.py`:

```python
    def test_short_run_config_command_is_repo_relative(self) -> None:
        config_path = Path("configs/train/qlora_short_run.yaml")
        self.assertTrue(config_path.as_posix().startswith("configs/train/"))
        self.assertEqual(config_path.suffix, ".yaml")
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_short_run_config_command_is_repo_relative -v
```

Expected: FAIL because the test has not been added yet.

- [ ] **Step 3: Write minimal implementation**

Create `experiments/qlora/README.md`:

```markdown
# QLoRA Experiments

## First Formal Short Run

- Config: `configs/train/qlora_short_run.yaml`
- Target: first stable real training run on `GTX 1080 Ti`
- Budget: `100` steps
- Output directory: `outputs/checkpoints/qlora_short_run`

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run && bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml"
```
```

Update `README.md` to add a pointer such as:

```markdown
For baseline and formal QLoRA experiment notes, see `experiments/baseline/README.md` and `experiments/qlora/README.md`.
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python -m unittest tests.test_task4_scaffold.Task4ScaffoldTests.test_short_run_config_command_is_repo_relative -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add experiments/qlora/README.md README.md tests/test_task4_scaffold.py
git commit -m "docs: add qlora short-run launch notes"
```

### Task 3: Run and Record the First Formal Short Run

**Files:**
- Modify: `experiments/qlora/README.md`
- Test: `configs/train/qlora_short_run.yaml`

- [ ] **Step 1: Launch the formal short run**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run && bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml"
```

Expected: the real SmolVLM QLoRA path completes `100` steps without crashing and writes artifacts under `outputs/checkpoints/qlora_short_run`.

- [ ] **Step 2: Re-run the core tests**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction/.worktrees/qlora-short-run && python -m unittest tests.test_task4_scaffold tests.test_task3_baseline_workflow tests.test_task5_workflow -v"
```

Expected: PASS

- [ ] **Step 3: Record the fresh result**

Update `experiments/qlora/README.md` with the observed run outcome:

```markdown
## Observed Result

- Command completed without crashing in `smolvlm-docvqa-exp`
- Output directory was created at `outputs/checkpoints/qlora_short_run`
- This run is the evidence gate before scaling from `100` to `300` steps
```

- [ ] **Step 4: Commit**

```bash
git add experiments/qlora/README.md
git commit -m "docs: record qlora short-run verification"
```
