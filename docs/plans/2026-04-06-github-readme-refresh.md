# GitHub README Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the public repository landing page to a formal bilingual GitHub README and strengthen ignore rules so caches, artifacts, and secrets stay out of the public repo.

**Architecture:** Keep the root `README.md` as the single landing page and use GitHub-native Markdown anchors plus badge links for navigation. Add a focused test module that verifies the public-facing README structure and key `.gitignore` protections so future edits do not silently degrade the repository presentation or leak local artifacts.

**Tech Stack:** Markdown, `.gitignore`, Python `unittest`, GitHub anchor links, PowerShell, WSL2 + Miniconda

---

## File Structure

- Create: `tests/test_task6_repo_presentation.py`
  - Verifies the root README contains the expected bilingual landing-page sections and key repository links.
  - Verifies `.gitignore` contains the critical public-repo ignore patterns introduced by this change.
- Modify: `README.md`
  - Replace the minimal project summary with a formal bilingual GitHub landing page.
- Modify: `.gitignore`
  - Extend ignore coverage for Hugging Face caches, local secrets, archive clutter, and mixed Windows/WSL temporary files.

### Task 1: Add README Landing-Page Verification

**Files:**
- Create: `tests/test_task6_repo_presentation.py`
- Modify: `README.md`

- [ ] **Step 1: Write the failing test**

Create `tests/test_task6_repo_presentation.py` with this content:

```python
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"


class Task6RepositoryPresentationTests(unittest.TestCase):
    def test_readme_exposes_bilingual_landing_page_sections(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")

        expected_fragments = [
            "# SmolVLM DocVQA Reproduction",
            "[![Chinese]",
            "[![English]",
            "[![Quick Start]",
            "[![Experiments]",
            "[![Paper]",
            "## 中文说明",
            "## 项目简介",
            "## 研究目标",
            "## 当前进展",
            "## 快速开始",
            "## 仓库结构",
            "## 实验与论文入口",
            "## 课程信息",
            "## English Overview",
            "## Quick Start",
            "## Experiments and Paper",
            "experiments/baseline/README.md",
            "experiments/qlora/README.md",
            "paper/cvpr_template/",
        ]

        for fragment in expected_fragments:
            self.assertIn(fragment, readme)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task6_repo_presentation.py' -v"
```

Expected: FAIL because the current `README.md` does not contain the bilingual landing-page sections or badge links yet.

- [ ] **Step 3: Write minimal implementation**

Replace `README.md` with this content:

```markdown
# SmolVLM DocVQA Reproduction

> Coursework project for reproducing `SmolVLM-500M-Instruct` on `DocVQA` and running a lightweight QLoRA fine-tuning workflow in `WSL2 + Miniconda`.

[![Chinese](https://img.shields.io/badge/中文-项目说明-0F766E?style=for-the-badge)](#中文说明)
[![English](https://img.shields.io/badge/English-Overview-1D4ED8?style=for-the-badge)](#english-overview)
[![Quick Start](https://img.shields.io/badge/Quick%20Start-Runbook-CA8A04?style=for-the-badge)](#快速开始)
[![Experiments](https://img.shields.io/badge/Experiments-Logs-7C3AED?style=for-the-badge)](#实验与论文入口)
[![Paper](https://img.shields.io/badge/Paper-CVPR%20Draft-DC2626?style=for-the-badge)](#实验与论文入口)

## 中文说明

## 项目简介

本仓库用于课程论文项目：复现 `SmolVLM-500M-Instruct` 在 `DocVQA` 上的基线表现，并在单卡 `GTX 1080 Ti 11GB` 条件下构建可复现的 QLoRA 轻量微调流程。项目目标不是堆叠复杂工程，而是形成一套可以稳定运行、可记录实验、可对接论文写作的完整工作流。

## 研究目标

- 复现 `SmolVLM-500M-Instruct` 在 `DocVQA` 上的基线推理流程
- 建立面向 `WSL2 + Miniconda` 的稳定实验环境
- 完成 `SmolVLM` 的 QLoRA 短程训练验证
- 沉淀评测、导表、导图与论文撰写资产

## 当前进展

- 已完成基线推理工作流，当前公开基线结果为 `DocVQA validation[:256]` 上的 `0.6523` exact match
- 已完成 `SmolVLM` 真实 QLoRA smoke 路径验证
- 已完成 `100-step` 正式短程训练验证，并保留实验记录
- 当前仓库已整理为公开 GitHub 版本，代码、文档、实验入口分离明确

## 快速开始

### 环境

- OS: `WSL2`
- Python: `3.10`
- Environment: `smolvlm-docvqa-exp`
- GPU target: `GTX 1080 Ti 11GB`

### 常用入口

1. 创建环境并进入实验目录

```bash
conda env create -f environment.yml
conda activate smolvlm-docvqa-exp
```

2. 运行基线流程

```bash
python scripts/baseline/run_docvqa_baseline.py --help
```

3. 运行 QLoRA 短程训练

```bash
bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml
```

## 仓库结构

- `configs/`: 模型、数据与训练配置
- `data/`: 数据下载与处理中间目录
- `docs/`: 设计文档、计划、笔记与参考资料
- `experiments/`: 基线与微调实验记录
- `notebooks/`: 探索性分析与定性观察
- `outputs/`: checkpoint、预测、图表与日志输出
- `paper/`: 论文模板与草稿资产
- `scripts/`: 训练、评测、导出入口
- `src/`: 复用代码

## 实验与论文入口

- 基线实验记录：[experiments/baseline/README.md](experiments/baseline/README.md)
- QLoRA 短程训练记录：[experiments/qlora/README.md](experiments/qlora/README.md)
- 论文模板目录：[paper/cvpr_template/](paper/cvpr_template/)

## 课程信息

- 项目类型：课程论文 / 复现与实验项目
- 方向：Document VQA / 轻量多模态微调
- 作者：KoPang

---

## English Overview

This repository is a coursework-focused reproduction project for `SmolVLM-500M-Instruct` on `DocVQA`, with an emphasis on a stable baseline workflow, lightweight QLoRA fine-tuning, and paper-ready experiment tracking.

## Quick Start

- Verified environment: `WSL2 + Miniconda`
- Python: `3.10`
- GPU target: `GTX 1080 Ti 11GB`
- Short-run training config: `configs/train/qlora_short_run.yaml`

```bash
conda activate smolvlm-docvqa-exp
bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml
```

## Experiments and Paper

- Baseline notes: [experiments/baseline/README.md](experiments/baseline/README.md)
- QLoRA notes: [experiments/qlora/README.md](experiments/qlora/README.md)
- Paper assets: [paper/cvpr_template/](paper/cvpr_template/)
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task6_repo_presentation.py' -v"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add README.md tests/test_task6_repo_presentation.py
git commit -m "docs: refresh github landing readme"
```

### Task 2: Strengthen Public-Repo Ignore Rules

**Files:**
- Modify: `.gitignore`
- Modify: `tests/test_task6_repo_presentation.py`

- [ ] **Step 1: Write the failing test**

Append this test to `tests/test_task6_repo_presentation.py`:

```python
    def test_gitignore_covers_public_repo_risk_paths(self) -> None:
        ignore_rules = GITIGNORE_PATH.read_text(encoding="utf-8")

        expected_rules = [
            ".env",
            ".env.*",
            ".cache/",
            ".huggingface/",
            "huggingface/",
            "*.safetensors",
            "*.bin",
            "*.pt",
            "*.ckpt",
            "*.tar",
            "*.tar.gz",
            "*.zip",
            "*.7z",
            "*.tmp",
            "*.bak",
        ]

        for rule in expected_rules:
            self.assertIn(rule, ignore_rules)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task6_repo_presentation.py' -v"
```

Expected: FAIL because the current `.gitignore` does not yet contain all of the new public-repo protection rules.

- [ ] **Step 3: Write minimal implementation**

Update `.gitignore` so it contains at least these additional rules:

```gitignore
# Secrets and local env
.env
.env.*
*.secret
*.token

# Model and cache directories
.cache/
.huggingface/
huggingface/

# Local model artifacts and archives
*.safetensors
*.bin
*.pt
*.pth
*.ckpt
*.tar
*.tar.gz
*.zip
*.7z

# Temporary files
*.tmp
*.temp
*.bak
```

Keep the existing ignore rules for Python caches, LaTeX outputs, local worktrees, and `outputs/` directories.

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task6_repo_presentation.py' -v"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add .gitignore tests/test_task6_repo_presentation.py
git commit -m "chore: harden public repo ignore rules"
```

### Task 3: Final Verification and Publish

**Files:**
- Modify: `README.md`
- Modify: `.gitignore`
- Modify: `tests/test_task6_repo_presentation.py`

- [ ] **Step 1: Run the targeted verification suite**

Run:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "source /root/miniconda3/etc/profile.d/conda.sh && conda activate smolvlm-docvqa-exp && cd /mnt/f/学习/master/自然语言处理/smolvlm-docvqa-reproduction && python -m unittest discover -s tests -p 'test_task6_repo_presentation.py' -v && python -m unittest discover -s tests -p 'test_task4_scaffold.py' -v && python -m unittest discover -s tests -p 'test_task3_baseline_workflow.py' -v && python -m unittest discover -s tests -p 'test_task5_workflow.py' -v"
```

Expected: PASS

- [ ] **Step 2: Confirm only intended files changed**

Run:

```bash
git status --short
```

Expected: only `README.md`, `.gitignore`, and `tests/test_task6_repo_presentation.py` are modified before the final commit.

- [ ] **Step 3: Commit**

```bash
git add README.md .gitignore tests/test_task6_repo_presentation.py
git commit -m "docs: polish public github presentation"
```
