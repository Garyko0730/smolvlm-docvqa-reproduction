# SmolVLM DocVQA Reproduction

> A coursework-oriented, reproducible repository for baseline inference and lightweight QLoRA fine-tuning of `SmolVLM-500M-Instruct` on `DocVQA` under `WSL2 + Miniconda`.

[![Chinese](https://img.shields.io/badge/Chinese-%E4%B8%AD%E6%96%87%E8%AF%B4%E6%98%8E-0F766E?style=for-the-badge)](#中文说明)
[![English](https://img.shields.io/badge/English-Overview-1D4ED8?style=for-the-badge)](#english-overview)
[![Quick Start](https://img.shields.io/badge/Quick%20Start-Runbook-CA8A04?style=for-the-badge)](#快速开始)
[![Experiments](https://img.shields.io/badge/Experiments-Logs-7C3AED?style=for-the-badge)](#experiments-and-paper)
[![Paper](https://img.shields.io/badge/Paper-CVPR%20Draft-DC2626?style=for-the-badge)](#experiments-and-paper)

## 中文说明

## 项目简介

本仓库用于课程论文复现项目：围绕 `SmolVLM-500M-Instruct` 在 `DocVQA` 上建立可复现基线，并在单卡 `GTX 1080 Ti 11GB` 条件下验证轻量 QLoRA 微调流程。项目目标是形成可运行、可追踪、可用于论文写作的完整实验链路。

## 研究目标

- 复现 `SmolVLM-500M-Instruct` 在 `DocVQA` 上的基线推理流程
- 建立面向 `WSL2 + Miniconda` 的稳定实验环境
- 完成 `SmolVLM` 的 QLoRA 短程训练验证
- 沉淀可用于图表、结果复核与论文撰写的实验资产

## 当前进展

- 已完成基线推理工作流，当前公开基线结果为 `DocVQA validation[:256]` 上的 `0.6523` exact match
- 已完成真实 `SmolVLM` 路径下的 QLoRA 训练链路验证
- 已完成 `100-step` 短程训练执行与记录沉淀
- 仓库已整理为公开 GitHub 版本，代码、文档、实验入口职责分离清晰

## 快速开始

### 环境

- OS: `WSL2`
- Python: `3.10`
- Environment: `smolvlm-docvqa-exp`
- GPU target: `GTX 1080 Ti 11GB`

### 常用入口

1. 创建并激活环境

```bash
conda env create -f environment.yml
conda activate smolvlm-docvqa-exp
```

2. 运行基线推理

```bash
bash scripts/eval/run_baseline.sh --help
# or
python src/inference/run_baseline.py --help
```

3. 运行 QLoRA 短程训练

```bash
bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml
```

## 仓库结构

- `configs/`: 模型、数据与训练配置
- `data/`: 数据下载与处理中间目录
- `docs/`: 计划、规范、记录与参考资料
- `experiments/`: 基线与微调实验记录
- `notebooks/`: 探索分析与定性观察
- `outputs/`: checkpoint、预测、图表与日志输出
- `paper/`: 论文模板与草稿资产
- `scripts/`: 训练、评测与导出入口
- `src/`: 复用代码

## 实验与论文入口

- 基线实验记录: [experiments/baseline/README.md](experiments/baseline/README.md)
- QLoRA 实验记录: [experiments/qlora/README.md](experiments/qlora/README.md)
- 论文模板目录: [paper/cvpr_template/](paper/cvpr_template/)

## 课程信息

- 项目类型: 课程论文复现与实验项目
- 方向: Document VQA / 轻量多模态微调
- 作者: KoPang

---

## English Overview

This repository is a coursework-focused reproduction project for `SmolVLM-500M-Instruct` on `DocVQA`, emphasizing baseline stability, lightweight QLoRA fine-tuning, and paper-ready experiment records.

## Quick Start

- Verified environment: `WSL2 + Miniconda`
- Python: `3.10`
- GPU target: `GTX 1080 Ti 11GB`
- Training config: `configs/train/qlora_short_run.yaml`

```bash
conda activate smolvlm-docvqa-exp
bash scripts/eval/run_baseline.sh --help
# or
python src/inference/run_baseline.py --help
bash scripts/train/run_qlora.sh --config configs/train/qlora_short_run.yaml
```

## Experiments and Paper

- Baseline notes: [experiments/baseline/README.md](experiments/baseline/README.md)
- QLoRA notes: [experiments/qlora/README.md](experiments/qlora/README.md)
- Paper assets: [paper/cvpr_template/](paper/cvpr_template/)
