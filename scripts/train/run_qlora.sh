#!/usr/bin/env bash
set -euo pipefail
python src/training/train_qlora.py "$@"
