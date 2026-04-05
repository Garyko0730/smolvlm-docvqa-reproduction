#!/usr/bin/env bash
set -euo pipefail

conda env create -f environment.yml || conda env update -f environment.yml
conda run -n smolvlm-docvqa python -c "import torch; print(torch.__version__)"
