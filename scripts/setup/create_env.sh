#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="smolvlm-docvqa"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Updating existing Conda environment '$ENV_NAME'"
  conda env update -f environment.yml
else
  echo "Creating Conda environment '$ENV_NAME'"
  conda env create -f environment.yml
fi

conda run -n "$ENV_NAME" python -c "import torch; print(torch.__version__)"
