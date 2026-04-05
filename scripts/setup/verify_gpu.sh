#!/usr/bin/env bash
set -euo pipefail

conda run -n smolvlm-docvqa python -c "import torch, sys; ok = torch.cuda.is_available(); print(ok); print(torch.cuda.get_device_name(0) if ok else 'no-gpu'); sys.exit(0 if ok else 1)"
