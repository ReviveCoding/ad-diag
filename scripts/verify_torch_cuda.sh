#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
export CUDA_HOME=/usr/local/cuda-12.8
export AD_DIAG_RUN_MODE=full
export AD_DIAG_ACCELERATOR=gpu

.venv/bin/python - <<'PY'
import json
import torch

value = torch.arange(8, device="cuda", dtype=torch.float32)
result = (value.square().sum() + 1).item()
print(json.dumps({
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0),
    "tensor_result": result,
}, indent=2))
PY
