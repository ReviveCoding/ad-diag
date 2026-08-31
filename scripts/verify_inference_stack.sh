#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
export CUDA_HOME=/usr/local/cuda-12.8
.venv/bin/python - <<'PY' > artifacts/manifests/inference_stack_runtime.json
import json
import accelerate
import huggingface_hub
import sentence_transformers
import torch
import transformers

print(json.dumps({
    "accelerate": accelerate.__version__,
    "huggingface_hub": huggingface_hub.__version__,
    "sentence_transformers": sentence_transformers.__version__,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.cuda.is_available(),
}, indent=2))
PY
.venv/bin/pip check > artifacts/manifests/pip_check.txt
cat artifacts/manifests/inference_stack_runtime.json
cat artifacts/manifests/pip_check.txt
