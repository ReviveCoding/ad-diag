#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
clean_venv="build/clean-torch-cu128-venv"
python3 -m venv "$clean_venv"
"$clean_venv/bin/python" -m pip install --disable-pip-version-check -r requirements-cu128.txt
"$clean_venv/bin/python" - <<'PY' > artifacts/manifests/clean_torch_install.json
import json
import torch

value = torch.arange(4, device="cuda").square().sum().item()
assert torch.__version__ == "2.7.1+cu128"
assert torch.version.cuda == "12.8"
assert torch.cuda.is_available()
print(json.dumps({
    "status": "PASS",
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "device": torch.cuda.get_device_name(0),
    "tensor_result": value,
    "package_source": "https://download.pytorch.org/whl/cu128",
}, indent=2))
PY
