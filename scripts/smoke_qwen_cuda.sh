#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
export CUDA_HOME=/usr/local/cuda-12.8
export HF_HOME="$PWD/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$PWD/.cache/huggingface/hub"

.venv/bin/python - <<'PY' > artifacts/manifests/qwen_smoke.json
import json
from pathlib import Path
from ad_diag.agents import LocalQwen

path = str(Path.cwd() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c")
model = LocalQwen(path, "1cfa9a7208912126459214e8b04321603b3df60c")
text, tokens, latency = model.generate("Return JSON exactly: {\"causes\":[]}", 20260831, 24)
print(json.dumps({"status":"PASS", "tokens":tokens, "latency_ms":latency, "text":text}, indent=2))
PY

cat artifacts/manifests/qwen_smoke.json
