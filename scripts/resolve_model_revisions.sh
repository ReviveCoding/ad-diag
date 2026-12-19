#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
export HF_HOME="$PWD/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$PWD/.cache/huggingface/hub"

.venv/bin/python - <<'PY' > artifacts/manifests/model_revisions.json
import json
from huggingface_hub import HfApi

api = HfApi()
models = {}
for model_id in ("Qwen/Qwen3-4B", "sentence-transformers/all-MiniLM-L6-v2"):
    info = api.model_info(model_id)
    models[model_id] = {"sha": info.sha, "private": info.private, "gated": info.gated}
print(json.dumps(models, indent=2))
PY

cat artifacts/manifests/model_revisions.json
