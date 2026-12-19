#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
export HF_HOME="$PWD/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$PWD/.cache/huggingface/hub"
export TRANSFORMERS_CACHE="$PWD/.cache/huggingface/transformers"

.venv/bin/python - <<'PY' > artifacts/manifests/model_downloads.json
import json
from huggingface_hub import snapshot_download

models = {
    "embedding": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "llm": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
}
result = {}
for name, (model_id, revision) in models.items():
    result[name] = {"model_id": model_id, "revision": revision, "path": snapshot_download(model_id, revision=revision)}
print(json.dumps(result, indent=2))
PY

cat artifacts/manifests/model_downloads.json
