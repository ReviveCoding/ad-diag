#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
export CUDA_HOME=/usr/local/cuda-12.8
export AD_DIAG_RUN_MODE=full
export AD_DIAG_ACCELERATOR=gpu
export HF_HOME="$PWD/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$PWD/.cache/huggingface/hub"
export TRANSFORMERS_CACHE="$PWD/.cache/huggingface/transformers"
export XDG_CACHE_HOME="$PWD/.cache"
export TORCH_HOME="$PWD/.cache/torch"

mkdir -p artifacts/logs
export PYTHONPATH="/mnt/c/Users/bjw-0/Downloads/ad-diag/src${PYTHONPATH:+:$PYTHONPATH}"
/mnt/c/Users/bjw-0/Downloads/ad-diag/.venv/bin/python -m ad_diag.cli "$@" > artifacts/logs/last_command.log 2>&1
