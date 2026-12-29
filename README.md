# AD-DIAG

Offline, public-data-calibrated semi-synthetic advertising delivery diagnostic and recovery benchmark. It is not production telemetry, production advertiser evidence, or a claim of real-world lift.

## What the development tests showed

An eight-feature logistic model with probability calibration estimates whether the diagnosis is correct before review. All six E6 critic checks passed on development data, but C5 trailed B2 at the primary review capacity. The frozen D0 detector missed seven of eight required E1-v3 validation gates. [Development audit](artifacts/reports/E0_E9_TERMINAL_AUDIT_20260907.md)

The [locked E10 metric](artifacts/locked/FINAL_METRICS.json) remains unmeasured.

## Running the benchmark

Run from WSL2/Linux CUDA:

```bash
AD_DIAG_RUN_MODE=full .venv/bin/ad-diag run-all --profile full
```

`full` runs E0--E9 and pre-final preflight only. E10 is only authorized in `locked` mode.

## WSL2 CUDA bootstrap requirements

GPU qualification is supported only through WSL2/Linux CUDA. Install
`torch==2.7.1+cu128` using `requirements-cu128.txt`, which explicitly adds the
official PyTorch CUDA 12.8 wheel index; the default PyPI index alone is not a
reproducible source for the local-version build.

Core LightGBM evidence requires LightGBM 4.7.0 built from source with
`USE_CUDA=ON`, CUDA Toolkit 12.8 at `/usr/local/cuda-12.8`, and NCCL
2.26.2+cuda12.8. A generic PyPI LightGBM wheel is not acceptable. Every core
training invocation must set `device_type="cuda"`; validation fails rather than
falling back to CPU. The clean Torch check is `scripts/verify_clean_torch_install.sh`.

## Pretrained weights and inference

The E6 critic estimates the probability that a diagnosis is correct before an incident is sent for review. The download contains the eight-feature logistic model and its fitted probability calibrator.

[Download the weights](https://github.com/ReviveCoding/ad-diag/releases/tag/critic-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](infer_critic.py)
