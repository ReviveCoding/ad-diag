# Hosted CI boundary

GitHub-hosted CI runs the repository's CPU-safe unit, contract, leakage,
atomicity, interruption, parsing, metric, schema, evidence, and packaging
checks. The explicit exclusions and their reasons live in
`ci/hosted_pytest_profile.json`; the workflow prints every exclusion before
pytest starts.

Hosted CI does **not** download production datasets, reconstruct ignored
artifacts, open the sealed E1-v3 validation population, or invoke a one-shot
evaluator. It also does not access E10 or E11. The hosted runner's CPU
LightGBM and PyTorch wheels are used only to satisfy imports and ordinary
CPU-safe unit tests; they are not scientific backend substitutes and no
CUDA-required test is silently run on CPU. No model is downloaded in CI.

Live accelerator verification remains bound to the committed local evidence:

- WSL2/Linux on an NVIDIA GeForce RTX 4090 Laptop GPU
- PyTorch 2.7.1+cu128 with CUDA 12.8 and NCCL 2.26.2
- source-built LightGBM 4.7.0 using `device_type="cuda"`, `gpu_device_id=0`,
  and `num_gpu=1`

The hosted evidence guard validates the structure and frozen hashes of that
local evidence without claiming that GitHub's runner executed it. E1-v3 stays
an immutable scientific **FAIL** with `validation_access_count=1`.
