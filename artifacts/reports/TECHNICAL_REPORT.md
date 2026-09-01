# Technical report

Scope: offline, Criteo-and-BAT-calibrated semi-synthetic advertising benchmark. The verified Criteo archive and BAT revision are recorded in the data lock.

Verified E0/E1 remediation checkpoint: `9c958e735c5d97fc174de02ce1d3754ab69e19a8`.

Report-build Git HEAD: `9c958e735c5d97fc174de02ce1d3754ab69e19a8`.

| Experiment | Status |
|---|---|
| E0 | PASS |
| E1 | ITERATE |
| E2 | PASS |
| E3 | PASS |
| E4 | PASS |
| E5 | PASS |
| E6 | PASS |
| E7 | PASS |
| E8 | PASS |
| E9 | PASS |

The requirement matrix under `artifacts/reports/E0_E9_REQUIREMENT_MATRIX.md` records every acceptance decision. This Full-mode report reads only E0-E9 evidence. Metrics are sourced from each experiment result JSON. E0 is PASS; E1 remains scientifically ITERATE under the unchanged recall gate; E2-E9 are PASS. Consequently the guarded Full-mode decision remains HOLD.

Recovery disclosure: a legacy combined split manifest was inadvertently read during the initial dependency audit. No protected incident record, label, result, model output, or cache was opened. The loader was then changed to reject protected or unscoped requests before filesystem access, and all current evidence uses the partitioned non-final cache. No E10 transaction or E11 evaluation was run.

## Verification closure

- Pytest: 74 passed, 0 failed, 0 errors, 0 skipped in 75.635 seconds.
- Ruff format and lint: PASS across 54 checked files.
- mypy: PASS across 38 source files.
- Package build: sdist `d232675d6274f69e6a698abad994e94bda026977704a381b4d3cdab4e948659e`; wheel `517d52498acc306781f4239ee434131f522e544af1544cfa88cd6ea385c637a8`.
- Current-environment reinstall and `pip check`: PASS.
- Source-tree, installed, and isolated clean-wheel code identities: identical.
- PyTorch: `2.7.1+cu128`, CUDA 12.8, `NVIDIA GeForce RTX 4090 Laptop GPU` on `cuda:0`.
- LightGBM: 4.7.0 source-built Linux CUDA; `device_type="cuda"`, `gpu_device_id=0`, `num_gpu=1`; library SHA-256 `301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`.
- Evidence verifier: PASS. Dependency closure: VALID. Guarded Full-mode preflight: HOLD because E1 is ITERATE.
