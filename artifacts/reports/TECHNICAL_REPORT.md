# Technical report

Scope: offline, Criteo-and-BAT-calibrated semi-synthetic advertising benchmark. The verified Criteo archive and BAT revision are recorded in the data lock.

Safe baseline checkpoint: `2349639fa67e25f3b8710fabd53c11cbb715223c`.

Post-update recovery checkpoint: `d2f6996a51399f0efdd9be0162f93381bd16989b`.

Report-build Git HEAD: `1a5f6aa507ef238f5c9c632c447b916a12bcf87c`.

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

The requirement matrix under `artifacts/reports/E0_E9_REQUIREMENT_MATRIX.md` records every acceptance decision. This Full-mode report reads only E0-E9 evidence. Metrics are sourced from each experiment result JSON.

## E0/E1 remediation from checkpoint 1a5f6aa507ef238f5c9c632c447b916a12bcf87c

The fixed E0 anchor gates are KS <= 0.25 and median-quantile relative error <= 0.25. Before remediation, Criteo campaign volume measured KS 0.602 and q50 error 0.343859; BAT budget measured KS 0.814 and q50 error 23.1592; BAT pacing measured KS 1.0 and q50 error 0.937857. BAT price already passed at KS 0.082 and q50 error 0.00262. The responsible evidence was `artifacts/experiments/E0/result.json`, derived from the normal-twin manifest and Criteo/BAT anchor artifacts.

The failures came from mismatched comparison semantics and a simulator accounting defect: cumulative target spend was compared with campaign budget, pacing was measured against the wrong horizon quantity, Criteo volume was inflated by an arbitrary supply multiplier/floor, and interval-level spend caps independently consumed the same opening campaign balance. E0 v4 now caps the aggregate campaign spend before allocating interval spend and compares like-for-like campaign quantities. The 1,344,000-row twin is COMPLETE at SHA-256 `6caf05354f62df4f203f8e2d92f7f03f981af73cc8485720b2cc7eb94147b1be`. Final failing-anchor measurements are now: Criteo volume KS 0.010/q50 0.003997, BAT budget KS 0.018/q50 approximately 0, BAT pacing KS 0.012/q50 0, and BAT price KS 0.086/q50 0.002723. Every E0 acceptance item passes.

The fixed E1 gates are event recall >= 0.90, false alarms <= 0.25 per campaign-day, and median delay <= 96 intervals. The initial measured candidates were D0 recall 1.00/false alarms 44.13, D1 0/0, D2 0.34/2.836, D3 1.00/3.578, D4 0.02/0.00562, and D5 1.00/85.36. The root causes included counting every flagged interval as a separate false alarm, permitting an already-active pre-onset flag to masquerade as a detection, noisy single-interval D0 residuals, and an EWMA state that accumulated opposite-direction history.

E1 v5 counts false-to-true alarm events, requires a post-onset alarm onset, calibrates a causal trailing seasonal D0 residual only on 50 campaign-disjoint calibration campaigns, and uses a reset-to-zero one-sided D4 EWMA calibrated on the same non-dev split. The frozen D0 calibration setting (ratio 0.65, window 96, two-interval debounce) passed calibration at recall 0.92, false alarms 0.1771/day, and median delay 43, but generalized to dev at recall 0.86, false alarms 0.1771/day, and median delay 42. Corrected D4 measured dev recall 0.36 and false alarms 0.2417/day. No D0-D5 candidate met both fixed constraints, so E1 remains ITERATE and the safest measured fallback is D5. The complete trajectory artifact SHA-256 is `19bb7245504fe9f3c010e443daa89de27803e6a292bb7ff60dc2b6549f2e42f3`; full calibration candidates are retained outside Git at SHA-256 `d5f9608a6cc70aad6f4bf749be178339f6aab3cfcd56cff508596d77a22eea1f` and referenced by the compact manifest.

All LightGBM q10/q50/q90 models used `device_type="cuda"`, `gpu_device_id=0`, `num_gpu=1`, and four threads. Runtime evidence records LightGBM 4.7.0, PyTorch 2.7.1+cu128, CUDA 12.8, and `NVIDIA GeForce RTX 4090 Laptop GPU`; saved boosters retain CUDA/device-0 metadata. Observed peak allocation was 332 MiB at 69 C with one GPU process.

Verification after remediation: 33 focused tests passed; Ruff format/lint passed across `src` and `tests`; mypy passed across 37 source files; evidence verification passed; the guarded Full-mode E0-E9 preflight returned HOLD with E1 as the sole incomplete stage. No final-split evidence was used for calibration or selection.
