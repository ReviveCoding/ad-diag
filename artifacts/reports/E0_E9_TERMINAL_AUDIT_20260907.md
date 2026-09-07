# AD-DIAG E0-E9 terminal audit — 2026-09-07

## Scope and terminal decision

This report covers only the permitted E0-E9 sequence. E10 and E11 were not
accessed. E1-v3 completed its one authorized validation evaluation at frozen
commit `48f0128b0a469bd2924bab6a43872bd105a2546d`. Its immutable result and
three-ledger chain verify with `validation_access_count=1`.

E1-v3 is **FAIL** because the frozen primary D0 candidate failed seven of its
eight mandatory gates. This is a scientific result, not an invalid run. No
post-validation fitting, tuning, threshold change, candidate ranking,
selection, amendment, or rerun occurred. E1-v2 remains immutable historical
**ITERATE**.

## E1-v3 immutable identities

| Artifact or identity | SHA-256 / value |
|---|---|
| Population identity | `4edb7414e6187ab0a536814b294d4d635b29d8940e9af66df78bd18694dc952c` |
| Aggregate inventory identity | `3b0f22763b80a5d5cb94a39d4fac4975b29ba7ee8db5ace5675d7aec6d0afcce` |
| Allocation identity | `329251afaa2c8b8c8001a98a47f22e73ae7d90f9161c3c1922bbbc9c8182b8ca` |
| Population manifest | `999ec1287ea71e68947b70bb4669c07b343f59d098a46918237eee7ecdb0544e` |
| Candidate lock | `01b6d9461899e52be2b7fa4c0345e3c6d9f7d6628b434514abe3c1f1e5df45bd` |
| One-shot claim | `7e6fb06d2a89ed35391048ee9bcd24af7ac738d44b859c316a731b0681269891` |
| Accessed ledger | `78083c157abdc83c72d833129ff2f1be0351ba4d467b9fbd42a19395d2fe0ee6` |
| Complete ledger | `f20272b00b3e77145aa051da06e5cdb4a0971105447a778219f209eac43539c8` |
| Result | `b97f1bbaa9613f4ed0d4cf53a729332aefc028bd0d5743f097c1d851ee3ba9fa` |
| Run identity | `c7b2d1f679908c81bfe0d3d676c64ed1913b2d45a2a87fa2e9236f0d1d326c28` |

The selected family is D0, candidate
`ce503ff2b3eaf38028a64f00928c0022d161edd7c6f61c0061662204075f2c7f`.
The population contains 270 campaigns, 180 incidents, 725,760 rows, and
527,040 clean detector-evaluable intervals (5,490 campaign-days).

## D0-D5 point metrics and intervals

All delays are 15-minute intervals. Bracketed recall, macro-recall, and false
alarm values are frozen 95% campaign-cluster bootstrap intervals. Null detected
delay means that no incident was detected. The canonical result JSON contains
the complete cause-specific and severity-specific point estimates and all
bootstrap outputs.

| Family | Detected / 180 | Micro recall [95%] | Macro recall [95%] | Min cause | Min severity | False alarms / day [95%] | Detected delay mean / median / p95 | Censored delay mean / median / p95 | p95 latency ms |
|---|---:|---|---|---:|---:|---|---|---|---:|
| D0 | 124 | 0.688889 [0.619792, 0.754288] | 0.688889 [0.646993, 0.726899] | 0.000000 | 0.444444 | 0.952277 [0.842261, 1.069951] | 23.306 / 18 / 66.7 | 45.922 / 31.5 / 96 | 0.309 |
| D1 | 0 | 0 [0, 0] | 0 [0, 0] | 0 | 0 | 0 [0, 0] | null / null / null | 96 / 96 / 96 | 52.982 |
| D2 | 14 | 0.077778 [0.040000, 0.118644] | 0.077778 [0.042408, 0.116598] | 0 | 0 | 0.084517 [0.067431, 0.105216] | 55.429 / 64.5 / 90.75 | 92.844 / 96 / 96 | 0.299 |
| D3 | 3 | 0.016667 [0, 0.038257] | 0.016667 [0, 0.038241] | 0 | 0 | 0.015301 [0.006903, 0.026412] | 24.333 / 25 / 37.6 | 94.806 / 96 / 96 | 0.602 |
| D4 | 0 | 0 [0, 0] | 0 [0, 0] | 0 | 0 | 0 [0, 0] | null / null / null | 96 / 96 / 96 | 0.575 |
| D5 | 4 | 0.022222 [0.005291, 0.044780] | 0.022222 [0.004274, 0.045207] | 0 | 0 | 0.017851 [0.010568, 0.026905] | 30 / 23 / 67.7 | 94.533 / 96 / 96 | 928.817 |

False-alarm counts are D0 5,228; D1 0; D2 464; D3 84; D4 0; D5 98.
The immutable result at `artifacts/experiments/E1_v3/result.json` is the
authoritative complete metric record, including each family’s nine
cause-specific recalls, twenty severity-specific recalls, and every associated
bootstrap interval.

## Every E1-v3 gate outcome

| Gate | Threshold | D0 | D1 | D2 | D3 | D4 | D5 |
|---|---:|---|---|---|---|---|---|
| Event recall | >= 0.90 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| False alarms / clean campaign-day | <= 0.25 | FAIL | PASS | PASS | PASS | PASS | PASS |
| Median detected delay | <= 96 | PASS | FAIL | PASS | PASS | FAIL | PASS |
| Nine-cause macro recall | >= 0.85 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| Minimum cause recall | >= 0.70 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| Minimum severity recall | >= 0.70 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| Recall bootstrap lower 95% | >= 0.80 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| False-alarm-rate upper 95% | <= 0.35 | FAIL | PASS | PASS | PASS | PASS | PASS |
| All mandatory gates | all eight | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |

Only D0 controls the confirmatory disposition; D1-D5 are frozen descriptive
baselines. D0 fails because its recall is too low and its false-alarm rate too
high, with complete failures for BUDGET_EXHAUSTION and
TELEMETRY_CORRUPTION (cause recall 0 for each).

## Final E0-E9 status matrix

| Stage | Terminal status | Re-audit conclusion |
|---|---|---|
| E0 | PASS | Public anchors, 1.344M-row twin, split isolation, distribution metrics, and all eight recorded acceptance checks verify. |
| E1 | FAIL | E1-v3 validly completed but D0 failed seven mandatory gates. E1-v2 remains historical ITERATE. |
| E2 | PASS | R0-R3, calibration/policy isolation, CUDA locks, complete metrics, and all six recorded acceptance checks verify. |
| E3 | PASS | Frozen B2 and every required challenge slice, independent injection, unseen-pair proof, and all five checks verify. |
| E4 | PASS | B3/B4 structured outputs and tool traces under equal budgets verify; weak measured accuracy remains disclosed. |
| E5 | PASS | B4/C5, Isolation Forest, Mahalanobis ablation, lineage, policy-only routing, and all six checks verify. |
| E6 | PASS | Disjoint critic data, strict allowlist, shuffle/leave-one-out ablations, equal review stream, and all six checks verify; C5 loses to B2 at the primary capacity. |
| E7 | PASS | RAG0-RAG4, CUDA embedding identity, retrieval/downstream metrics, and zero temporal leaks verify; retrieval degradation remains disclosed. |
| E8 | PASS | Four chronological lifecycle simulations, static/append/governed comparisons, frozen policy, and all four checks verify. |
| E9 | PASS | B0-B4/C5 paired replay, safety, abstention protection, equal B2/C5 review, paired intervals, and all six checks verify; C5 loses to B2 overall. |

PASS denotes completion of the stage’s frozen contract, not superiority. The
original E0-E9 result hashes remain those in the 2026-09-06 consolidated
report; no historical result was rewritten.

## Evidence integrity and limitations

The committed Full-mode preflight returns HOLD because its historical E1 result
is ITERATE. The global evidence verifier also returns HOLD with zero missing
artifacts, zero empty PASS artifacts, and one preserved legacy mismatch:
`E1:src/ad_diag/detectors.py`. The historical E1 snapshot is intentionally not
rebound to the later detector implementation. E1-v2 and E1-v3 have separate,
authenticated terminal evidence.

All results are offline, public-data-calibrated, semi-synthetic development
evidence. They do not establish production advertiser lift, real revenue
impact, commercial deployment, universal detector superiority, or causal
real-world recovery. E10 and E11 remain outside scope and were not accessed.
