# E1-v2 family calibration audit

This report describes the immutable 908-candidate calibration artifact. Calibration is model-selection evidence, not generalization evidence. D2–D5 values below are retained as historical diagnostics but are invalid acceptance evidence because of the implementation findings in `E1_V2_DETECTOR_IMPLEMENTATION_AUDIT.md`.

| Family | Candidates | Eligible | Recall failures | False-alarm failures | Delay failures | Best recall | Lowest false alarms/day | Lowest median delay | Historical within-family selection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| D0 | 98 | 3 | 61 | 95 | 0 | 1.00 | 0.123679 | 3 | `9ddd9d03…` |
| D1 | 54 | 0 | 54 | 1 | 34 | 0.18 | 0.000000 | 66 | `329235a0…` |
| D2 | 108 | 0 | 108 | 51 | 25 | 0.36 | 0.000000 | 3 | `6d39d471…` |
| D3 | 144 | 0 | 138 | 120 | 0 | 0.98 | 0.005622 | 7 | `aa0380ea…` |
| D4 | 360 | 0 | 360 | 64 | 213 | 0.54 | 0.000000 | 12 | `beb893b9…` |
| D5 | 144 | 0 | 144 | 0 | 66 | 0.18 | 0.053407 | 1 | `345e4d26…` |

The unchanged gates are recall ≥ 0.90, false alarms per campaign-day ≤ 0.25, and median delay ≤ 96. Deterministic replay reproduces D0 candidate `9ddd9d03b35d18eae36db79e48cb1a0ea02ea19df37a98c8fe1aada13466136a` globally and the six within-family identities recorded in the machine-readable audit.

The machine-readable audit contains every Pareto-front identity and extrema. Recall/false-alarm, recall/delay, and compute/performance tradeoffs can be reconstructed from the hash-bound candidate rows. Candidate density is 908 unique complete rows with no duplicates; only three D0 rows pass all gates.

Per-case fault-family, severity, archetype, catastrophic-delay, resource-memory, seed-stability, and rank-resampling analyses are explicitly `NOT_MEASURED`: the immutable aggregate artifact does not contain the necessary observations. Inventing them or rerunning an invalidated tournament would violate the decision barrier. The v3 runner records the missing per-case evidence for a separately authorized future run.
