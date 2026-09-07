# E1-v3 train/calibration tournament

The finite preregistered program completed at preregistration commit
`e5ff8d2d916b0d35271a75f58aa6f10991304f4c`. All 20 candidates produced
complete records; no validation or final partition was accessed.

- Protocol SHA-256: `e6341c263df366bfcea99e3f4664905053145a29484dd2803436bf964b159c80`
- Candidate lock SHA-256: `01b6d9461899e52be2b7fa4c0345e3c6d9f7d6628b434514abe3c1f1e5df45bd`
- Candidate metrics SHA-256: `9d03dd52e95941e42575dd8d449484b9a7f6ae6a9571b95466530e339cd40dff`
- Backend: source-built LightGBM 4.7.0, CUDA device 0, NVIDIA GeForce RTX 4090 Laptop GPU
- Native library SHA-256: `301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`

No family met every noncompensatory eligibility gate. This is preserved as a
negative calibration result; no gate was weakened. D0 is the frozen primary
fallback because the preregistered fallback rule first maximizes recall.

| Family | Eligible | Recall | False alarms/day | Median delay | Recall lower 95% | FA upper 95% | Minimum severity recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| D0 | no | 0.84 | 1.7484 | 9.5 | 0.7149 | 1.8913 | 0.7917 |
| D1 | no | 0.00 | 0.0000 | n/a | 0.0000 | 0.0109 | 0.0000 |
| D2 | no | 0.22 | 1.0962 | 37.0 | 0.1275 | 1.2106 | 0.1250 |
| D3 | no | 0.28 | 0.1209 | 35.0 | 0.1747 | 0.1628 | 0.1923 |
| D4 | no | 0.00 | 0.0000 | n/a | 0.0000 | 0.0109 | 0.0000 |
| D5 | no | 0.46 | 0.9782 | 17.0 | 0.3297 | 1.0865 | 0.3077 |
| D6 | no | 0.22 | 1.0962 | 37.0 | 0.1275 | 1.2106 | 0.1250 |
| D7 | no | 0.14 | 0.0450 | 37.0 | 0.0695 | 0.0731 | 0.1250 |

The ignored cache contains the immutable lock, all candidate records, and
three q10/q50/q90 model artifacts. The lock binds every artifact hash, every
family representative (including ineligible representatives), the primary
fallback, input partitions, seeds, thresholds, selection rule, and backend.
