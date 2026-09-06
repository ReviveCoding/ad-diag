# E1-v3 prospective preregistration

E1-v3 is frozen before fitting under protocol
`ad-diag-e1-v3-preregistration-v1`. Its protocol SHA-256 is
`e6341c263df366bfcea99e3f4664905053145a29484dd2803436bf964b159c80`.
The parent lifecycle commit is
`f8873d1e7fd0a5dcf0e79cf2f5ae2bf5803f6ffc`.

The only empirical design inputs are the immutable normal-twin train and
calibration partitions. E1-v2 validation aggregates, slices, trajectories,
predictions, and individual errors were prohibited design inputs. No E1-v3
validation population exists at this boundary and no validation or final
partition is permitted in the candidate reader.

The finite tournament contains 20 candidates across D0-D7. D0-D5 remain
explicit baselines. D6 is a scaled quantile prediction-interval family and D7
is a four-component score-fusion family. The quantile, CUSUM, and EWMA families
use one frozen q10/q50/q90 LightGBM configuration. All families, including
failed and ineligible families, must receive a terminal representative record.

The train/calibration gates preserve the public E1 operational targets and add
prospectively fixed uncertainty constraints. Family and primary selection use
noncompensatory eligibility followed by median delay, mean delay, false alarms,
p95 latency, and canonical identity. If no candidate is eligible, the safest
fallback is retained and labeled ineligible.

LightGBM candidates require source-built LightGBM 4.7.0, native library
SHA-256 `301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`,
`device_type=cuda`, `gpu_device_id=0`, `num_gpu=1`, and the NVIDIA GeForce RTX
4090 Laptop GPU. The runner fails closed on any identity or fallback mismatch.

The future one-shot population is frozen at 270 new campaigns: 180 fault
campaigns covering the exact 9-by-20 cause/severity Cartesian product and 90
clean campaigns. It uses namespace `AD_DIAG_E1_V3_VALIDATION_20260906`, is
campaign-disjoint and temporally isolated, and prohibits reuse of E1-v2 seeds,
campaign identities, or record contents.
