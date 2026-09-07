# E1-v3 one-shot evaluation freeze

The production evaluator is frozen before detector-performance access. It is
bound to the immutable E1-v3 preregistration, D0 primary, D0-D5 family
representatives, three CUDA-trained LightGBM models, v3.1 population contract,
published population manifest, record schema, and closed ledger/result schemas.

The one-shot claim is created without replacement and fsynced before an
`ACCESS_CLAIMED` ledger is likewise published. Only then may the first shard be
opened. Any claim makes later invocations fail closed. A failure after access
preserves the claim and writes an immutable failed terminal ledger; there is no
retry or scientific-amendment path after performance access.

Each frozen D0-D5 representative runs unchanged over all 270 campaigns. The
180 fixed fault campaigns provide incident recall and delay; false-alarm
exposure comprises all detector-evaluable intervals outside each fault window
and all detector-evaluable intervals in the 90 clean campaigns. Missed events
are censored at the fixed 96-interval event duration. Two thousand deterministic
campaign-cluster bootstrap replicates use Philox seed 2026090604.

The D0 confirmatory disposition is PASS only when all eight preregistered gates
pass, otherwise FAIL. D1-D5 are descriptive frozen baselines. The evaluator
does not fit, tune, recalibrate, change thresholds, rank candidates, or select a
model. It verifies the exact GPU, CUDA, NCCL, source-built LightGBM library,
model hashes, feature width, and retained CUDA-training metadata before access.
