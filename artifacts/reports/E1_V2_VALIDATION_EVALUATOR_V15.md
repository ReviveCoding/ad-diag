# E1-v2 v15 one-shot evaluator amendment

## Scope and status

This amendment implements the production-capable evaluator but does not execute it. No validation
record was opened, streamed, previewed, or evaluated while v15 was authored or tested. No
production one-shot ledger or E1-v2 result was created. E10 and E11 were not accessed.

Candidate selection and calibration, the v10/v10.1 validation semantics, and the v14 validation
population all precede this evaluator amendment. The evaluator does not alter any candidate,
threshold, gate, model, feature, population record, or scientific rule.

## Frozen evaluation interpretation

The v9 lock supplies exactly one immutable representative for each D0-D5 family. The D0 candidate
`9ddd9d03b35d18eae36db79e48cb1a0ea02ea19df37a98c8fe1aada13466136a`
is the sole confirmatory primary. D1-D5 and the corresponding D0 row are descriptive analyses and
cannot replace the primary or change PASS/ITERATE.

For every family, incident recall is the number of detected incidents divided by all 120 incidents.
Macro recall is the unweighted mean of the nine cause-specific recalls. Cause and severity slices
retain all assigned incidents. False alarms are qualifying alarm onsets in detector-evaluable clean
pre-onset intervals and restored post-fault intervals; the 96 fault intervals are excluded, and the
denominator is clean intervals divided by 96. Detection delay is the first qualifying alarm in the
96-interval incident window minus causal onset. Undetected incidents retain `detected=false`, have
no detected delay, and use 96 only in censored-delay summaries.

The fixed gates are micro incident recall >= 0.90, false alarms per clean campaign-day <= 0.25, and
median detected delay <= 96 intervals. If no incident is detected, the delay gate uses the frozen
96-interval censoring value while the recall gate necessarily fails. PASS means that the locked D0
representative passes every gate; all other outcomes are ITERATE.

The evaluator computes 2,000 campaign-cluster bootstrap replicates using the frozen Philox stream,
sampling 120 campaigns with replacement and using NumPy's linear 2.5th and 97.5th percentiles.
Intervals cover micro and macro recall, every cause and severity recall slice, false alarms per clean
campaign-day, and detected and censored delay means and medians.

## LightGBM and CUDA interpretation

The v9 quantile models must remain the exact CUDA-trained artifacts: LightGBM 4.7.0, source-built
native-library SHA-256
`301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`,
`device_type=cuda`, device 0, and one GPU. Production preflight also requires the NVIDIA GeForce RTX
4090 Laptop GPU, CUDA 12.8, and NCCL 2.26.2.

Prediction is reported honestly as `cpu_native_tree_traversal`. LightGBM documents `device_type` as
the device for tree learning, describes its CUDA implementation as moving training to GPUs, and
exposes no prediction-device selector in its prediction parameters. The evaluator therefore does
not claim CUDA prediction. See the official [LightGBM 4.7.0 parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
and [installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html).

## Access and atomicity

All completion-manifest, candidate-lock, model, feature, threshold, library, and backend identities
are checked before validation access. An exclusive durable ledger claim is then created with
create-if-absent semantics. Any existing claim or terminal/access record refuses execution. A
durable `ACCESS_CLAIMED` sibling is published immediately before the first population-file open.
Failure or interruption after the claim consumes the authorization permanently.

The population is streamed campaign-by-campaign in bounded memory. Its canonical bytes, logical
population hash, physical file hash, row count, campaign count, allocation, record schema, and
campaign invariants are checked in the same authorized pass that produces detector outcomes. The
result is schema-validated, reread, and atomically replaced into its fixed path. The immutable
`COMPLETE` terminal ledger is published only after the on-disk result hash is known.

The production command requires the frozen commit and every v15 source/schema identity as explicit
arguments plus both `--execute` and `--acknowledge-one-shot`. It has no arbitrary production-root
option and exposes no fitting, tuning, calibration, ranking, selection, E10, or E11 operation.

## Amendment verification record

The v15 verification workflow covers contract/schema validation, locked representative and
36-model identity checks, metric denominators and edge cases, deterministic bootstrap,
pointwise quantile rearrangement, claim-before-read ordering, concurrent/replay refusal, atomic
publication, pre-access mismatch failure, source and installed CLI behavior, static analysis,
package build/install, payload-size audit, and secret scan. All fixtures that exercise evaluation
are synthetic and live under test temporary directories.

The focused v15 suite passed 17 tests. The complete repository suite passed 425 tests with the
three frozen pre-production-only population-absence assertions deselected; an unfiltered run
produced the same 425 passes and only those three expected post-publication failures. Ruff format
and lint passed, mypy reported no issues in 64 source files, and every v15 schema passed Draft
2020-12 validation. The wheel built successfully, installed with dependencies in an isolated
environment, passed `pip check`, exposed both installed CLI commands, and preserved byte identity
for the installed runner and runtime. The final wheel SHA-256 was
`1c6541089e8343cba94afc34bc8f123a52d5ec53a02e2b3cbcd58a27d99466ea`.
The largest v15 artifact was the 42,110-byte runtime; no large payload or secret signature was
found.

At freeze time the following production attestations remain true:

- production evaluation executed: false
- validation records accessed by v15: false
- production one-shot ledger created: false
- production result created: false
- production model fits/tuning/recalibrations/reselections: 0
- E10 accessed: false
- E11 accessed: false
