# E1-v2-v5 quantile-rearrangement amendment

Status: **FROZEN — NOT EXECUTED**.

This separately versioned amendment resolves the v4 D2 quantile-crossing failure without observing failed-run predictions or metrics. The parent v4 runner, schema, protocol, and partial cache remain historical evidence and are not modified.

## Frozen correction

For every prediction point, v5 requires finite raw q10, q50, and q90 values, sorts their three-value multiset in ascending order, and assigns the ordered values to adjusted q10, q50, and q90. The adjusted postcondition is `q10 <= q50 <= q90`.

The correction is label-independent and is applied before D2 interval checks and before D3/D4 residual calculations. It does not drop candidates. Raw crossing diagnostics and raw/adjusted prediction hashes are descriptive evidence only and cannot affect gates, family ranking, tie-breaking, or global-primary selection.

## Scientific identity

The training search space, feature schema, train/calibration partitions, seeds, compute budget, gates, and selection rules are unchanged. The detector-evaluation and complete candidate-program identities are new because monotone rearrangement changes D2-D4 evaluation semantics.

| Family | Candidates |
|---|---:|
| D0 | 98 |
| D1 | 54 |
| D2 | 36 |
| D3 | 144 |
| D4 | 360 |
| D5 | 12 |
| Total | 704 |

The model matrix remains twelve LightGBM configurations with q10/q50/q90, totaling 36 models.

## V4 model provenance

The failed v4 run identity is `8a02d1cdb00a4bb8b9bdca86adbb831d575a1236aed70fec8fa0b3bdc185c99f`. Eleven complete bundles (33 model files) may be imported only after exact configuration, source-run, file-set, completion, SHA-256, environment, and deserialization checks. Valid imports are copied byte-for-byte into the ignored v5 namespace and bind both source and destination hashes. V4 metrics, predictions, selections, and evaluation artifacts are never reusable.

No model was copied or fit while preparing this amendment. No candidate metric or crossing statistic was calculated.

## Atomic publication

Future execution writes models and evidence first, validates all bound identities and hashes, and publishes the immutable candidate lock last through atomic replacement. A validation failure or interruption cannot publish a completed lock.

## Authorization boundary

The nine-fault validation-constructor defect remains unresolved and separately versioned. This amendment and any future candidate execution do not authorize validation construction. Validation, E10, and E11 were not accessed.
