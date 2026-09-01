# E1-v2-v6 quantile-trajectory contract amendment

Status: **FROZEN — NOT EXECUTED**.

This separately versioned amendment corrects the frozen v5 producer/consumer shape defect. It preserves the v5 source, protocol, schema, partial run, copied model bundle, log, and all earlier evidence byte-for-byte.

## Diagnosis

The v5 runtime produced a complete one-dimensional NumPy prediction trajectory for each q10, q50, and q90 campaign case. Its consumer passed each `numpy.ndarray` to a `collections.abc.Sequence` guard. NumPy arrays do not satisfy that runtime protocol, so the first D2-D4 evaluation stopped with `TypeError: adjusted q10 must be an array`.

The failure was not evidence that predictions were semantically scalar. V3 and v4 detector behavior, the trajectory feature matrix, and the required 50-case-per-candidate evidence cardinality establish that each D2-D4 input is a full campaign-time trajectory. Wrapping one scalar or flattening an unknown-dimensional value would silently change the detector semantics and is prohibited.

## Canonical v6 representation

V6 converts each raw model prediction to one immutable `tuple[float, ...]` per quantile. The q10, q50, q90, and observed trajectories must all be finite, nonempty, exactly one-dimensional, and equal in length. Scalar, nested, and multidimensional values are rejected.

Pointwise monotone rearrangement remains unchanged. The adjusted postcondition is `q10 <= q50 <= q90`, and the raw three-value multiset is preserved at every time point. Each canonical trajectory binds the model-configuration identity, campaign identity, length, and raw/adjusted hashes. D2-D4 evaluation additionally binds the candidate identity to that canonical case before per-case evidence is returned.

D0, D1, and D5 continue through the original unmodified calibration-case path. They reject the quantile wrapper, preventing the correction from changing non-quantile detector semantics.

## Frozen scientific invariants

The train/calibration partitions, campaign isolation, feature schema, model-training grid, seeds, compute budget, quantile crossing policy, acceptance gates, and family/global selection rules are unchanged. The detector-evaluation and complete candidate-program hashes change because the input representation and identity checks are now explicit.

| Family | Candidates |
|---|---:|
| D0 | 98 |
| D1 | 54 |
| D2 | 36 |
| D3 | 144 |
| D4 | 360 |
| D5 | 12 |
| Total | 704 |

Future execution still produces 35,200 candidate-case records, 600 configuration/campaign prediction records, and 36 quantile-model bindings.

## Failed-v5 provenance

The failed v5 run identity is `f4c1d268c9ce98c3f1de76c3afe4ed33a03015ceae16faf12c8407666625a99e`. Its run marker remains partial/RUNNING, and it contains one copied v4 bundle but no candidate metrics, per-case evidence, crossing evidence, selection, or lock. V6 never treats the v5 partial cache as completed or reusable evaluation evidence.

Future v6 model reuse continues to originate from the independently validated v4 bundles. V6 writes only to its separate ignored namespace and publishes its lock last after every required artifact and identity validates.

## Authorization boundary

No tournament was run, no model was fitted or imported, and CUDA was not initialized while preparing v6. Protected validation was not generated or accessed. E10 and E11 were not accessed. The separately versioned nine-fault validation-constructor defect remains unresolved and this amendment does not authorize validation construction.
