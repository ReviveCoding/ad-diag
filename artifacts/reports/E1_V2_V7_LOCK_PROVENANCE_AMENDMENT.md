# E1-v2-v7 candidate-lock provenance amendment

This amendment changes no detector, data split, feature, seed, grid, acceptance gate, or selection rule. It does not execute candidates. Failed v6 evidence remains calibration-only evidence with no published lock.

## Exact v6 mismatch

The closed v6 schema allowed and required the same 45 top-level fields. The v4 base builder produced 30 fields, including `parent_v3`. The v6 runtime inherited those fields and added v6-specific fields plus `parent_v5`. The union contained 44 of the 45 required fields: `parent_v4` was absent. There were no unexpected top-level fields, but the provenance representation was ambiguous because three historical aliases were intended to coexist without a canonical graph.

The failed payload therefore could not validate. The validator failed before `candidate_lock.json` publication, as required.

## Corrected provenance graph

The v7 lock has one `provenance` object with exactly five explicit nodes: `v3`, `v4`, `failed_v5`, `failed_v6`, and `v7`. No top-level `parent_vN` alias is permitted. Each node has one versioned identity and explicit commit/protocol/runner/runtime/schema/inventory bindings where applicable.

The canonical top-level field set is defined in `e1_v2_candidate_v7.py`; the schema properties, schema required list, and runtime payload are independently required to equal it exactly.

## Failed-v6 reuse

The failed-v6 cache is immutable. Its deterministic inventory contains 54 files, 12 model manifests, and 36 model files and hashes to `b44b492c5c40551faa063567900a2bdb100253be8133502c621840e65bfc084d`.

Future authorized v7 execution may atomically copy validated model and evidence components byte-for-byte. The run-completion state, executor log, and nonexistent v6 lock are not reusable. A missing or invalid component is recomputed only under the unchanged frozen program; it cannot trigger retuning or selective candidate changes. The v7 lock is published last.

Validation, E10, and E11 remain inaccessible and were not accessed by this amendment.
