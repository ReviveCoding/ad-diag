# E1-v2-v8 production execution-interface amendment

V8 adds the committed production interface missing from v7. It changes no detector, feature, seed, grid, split, metric, acceptance gate, or selection rule.

The production CLI exposes protocol verification, failed-v6 audit, dry-run, execute, and lock verification. Execute accepts only frozen identity arguments; source and destination paths are repository-controlled.

The shared internal execution path validates the complete 54-file failed-v6 inventory, 704 candidate specifications, 35,200 case records, 600 quantile prediction records, 12 model configurations, 36 individual model hashes, frozen inputs, selection replay, and CUDA/LightGBM provenance. It imports 52 permitted non-lock files byte-for-byte. The failed run marker, executor log, and nonexistent historical lock are not imported.

The v8 run identity is deterministic. Every destination is written through a same-directory temporary, flushed, hashed, and atomically replaced. A temporary candidate lock is reconstructed, Draft 2020-12 validated, reread, compared, and atomically published last. The COMPLETE marker follows successful lock publication.

Synthetic tests exercise the same internal function and every specified interruption boundary. No production v8 execution, model fitting, candidate reevaluation, validation access, E10 access, or E11 access occurs while freezing this amendment.

## Frozen behavior

- The canonical provenance graph is `v3 -> v4 -> failed_v5 -> failed_v6 -> v7 -> v8`; ambiguous top-level parent aliases are rejected.
- Production paths are repository-controlled. Arbitrary source, destination, protected-data, or lock paths are not CLI options.
- `execute` requires the exact clean freeze commit plus protocol, runner, runtime, schema, execution-contract, provenance-contract, and reuse-contract hashes.
- An existing imported file is reused only when its SHA-256 matches the failed-v6 inventory. Conflicts fail closed.
- A deterministic run identity is retained across interruption. Imports, temporary locks, published locks, and completion markers are validated independently.
- The complete lock and the Draft 2020-12 schema have identical closed top-level key sets.
- The scientific identities from v6/v7 are unchanged: the detector program, training/search space, feature schema, gates, and family/global selection rules are not amended.

## Verification evidence

Verification on 2026-09-01 completed without executing the production v8 command:

- Focused v8 synthetic suite: 23 passed.
- Complete repository suite: 247 passed.
- Ruff format: 75 files compliant.
- Ruff lint: passed.
- mypy: 50 source files passed.
- Production-shaped synthetic execution: 704 candidates, 35,200 per-case records, 600 prediction records, 12 configurations, 36 model bindings, and 52 byte-identical imports; zero model fits and zero candidate reevaluations.
- Failure injection: all ten frozen boundaries recovered to one deterministic lock and one run identity.
- Failed-v6 production audit: 54-file inventory, 36-model inventory, exact scientific counts, selection replay, campaign isolation, and CUDA/LightGBM provenance passed without materialization.
- Wheel and sdist build: passed.
- Isolated wheel install and `pip check`: passed.
- Source and installed v8 runner SHA-256: byte-identical.
- Source and installed CLI help exposed `execute` and `verify-lock`; their required identity options were present.

Package artifacts were generated only in ignored build storage:

- Wheel SHA-256: `cc153edd77f9f2f62bb66aeac53cc31ce8824951d6a8fe8fb888e146bfdc3c07`
- sdist SHA-256: `22fd7a0b0ff7b21dccbea673d106985308e4e9a3e9cb80ec96a59939b676c492`

## Access and execution attestations

- Production v8 cache and candidate lock: absent.
- Real tournament execution: did not occur.
- Real model fitting or importing: did not occur.
- Real candidate evaluation or metric recomputation: did not occur.
- Protected validation access: false.
- E10 access: false.
- E11 access: false.
