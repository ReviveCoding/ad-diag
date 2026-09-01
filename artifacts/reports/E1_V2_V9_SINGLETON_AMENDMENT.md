# E1-v2-v9 advisory-singleton amendment

## Scope

This amendment fixes only the frozen v8 production singleton defect. The v8
process scan treated a `bash -lc` ancestor containing the full execute command
as a competing executor. The observed v8 attempt stopped before import, model
fitting, candidate reevaluation, metric recomputation, or candidate-lock
publication.

V9 replaces command-line substring matching with a nonblocking Linux
`fcntl.flock(LOCK_EX | LOCK_NB)` held for the complete production execution
lifetime. The lock file is a regular, current-UID-owned, single-link object on
the WSL Linux `/tmp` filesystem. Its deterministic name binds the canonical
repository identity and v9 executor identity. `O_NOFOLLOW` is used when the
platform provides it. Symlinks and special objects fail closed. A stale regular
pathname without a held advisory lock does not block execution. The kernel
releases the lock after abrupt process death.

The lock file contains only PID, Linux process-start identity, repository
identity, and runner identity. No signal is sent to another process. Ancestors,
the current PID, wrapper shells, and unrelated command text are not scanned and
cannot override the advisory lock.

## Scientific invariants

V9 preserves the v8 scientific program and failed-v6 evidence byte semantics:

- D0-D5 counts: 98 / 54 / 36 / 144 / 360 / 12; total 704.
- 35,200 calibration case records and 600 quantile records.
- 12 LightGBM configurations and 36 model bindings.
- No fitting, candidate reevaluation, scientific metric recomputation, tuning,
  threshold change, ranking change, or selection change.
- Training/search, detector-evaluation, candidate-program, feature-schema,
  acceptance-gate, family-selection, global-selection, split, CUDA, and
  LightGBM identities are unchanged.

The v8 import, recovery, protected-output, and atomic-publication behavior is
retained. V9 additionally binds the singleton contract and deterministic lock
location derivation in its protocol and completed lock.

## Regression and recovery coverage

The amendment tests the real `bash -lc` parent failure shape, current process,
parent/grandparent wrappers, unrelated command text, stale path reuse, live
contention, pre-import rejection, normal and exceptional release, SIGKILL
release, a real two-process race, repository isolation, symlink/special-object
rejection, full 704-candidate synthetic import, and every inherited v8
failure-injection recovery point.

Synthetic tests use temporary generated fixtures only. They do not use the
production v6 cache and do not create a production v9 cache or lock.

## Protected-data attestation

Validation was not generated, opened, evaluated, enumerated, or hashed. The
quarantined E10 and E11 directories were not opened, enumerated, hashed,
followed, copied, restored, or modified. Their repository paths remain absent.
No E10 or E11 workload ran.

## Freeze state

The protocol records that this amendment did not run production execution,
import production artifacts, fit models, reevaluate candidates, recompute
scientific metrics, or publish a production candidate lock. Production v9
execution requires a separately authorized exact clean freeze commit and all
frozen identity arguments.

## Verification evidence

- Focused v9 singleton, synthetic, and recovery suite: 34 passed.
- Complete repository suite: 281 passed.
- Ruff format and lint: passed.
- Mypy: passed across 52 source files.
- Draft 2020-12 schema and exact runtime/schema key-set checks: passed.
- Sdist and wheel build: passed.
- Isolated wheel install with declared core dependencies and `pip check`:
  passed.
- Source and installed v9 runner/runtime byte hashes: identical.
- Wheel SHA-256:
  `89b903d807c5fcba4841a3a7ee5b1c308fc2c83aeaf73dc651c06f864f437133`.
- Sdist SHA-256:
  `74102498481f05cc06ae277a612401f20f86240b8055ef7b647b2bee20730769`.
