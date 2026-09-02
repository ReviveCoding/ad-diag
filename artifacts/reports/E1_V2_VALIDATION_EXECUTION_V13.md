# E1-v2 validation execution v13

## Scope and disclosure

V13 is a control-flow amendment written after the sole failed v12 production
construction attempt. That attempt created partial staging but published no
population and no completion manifest. The staging was quarantined without
opening, traversing, hashing, parsing, or inspecting its records. No validation
performance, detector output, prediction, metric, ledger, result, E10, or E11
content was observed.

## Root cause

The exception originated in
`src/ad_diag/e1_v2_validation_v11_runtime.py:549`, inside
`validate_no_op()`. The function correctly enforced the already-frozen pacing
condition that remaining budget stay positive throughout the scoring window.

The control-flow defect precedes that check:

- V10 requires pacing allocation only when faulted remaining budget stays
  strictly positive for all 96 scoring intervals.
- V10.1 requires ascending-ordinal deterministic rejection sampling: reject an
  ineligible candidate and advance to the next unused ordinal for the same
  preassigned cause/severity cell, up to the unchanged 100,000-attempt bound.
- V11 `_candidate_eligible()` tested only positive supply for pacing.
- V12 inherited that shallow predicate, finalized the allocation, generated the
  record stream, and only then called `validate_no_op()`.

Thus an intermediate, ineligible pacing candidate was treated as final and the
constructor aborted before the frozen rejection/resampling step. With unchanged
code and seed, deterministic allocation and generation necessarily reproduce
the same failure.

## Mechanical correction

V13 evaluates the existing v11 pacing RB/no-op validation on an ephemeral,
model-blind deterministic causal trajectory before accepting a pacing candidate.
The timestamp origin used for this check is fixed and cannot affect RNG keys or
causal values. If the existing pacing RB or expected-delivery no-op condition
fails, the candidate is rejected and the unchanged v10.1 allocator advances to
the next ordinal. Unexpected errors remain fatal.

Profiles are now derived lazily for any canonical ordinal below the already
frozen 100,000-attempt ceiling, fixing the mechanical inability of v11/v12's
120-entry eager profile table to service a rejection.

Non-pacing eligibility, causal generation, labels, severity, onset, duration,
RNG, allocation cell order, attempt limit, record schema, v12 physical
inventory, read-only verification, and atomic publication remain unchanged.
No new scientific choice, detector behavior, or performance-dependent rule is
introduced.

## Why tests missed it

The v11 allocation test supplied `eligible=lambda ...: True`. Its pacing test
used hand-built records that already satisfied the invariant. Publisher tests
mocked both record generation and `validate_no_op()`. V12 integrity tests used a
small prebuilt supply-fault fixture. None integrated deterministic allocation,
real synthetic causal generation, and the pacing postcondition.

V13 adds that missing synthetic integration regression, all frozen pacing
severity boundaries, onset boundaries, deterministic rejection order,
non-pacing preservation, and protected-path non-access checks.

## Production status

Production v13 construction was not run. The failed staging and root-level
zero-byte object are preserved by same-volume rename outside the repository.
The production population, completion manifest, one-shot ledger, and E1-v2
result remain absent. E10 and E11 remain untouched in their prior quarantine.

The failed-attempt objects are preserved, without child inspection, at:

- `C:\Users\bjw-0\Downloads\ad-diag-failed-v12-hold\failed-v12-stage-132xmi32-0001`
- `C:\Users\bjw-0\Downloads\ad-diag-failed-v12-hold\failed-v12-root-U+F05C-0001`

## Verification recorded before freeze

- Focused v13 synthetic suite: 39 passed.
- Complete E1-v2 suite: 308 passed.
- Complete repository suite: 382 passed.
- Ruff format check and lint: passed.
- Mypy over all source modules: passed.
- Draft 2020-12 execution and population schema checks: passed.
- Source-tree and isolated installed-wheel v13 CLI checks: passed.
- Dependency-resolving isolated installation and `pip check`: passed.
- Sdist and wheel build: passed.

No production seed, production constructor, detector, evaluator, model, CUDA,
ledger, or result path was invoked by these checks.
