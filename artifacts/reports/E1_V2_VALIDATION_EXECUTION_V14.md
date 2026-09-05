# E1-v2 validation execution v14

## Scope and disclosure

V14 is a control-flow amendment written after the failed v13 production
construction attempt. The attempt generated retained partial staging but
published neither the production population nor its completion manifest. The
retained staging object was not opened, enumerated, traversed, hashed, parsed,
moved, deleted, or repaired during this postmortem. The exact exception was
`ValueError: delivery fault is a causal no-op`. No validation performance,
detector inference, metric, ledger, result, E10, or E11 content was observed.

## Exact source-only failure path

The frozen path is:

1. `e1_v2_validation_v13.construct_production()` calls
   `allocate_frozen_profiles()`.
2. V13's `candidate_passes_frozen_eligibility()` fully simulates only
   `PACING_THROTTLE`; every other cause returns the shallow v11 predicate.
3. The resulting allocation becomes final.
4. `e1_v2_validation_v12_runtime.publish_v12_population()` generates that
   campaign and calls v11 `validate_no_op()`.
5. At frozen v13 source line `src/ad_diag/e1_v2_validation_v11_runtime.py:571`,
   the six-family delivery branch raises when the absolute 96-interval
   difference between baseline and fault expected rendered delivery is at most
   `1e-9`.

The shared exception can arise for `SUPPLY_COLLAPSE`, `PACING_THROTTLE`,
`UNDER_BIDDING`, `COMPETITION_SHOCK`, `DEAL_ELIGIBILITY_FAILURE`, or
`TARGETING_RESTRICTION`. Because the retained records were not inspected, the
specific production family is deliberately not inferred.

## Contract decision

No new scientific decision is needed. The frozen v10.1 allocation contract
requires, for each preassigned cause/severity cell, acceptance of the first
ascending validation-only candidate satisfying that cause's frozen eligibility
predicate. It permanently rejects an ineligible candidate and advances to the
next ordinal, with the already-frozen 100,000-attempt bound. The frozen no-op
contract defines those eligibility outcomes for all nine causes.

V11 implemented only coarse profile predicates and deferred causal validation
until publication. V13 moved the pacing conditions earlier but explicitly left
non-pacing behavior unchanged. The v13 terminal failure therefore demonstrates
the same omitted pre-allocation control flow in another member of the shared
delivery branch. With the unchanged deterministic inputs, v13 would necessarily
reach the same final allocation and fail again.

## All-family audit and mechanical correction

V14 evaluates the deterministic trajectory prefix through
`fault_end_exclusive` before accepting any candidate:

| Cause | Frozen pre-allocation evidence |
|---|---|
| BUDGET_EXHAUSTION | baseline RB/spend eligibility, healthy baseline delivery, and fault unavailability |
| PACING_THROTTLE | positive fault RB throughout the window and expected-delivery delta |
| UNDER_BIDDING | expected-delivery delta after bid-floor transformation and win recomputation |
| COMPETITION_SHOCK | expected-delivery delta after competition and win recomputation |
| SUPPLY_COLLAPSE | expected-delivery delta after supply perturbation |
| DEAL_ELIGIBILITY_FAILURE | expected-delivery delta after deal perturbation |
| TARGETING_RESTRICTION | expected-delivery delta after targeting perturbation |
| PERFORMANCE_REGIME_SHIFT | unchanged impressions and nonzero expected click/conversion delta |
| TELEMETRY_CORRUPTION | unchanged latent counts and at least one changed frozen reported channel |

Only the exact frozen ineligibility outcomes trigger deterministic rejection.
Structural errors and contradictions still fail closed. The accepted candidate
is regenerated deterministically by the unchanged publisher, so publication's
same late check cannot newly fail without an identity or implementation defect.

## Semantics-preserving performance changes

Pre-allocation materializes only the deterministic prefix ending with the
fault window; later intervals cannot affect eligibility. V14 also caches the
already-validated immutable hidden-field tuple once per process. V11 previously
reloaded and Draft-2020-12-validated the same v10 manifest once per generated
record. Tests compare generated records before and after the cache and establish
exact value equality. No causal draw, stream, field, ordering, record encoding,
inventory algorithm, or publication behavior changes.

## Regression and termination coverage

The synthetic suite reproduces the exact v13 delivery exception, demonstrates
that v13 accepts the same non-pacing no-op before generation, and demonstrates
that v14 rejects it before final allocation. It exercises all nine causes,
every one of the 120 frozen cause/severity/onset cells, deterministic ordinal
advancement, the 100,000-bound mechanism through a smaller test bound, budget
and telemetry-specific predicates, unexpected-error fail-closed behavior,
unchanged v12 integrity bindings, and protected-path barriers.

## Production and access state

Production v14 construction was not run. The failed v13 staging object remains
untouched at its retained location. The production population, completion
manifest, one-shot ledger, and E1-v2 result were not accessed or created. E10
and E11 were not accessed.

## Verification recorded before freeze

- Focused v14 synthetic suite: 29 passed.
- Complete E1-v2 suite: 337 passed.
- Complete repository suite: 411 passed.
- Ruff format check and lint over all source and tests: passed.
- Mypy over all 62 source modules: passed.
- Draft 2020-12 execution and population schemas: passed.
- Dependency-resolving isolated wheel installation and `pip check`: passed.
- Installed-wheel v14 CLI/import smoke test: passed.
- Source/installed runner and runtime SHA-256 parity: passed.

No production seed, production constructor, validation verifier, detector,
evaluator, model, CUDA, ledger, result, retained staging, E10, or E11 path was
invoked by these checks.
