# E1-v2 terminal archive and leakage-safe root-cause audit v17

## Terminal status and immutable evidence

E1-v2 is terminal with disposition **ITERATE**. The evaluated source HEAD is
`96faff6bd0b9f787f0128d7383fe4aa0b8488218`; run identity is
`a1bf5597982c670b6274f39aa4ab4752479a92f7dea8b20b738fcfcddd6b6c80`.
The immutable COMPLETE ledger SHA-256 is
`451c3547559187ffa0b643ac269151ef342912b009a672cb71410b46eddae3f5`; the
immutable result SHA-256 is
`8f402554db1ab1a5230f6754a6a6fc1acd253f0cbfc8dc8d4dada5d17fc7151f`.
The append-only chain is IN_PROGRESS (access count 0), ACCESS_CLAIMED (access
count 1), COMPLETE (access count 1). The result, all ledger states, and their
cross-state immutable bindings validate. No validation row was opened by this
audit.

The full aggregate, cause, severity, bootstrap, false-alarm, delay, parameter,
seed, and gate result is the immutable `artifacts/experiments/E1_v2/result.json`.
Its complete D0-D5 `family_results` projection is bound by SHA-256
`4bdd4c05eaa406df61e01721cec5ec83834f62937df33b24343773394c49b0f8` and by
the six per-family hashes in the v17 manifest. This avoids creating a divergent
second copy of the terminal evidence.

## Aggregate family results

All families evaluated 120 incidents over 2,400 clean campaign-days. Values in
brackets are frozen campaign-cluster bootstrap 95% intervals.

| Family | Detected | Micro recall | Macro recall | False alarms/day | Detected delay median / mean | Censored delay median / mean | Gates recall / FA / delay |
|---|---:|---:|---:|---:|---:|---:|---|
| D0 | 96 | 0.800000 [0.725000, 0.866667] | 0.801587 [0.727402, 0.865903] | 0.622917 [0.574583, 0.672094] | 57 [40,60] / 48.9167 [43.5052,54.3488] | 60.5 [57,66.0125] / 58.3333 [52.9246,63.8008] | fail / fail / pass |
| D1 | 0 | 0 [0,0] | 0 [0,0] | 0 [0,0] | null / null | 96 [96,96] / 96 [96,96] | fail / pass / pass |
| D2 | 1 | 0.008333 [0,0.025] | 0.007937 [0,0.027778] | 0.005 [0.0025,0.007927] | 1 [1,1] / 1 [1,1] | 96 [96,96] / 95.2083 [93.625,96] | fail / pass / pass |
| D3 | 0 | 0 [0,0] | 0 [0,0] | 0 [0,0] | null / null | 96 [96,96] / 96 [96,96] | fail / pass / pass |
| D4 | 0 | 0 [0,0] | 0 [0,0] | 0 [0,0] | null / null | 96 [96,96] / 96 [96,96] | fail / pass / pass |
| D5 | 49 | 0.408333 [0.325,0.5] | 0.404762 [0.318482,0.492832] | 1.003333 [0.842479,1.176260] | 28 [17,43.5] / 35.8571 [27.6975,44.4268] | 96 [94.5,96] / 71.4417 [65.0083,77.5338] | fail / fail / pass |

The frozen confirmatory gates are micro recall >= 0.90, false alarms per clean
campaign-day <= 0.25, and median detected delay <= 96 intervals. Only D0 is
confirmatory. D0 fails recall and false alarms, so the result is ITERATE.
D1-D5 are descriptive and cannot change the disposition.

## Cause-specific recall

The nine values below are exact point estimates. All cause-specific bootstrap
intervals remain in, and are bound to, the immutable result. D1, D3, and D4 are
zero for every cause with [0,0] intervals. D2 is zero except budget exhaustion,
which is 0.071429 [0,0.25].

| Cause | D0 | D5 |
|---|---:|---:|
| BUDGET_EXHAUSTION | 0.642857 | 0.714286 |
| PACING_THROTTLE | 0.714286 | 0.500000 |
| UNDER_BIDDING | 0.857143 | 0.428571 |
| COMPETITION_SHOCK | 0.769231 | 0.307692 |
| SUPPLY_COLLAPSE | 1.000000 | 0.384615 |
| DEAL_ELIGIBILITY_FAILURE | 0.769231 | 0.307692 |
| TARGETING_RESTRICTION | 0.923077 | 0.153846 |
| PERFORMANCE_REGIME_SHIFT | 0.692308 | 0.538462 |
| TELEMETRY_CORRUPTION | 0.846154 | 0.307692 |

## Severity-specific recall

D1, D3, and D4 are zero at every severity. D2 is zero except 0.756, where it is
0.166667. The complete severity-specific bootstrap intervals are bound by the
per-family result hashes.

| Severity | D0 | D5 |
|---:|---:|---:|
| 0.300 | 0.500000 | 0.500000 |
| 0.324 | 0.833333 | 0.666667 |
| 0.348 | 0.833333 | 0.000000 |
| 0.372 | 0.833333 | 0.500000 |
| 0.396 | 0.833333 | 0.333333 |
| 0.420 | 0.833333 | 0.333333 |
| 0.444 | 0.833333 | 0.500000 |
| 0.468 | 0.833333 | 0.833333 |
| 0.492 | 0.833333 | 0.333333 |
| 0.516 | 0.833333 | 0.000000 |
| 0.540 | 0.833333 | 0.166667 |
| 0.564 | 0.833333 | 0.333333 |
| 0.588 | 0.500000 | 0.333333 |
| 0.612 | 1.000000 | 0.333333 |
| 0.636 | 1.000000 | 0.500000 |
| 0.660 | 0.833333 | 0.333333 |
| 0.684 | 0.500000 | 0.666667 |
| 0.708 | 1.000000 | 0.500000 |
| 0.732 | 1.000000 | 0.500000 |
| 0.756 | 0.500000 | 0.500000 |

## Leakage-safe implementation audit

The audit used committed source/tests, the candidate lock and calibration
aggregates, and aggregate result fields. It did not open population JSONL,
campaign trajectories, prediction rows, or validation errors.

- Feature/preprocessing: training, calibration, and validation all call the
  same `trajectory_features` implementation. Validation's ISO timestamps are
  explicitly normalized to the same integer-second representation. The 14
  feature positions, burn-in index 672, and feature-schema identity are stable.
- D0-D5 formulas: validation preserves the calibration score direction,
  denominator floors, comparison operators, thresholds, persistence, CUSUM,
  EWMA, and PELT impulse semantics. Quantiles are pointwise rearranged before
  D2-D4 use.
- State/alignment: each campaign is evaluated independently; detector state is
  recreated per campaign. Onset and end are shifted by the same burn-in index,
  the fault window is exactly 96 intervals, and delay begins at causal onset.
- Data encoding: the detector-visible contract is enforced; ground-truth-only
  fields are excluded. The feature matrix is finite float32 with numeric
  campaign archetype encoding. No missing-value substitution is introduced at
  validation time.
- Model binding: exactly 36 model artifacts are hash checked. D2/D3 bind model
  configuration `be922a...a2dc`; D4 binds `7f38b6...001bc`; quantile names and
  feature width are checked. All models retain CUDA-training provenance.
- Backend: source-built LightGBM 4.7.0 and native library hash
  `301c2199...2cb9` validate. Training provenance is RTX 4090/CUDA 12.8/NCCL
  2.26.2; prediction is honestly recorded as CPU native-tree traversal.
- Calibration metrics count false alarms only before onset. The later frozen
  validation contract counts both detector-evaluable pre-onset and restored
  post-fault exposure. This prespecified denominator difference is not an
  evaluator defect and limits direct false-alarm transfer comparisons.

No score-producing implementation defect was confirmed.

Two terminal-verification defects were confirmed and are corrected only in
the versioned v17 archive verifier:

1. v16 `verify-evaluation` hard-codes `production_ledger_created=false` and
   `production_result_created=false`, so that phase-era summary is stale after
   completion. It did not affect evaluation or one-shot enforcement.
2. The inherited read-only result verifier omits the ACCESS_CLAIMED object and
   does not compare every immutable identity across all ledger states and the
   result. v17 performs that complete check. This did not affect scores.

## Root-cause classification

D0 was calibration-eligible (recall 0.92, false alarms/day 0.177085, median
delay 43) and failed validation (0.80, 0.622917, 57). With score-producing
parity intact, this is a **calibration-transfer failure**. Aggregate evidence
does not authorize a more specific cause without prohibited row-level error
analysis.

D1-D4 were already calibration-ineligible on recall (0.14, 0.06, 0.40, 0.26).
D5 was calibration-ineligible on false alarms/day (5.335051) despite recall
0.92. Their validation failures are therefore **detector-family scientific
failures**, not evidence for repairing the evaluator. More specific causal
claims are **insufficient evidence**.

## Prospective E1-v3 boundary

Any redesign must be a new E1-v3 program. E1-v2 remains immutable historical
evidence and none of its validation metrics, slices, trajectories, predictions,
or errors may choose E1-v3 parameters. E1-v3 must use train/calibration evidence
only, freeze candidates and thresholds before validation, use a new seed
namespace, and construct a new population disjoint from all earlier campaigns.
Only a separately authorized one-shot evaluation may then access that new
population.

No fitting, tuning, recalibration, reselection, validation-row access, E10
access, or E11 access occurred during this archive and audit.

## Engineering verification

- Focused v17 suite: 15 passed.
- All E1-v2 tests, unfiltered: 381 passed and four expected historical
  phase-absence assertions failed because the authorized production population,
  ledger, and result now exist.
- Full repository suite, unfiltered: 455 passed with those same four historical
  phase-absence failures.
- Phase-aware full suite: 455 passed, four historical phase-absence tests
  deselected explicitly; no scientific or production test was weakened.
- Ruff format check: 102 files already formatted. Ruff lint: passed.
- mypy: passed for 67 source files.
- Draft 2020-12 manifest/schema validation and the v17 immutable-terminal CLI:
  passed.
- Package build: source distribution and wheel built successfully. Source-tree
  and isolated installed-wheel CLI help both passed, and the installed v17
  module was byte-identical to its source-tree module.

The four phase-absence assertions are
`test_production_cache_and_protected_outputs_remain_absent` (v8),
`test_phase_aware_production_cache_and_protected_outputs` (v9),
`test_cli_verify_is_read_only_and_no_real_validation_path_is_touched` (v11),
and `test_no_production_ledger_result_or_validation_access` (v16). They are
preserved unchanged as historical pre-production tests.
