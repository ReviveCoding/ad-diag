# E1-v2 Validation Scientific Semantics v10

## Status and claim boundary

This amendment freezes scientific semantics only. Candidate selection and calibration locking occurred before this amendment. The real validation population did not exist and was not accessed while this amendment was authored. The mechanism amendment is prospective with respect to validation but late-bound relative to calibration. No confirmatory claim may describe this validation mechanism as having been completely preregistered before calibration.

The design uses domain semantics, tracked field contracts, and public standards. It was not selected using calibration rankings, candidate trajectories, threshold-crossing diagnostics, validation observations, E10, or E11, and it must not be optimized to improve D0 or D1-D5. No production constructor or evaluator is implemented by v10.

## Frozen taxonomy

The canonical order and one-to-one causal mapping are:

| Index | Canonical label | Causal node |
|---:|---|---|
| 0 | `BUDGET_EXHAUSTION` | remaining budget / budget availability |
| 1 | `PACING_THROTTLE` | pacing participation |
| 2 | `UNDER_BIDDING` | effective bid |
| 3 | `COMPETITION_SHOCK` | auction competition |
| 4 | `SUPPLY_COLLAPSE` | available supply opportunity |
| 5 | `DEAL_ELIGIBILITY_FAILURE` | private-deal matching eligibility |
| 6 | `TARGETING_RESTRICTION` | audience/targeting reach |
| 7 | `PERFORMANCE_REGIME_SHIFT` | downstream click and conversion performance |
| 8 | `TELEMETRY_CORRUPTION` | telemetry/reporting integrity |

There is no standalone policy/creative-eligibility fault. Budget exhaustion and pacing throttle remain distinct: the former is a stock constraint on remaining budget and availability; the latter is a flow-control constraint on participation while budget remains available.

## Causal contract

The frozen causal order is supply → targeting → deal eligibility → budget availability → pacing participation → auction entry → bid-versus-competition win probability → rendering → true impressions → clicks → conversions → reported telemetry. The manifest binds the exact equations, probability/count/cost bounds, remaining-budget recursion, and common-random-number streams.

Budget exhaustion applies one onset shock to remaining budget and then recursively depletes it. Allocation requires baseline projected 96-interval spend to exceed the shocked onset budget, ensuring eventual unavailability without consulting detector behavior. Pacing throttle leaves onset budget unchanged and reduces participation for all 96 intervals, with positive budget required throughout its scoring window. Neither mechanism directly multiplies impressions.

Under-bidding and competition shocks act only through the auction win equation. Supply, deal eligibility, and targeting perturb their respective upstream nodes and recompute downstream outcomes. Performance shifts reduce CTR and CVR while leaving already delivered true impressions unchanged. Telemetry corruption changes only reported channels, preserves latent delivery, injects no NaNs, and adds no detector-visible feature.

## Population and isolation

The prospective population remains fixed at 120 campaigns × 28 days × 96 fifteen-minute intervals per day = 322,560 rows. Every incident lasts exactly 96 consecutive intervals. The existing 20-value severity grid, seed identities, and frozen onset digest rule remain unchanged.

Validation uses a fresh deterministic campaign and trajectory namespace. It is campaign-disjoint and trajectory-disjoint from train and calibration. Its absolute UTC grid begins on the first Monday no earlier than seven complete days after the auditable maximum bound train/calibration timestamp. The future authorized constructor must verify that maximum against the v9-bound telemetry artifact before materializing anything; the guard gap belongs to no split. No source row, seed stream, preprocessing fit, normalization statistic, or learned imputation value may be reused.

Cause allocation is maximally balanced in canonical order: the first three labels receive 14 campaigns and the remaining six receive 13. Each severity occurs six times. The allocation operates on abstract campaign slots and model-blind baseline eligibility only. It fails closed if a budget or deal incident cannot meet its prespecified causal eligibility rule.

## Evaluation scope

The confirmatory primary is solely the immutable v9 D0 candidate `9ddd9d03b35d18eae36db79e48cb1a0ea02ea19df37a98c8fe1aada13466136a` with `ratio=0.65`, `window=96`, and `consecutive=2`. All nine causes remain in the recall denominator and the existing gates remain unchanged. No fitting, calibration, tuning, ranking, threshold adjustment, or selection is allowed.

One locked representative from each D0-D5 family may be evaluated descriptively. Those comparisons cannot replace D0, change PASS/ITERATE, create an ensemble, or rescue a threshold after access. Performance-only faults are intentionally allowed to be weakly identifiable to an impressions-only detector.

False alarms use only clean exposure. Delay begins at the causal onset; undetected incidents are separately marked and receive delay 96 only in censored summaries. Reporting includes macro and micro recall, cause and severity recall, false alarms per clean campaign-day, detected-delay and censored-delay summaries, and deterministic 2,000-replicate campaign-cluster bootstrap 95% intervals.

## Public semantic basis

The [IAB Tech Lab OpenRTB 2.6 specification](https://iabtechlab.com/wp-content/uploads/2022/04/OpenRTB-2-6_FINAL.pdf) supplies the public vocabulary for impression opportunities, auctions, and private-marketplace/deal structure. [Google Ads budget and bid documentation](https://support.google.com/google-ads/answer/2375454?hl=en) describes budget as a spend constraint and bids as auction controls, while [Google Ads targeting documentation](https://support.google.com/google-ads/answer/7365594) describes targeting as a reach constraint. The [scikit-learn data-leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) supports fitting preprocessing only on permitted training data and isolating held-out evaluation. These sources justify mechanisms; they provide no validation observations.

## Access and implementation attestations

- Validation generated: false
- Validation accessed: false
- One-shot evaluation started: false
- Constructor implemented: false
- Evaluator implemented: false
- E10 accessed: false
- E11 accessed: false

The immutable machine-readable contract and every scientific block hash are in `artifacts/manifests/e1_v2_validation_science_v10.json`; its strict Draft 2020-12 schema is `artifacts/manifests/e1_v2_validation_science_schema_v10.json`.

## Verification record

The historical v9 pre-production suite result was 279 passed. After the authorized v9 production publication, two v9 cache-absence assertions became phase-sensitive by design. V10 replaces those assumptions with explicit pre-production fixture behavior and read-only post-production verification; it does not delete, hide, rename, or alter the completed v9 cache.

V10 verification completed with:

- focused v10 and phase-aware v9 tests: passed;
- final phase-aware repository suite: 298 passed;
- Ruff format and lint: passed;
- mypy: passed across 53 source files;
- Draft 2020-12 schema plus semantic and block-hash validation: passed;
- source manifest validator and immutable v9 lock bindings: passed;
- sdist and wheel build: passed;
- isolated installed-wheel dependency check, CLI help, and source/installed module-byte parity: passed.

Package identities for this freeze candidate:

- wheel SHA-256: `34f67c726f095b39433ab20786f39fd7520a7f7e68d4e0d494377d34023bab8a`
- sdist SHA-256: `576d8465718e2a785139c99a0ffa7ac858c38b0524f7b13b7b45bcad3dc25359`
- v10 validator source/install SHA-256: `45ce4f914205a0931ef2ebfbdf34b1d5dddd74f4d1b2865e3c50790ae8f4007c`

No real validation record was constructed or read during these checks. No one-shot evaluation, model fit, recalibration, reranking, or candidate selection occurred.
