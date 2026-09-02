# E1-v2 validation determinism clarification v10.1

## Status and claim boundary

This frozen clarification is prospective relative to validation, but late-bound relative to calibration and candidate selection. Candidate selection preceded v10 and v10.1. No validation population existed or was accessed while this clarification was authored. The choices below were based on deterministic simulation and statistical semantics; detector performance evidence did not influence them. Confirmatory claims must disclose this timing and must not describe these rules as preregistered before calibration.

This amendment clarifies deterministic execution only. It does not implement a production constructor or evaluator, and it does not alter the v9 candidate lock, the v10 causal science, detector selection, numerical acceptance thresholds, or the protected-data boundary.

## Frozen choices

1. Fresh validation baselines use the tracked normal-twin generator and public-anchor transformations with validation-only campaign IDs, timestamps, and RNG namespaces. Train/calibration records may later be read only to verify hashes, their maximum timestamp, and campaign disjointness; their rows and trajectories cannot be copied.
2. Latent values have one binding each. Counts use Poisson supply followed by Binomial targeting, deal, pacing, win, render, click, and conversion thinning. Spend uses the tracked generator's target-spend, expected-win ratio, two-times clamp, and remaining-budget cap without currency rounding.
3. NumPy 2.2.6 and `Generator(Philox(key=..., counter=0))` are pinned. Keys are the unsigned big-endian value of the first 16 bytes of the prescribed SHA-256 material. Baseline and counterfactual branches use identical keys.
4. The 180 cause/severity cells use `cause_index=k mod 9` and `severity_index=(7*k) mod 20`; this is the complete Cartesian product. The first 120 cells preserve v10's cause remainder and six occurrences per severity. Prospective candidates use monotonically increasing `E1V2V10_1_######` identifiers and first-eligible rejection sampling capped at 100,000 attempts.
5. Remaining budget is interval-start state. Budget-exhaustion eligibility requires a healthy baseline window and realized baseline spending sufficient to reach the shocked onset budget. Pacing has no onset budget shock.
6. No-op rejection is causal: every fault changes its assigned node; delivery causes change expected rendered delivery; performance preserves impressions but changes expected clicks or conversions; telemetry preserves latent values but changes a visible reported value. Equal realized impressions alone are not a no-op.
7. The unchanged event-recall gate is micro incident recall over all 120 incidents. Macro nine-cause recall remains confirmatory reporting but is not a replacement gate.
8. Bootstrap inference uses 2,000 campaign-cluster replicates of 120 clusters sampled with replacement, fixed Philox streams, and NumPy linear 2.5/97.5 percentiles. Rows are never resampled within campaigns.
9. Undefined zero-denominator metrics are JSON null with `ZERO_DENOMINATOR`; no detected delays retain the frozen 96-interval censor while separately recording `detected=false`.

## Exact supersession

V10.1 clarifies v10's latent bindings, count generation, RNG streams, source-candidate allocation, budget timing, no-op rules, recall mapping, and bootstrap mechanics. It supersedes only v10's underspecified `true_spend` equation with the tracked generator's exact budget-capped spend equation and its incomplete allocation prose with the complete modular cell order and ordinal rejection algorithm.

The canonical labels and nodes, severity grid, transformations, duration, population size, temporal guard, D0 primary, D0-D5 descriptive representatives, thresholds, and protected-data rules remain unchanged.

## Safety attestations

- validation_generated=false
- validation_accessed=false
- one_shot_evaluation_started=false
- v11_implemented=false
- E10_accessed=false
- E11_accessed=false

All tests use synthetic in-memory values. The historical E10/E11 directories remain quarantined outside the repository and were checked only as path objects; their contents were not inspected.
