# E1-v2-v4 family-lock amendment

Status: **FROZEN — NOT EXECUTED**.

This amendment preserves the v3 detector program byte-for-byte under canonical JSON identity `8c388ad0a15e0f2ef652954bb18e651554d5c12973527dc7015e33941d7897b8`. It changes only the generated evidence and candidate-lock contract.

## Frozen selection semantics

Each D0–D5 family always receives exactly one calibration-selected representative. A representative that passes all three unchanged gates is labeled `eligible_family_champion`; otherwise the unchanged deterministic fallback is retained as `best_observed_ineligible`. Failed gates remain explicit.

The global primary pool contains eligible family champions only. If that pool is empty, the completed lock records `primary_selection_status=no_eligible_primary` with a null selection. An ineligible candidate can never be presented as an accepted primary.

## Evidence and publication

The future execution binds 704 candidate summaries, 35,200 per-case records, twelve CUDA LightGBM configurations with q10/q50/q90 artifacts (36 model files), six family selections, and one eligible-only global-primary state. Metrics, case evidence, and model bundles are atomically completed and hash-verified before the final immutable lock is published.

The strict schema closes every contract-owned object with `additionalProperties=false`; dynamic model paths are represented as a fixed-length array of closed `{path, sha256, model_configuration_id, quantile}` records.

No candidate was evaluated, no model was fit, and CUDA was not initialized while preparing this amendment.

## Preserved scientific contract

| Family | Candidates | Backend |
|---|---:|---|
| D0 | 98 | CPU deterministic detector |
| D1 | 54 | CPU deterministic detector |
| D2 | 36 | Locked CUDA LightGBM q10/q50/q90 |
| D3 | 144 | Locked CUDA LightGBM q10/q50/q90 |
| D4 | 360 | Locked CUDA LightGBM q10/q50/q90 |
| D5 | 12 | Non-LightGBM PELT |

The fixed gates remain recall ≥ 0.90, false alarms per campaign-day ≤ 0.25, and median detection delay ≤ 96 intervals.

## Unresolved pre-validation blocker

The known validation-constructor defect is deliberately outside this amendment: nine fault-family labels currently map to identical impression-underdelivery behavior. Candidate execution does not authorize validation construction. A separate versioned amendment is required before validation can be authorized.

Validation, E10, and E11 were not generated, inspected, enumerated, hashed, or accessed.
