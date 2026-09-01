# E1-v2 detector implementation audit

Status: **DEFECT CONFIRMED — DECISION BARRIER**.

The immutable v2 lock and its D0 primary remain historical evidence. No validation, development, E10, or E11 data was read. The corrected production tournament was not executed.

## Findings

| Area | Expected | Historical v2 implementation | Impact |
|---|---|---|---|
| D2–D4 quantiles | q10/q50/q90 | q05/q10/q15/q50 | All 612 D2–D4 candidate measurements fail the exact model-set contract. |
| D2 interval | q10/q90 interval violation | one-sided `actual < lower` | All 108 D2 candidates are invalidated. |
| D5 input/backend | PELT via `ruptures`; CUDA applies only to D2–D4 | PELT on a LightGBM residual, repeated for all 12 model configurations | All 144 D5 candidates are invalidated. |
| PELT event encoding | each breakpoint remains an alarm event | each breakpoint marked a persistent suffix | `alarm_onsets` could retain only the earliest breakpoint. |
| Audit provenance | per-case slice, seed, resource, and onset records | candidate aggregates only | Requested slice and stability analyses cannot be reconstructed honestly. |

D0 and D1 definitions, causal campaign resets, calibration-only ranking, fixed gates, deterministic selection, and access attestations were consistent with their declared implementation. Underperformance was not classified as a defect.

The master prompt is authoritative for D5 and explicitly requires PELT. The request’s BOCPD checklist is therefore inapplicable and was not used to replace the frozen family.

The validation constructor also labels nine fault families while applying identical impression underdelivery to all nine. Since validation has never been generated or accessed, this ambiguity is documented and validation remains unauthorized pending a separate frozen fault-semantics amendment.

## Narrow correction

The v3 runner uses a separate ignored cache namespace, fits exactly q10/q50/q90 for D2–D4, implements two-sided D2 intervals, removes D5’s LightGBM dependency, emits one alarm impulse per PELT breakpoint, and retains per-case calibration audit records. It preserves the splits, seeds, grids where semantically applicable, compute ceiling, selection rule, fixed gates, and historical D0 lock.

Following the preregistered decision barrier, no corrected candidate tournament, family champion freeze, secondary preregistration, validation construction, or one-shot evaluation occurred in this turn.
