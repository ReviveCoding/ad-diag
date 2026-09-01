# E1-v2 preregistration

Status: **FROZEN, NOT GENERATED, NOT EVALUATED**.

This protocol treats every previously observed train, calibration, and development result as development information. The E1-v5 result remains a negative result: D0 recall was 0.86 against the unchanged 0.90 requirement, with false alarms 0.1771 per campaign-day and median delay 42 intervals.

## Validation population

After a separate human authorization, `e1-v2-generator-v1` will create 120 fresh, synthetic, non-final campaigns of 28 chronological days at 15-minute resolution (322,560 rows). It may read only the frozen train partition. NumPy PCG64 selects a train campaign from a lexically sorted list, and fresh Poisson/binomial observations plus preregistered lognormal campaign and budget perturbations are drawn. Campaign identifiers use an E1-v2-only SHA-256 namespace. Generation, fault assignment, campaign ordering, and confidence-interval seeds and formulas are fixed in `e1_v2_preregistration.json` and the commit-bound implementation.

Each campaign receives exactly one causal fault. The onset is at least 14 days after the start and leaves at least seven days after onset. The primary scoring window is the first 96 intervals after onset. Construction must prove chronological ordering, exact row counts, campaign-namespace disjointness, and absence of overlap with every development campaign before atomically publishing the sealed bundle.

Validation records cannot be opened for training, calibration, tuning, model selection, or development reporting. Access is allowed only for authorized construction or the one-shot evaluation, and the software rejects forbidden purposes before resolving a validation path.

## Candidate development and selection

D0-D5, their causal features, their finite grids, LightGBM settings, seeds, and compute ceiling are frozen in the manifest. Models may be fitted on train campaigns only. Thresholds and hyperparameters may be selected on the campaign-disjoint calibration split only. Previously observed dev metrics are historical context and cannot be used for another selection decision.

The single primary candidate is selected before validation authorization. A candidate is eligible only if all fixed calibration gates pass. Among eligible candidates the order is median delay, mean delay, false alarms, compute, then stable lexical identity. If none qualifies, the safe fallback maximizes calibration recall among nonzero-recall candidates satisfying the unchanged false-alarm gate, then uses the same stable tie-breakers. The frozen candidate lock must attest that validation was not accessed. It and the identity-bound run ledger live in ignored generated-artifact storage so their later creation does not alter the exact clean preregistration commit. Authorization validates the exact family grid, parameter values, train/calibration campaign hashes and zero overlap, selection rule, and (where applicable) CUDA LightGBM settings before a validation path can be resolved.

D0-D5 improvements are limited to the declared finite grids and causal feature sets. No family, feature, threshold, seed, model capacity, calibration rule, or selection rule may change after this preregistration based on future validation behavior. LightGBM-dependent families require the pinned RTX 4090 CUDA backend and reject CPU, OpenCL, Intel, or fallback execution.

## One-shot decision

Only the calibration-selected primary is authoritative. The unchanged gates are event recall >= 0.90, false alarms <= 0.25 per campaign-day, and median detection delay <= 96 intervals. All must pass; no compensation or threshold relaxation is permitted. Secondary family results cannot replace the primary.

The future authorization receipt must bind the protocol hash, candidate-lock hash, and exact clean preregistration commit. The command is intentionally not run here:

```text
python -m ad_diag.e1_v2 construct-validation --authorization-receipt <receipt.json> --candidate-lock <lock.json> --frozen-commit <commit>
python -m ad_diag.e1_v2 evaluate-once --authorization-receipt <receipt.json> --candidate-lock <lock.json> --frozen-commit <commit>
```

The evaluator uses an identity-bound ledger and atomic result publication. An interruption may resume only with the identical protocol, commit, candidate lock, and validation-bundle hashes. No configuration changes or human inspection of partial metrics are allowed.

## Resource plan

The frozen ceiling is one GPU-heavy process, four CPU threads, 24 LightGBM CUDA training jobs, 8 GiB RAM, 2 GiB VRAM, 1 GiB temporary disk, and 180 minutes wall time. Construction/evaluation must stop on CUDA identity change, fallback, driver reset, or resource-guard violation.

## Freeze verification

- Protocol SHA-256: `a311bee4f10c45685dde9989a4386fee0d49ce5726b914b581226a77b748ab23`
- E1-v2 source/installed module SHA-256: `3e90b1a12cebe8277c56a2ab6435229bbab67a54229a4aa4d3369b288336da53`
- Full pytest: 91 passed
- Focused preregistration tests: 17 passed
- Ruff format and lint: PASS
- mypy: PASS across 39 source files
- Wheel SHA-256: `111ab8661a22cb10903345cfc49a2fcb9b7ed2de5bf931ab167d813c969fedb9`
- sdist SHA-256: `bdfa027230e2aa51aa5aec7b590a567638bb6361308d4f9ee957ea7b7d08e778`
- Installed console smoke, installed protocol verifier, source/installed parity, and provisioned-environment `pip check`: PASS

Neither `construct-validation`, `evaluate-once`, nor `publish-result` was executed. The validation root, candidate lock, one-shot ledger, and E1-v2 result were absent at freeze time. The final preregistration commit is intentionally recorded outside this committed document to avoid a self-referential commit identity.
