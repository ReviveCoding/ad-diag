# E1-v2 preregistration implementation amendment

Status: **FROZEN IMPLEMENTATION AMENDMENT; CANDIDATE PROGRAM NOT RUN**.

The historical v1 preregistration remains unchanged at commit `264735d9e2da7eaf98bf94afee1c3f1f4df2e0a8`, protocol SHA-256 `a311bee4f10c45685dde9989a4386fee0d49ce5726b914b581226a77b748ab23`. It omitted an executable train/calibration-only D0-D5 runner and atomic candidate-lock writer. No candidate fitting, candidate lock, dev access, validation construction or access, protected-data access, or final evaluation occurred under that superseded implementation.

The amendment adds only executable plumbing, a lock schema, and isolation/recovery tests. The v1 scientific blocks remain authoritative and are imported by canonical hashes. Acceptance gates, D0-D5 families, features, splits, grids, seeds, selection rules, compute ceiling, CUDA requirements, planned validation population and seeds, one-shot rule, E1-v5 negative result, and replacement-final governance are unchanged.

## Narrow executable interpretations

The E0 twin exists as one immutable split-bearing Parquet rather than separate physical files. The runner uses an equality-filtered Arrow read for exactly `train` or `calibration`, then rejects any returned row with another role before fitting or measurement. Legacy combined incident caches and unscoped inputs remain prohibited.

The frozen compute block lists 12 LightGBM hyperparameter combinations, three seeds, four required quantiles, and a maximum of 24 training jobs. A job is interpreted as one sequential hyperparameter bundle: it fits all four quantiles without GPU concurrency. The 12 configurations therefore consume 12 jobs; seeds cycle in stable product order. This covers every declared grid value without expanding the search space.

The v1 specified calibration injection only in executable D0/D4 helpers. The narrow amendment applies that same causal calibration construction to every family: one event per campaign, the existing deterministic onset formula, and existing deterministic severity formula. No dev metric participates.

## Commands

These commands are frozen but were not executed during the amendment:

```text
python -m ad_diag.e1_v2_candidate dry-run --frozen-commit <commit> --protocol-sha256 <sha256>
python -m ad_diag.e1_v2_candidate execute --frozen-commit <commit> --protocol-sha256 <sha256>
python -m ad_diag.e1_v2_candidate verify-lock --frozen-commit <commit> --protocol-sha256 <sha256>
```

Protocol verification is read-only:

```text
python -m ad_diag.e1_v2_candidate verify-amended-protocol
```

The candidate lock, metrics, run manifest, and models are ignored generated artifacts. Models and metrics publish atomically; complete model bundles resume only with exact identity; stale, partial, corrupt, cross-commit, or cross-protocol artifacts are rejected. A candidate lock cannot appear `COMPLETE` until its schema, scientific identities, inputs, campaign isolation, candidate identity, complete metrics, model hashes, CUDA identity, LightGBM library identity, compute evidence, and no-access attestations validate.

The separately authorized validation runtime now defaults to the amended protocol, imports the historical scientific blocks by their frozen hash, and accepts only a schema-valid v2 `COMPLETE` candidate lock bound to the authorized clean commit. Candidate execution remains a distinct command and cannot construct or evaluate validation.

## Amendment verification

- Focused synthetic runner/lock/isolation tests: 46 passed.
- Complete repository suite: 120 passed.
- Ruff format: 58 files checked; Ruff lint: passed.
- mypy: 40 source files checked; passed.
- Clean wheel installation, `pip check`, source/installed runner identity, module command, and installed console entry point: passed.
- Wheel SHA-256: `40b2e974ae2978651678c21b6467225fd551359eff5df300286bae68125be8ee`.
- Source distribution SHA-256: `76ab478631cd813424dcf4446b1f1cf9f5df5c942c20dba3db1aa4125528ed53`.
- Candidate runner SHA-256: `bfa5493660d46c47ec5d3cb1271b2396683c84952cd70930ab6eb3b95156a8e3`.
- Candidate-lock schema SHA-256: `f0965c4d1e51663f2e9d6c0383418273153342250c33a0bd578e334f5fd2d677`.
- Amended protocol SHA-256: `6902d498befb2d8f24c6c1663f5ab6454a877b58564c6812a710abd5c5e9dd90`.

No real candidate program, model fitting, candidate-lock publication, validation construction/evaluation, E10, or E11 operation was performed during this amendment.
