# E1-v3 evaluator v1.1 mechanical compatibility amendment

The frozen v1 evaluator's no-record preflight used
`lightgbm.libpath.find_lib_path`, an API absent from the pinned source-built
LightGBM 4.7.0 installation. The failure occurred before the one-shot ledger
was claimed and before any validation shard was opened.

Version 1.1 changes only native-library path discovery. It resolves
`lib/lib_lightgbm.so` relative to the imported LightGBM package, verifies that
the package is inside the repository virtual environment, and verifies the
same pinned native-library SHA-256 before access. It delegates population,
candidate, model, feature, detector, metric, bootstrap, gate, result-schema,
atomic-publication, and terminal-verification behavior to the immutable v1
implementation.

This amendment is prospective to validation access but late-bound after
candidate selection. It introduces no scientific choice and does not change
the selected D0 candidate, D1-D5 representatives, models, features,
preprocessing, thresholds, seeds, population, metrics, confidence intervals,
acceptance gates, or disposition rule.
