# E1-v3 population construction failure

E1-v3 population construction terminated before publication at frozen ordinal
17 (`BUDGET_EXHAUSTION`, severity 0.44). The committed causal validity check
raised `ValueError: budget exhaustion did not become unavailable`: this anchor
and severity did not make the budget unavailable during the fixed 96-interval
fault window.

The destination population is absent. The preserved staging directory contains
17 hash-checkpointed shards and a `RUNNING`, `partial=true` constructor state
with SHA-256 `551c3bc05f8388e9feff0526720e05f25c0f53d12df4889c5660b8ac71d043d1`.
No validation record was evaluated and no one-shot ledger exists. The frozen
science is not changed and construction will not be retried in this run.

This blocks E1-v3 population verification and one-shot evaluation. It does not
invalidate the completed train/calibration tournament or scientifically
independent E0/E2-E9 evidence.
