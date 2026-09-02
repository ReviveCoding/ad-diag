# E1-v2 validation implementation v11

## Status

V11 implements the future production constructor, atomic publisher, and one-shot evaluation barrier from the frozen v10/v10.1 contracts. This freeze does not generate a validation population, publish a one-shot ledger or result, run validation inference, fit a model, recalibrate a detector, or access E10/E11.

## Constructor and publisher

The constructor verifies v9, v10, and v10.1 hashes before opening a future source artifact. It derives fresh `E1V2V10_1_######` validation campaigns, uses only public-anchor semantics and Philox streams, preserves common random numbers, applies all nine causal mechanisms, writes bounded JSONL chunks to same-filesystem staging, validates identities/counts/no-op conditions, fsyncs files, atomically renames the completed population, and writes its completion manifest last.

The production path is explicit (`construct --execute`) and is not invoked by verification. Existing destination, completion, ledger, result, protected E10/E11 path, malformed staging, singleton, or identity conflicts fail closed.

## One-shot barrier and evaluator

Before any future validation read, `claim_one_shot` creates an immutable `IN_PROGRESS` ledger with the v9/v10/v10.1/v11 bindings, locked D0 and D0–D5 identities, population identity, CUDA/LightGBM evidence, and false access attestations. A crash after that claim consumes the authorization; later attempts are refused. Terminal audit records are append-only.

The evaluation accounting path accepts only exactly six locked families, preserves D0 as the only confirmatory primary, reports D0–D5 descriptively without reselection, maps the event-recall gate to micro incident recall, and uses exactly 2,000 deterministic campaign-cluster bootstrap replicates with NumPy linear percentiles. The CUDA boundary rejects CPU, OpenCL, Intel, wrong-device, wrong-version, and wrong-library identities before inference.

## Test boundary

All v11 tests use temporary synthetic roots and synthetic records. They exercise atomic staging, interruption, singleton flock behavior, ledger claim ordering, no-op/budget/telemetry semantics, allocation balance, bootstrap reproducibility, feature hiding, schema validation, and CUDA rejection. Production validation paths and quarantined E10/E11 directories are never opened or enumerated.
