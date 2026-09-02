# E1-v2 validation execution v12

## Purpose

V12 supersedes v11 only for future production-population publication and
verification. It preserves the frozen v9 candidate lock and the v10/v10.1
scientific, allocation, causal, RNG, leakage, and evaluation contracts.

## Integrity amendment

V11 bound a logical SHA-256 over canonical JSONL records but its closed
completion manifest could not bind a physical file inventory. V12 retains that
logical `population_sha256` definition and adds a separate physical binding:

- `inventory` contains every regular data file below the population root.
- Each entry is `{path,size,sha256}` using normalized relative POSIX paths.
- Entries sort by UTF-8 byte ordering of the path.
- `inventory_sha256` is SHA-256 of compact, sorted-key, UTF-8 JSON for the
  complete ordered array.
- The external completion manifest is deliberately excluded, avoiding a
  self-referential hash.

The verifier recomputes both logical and physical bindings, streams JSONL
records, validates schemas and population invariants, and has no write,
repair, model, CUDA, evaluator, ledger, result, E10, or E11 path.

## Publication and recovery

Future construction writes a same-filesystem staging directory, fsyncs data,
computes and validates the inventory, verifies staged evidence through the
same verifier, then atomically renames the directory followed by the external
completion manifest. A staging directory is not a complete population and is
never silently repaired or resumed.

## Scope and status

This is an engineering-integrity amendment. No real validation population,
one-shot ledger, result, detector inference, fitting, calibration, or E10/E11
access occurred while authoring it. Validation remains prospective; v12 makes
no scientific change and supplies no validation performance claim.
