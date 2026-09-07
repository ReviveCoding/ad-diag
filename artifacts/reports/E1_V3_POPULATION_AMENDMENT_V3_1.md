# E1-v3 population amendment v3.1

## Scope and disclosure

V3.1 is prospective to every E1-v3 validation-record read, but it is late-bound
relative to the completed 20-candidate calibration tournament. No validation
record, detector output, validation metric, E10 object, or E11 object was used
to design it. The D0 primary and all D0-D7 representative identities remain
unchanged.

## Root cause

The v3 constructor selected exactly one deterministic public-anchor pair for
each already-fixed campaign/cause/severity/onset cell. It finalized that anchor
before applying the committed causal `validate_no_op` predicate during shard
publication. At ordinal 17 (`BUDGET_EXHAUSTION`, severity 0.44), the selected
anchor's budget remained available throughout the 96-interval fault window.
The constructor therefore failed before publication. This is an omitted
allocation rejection/resampling step, not an impossible cell and not a change
to the scientific fault definition.

## Mechanical correction

The fixed 270 campaign identities, 9-by-20 fault-cell order, 90 clean cells,
severity values, onset draws, fault duration, causal equations, master seed,
seed namespace, common-random-number streams, record schema, candidate lock,
and acceptance gates are unchanged. Attempt zero exactly reproduces the v3
anchor draw. If and only if the committed no-op predicate rejects that draw,
v3.1 advances deterministically to draw ordinal `cell + attempt * 270` and
accepts the first eligible public-anchor pair, up to the fixed 100,000-attempt
bound. Clean cells retain attempt zero.

Accepted-anchor and shard checkpoints are written durably. Resume re-derives
and verifies each accepted anchor and hash-verifies every completed shard.
Publication uses a v3.1-specific same-filesystem staging directory, validates
the closed completion schema, fsyncs, and atomically renames. Historical v3
failure evidence is neither edited nor replaced.

The read-only population verifier checks the frozen identities, allocations,
anchor resampling evidence, eligibility predicates, canonical inventory,
file hashes and sizes, record schemas, campaign isolation, complete 15-minute
temporal coverage, cell labels, row counts, budget-exhaustion invariant, and
pre-evaluation access counters without computing detector performance.
