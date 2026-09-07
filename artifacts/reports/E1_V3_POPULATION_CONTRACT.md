# E1-v3 population construction contract

The E1-v3 population implementation is frozen at contract SHA-256
`98cee81fca87ec6e77c3a2340e909932d84045eaf28ce522552ccaf79a2db7d6`
and candidate-lock SHA-256
`01b6d9461899e52be2b7fa4c0345e3c6d9f7d6628b434514abe3c1f1e5df45bd`.
This implementation freeze follows the calibration lock, as required for
population construction, but did not use calibration metrics or change the
population size, cells, seed namespace, or acceptance gates frozen in the
original preregistration.

The population contains 270 new campaign identities. The 180 fault campaigns
form the exact Cartesian product of nine committed causes and 20 frozen
severities; 90 campaigns are clean. All effective Philox keys use new master
seed `2026090603` and E1-v3-only campaign identities. Records start on
2036-01-07, use only public anchor tables, and are temporally and campaign
isolated from the development partitions. No prior validation record is read.
The constructor explicitly adapts every draw made by the inherited causal
mechanism to the new master seed; a pre-construction audit caught and corrected
an initial implementation that changed campaign keys but not that scalar seed.
The inherited hidden-field list is validated once per shard and cached only for
that shard; this removes repeated invariant schema work without changing rows.

Each campaign is an individually hashed JSONL shard. Construction checkpoints
every completed shard atomically, verifies a checkpoint before reuse, and
publishes the completed directory by same-filesystem atomic rename. The
independent verifier validates only the closed completion manifest, inventory,
sizes, and SHA-256 hashes; it cannot parse raw records.
