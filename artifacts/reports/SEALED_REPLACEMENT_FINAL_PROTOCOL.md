# Sealed replacement-final protocol proposal

This is a governance proposal only. No replacement protected dataset, record, label, manifest, count, hash, cache, or result has been created or accessed.

Because count metadata from the legacy protected split was previously disclosed, any future final claim should use a newly commissioned replacement rather than the legacy protected split. An independent custodian should generate or acquire the replacement after the E1-v2 preregistration and all model locks are committed.

The custodian should keep construction seeds, records, labels, counts, distributions, and storage identities unavailable to the development team. The evaluation interface should accept only a frozen container or commit identity and return a signed, aggregate result after one execution. It must reject any artifact whose protocol, code, model, prompt, calibration, threshold, or split hash differs from the authorized lock.

Authorization should be split into two explicit acts: sealing the replacement and permitting the one-shot final evaluation. Failed infrastructure runs may resume only from opaque identity-matched checkpoints; partial predictions and metrics must remain inaccessible. Debugging, tuning, parser changes, model selection, calibration, and threshold adjustment using replacement evidence are prohibited.

The replacement must be campaign-disjoint from every development and E1-v2 validation campaign, chronologically valid, sufficiently powered by a preregistered analysis, and audited by the independent custodian before unsealing aggregate results. This proposal neither authorizes nor performs those actions.
