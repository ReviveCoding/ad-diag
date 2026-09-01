# E2-E9 dependency invalidation audit

Checkpoint: `9c958e735c5d97fc174de02ce1d3754ab69e19a8`

The initial audit used only explicitly partitioned non-final metadata after the loader correction. E0 and E1 outputs were not material inputs to E2-E9.

| Stage | Initial decision | Completed action | Closure validation | Reason |
|---|---|---|---|---|
| E2 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
| E3 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
| E4 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
| E5 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
| E6 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
| E7 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
| E8 | REUSE | REUSED | VALID | Reusable: E8 is a standalone chronological memory-policy simulation; its two material coverage artifacts still match. The old generic split manifest field was not a semantic E8 input. |
| E9 | REGENERATE | REGENERATED | VALID | Invalidated: the prior run recorded the legacy combined-cache split identity. Regenerate from the role-partitioned non-final cache; identity-valid per-request model outputs may be reused, but the stage manifest/result must be refreshed. |
