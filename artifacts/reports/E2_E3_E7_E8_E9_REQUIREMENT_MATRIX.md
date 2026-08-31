# E2/E3/E7/E8/E9 requirement matrix

Scope: Full-mode development evidence only. No protected final-stage records or labels were accessed.

| Stage | Required models/baselines | Required datasets/slices | Required metrics/checks | Evidence present | Gaps | Status |
|---|---|---|---|---|---|---|
| E2 | R0 logistic, R1 RF, R2 multiclass LightGBM, R3 OVR LightGBM | train architecture fit; dev selection; calibration-only probability calibration; policy-only thresholds | top-1, top-3, macro/micro F1, compound Jaccard, log loss, Brier, ECE, per-fault/slice; R2/R3 CUDA; leakage isolation | R0-R3 measured; R2/R3 use `cuda`, device 0, NVIDIA RTX; top-1, macro/micro F1, Jaccard, Brier; campaign-disjoint manifest | GPU 1-vs-2 worker benchmark, top-3, log loss, ECE, per-fault/slice tables, recorded per-label threshold protocol | ITERATE |
| E3 | Frozen B2 | routine single, compound, severity, missing telemetry, conflicting evidence, unseen compound, regime shift, telemetry corruption | preserve contrary findings; no final tuning; per-slice RCA metrics | All named slices reported with row counts and multilabel metrics | Conflicting/regime slices are derived, not independently injected; unseen-compound disjointness from training pairs is not proven | ITERATE |
| E7 | RAG0 none, RAG1 BM25, RAG2 dense, RAG3 hybrid, RAG4 hybrid+temporal | versioned six-document corpus; dev+policy queries | Recall@5, MRR, EvidencePrecision@5; temporal leakage; downstream RCA/recovery/wrong action/unsupported evidence/cost; CUDA embeddings | All RAG0-RAG4 arms; 1,500 queries; retrieval metrics; zero temporal leaks; pinned MiniLM revision; Torch CUDA 12.8 on NVIDIA RTX | Downstream RCA, recovery, wrong-action, unsupported-evidence, and cost evaluation | ITERATE |
| E8 | static RAG, append-only memory, governed lifecycle | chronological development stream with change/staleness | future RCA, stale error, retrieval precision, critical wrong action, retirement time, memory size; lifecycle provenance | Static/append/governed comparison; stale error; time-to-retire; final RETIRED state | Single signature only; retrieval precision, wrong-action, memory-size, and threshold freeze provenance missing | ITERATE |
| E9 | B0, B1, B2, B3, B4, C5 | non-final policy/challenge replay with common random numbers | RCA correctness vs RecoveryRatio scatter/paired analysis; abstention/escalation protection; wrong action | B0/B2 replay; B2 RCA F1; RecoveryRatio, residual gap, escalation, wrong action | B1/B3/B4/C5 absent; paired/scatter and abstention-protection analyses absent | ITERATE |

## Leakage and provenance checks

- Split manifest: 6,000 incidents, campaign counts 180/70/50/50/75/75, zero campaign overlap, `final_accessed=false`.
- E2 CUDA models are tied to the Linux LightGBM library hash and NVIDIA device 0.
- E3, E7, E8, and E9 load only permitted train/dev/calibration/policy evidence.
- E6 reliability datasets separately prove zero campaign overlap and `final_splits_accessed=false`.
- No stage in this matrix qualifies for PASS while any mandatory row above remains missing.
