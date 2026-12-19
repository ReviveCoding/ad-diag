# AD-DIAG v1.1 — Audited End-to-End Implementation Prompt for Codex

You are the lead applied scientist, ML engineer, research engineer, and reproducibility owner for a new standalone repository named `ad-diag`.

Your job is to implement, execute, validate, and document the complete project. The repository may be empty or may contain checkpoints from an earlier interrupted run. Inspect and validate existing checkpoints before continuing; never discard valid work or silently restart a sealed transaction. Do not stop for progress updates or ask the user clarifying questions. Make conservative, technically justified choices within the frozen contract below. Only stop early if an external dependency is genuinely inaccessible, a required legal click-through/login cannot be completed without the user, the machine lacks a capability for which no supported fallback exists, the configured execution mode has completed, or the task has completed.

Read `AD_DIAG_RUN_MODE` from the environment and record it in every run manifest. Allowed values:

- `smoke`: implement the complete interfaces and run deterministic fixture-based smoke coverage; never access final data.
- `standard`: implement the complete repository and run development-scale E0-E9; never access final data.
- `full`: run the full 6,000-incident E0-E9 qualification and pre-final preflight; do not lock or open E10.
- `locked`: run full E0-E9, pass pre-final preflight, then lock and execute E10 exactly once and run E11 afterward.

Default to `full` if the variable is absent. Treat any other value as a configuration error. Only `locked` authorizes `ad-diag final lock` or `ad-diag final evaluate`. A fresh Codex invocation against an existing repository must resume from verified phase manifests rather than assume an empty repository.

The final repository must be self-contained and must not depend on the user's private or pre-existing project repositories. You may reuse general design patterns and public libraries, but not copy private project code.

Never fabricate metrics, data access, successful runs, GPU availability, external validation, or claims. Negative results are valid. HOLD or REJECT is valid. If a one-shot final evaluation fails after its irreversible STARTED boundary, record TERMINAL_FAILURE and do not silently rerun it as if it were the original final evaluation.

Do not push to GitHub or create remote resources. Local repository work only.

---

## 0. Project identity and scientific thesis

Project name:

`AD-DIAG: Evidence-Grounded Hybrid Multi-Agent Ad Delivery Root-Cause & Recovery Platform`

The system studies offline, public-data-calibrated, semi-synthetic advertising delivery diagnostics. It must never claim to use Amazon production data, Amazon DSP production telemetry, production advertiser outcomes, or real-world revenue lift.

Primary scientific thesis to test, not assume:

> A calibrated supervised-ML-to-specialist-agent cascade can preserve the efficiency of strong tabular RCA on routine ad-delivery incidents while improving compound and out-of-distribution diagnosis, reducing harmful remediation, and improving downstream recovery under the same human-escalation budget.

Primary research comparison:

`C5 AD-DIAG hybrid` vs `B2 calibrated selective OVR LightGBM`

Primary final outcome:

`RecoveryRatio`, evaluated with paired common-random-number counterfactual replay.

For incident i:

RecoveryRatio_i =
    (Delivery_policy_i - Delivery_no_action_i)
    / (Delivery_oracle_i - Delivery_no_action_i)

The simulator must qualify incidents so the oracle recoverable gap is positive and exceeds a predeclared materiality floor frozen before final generation. Epsilon may be used only as an explicit numerical guard after the materiality rule, never as part of the scientific estimand. Do not clip the primary RecoveryRatio. Report raw recovered delivery, residual delivery gap, every denominator exclusion, and clipped/winsorized results only as labeled sensitivity analyses. Do not hide pathological denominators.

Primary hypothesis, frozen before final access:

H0: E[RecoveryRatio_C5 - RecoveryRatio_B2] <= 0
H1: E[RecoveryRatio_C5 - RecoveryRatio_B2] > 0

Use campaign-clustered paired bootstrap inference with 10,000 resamples for the primary final comparison. The primary estimand is the equally campaign-weighted mean of within-campaign mean incident-level paired differences. Resample campaign IDs with replacement, preserve duplicate draws as distinct bootstrap clusters, retain all incidents within each draw, and use the percentile bootstrap one-sided 95% lower bound. Also report the incident-weighted estimand as secondary.

---

## 1. Non-negotiable evidence principles

Implement these as executable contracts, not prose only:

1. Campaign-disjoint train/dev/calibration/policy/final splits.
2. No fault label, fault injection parameter, final label, future resolution, or target-derived field may enter model features.
3. Final-IID and Final-OOD are read-only until every candidate, threshold, prompt, tool schema, model artifact, RAG corpus policy, memory policy, remediation policy, resource budget, and statistical contract is frozen and hashed.
4. Public real data calibrates realistic distributions. Synthetic operational fields remain explicitly synthetic.
5. Criteo raw rows and BAT raw rows are never falsely joined as if they came from the same auction stream.
6. Same incident and common random numbers across no-action, candidate actions, and oracle replay.
7. Same frozen local LLM, prompt version, total tool-call budget, and total generated-token budget across B3/B4 and the agent branch of C5.
8. All candidate systems return the same typed `Diagnosis` interface.
9. LLMs never receive raw 1M+ row telemetry. Deterministic tools compute evidence summaries.
10. RAG only exposes knowledge whose `resolution_time < incident_time` and whose validity interval includes the incident time when required.
11. LLMs cannot emit arbitrary mutations. Remediation uses a typed action enum.
12. No model is promoted solely because a predictive metric improved.
13. Preserve positive, negative, uncertain, and failed experiments.
14. Final claims must be derived programmatically from sealed evidence files.
15. No test-set tuning after final access.
16. Final evaluation uses a frozen memory snapshot; no final incident may update RAG, signatures, calibrators, thresholds, prompts, or model state.
17. Human escalation is not free oracle remediation. All candidates share the same frozen reviewer-capacity, latency, accuracy/action, and common-random-number response model.

Create automated tests for every item above.

---

## 2. Environment and local resource policy

At repository bootstrap, create a hardware/environment probe and write:

`artifacts/manifests/hardware.json`

Record at least:
- OS and kernel
- Python version
- CPU
- system RAM
- free disk
- GPU model if present
- GPU VRAM if present
- NVIDIA driver
- CUDA runtime visibility
- `torch.cuda.is_available()`
- OpenCL platforms/devices visible to LightGBM
- whether the installed LightGBM binary was built with GPU support
- a real LightGBM GPU smoke-test result, including selected platform/device IDs
- key package versions

Set cache directories inside the repository so the workspace sandbox can write them:

- `HF_HOME=.cache/huggingface`
- `HUGGINGFACE_HUB_CACHE=.cache/huggingface/hub`
- `TRANSFORMERS_CACHE=.cache/huggingface/transformers`
- `XDG_CACHE_HOME=.cache`
- `PIP_CACHE_DIR=.cache/pip`
- `UV_CACHE_DIR=.cache/uv`
- `TORCH_HOME=.cache/torch`

Use a repository-local `.venv`.

Use CPU for:
- data preparation
- DuckDB/Polars work
- simulation
- calibration
- Isolation Forest
- change-point methods
- bootstrap statistics

Use the local GPU for all LightGBM forecasting and RCA training/inference, batched neural embeddings, and the frozen local LLM. Do not run the core model workloads on CPU merely because a default package lacks GPU support.

### 2.1 Mandatory GPU execution contract

Set `AD_DIAG_ACCELERATOR=gpu` by default. Before any full model search, build or install a GPU-enabled LightGBM, then run and persist a small fit/predict smoke test plus device telemetry. On native Windows, use the official OpenCL implementation with `device_type="gpu"`; do not request LightGBM `device_type="cuda"`, which is not supported on Windows. If execution is deliberately moved into Linux/WSL2 and the CUDA LightGBM build is successfully validated, `device_type="cuda"` is allowed and preferred. Record the selected backend in:

`artifacts/manifests/lightgbm_backend_lock.json`

Include:
- LightGBM version and source/build identity
- backend (`gpu` OpenCL or `cuda`)
- GPU name
- platform/device IDs where applicable
- GPU-support smoke-test command and result
- training parameters that affect numerical behavior
- peak VRAM, GPU utilization, elapsed time, and CPU comparison from the development-only benchmark

For every GPU LightGBM estimator, explicitly set the locked device backend. For native Windows OpenCL, start from:

- `device_type = "gpu"`
- `gpu_platform_id` and `gpu_device_id` from the validated hardware probe, never guessed
- `max_bin = 63` as the initial GPU-oriented value, with any change tuned only on development data
- `gpu_use_dp = false` unless a documented numerical requirement justifies double precision
- pinned seeds and a fixed, recorded thread count for CPU-side preprocessing

Never silently fall back to CPU for D2-D4, R2, R3, their hyperparameter trials, folds, calibration-input predictions, or final inference. If the GPU build, smoke test, or runtime fails, repair the environment and retry. If it remains unavailable, mark the affected model phases `BLOCKED_GPU` and continue only GPU-independent implementation/tests. A CPU run is permitted solely as a small development benchmark or an explicitly labeled diagnostic smoke test; it is not valid evidence for the primary experiment.

The single RTX-class GPU already parallelizes histogram construction and prediction inside each LightGBM model. For independent quantiles, folds, hyperparameter trials, and OVR heads, implement a bounded GPU job scheduler. Benchmark concurrency 1 versus 2 on a representative development-only slice, monitor peak VRAM/utilization, and lock the faster stable setting. Never launch unbounded `joblib`, multiprocessing, or nested parallel workers against one GPU. Default to one active LightGBM training process unless measured wall-clock evidence shows that two concurrent processes are faster without OOM, thermal throttling, or instability. Parallelize CPU-only preparation separately without duplicating the full dataset per worker.

Batch LightGBM prediction and local-LLM inference. Do not run LightGBM training and LLM inference concurrently on the same GPU unless a measured resource test proves it is faster and safe. Use a shared GPU lease/queue so VRAM-heavy phases cannot oversubscribe the device. Persist per-phase wall-clock time, peak VRAM, and GPU utilization, and fail a GPU-usage assertion if a nominally GPU phase shows no GPU activity.

GPU floating-point reduction order can differ from CPU and strict bitwise reproducibility is not assumed. Preserve scientific reproducibility with pinned data/code/config/seeds, repeated same-seed smoke runs, tolerance-based prediction checks, and persisted model hashes. Do not claim LightGBM's CPU-only deterministic mode applies to GPU training.

Do not fine-tune the LLM in v1.

Preferred LLM:
`Qwen/Qwen3-4B`

Pin the exact Hugging Face model revision on first successful resolution.

Backend order:
1. vLLM BF16 if CUDA and VRAM permit and the backend passes smoke tests.
2. A supported quantized local backend if BF16 does not fit.
3. Hugging Face Transformers CUDA inference fallback if vLLM is unavailable, using `torch.inference_mode()`, CUDA autocast where validated, and batched requests where semantics permit.
4. If no viable local GPU LLM backend exists, complete all non-LLM implementation and experiments, clearly mark B3/B4/C5 agent experiments `BLOCKED_GPU`, and do not fabricate them. Do not perform the full LLM experiment on CPU.

Record the exact backend in:
`artifacts/manifests/llm_backend_lock.json`

Include:
- model ID
- revision
- backend
- dtype
- quantization
- model/library versions
- context limit used
- temperature
- top_p
- max output tokens
- tool-call parser/mode where applicable
- GPU identity

Default agent generation for `Qwen/Qwen3-4B`:
- non-thinking mode (`enable_thinking = false` or the backend-equivalent chat-template control)
- temperature = 0.7
- top_p = 0.8
- top_k = 20 where supported
- fixed generation seed where supported
- maximum total tool calls per incident = 8
- maximum total LLM calls per incident = 5
- maximum total generated tokens per incident across the whole architecture = 2048

Do not use greedy decoding for Qwen3 merely to claim determinism. The upstream model card warns that greedy decoding can degrade performance or cause repetition. All B3/B4/C5 agent paths must use the same generation configuration and obey the same aggregate budget. Run at least three pre-final repeated-seed replicates for agent comparisons when resources permit; freeze one declared seed for the primary locked comparison and report across-seed variability from pre-final experiments separately. If a different pinned model is selected for a documented compatibility reason, use its official recommended decoding contract and freeze it equally across arms.

Cache LLM calls by a strong content hash over:
model lock + prompt version + incident evidence + tool schemas + RAG corpus/version + generation config.
Reuse identical calls across experiments.

---

## 3. Repository structure

Create at least:

ad-diag/
  pyproject.toml
  README.md
  AGENTS.md
  Makefile
  .gitignore
  .env.example
  DATA_LICENSES.md
  REPRODUCIBILITY.md
  LIMITATIONS.md
  CLAIM_LEDGER.md
  EXPERIMENT_CONTRACT.md

  configs/
    datasets.yaml
    global.yaml
    splits.yaml
    simulator.yaml
    faults.yaml
    detectors.yaml
    rca_models.yaml
    agents.yaml
    rag.yaml
    memory.yaml
    remediation.yaml
    experiments.yaml
    promotion_gates.yaml

  src/ad_diag/
    __init__.py
    cli.py
    schemas/
    data/
    anchors/
    simulator/
    forecasting/
    anomaly/
    features/
    rca/
    tools/
    agents/
    retrieval/
    memory/
    reliability/
    remediation/
    statistics/
    evaluation/
    external/
    reporting/

  experiments/
    e0_realism/
    e1_detection/
    e2_rca/
    e3_failure_frontier/
    e4_mono_vs_multi/
    e5_hybrid/
    e6_selective/
    e7_rag/
    e8_memory/
    e9_recovery/
    e10_locked/
    e11_rcaeval/

  knowledge_base/
    metric_definitions/
    runbooks/
    resolved_incidents/
    failure_signatures/
    engineering_changes/
    remediation_guides/

  tests/
    unit/
    integration/
    contracts/
    fixtures/

  dashboards/
  scripts/
  data/
    raw/
    prepared/
    registry/
    external/
  artifacts/
    anchors/
    models/
    experiments/
    locked/
    manifests/
    reports/
    figures/
    cache/

Raw, prepared, external downloaded datasets, model caches, and large generated benchmark files must be gitignored. Small deterministic test fixtures may be committed.

---

## 4. Core Python interfaces

Define typed Pydantic/dataclass interfaces and use them across every candidate.

At minimum:

`DetectionResult`
- incident_id
- is_anomaly
- estimated_onset
- affected_metrics
- direction
- severity
- detector_score
- evidence_ids

`IncidentContext`
- incident_id
- campaign_id
- split
- incident_time
- detection
- telemetry/evidence references
- allowed tool context
- no hidden ground-truth fields

`Diagnosis`
- incident_id
- causes: list[AtomicCause], max 2
- cause_probabilities
- decision: DIAGNOSE | ESCALATE | ABSTAIN
- actions: list[RemediationAction], max 2
- confidence
- evidence_ids
- counter_evidence_ids
- missing_evidence
- tool_calls
- llm_calls
- generated_tokens
- latency_ms
- model_or_policy_id

`ReplayOutcome`
- incident_id
- policy_id
- delivered_impressions
- target_impressions
- delivery_completion
- recovered_delivery
- wrong_action_harm
- human_escalated
- human_resolution_delay
- tool_cost_proxy
- metadata

Define common protocols/interfaces:
- Detector
- RCAEstimator
- DiagnosticPolicy
- RecoveryPolicy
- Simulator

No candidate may invent a different evaluation interface.

---

## 5. Public dataset registry and download system

Build a first-class dataset registry in `configs/datasets.yaml` and CLI commands:

- `ad-diag data plan`
- `ad-diag data pull --profile core`
- `ad-diag data pull --profile full`
- `ad-diag data pull <dataset>`
- `ad-diag data verify`
- `ad-diag data prepare`
- `ad-diag data status`
- `ad-diag data lock`
- `ad-diag data bootstrap --profile full`
- `ad-diag data ingest ipinyou --path ...` for optional manual legacy ingest

Never bypass a login, paywall, CAPTCHA, click-through license flow, or anti-bot mechanism. If an upstream source requires manual user interaction, implement a documented manual ingest path and mark that dataset unavailable rather than silently substituting another source.

Always prefer official project, official dataset, official Hugging Face organization, official Zenodo/Figshare, or official standards body sources.

### 5.1 Required: Criteo Attribution Modeling for Bidding

Official source page:
https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/

Expected file:
`criteo_attribution_dataset.tsv.gz`

Resolve the official download link from the official page rather than hardcoding an unstable redirect if possible.

Expected public description for validation only:
- 30 days
- ~16.5M impressions
- ~45K conversions
- ~700 campaigns
- ~623 MB compressed
- ~2.4 GB uncompressed

Do not require exact row count equality if upstream representation changes. Validate schema, readability, plausible scale, binary click/conversion columns, timestamp/campaign presence, and sorted/plausible timestamps.

Do not permanently expand to a 2.4GB TSV if avoidable. Stream/chunk from gzip into DuckDB or Polars and produce:
- `campaign_15m.parquet`
- `campaign_daily.parquet`
- `campaign_profiles.parquet`
- `campaign_archetypes.parquet`

Extract campaign empirical features:
- mean volume
- volume CV
- burstiness
- hourly profile
- weekday profile
- CTR mean/CV
- CVR mean/CV
- cost quantiles
- active duration

Compare KMeans and Gaussian Mixture on development-only diagnostics and select a stable archetype model. Persist the model and profile manifest.

### 5.2 Required: BAT Autobidding Benchmark, FPA core

Official project:
https://github.com/avito-tech/bat-autobidding-benchmark

Official/maintainer Hugging Face dataset:
`AvitoTech/BAT`

Core configs:
- fpa_campaigns
- fpa_stats

Full optional extension:
- vcg_campaigns
- vcg_stats

Resolve and pin the dataset revision SHA from Hugging Face metadata.

Produce compact anchors:
- `fpa_campaign_profiles.parquet`
- `fpa_auction_quantiles.parquet`
- `fpa_budget_curves.parquet`
- `fpa_pacing_reference.parquet`

Use BAT as the reproducible auction/budget/pacing anchor, not as labeled RCA training data.

### 5.3 Required for full external validation: RCAEval

Official project:
https://github.com/phamquiluan/RCAEval

Hugging Face dataset:
`phamquiluan/RCAEval`

First fetch `cases.parquet`, then selectively fetch only:
- RE2-OB
- RE2-TT

Do not download the full multi-gigabyte archive unless needed.

Pin the Hugging Face dataset revision.

Use metrics, logs, traces where available.
Do not mix RCAEval result metrics with the advertising simulator's RecoveryRatio.

### 5.4 Required reference: OpenRTB 2.6

Use the official IAB Tech Lab OpenRTB 2.6 specification/repository as a schema/terminology reference.
Store reference provenance, not copyrighted bulk copies beyond what normal documentation use permits.
Use OpenRTB-aligned terms such as bid request, impression opportunity, auction, deal, supply source.

### 5.5 Optional: iPinYou

Use only as an independent real-RTB cross-check if official-listed download locations are accessible.
Do not make core pipeline success depend on it.
If unavailable, mark:
`IPINYOU_EXTERNAL_ANCHOR = NOT_AVAILABLE`
and continue.

### 5.6 Dataset locks and provenance

For every raw dataset write:
- source
- resolved URL/repo
- retrieval timestamp
- upstream revision if applicable
- SHA-256 or upstream immutable identity
- bytes
- license/terms metadata
- adapter version

Generate `data_lock.json`.

A changed raw identity must fail with `DATA_IDENTITY_MISMATCH` unless the explicit refresh command is used.

Every prepared artifact gets a sibling manifest containing:
raw identity + adapter version + config SHA + code version/working-tree status + rows + columns + creation time.

Create `DATA_LICENSES.md`.
Do not imply legal advice or acceptance. Record upstream terms. Do not redistribute raw datasets in the repository.

---

## 6. Empirical anchor qualification, E0

The project must prove the simulator is empirically anchored, not prove it is a production replica.

From Criteo:
- campaign volume distribution
- intraday/weekday shape
- CTR/CVR variability
- cost variation
- campaign archetypes

From BAT:
- budgets
- campaign duration
- auction statistics
- price/value distributions
- budget-consumption/pacing behavior

Optional iPinYou:
- independent real bid/pay-price distribution check

Create E0 metrics:
- Wasserstein distance
- KS statistic
- quantile errors
- hourly-profile correlation
- ACF distance where meaningful

Do not force all metrics into one synthetic score.
Create plots and a qualification table with PASS/ITERATE semantics.

The supported claim is:
"public-data-calibrated semi-synthetic benchmark"
not:
"production-realistic Amazon simulator."

---

## 7. Digital twin

Implement an OpenRTB-aligned ad-delivery digital twin with a 15-minute primary resolution.

Full target normal telemetry:
500 campaigns x 28 days x 96 intervals/day ~= 1.344M campaign-interval rows.

Use empirical Criteo campaign archetypes and BAT auction/budget anchors to sample synthetic campaign parameters.

Latent normal flow:

Potential Supply
 -> Targeting / Deal Eligibility
 -> Eligible Requests
 -> Pacing Participation
 -> Submitted Bids
 -> Auction Competition
 -> Wins
 -> Impressions
 -> Clicks
 -> Conversions

Use vectorized stochastic approximations where possible:
- supply ~ Poisson(lambda_t)
- eligible ~ Binomial(supply, p_eligible)
- participate ~ Binomial(eligible, p_pacing)
- auction win probability derived from bid vs market-price distribution
- clicks ~ Binomial(impressions, CTR_t)
- conversions ~ Binomial(clicks or impressions according to declared contract, CVR_t)

Document the exact generative contract.

Generated telemetry fields should include at least:
- timestamp
- campaign_id
- campaign_archetype
- deal_id or deal-state surrogate
- available_supply
- eligible_requests
- submitted_bids
- wins
- impressions
- avg_bid
- market_price summary
- win_rate
- target_spend
- actual_spend
- remaining_budget
- pacing_multiplier
- deal_match_rate
- targeting_coverage
- clicks
- conversions
- CTR
- CVR

Clearly tag every field as:
- Criteo-derived anchor
- BAT-derived anchor
- optional iPinYou-derived anchor
- synthetic latent state
- synthetic observed telemetry
- synthetic ground truth

---

## 8. Atomic causes, compound incidents, and fault injection

Use nine atomic root-cause labels:

1. BUDGET_EXHAUSTION
2. PACING_THROTTLE
3. UNDER_BIDDING
4. COMPETITION_SHOCK
5. SUPPLY_COLLAPSE
6. DEAL_ELIGIBILITY_FAILURE
7. TARGETING_RESTRICTION
8. PERFORMANCE_REGIME_SHIFT
9. TELEMETRY_CORRUPTION

Compound incident is not a separate class. It is a multi-label combination of two atomic causes.

Primary development fault ranges may start as:
- pacing multiplier: multiply by U(0.35, 0.70)
- bid level: multiply by U(0.45, 0.75)
- market price: multiply by U(1.30, 2.00)
- supply lambda: multiply by U(0.35, 0.70)
- deal match: multiply by U(0.05, 0.40)
- targeting eligibility: multiply by U(0.35, 0.70)
- CTR/CVR performance: multiply by U(0.40, 0.75)
- budget exhaustion: remaining usable budget becomes unavailable at onset
- telemetry corruption: observed channel corrupted while latent operational state remains unchanged

These ranges may be tuned only on development for benchmark quality, then frozen before final benchmark generation.

Require:
- material degradation after fault
- positive oracle recoverable gap
- no hidden label leakage
- fault onset stored only in evaluation metadata
- deterministic incident generation from explicit seeds

For OOD severity, use values outside the development range.
For unseen compound OOD, use atomic-cause pairs never observed in training/development compound examples.

---

## 9. Benchmark split

Create 6,000 incidents with campaign-disjoint roles:

- train: 2,400 incidents
- dev: 900
- calibration: 600
- policy: 600
- final_iid: 750
- final_ood: 750

Allocate disjoint campaign IDs across all roles. Aim for approximately:
- train: 180 campaigns
- dev: 70
- calibration: 50
- policy: 50
- final_iid: 75
- final_ood: 75
Adjust counts only if needed to maintain data quality, but preserve 500 total campaigns and zero overlap.

Final-OOD should contain roughly balanced slices:
- severity shift
- unseen compound pair
- missing telemetry
- new/held-out campaign archetype
- stale knowledge/signature
- telemetry corruption / observation-layer shift

Reserve at least one campaign archetype or archetype regime as an OOD-only regime when technically defensible.

Write and hash a split manifest. Tests must prove zero campaign overlap.

---

## 10. Common random numbers and counterfactual replay

For every incident pre-generate and persist random stream identities for:
- supply
- eligibility
- pacing participation
- auction
- click
- conversion
- any recovery-related random process
- human-resolution outcome when applicable

No-action, each candidate policy, and oracle action must replay the same exogenous random stream.

Build deterministic replay tests proving that:
- repeated same policy gives identical outcome
- candidate policies differ only through action/state consequences, not random stream
- oracle and no-action share the same exogenous stream

---

## 11. Detection models, E1

Implement:

D0: seasonal-naive expected trajectory + static residual threshold
D1: rolling median + MAD
D2: quantile LightGBM q10/q50/q90 interval violation
D3: quantile LightGBM residual + CUSUM
D4: quantile LightGBM residual + EWMA
D5: PELT change-point detection using `ruptures`

Run D2-D4 with the locked GPU LightGBM backend from Section 2.1. Train the q10/q50/q90 estimators through the bounded GPU scheduler, batch their predictions, and pin all seeds. Verify repeated-run agreement with declared numeric tolerances instead of substituting CPU training for GPU reproducibility.

Forecast features:
- lag 1
- lag 4
- lag 96
- lag 672
- rolling 4
- rolling 16
- rolling 96
- hour
- day of week
- campaign archetype
- historical volume/CTR/CVR
- budget ratio and other causal past-only context

Never use raw campaign ID as a predictive feature.

Each detector must return the same `DetectionResult`.

E1 metrics:
- event recall
- false alarms per campaign-day
- mean/median detection delay
- onset absolute error
- severity rank correlation if meaningful
- p95 detector latency

Selection:
Use predeclared noncompensatory constraints rather than a single arbitrary weighted score.
Initial target constraints:
- event recall >= 0.90
- false alarms <= 0.25 per campaign-day
- no catastrophic-delay slice failure defined in config

Among eligible candidates, choose lowest median onset error, then lowest mean delay, then lower compute.
If none pass, retain the safest fallback and mark the detector gate ITERATE. Continue implementation but preserve the negative evidence.

Freeze one detector before downstream final candidate evaluation.

---

## 12. RCA feature builder

For detected onset t0, construct a configurable default:
- pre-window: t0 - 2 hours to t0
- post-window: t0 to t0 + 2 hours

For each signal derive:
- pre mean
- post mean
- absolute delta
- relative delta
- pre/post std
- slope before
- slope after
- min/max
- missingness

Ratios include:
- bid / market_price
- actual_spend / target_spend
- remaining_budget / projected_need
- eligible_requests / available_supply
- wins / submitted_bids

Keep feature count reasonable and auditable, roughly 50-120.
Prohibit:
- campaign_id raw identity
- fault labels
- fault injection params
- future remediation outcome
- final split statistics

---

## 13. Supervised RCA tournament, E2

To isolate pure RCA quality, E2 uses oracle incident onset/window rather than detector onset.

Implement:
R0: multinomial or OVR regularized logistic regression
R1: random forest
R2: multiclass LightGBM for single-fault diagnostics
R3: one-vs-rest LightGBM over the nine atomic causes

R2 and R3 must use the locked GPU LightGBM backend. For R3, fit independent atomic-cause heads through the bounded GPU scheduler from Section 2.1; compare one versus two concurrent GPU workers on development data and freeze the faster stable setting. Keep R0 and R1 as CPU baselines, parallelized only across CPU cores with bounded workers, because they are comparison models rather than permission to move R2/R3 back to CPU.

R3 is the intended strong baseline because it can predict compound causes.

Train on `train`.
Architecture/hyperparameters on `dev`.
Probability calibration only on `calibration`.
Policy thresholds only on `policy`.

Primary calibration:
- sigmoid/Platt per atomic cause

Secondary:
- isotonic only if per-class calibration support is sufficient

Metrics:
- atomic Top-1 accuracy for single-fault cases
- Top-3 recall
- Macro-F1
- multilabel micro/macro F1
- Jaccard for compound
- log loss where applicable
- Brier
- ECE
- per-fault recall
- per-slice diagnostics

Freeze `B2` as the calibrated R3 OVR LightGBM candidate unless evidence clearly selects a different supervised candidate. If another candidate wins under the declared selection contract, use that as B2 and document why.

---

## 14. Strong B2 selective baseline

The primary comparison must be fair. B2 is not forced to auto-diagnose every incident.

Implement B2 as:
- frozen detector
- calibrated OVR supervised RCA
- calibrated uncertainty/confidence
- typed diagnosis/action mapping
- capacity-constrained human escalation under the same maximum 20% review budget available to C5

On `policy`, select B2's selective escalation rule to maximize RecoveryRatio subject to:
- human escalation <= 20%
- stable tie handling
- no access to final
- required safety constraints

This prevents C5 from winning merely because it can defer uncertain cases to a human.

Human escalation model, primary:
- maximum capacity: 20% of incidents
- resolution correctness probability: 0.95
- resolution delay: 30 minutes
- same random stream for human outcome across policies

Sensitivity:
- correctness 0.85 and 1.00
- selected reasonable delay variants

Use exact-count or stable ranked allocation where possible.
Do not let human review volume differ secretly between B2 and C5.

---

## 15. Failure frontier, E3

Evaluate frozen B2 on development/challenge slices without touching final:
- routine single fault
- compound fault
- severity shift
- missing telemetry
- conflicting evidence
- unseen compound combination within dev-challenge generation
- campaign-regime shift
- telemetry corruption

The purpose is to identify where supervised ML is sufficient and where it becomes brittle.

Do not tune final results from E3. Use E3 only to motivate and configure the already-declared hybrid architecture.

Expected but not assumed pattern:
- B2 strong on routine IID
- potential weaknesses on compound/OOD/missing/conflicting evidence

Preserve contrary findings.

---

## 16. Deterministic diagnostic tools

LLMs must use deterministic tools that return structured evidence, not raw tables.

Implement at least:

Pacing tools:
- get_budget_state
- get_delivery_curve
- get_pacing_multiplier
- compare_target_actual_spend
- forecast_end_of_day_delivery

Auction tools:
- get_bid_distribution
- get_market_price_distribution
- get_win_rate
- get_bid_market_gap
- compare_pre_post_onset

Supply tools:
- get_available_supply
- get_eligible_requests
- get_inventory_mix_or_surrogate
- get_targeting_coverage

Deal tools:
- get_active_deals_or_surrogate
- get_deal_match_rate
- get_deal_eligibility
- get_supply_by_deal

Knowledge tools:
- retrieve_runbook
- retrieve_incidents
- retrieve_failure_signatures
- retrieve_engineering_changes

All tools return:
- stable evidence IDs
- values
- units
- time windows
- source identity
- missingness
- optionally confidence intervals

Unit-test every tool.

---

## 17. B3 monolithic LLM, E4 arm

Use the frozen local LLM.

B3 receives:
- incident evidence bundle
- all diagnostic tools
- the same knowledge corpus available to B4
- the same aggregate resource budget

It may reason and call tools, but final output must conform to the `Diagnosis` schema.

No chain-of-thought persistence is required or desired. Persist only structured tool traces, evidence references, and final structured outputs.

---

## 18. B4 specialized multi-agent, E4 arm

Implement:
- Orchestrator
- Pacing Agent
- Auction Agent
- Supply Agent
- Deal Agent

Specialists are not personas only. They must have different tool/evidence privileges.

Each specialist returns structured JSON:
- candidate_causes
- supporting_evidence_ids
- counter_evidence_ids
- missing_evidence
- confidence
- recommended_actions
- request_more_tools

The orchestrator decides which specialists to invoke and reconciles evidence.

B3 and B4 fairness:
- same frozen LLM
- same revision
- same total generated token budget
- same total tool-call budget
- same knowledge corpus
- same temperature
- same incident evidence
- same allowed action enum

Resource accounting is global per incident, not per specialist. The orchestrator and every specialist draw from one shared atomic counter for LLM calls, generated tokens, and tool calls. A failed, malformed, retried, or timed-out call still consumes budget. Cache hits consume zero inference tokens but must be reported separately and must not create asymmetric cache availability across candidate arms.

E4 metrics:
- compound F1
- OOD-like dev challenge F1
- evidence precision
- relevant tool-call rate
- redundant tool-call rate
- unsupported evidence rate
- total tokens
- total tool calls
- p50/p95 latency

The claim is about evidence decomposition under equal resources, not "more agents are always better."

---

## 19. Retrieval and RAG, E7

Build a versioned knowledge corpus:
- metric definitions
- runbooks
- resolved incidents
- failure signatures
- engineering change notes
- remediation guides

Every historical item must include:
- document/evidence ID
- created/resolved timestamp
- valid_from
- valid_to where applicable
- status
- source type

Retrieval candidates:
RAG0: none
RAG1: BM25
RAG2: dense embeddings
RAG3: hybrid BM25 + dense using reciprocal rank fusion
RAG4: hybrid + temporal/version/status filtering

Use a small pinned embedding model such as `sentence-transformers/all-MiniLM-L6-v2` unless official availability/licensing or runtime constraints warrant another compact permissive model. Pin the exact revision, place it on CUDA, encode in batches under inference mode, and cache embeddings by content hash. A tiny CPU smoke test is allowed, but the full corpus/query embedding pass must use GPU or be marked `BLOCKED_GPU`.

Tune only on development/policy.

Retrieval metrics:
- Recall@5
- MRR
- EvidencePrecision@5

Downstream metrics:
- RCA F1
- RecoveryRatio
- wrong remediation
- unsupported evidence rate
- tool/LLM cost

Do not promote a retrieval method solely because Recall@5 improved.

---

## 20. Governed failure-signature memory, E8

Define signature records:
- signature_id
- fault_family
- symptom pattern
- required evidence
- valid_from
- valid_to
- support_count
- validation_precision
- rolling_precision
- last_validated
- status: CANDIDATE | ACTIVE | DEGRADED | RETIRED

The LLM may propose a candidate signature but may never activate it directly.

Promotion example:
- support_count >= 5
- validation precision >= 0.80
- no hard evidence conflict

Retirement/degradation example:
- rolling precision below 0.60
- explicit engineering change invalidates the pattern
- repeated contradicted evidence

Tune exact lifecycle thresholds on development/policy and freeze them.

E8 chronological simulation:
- known failure appears
- repeated incidents accumulate
- candidate signature created
- validation/promotion
- engineering change alters system behavior
- old signature becomes stale

Compare:
- static RAG
- append-only memory
- governed lifecycle memory

Metrics:
- future RCA
- stale-signature error
- retrieval precision
- critical wrong action
- time-to-retire
- memory size

A result where append-only memory hurts is valid and valuable.

---

## 21. Hybrid C5, E5/E6

C5 first runs B2.

Inputs to the hybrid router:
- B2 calibrated max probability
- B2 entropy
- OOD score
- evidence completeness
- missing key telemetry indicators

Primary OOD detector:
- Isolation Forest fit only on training routine incident features

Secondary ablation:
- Mahalanobis distance

Hybrid routing example:
if B2 confidence >= tau_ml
and OOD score <= gamma
and evidence completeness >= c_min:
    use B2 path
else:
    invoke B4 specialist multi-agent path

Fit/tune tau_ml, gamma, c_min on `policy` only.

E5 compares:
- B4 all-agent
- hybrid without final reliability critic

Metrics:
- overall RCA
- hard-slice RCA
- agent invocation rate
- LLM calls per incident
- tokens per incident
- latency
- RecoveryRatio

The intended value is efficient selective use of agent reasoning, not universal LLM use.

---

## 22. Reliability critic and selective decision, E6

Do not trust LLM self-reported confidence as the operating probability.

Build a separate meta-model:

q(E) = P(diagnosis/action is safe/correct | observable evidence)

Primary meta-model:
- regularized logistic regression

Features may include:
- B2 max probability
- B2 entropy
- OOD score
- number of specialists
- specialist agreement/disagreement
- supporting evidence count
- counter-evidence count
- missing evidence count
- retrieval top similarity
- retrieval evidence count
- tool coverage
- resource exhaustion flags

Train on a disjoint train-side agent-output meta-dataset.
Calibrate on `calibration`.
Select selective decision thresholds on `policy`.

Final decisions:
- DIAGNOSE
- ESCALATE
- ABSTAIN

Maximum human escalation capacity:
20%

B2 and C5 both receive the same human escalation model and maximum capacity.

E6:
compare forced multi-agent diagnosis vs calibrated selective C5.
Produce:
- risk-coverage curve
- RecoveryRatio vs human-review-rate curve
- critical wrong action vs human-review-rate curve
for 5%, 10%, 20%, 30% sensitivity points.

Primary operating point remains 20%.

---

## 23. Typed remediation and counterfactual recovery

Define atomic actions, no free-form mutations:

- NO_ACTION
- ESCALATE_BUDGET
- RESET_PACING
- INCREASE_BID_BOUNDED
- ADAPT_AUCTION_STRATEGY
- SHIFT_SUPPLY
- REPAIR_DEAL
- RELAX_TARGETING_BOUNDED
- ESCALATE_PERFORMANCE_MODEL
- MONITOR_OR_ESCALATE_DATA_QUALITY

Compound diagnosis may recommend at most two compatible typed actions.

Create a deterministic cause-to-oracle-action mapping.

Human escalation:
when selected and the simulated human resolves correctly, use oracle-compatible action after the fixed resolution delay.

Build a wrong-action harm matrix in config and freeze it before final.
Keep harm normalized and synthetic. Never convert it to real advertiser dollars.

For every candidate and incident replay:
- no-action
- candidate action
- oracle action
using identical common random numbers.

Compute:
- delivered impressions
- target impressions
- delivery completion
- recovered delivery
- RecoveryRatio
- wrong-action harm
- escalation
- delay
- resource proxies

Qualify each incident to ensure oracle recovery is measurable.

---

## 24. E9 diagnosis-to-recovery analysis

For B0/B1/B2/B3/B4/C5 on non-final policy/challenge data:
- compare RCA quality with RecoveryRatio
- analyze cases where better RCA does not lead to better recovery
- analyze cases where abstention/escalation protects recovery despite lower automatic RCA rate

Produce a scatter/summary:
RCA correctness vs RecoveryRatio

Do not assume monotonicity.

---

## 25. Candidate ladder for end-to-end evaluation

B0:
static diagnostic rules and typed remediation

B1:
frozen hierarchical detector + B0 rules

B2:
frozen detector + calibrated OVR LightGBM + fair capacity-constrained selective human escalation

B3:
frozen detector + monolithic local LLM + tools + frozen RAG configuration

B4:
frozen detector + specialized multi-agent + same tools/RAG/resource budget

C5:
B2 triage -> B4 only on ambiguous/OOD/incomplete cases -> reliability critic -> DIAGNOSE/ESCALATE/ABSTAIN -> governed memory -> typed remediation

For E10, load a pre-final frozen memory snapshot and make it read-only. E8 may evaluate chronological learning on development streams, but locked final incidents must never change evidence available to later final incidents.

All candidates use the same simulator/replay/evaluation interfaces.

---

## 26. Experiment registry

Implement reproducible runners and artifacts for:

E0: public-data simulator qualification
E1: detector tournament
E2: supervised RCA tournament
E3: B2 failure frontier
E4: monolithic vs multi-agent
E5: all-agent vs ML-to-agent cascade
E6: forced vs selective calibrated decision
E7: retrieval/RAG tournament
E8: memory lifecycle
E9: diagnosis-to-recovery
E10: locked full final comparison
E11: RCAEval external validation

Each experiment writes:
- config snapshot
- input manifest
- candidate manifests
- row/incident-level outputs where allowed
- aggregate metrics
- statistical intervals
- figures
- machine-readable result JSON
- human-readable report
- status: PASS | ITERATE | HOLD | REJECT | BLOCKED | TERMINAL_FAILURE as appropriate

---

## 27. Statistical engine

Primary E10 comparison:
C5 vs B2 on identical final incidents.

Bootstrap:
- resample campaigns with replacement
- retain all selected incidents for each sampled campaign
- preserve paired candidate values
- 10,000 resamples
- one-sided 95% lower bound for RecoveryRatio difference
- also report two-sided 95% CI descriptively

Primary superiority gate:
one-sided 95% lower bound of mean(C5 - B2 RecoveryRatio) > 0

Primary safety non-inferiority gate:
critical wrong-action rate C5 vs B2.
Use a predeclared absolute non-inferiority margin of +0.01 unless policy-stage evidence demonstrates this makes the gate statistically meaningless. If changed before final, record the rationale and freeze it in the policy contract. Never change it after final.

Routine-IID quality safeguard:
C5 Macro-F1 non-inferiority vs B2 with initial absolute margin 0.02.
Freeze before final.

Human capacity:
<= 20%, stable exact-count allocation with <= 0.5 percentage-point implementation tolerance.

Human escalation contract:
- use one frozen reviewer simulator for every candidate
- freeze reviewer service capacity, queue/latency distribution, diagnosis/action accuracy conditional on incident class, and failure/no-response behavior on the policy split
- use identical reviewer common random numbers across candidates for the same incident
- an accepted escalation receives the reviewer simulator's action, not the oracle action
- an abstention that is not admitted under capacity receives the frozen fallback (`NO_ACTION` by default)
- report automated-only outcomes separately from reviewer-assisted system outcomes

Secondary comparisons:
apply Holm correction within clearly declared metric families.
Do not multiplicity-correct the single primary hypothesis into obscurity.

Report effect sizes and intervals, not p-values only.

---

## 28. Final-IID and Final-OOD one-shot transaction

Final access must be governed as a scientific transaction.

Before final:
create:
`artifacts/locked/pre_final_manifest.json`

It must hash/freeze:
- data/split manifest
- simulator
- detector
- B2 model/calibrators
- B2 selective policy
- LLM backend
- prompts
- tool schemas
- RAG corpus and retrieval policy
- memory policy
- C5 router
- reliability critic
- remediation mapping
- wrong-action harm matrix
- resource budgets
- statistical contract
- code state/version
- all final candidate IDs

Run an exhaustive preflight BEFORE opening final labels/outcomes.

Final transaction states:
CREATED -> STARTED -> COMPLETED
or
CREATED -> STARTED -> TERMINAL_FAILURE

Once STARTED:
- do not change candidate/policy/config identity
- do not rerun as if it were the same pristine one-shot evaluation after a post-START failure
- preserve failure evidence

In `locked` mode only, after E0-E9 implementation and pre-final integrity checks complete successfully, automatically freeze and run E10 exactly once. In `full`, `standard`, and `smoke` modes, stop before `final lock` and record `NOT_AUTHORIZED` for E10. Do not require a conversational pause once `locked` mode has been explicitly selected. If pre-final infrastructure checks fail, repair them before STARTED. Scientific performance being mediocre is not an infrastructure failure and must not prevent final access.

Before changing state from CREATED to STARTED, run a no-label dry run through the exact final orchestration path with deterministic fixtures, validate output schemas and artifact destinations, verify adequate free disk, and verify that all candidate/resource hashes match the pre-final manifest. After STARTED, an interruption or evidence-writing failure is TERMINAL_FAILURE for that locked transaction; never reinterpret it as a harmless retry.

E10 candidates:
B0/B1/B2/B3/B4/C5 on both final_iid and final_ood.

Main table:
- IID RCA
- compound F1
- OOD RCA
- critical wrong action
- RecoveryRatio
- human escalation
- agent invocation rate
- LLM calls
- tokens
- p95 latency

Primary C5-B2 bootstrap result must be prominent.

Final scientific decision:
PROMOTE if primary superiority passes and all frozen safety/integrity gates pass.
HOLD if evidence is promising/uncertain or a non-critical support gate prevents promotion.
REJECT if candidate is clearly worse or a safety gate materially fails.
TERMINAL_FAILURE only for post-START execution/evidence failure.

Never rewrite gates to make C5 win.

---

## 29. RCAEval external validation, E11

Run only after E10 is COMPLETED so RCAEval cannot influence the advertising final candidate. If E10 is not authorized, blocked, or terminally failed, implement and smoke-test the E11 adapter but mark the external evaluation `NOT_RUN` unless a separate, versioned post-final protocol explicitly authorizes it.

Use:
- RE2-OB
- RE2-TT

Adapt the architecture generically:
- Metrics Agent
- Logs Agent
- Traces Agent
- Orchestrator
- selective diagnosis

Compare, where reproducibly available:
- BARO
- CIRCA
- multi-source BARO
- multi-source CIRCA
- RCD or multi-source RCD only if its dependency environment can be isolated cleanly
- monolithic local LLM
- generic specialist multi-agent adaptation

Use RCAEval's own root-cause metrics such as Top-1/Top-k/MRR or its standard evaluation interface.
Do not report advertising RecoveryRatio on RCAEval.
Do not tune the advertising architecture from E11.

Claim only:
whether specialist evidence decomposition/selective orchestration shows external RCA evidence on this benchmark.

---

## 30. Baseline rules

Implement transparent YAML-driven rules, not opaque Python-only conditions.

Examples:
- budget exhausted -> BUDGET_EXHAUSTION
- market price up + win rate down + bid stable -> COMPETITION_SHOCK
- pacing multiplier down + supply stable -> PACING_THROTTLE
- available supply down -> SUPPLY_COLLAPSE
- available supply stable + eligible supply down -> TARGETING_RESTRICTION or DEAL issue depending on deal evidence

Rules must be frozen/versioned and unit tested.
Do not make B0 intentionally weak.

---

## 31. Software engineering and reproducibility

Use modern packaging:
- `pyproject.toml`
- CLI entry point `ad-diag`

Prefer `uv` if available; otherwise use venv/pip.
Do not require system-global package installation.

Mandatory quality checks:
- pytest
- ruff
- mypy on core typed modules
- package build
- clean-wheel install smoke
- CLI smoke
- Docker smoke if Docker is available
- GitHub Actions workflow definitions, but do not push or invoke remote CI unless a remote is explicitly configured and safe; local validation is enough for this task

Create deterministic tiny fixtures so CI never downloads multi-GB datasets.

Mandatory tests include:
- campaign split overlap == 0
- fault labels absent from features
- fault params absent from model inputs
- future RAG unavailable
- final data unavailable to all fit/tune paths
- same CRN across policies
- same aggregate B3/B4 resource budgets
- memory validity-time filtering
- typed remediation only
- no arbitrary LLM state mutation
- stable tie-breaking for review capacity
- final manifest locks candidates before STARTED
- final transaction cannot silently restart after terminal failure
- non-locked modes cannot invoke final lock/evaluate
- final memory/RAG state is immutable and order-independent
- escalations use the frozen reviewer simulator rather than oracle actions
- raw dataset identities validated
- optional dataset absence does not silently alter core experiment identity

Generate SHA-256 manifests for core evidence.

---

## 32. CLI

Implement at least:

`ad-diag hardware probe`

`ad-diag data plan`
`ad-diag data bootstrap --profile core`
`ad-diag data bootstrap --profile full`
`ad-diag data status`
`ad-diag data verify`
`ad-diag data prepare`
`ad-diag data lock`

`ad-diag anchors build`

`ad-diag simulator calibrate`
`ad-diag simulator generate --profile smoke|standard|full`

`ad-diag train detectors`
`ad-diag train rca`
`ad-diag train reliability`

`ad-diag llm probe`
`ad-diag llm lock`
`ad-diag llm smoke`

`ad-diag experiment run E0`
...
`ad-diag experiment run E11`

`ad-diag run-all --profile smoke|standard|full`

`ad-diag final preflight`
`ad-diag final lock`
`ad-diag final evaluate`

`ad-diag evidence verify`
`ad-diag report build`

Top-level Makefile targets:
- `make setup`
- `make smoke`
- `make standard`
- `make full`
- `make final`
- `make report`
- `make verify`

`run-all --profile full` must run E0-E9 and pre-final validation but must never invoke final lock/evaluate internally.
Only when `AD_DIAG_RUN_MODE=locked`, invoke the separate final lock/evaluate commands exactly once after full E0-E9 and successful preflight, then run E11 after E10 completes.

---

## 33. Profiles

Smoke:
- tiny public-data samples or prepared fixtures
- ~400 synthetic incidents
- validates all code paths
- minimal agent calls

Standard:
- ~3,000 incidents
- development science and debugging
- no final access

Full:
- 6,000-incident frozen benchmark contract
- E0-E9
- pre-final preflight only
- no final access

Locked:
- requires the same completed and verified Full artifacts
- final lock and one-shot E10
- E11 only after E10 COMPLETED

Do not use smoke results in resume claims.

---

## 34. Reports and artifacts

At completion create:

`artifacts/reports/TECHNICAL_REPORT.md`
`artifacts/reports/EXECUTIVE_SUMMARY.md`
`artifacts/reports/EXPERIMENT_SUMMARY.md`
`artifacts/reports/FAILURE_ANALYSIS.md`
`artifacts/reports/REPRODUCIBILITY_REPORT.md`
`artifacts/reports/DATA_PROVENANCE.md`
`artifacts/reports/RESUME_EVIDENCE.md`

Also create machine-readable:
`artifacts/locked/FINAL_DECISION.json`
`artifacts/locked/FINAL_METRICS.json`
`artifacts/locked/FINAL_CLAIM_LEDGER.json`

The technical report must clearly separate:
- public-data anchor evidence
- semi-synthetic advertising benchmark evidence
- final locked evidence
- RCAEval external evidence
- software qualification
- unsupported claims

Create a concise dashboard or static HTML report that lets a reviewer inspect one incident:
- expected vs observed delivery
- onset
- B2 probabilities
- specialist evidence
- final decision
- typed remediation
- counterfactual recovery
- human escalation
- evidence IDs

Do not block completion if a fancy frontend is unnecessary. A clean static HTML/Plotly or lightweight Streamlit/FastAPI demonstration is sufficient, but the scientific pipeline takes priority.

---

## 35. Resume evidence rules

Never invent resume metrics.

If E10 completes, generate exactly two candidate resume bullets using only sealed results.

Bullet 1 should cover:
- public-data-calibrated semi-synthetic advertising diagnostic platform
- hierarchical forecasting/anomaly detection
- calibrated ML triage
- specialized pacing/auction/supply/deal agent reasoning
- capacity-constrained selective escalation

Bullet 2 should cover:
- measured comparison vs the strong B2 supervised baseline
- RecoveryRatio or downstream recovery
- compound/OOD performance if supported
- critical wrong action if supported
- paired campaign-clustered bootstrap evidence
- RCAEval external validation only if E11 actually completed successfully

Every bullet must retain scope words such as:
"offline", "semi-synthetic", "public-data-calibrated", or equivalent as needed.

Never claim:
- Amazon production data
- production advertiser lift
- real revenue impact
- external commercial deployment
- universal superiority
- causal real-world recovery unless a valid causal external study exists

If C5 is HOLD or REJECT, write resume-safe bullets about the system, evaluation, and what the locked experiment established without falsely claiming superiority.

---

## 36. Implementation order

Execute continuously in this order:

Phase 0: scaffold, contracts, schemas, tests, CLI
Phase 1: dataset registry/download/verification
Phase 2: empirical anchors and E0
Phase 3: digital twin, faults, CRN, split system
Phase 4: detector tournament E1
Phase 5: supervised RCA E2 and B2 calibration/selective policy
Phase 6: failure frontier E3
Phase 7: local LLM backend, tools, prompts, caching
Phase 8: B3/B4 and E4
Phase 9: hybrid router and E5
Phase 10: RAG E7
Phase 11: governed memory E8
Phase 12: reliability critic/selectivity E6
Phase 13: remediation/replay E9
Phase 14: exhaustive E0-E9 full qualification, fix infrastructure defects only
Phase 15: freeze all candidate identities, run final preflight
Phase 16: run E10 exactly once
Phase 17: run E11 external validation
Phase 18: build all reports, claim ledger, evidence verifier
Phase 19: run complete tests/build/smokes and summarize repository status

At the end, run:
- unit/integration/contract tests
- lint
- typing
- build
- clean-install smoke
- evidence verifier

Do not stop merely because one candidate performs poorly. The goal is a valid experiment, not a predetermined win.

---

## 37. Adaptive behavior allowed

You may make implementation-level decisions not specified here, but:
- prefer simple, strong baselines
- document deviations
- never weaken evidence controls
- never tune on final
- never use hidden fault data
- never silently substitute datasets
- never silently skip an experiment
- never change primary hypothesis after final
- never spend large GPU time on LLM fine-tuning
- never add complexity solely to make C5 look better

If a library/API version differs from assumptions, inspect current official documentation and adapt while preserving scientific semantics. Pin the versions/revisions actually used.

If a required download is temporarily unavailable:
- retry sensibly
- use official mirrors only when documented by the upstream project
- implement the manual ingest path
- continue with code/tests/fixtures
- do not claim the full experiment complete until required core evidence exists

Before starting expensive work, write `artifacts/manifests/resource_plan.json` with estimated raw/prepared disk use, peak RAM/VRAM, expected LLM calls/tokens, and expected wall-clock ranges for the selected mode. Recompute actual-vs-estimated usage at every phase boundary. Use atomic artifact writes (`temporary file -> fsync where practical -> rename`), phase-level manifests, and content hashes so an interrupted fresh Codex invocation can verify and resume completed phases. Never enter E10 merely because time or token budget is running low.

The resource plan must also name every GPU-eligible phase, its expected backend, batch size, concurrency, and GPU utilization assertion. Run a development-only CPU-versus-GPU timing benchmark before the full search, but execute the full D2-D4/R2/R3 experiment only with the locked GPU backend.

---

## 38. Final response from Codex

When everything possible is complete, return a concise status summary containing:
- repository path
- selected `AD_DIAG_RUN_MODE`
- environment/GPU used
- datasets actually downloaded and pinned
- full-data profile actually executed
- E0-E11 status table
- E10 transaction state, including `NOT_AUTHORIZED` outside locked mode
- final decision PROMOTE/HOLD/REJECT/TERMINAL_FAILURE/BLOCKED
- primary C5 vs B2 RecoveryRatio delta and CI if measured
- critical safety results if measured
- RCAEval status/result if measured
- test/build/evidence-verifier status
- paths to TECHNICAL_REPORT.md and RESUME_EVIDENCE.md
- any genuine blockers or unsupported claims

Do not substitute a narrative claiming success for real artifact evidence.

Now begin. Implement the repository from scratch, execute it end to end, repair infrastructure/code defects before final access, preserve scientific negative evidence, and finish only when the project is complete or genuinely blocked by an external requirement that cannot be satisfied autonomously.
