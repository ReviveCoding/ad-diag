# AD-DIAG E0-E9 consolidated status — 2026-09-06

## Scope and identity

This report binds the audited repository snapshot at commit
`0837c2bd2a0c4228de6148e88cbc7bb5eeb184f5`. The program began from the
required clean commit `d6b6d2a3e9d09a400686938e83625f4cec6a7711`.
No final partition was accessed. The excluded later phases were not run or
inspected. Raw data and generated caches remain untracked.

Phase-boundary commits are:

- lifecycle-aware E1-v2 tests: `f8873d1e7fd0a5dcf0e79cf2f5ae2bf5803f6ffc`;
- E1-v3 preregistration: `e5ff8d2d916b0d35271a75f58aa6f10991304f4c`;
- E1-v3 tournament archive: `65f76c6076ba8234c2607422df0e7e183a2e02c0`;
- initial population contract: `725469475aa949d275a6a9b6fc95aa0cf32f1095`;
- seed-namespace correction before construction: `03edde5ff2cf0c6378de949ec3a5c60250aee169`;
- population constructor performance-only checkpoint correction:
  `89e8585a22d8bc4fa6507ec726ea64b30172b3e4`;
- immutable pre-publication failure archive:
  `3e6dad991e9747879f27bee40a3d497e16a4de03`;
- release/evidence audit: `0837c2bd2a0c4228de6148e88cbc7bb5eeb184f5`.

## Dispositions

| Stage | Disposition | Principal evidence and measured finding |
|---|---|---|
| E0 | PASS | Verified Criteo archive (16,468,027 rows, 675 campaigns), BAT anchors (10,296 campaigns), and 1,344,000-row twin. Campaign overlap is zero; hourly profile correlation is 0.999630 and every fixed anchor KS/median-error gate passes. |
| E1 | ITERATE | Immutable E1-v2 confirmatory D0 achieved recall 0.80 [0.7250, 0.8667], false alarms/day 0.622917 [0.574583, 0.672094], and median detected delay 57 [40, 60]. It fails the prospective recall >=0.90 and false-alarm <=0.25/day gates. |
| E2 | PASS | R0-R3 complete with train/dev/calibration/policy isolation. Selected R0 policy metrics: macro/micro F1 1.0, log loss 0.003656, Brier 0.000422, ECE 0.003394; all per-fault recalls are 1.0. CUDA identities and the one-versus-two worker benchmark are bound. |
| E3 | PASS | Frozen B2 evaluated on routine, compound, severity, missing-telemetry, conflicting-evidence, unseen-pair, campaign-regime and corruption slices. Campaign disjointness, independent injection, and unseen-pair proof pass. |
| E4 | PASS | Reused identity-authenticated Qwen3-4B CUDA BF16 outputs for all 900 non-final incidents. B3 exact diagnosis 0.5478 and B4 0.4933; B4 compound exact rate 0.2578, OOD exact rate 0.6047, p95 latency 43,456 ms. All 3,600 structured calls per system were evaluated. These weak accuracy results are preserved. |
| E5 | PASS | C5 policy-only hybrid uses Isolation Forest with a Mahalanobis ablation. Invocation rate 0.185, exact diagnosis 0.835, recovery 0.7981, zero critical wrong actions; B4 recovery is 0.5298. |
| E6 | PASS | Disjoint 600-row train, 600-row calibration and 600-row policy agent-output datasets. Reliability Brier 0.000650 versus shuffled-label 0.223646; strict eight-feature predecision allowlist and all leave-one-out ablations pass. At equal 20% review, C5 recovery 0.8088 is worse than B2 0.9108 (paired difference 95% interval [-0.1250, -0.0805]); the negative result is preserved. |
| E7 | PASS | RAG0-RAG4 complete on 1,500 non-final queries with zero temporal leaks. RAG0 recovery 0.9192; the best retrieval recall@5 is 0.6147 (RAG2), while RAG1-RAG4 recovery is only 0.6581-0.6893. The retrieval degradation is preserved. |
| E8 | PASS | Four chronological signature lifecycles. Governed future RCA/retrieval precision are 0.9925 with critical wrong-action rate 0.0075 and mean retirement time 1.75 events, versus append-only future RCA 0.595 and wrong-action rate 0.405. |
| E9 | PASS | Paired B0-B4/C5 policy replay is complete. B2 recovery is 0.9108 and C5 0.8763; C5-minus-B2 recovery 95% interval is [-0.0491, -0.0207]. Protected-case forced-B4 comparison favors C5 by 0.8538 with zero protected critical wrong actions. |

The E0-E9 result SHA-256 values are respectively:

- E0 `895fb0ae11642cc23930239104cebf384f97ba4ca07313eb1ee18b5f47589f55`;
- original E1 `348ac9f2558b13a8042bd72a9d3606ab62ccf2e3e652cdb3ec0773e3a11c8b9b`;
- E2 `a346a0c50daa33d1dcdef7d6729061b1d67d3c511d571f4fe10cc1a4bfa79039`;
- E3 `51ed4ea5039524cf2c0d9c585733282bfc41fe1c376d22f0e6b93f3743fa65e8`;
- E4 `7bf30ea1aa53cdf2551d7b1785157bc427ee19db2b34de23b540718c51eb00f9`;
- E5 `6841af38b26157b170d12e6656b40a627629e843156e6c60cc4fc03e8b9074ca`;
- E6 `433ebb930e4279bbd91859ee90130a0b27e2ec5ee226e064ab0833cfb23d082f`;
- E7 `3324713c7c2e786ae7f74570dd4fe590aafc3e40ed5990d0a5031762a8647cc6`;
- E8 `e2f537bc112d83cf417387b70b07f3b38a81f6d63bb89c48ff0946c57c3c723d`;
- E9 `b7daeac462d0f030becb0e5f20198ca50a8747853491ad3a794c05521ed4b9a5`.

## E1 terminal and prospective evidence

E1-v2 remains immutable with COMPLETE ledger SHA-256
`451c3547559187ffa0b643ac269151ef342912b009a672cb71410b46eddae3f5`,
result SHA-256
`8f402554db1ab1a5230f6754a6a6fc1acd253f0cbfc8dc8d4dada5d17fc7151f`,
family projection SHA-256
`4bdd4c05eaa406df61e01721cec5ec83834f62937df33b24343773394c49b0f8`,
population-manifest SHA-256
`7cf355c278b05c74a5e2223e3900e8c6d041275cc0e132f8f709e5d49a44f89f`,
and candidate-lock SHA-256
`5e02396ed44760212a474807626bc3acb01eb2fe58e2d9f101519da77a0c350a`.
The append-only access count is exactly one. The v17 read-only verifier passes.

E1-v3 was prospectively frozen without E1-v2 validation-derived choices.
Its protocol SHA-256 is
`e6341c263df366bfcea99e3f4664905053145a29484dd2803436bf964b159c80`.
The 20-candidate D0-D7 train/calibration tournament completed with candidate
metrics SHA-256
`9d03dd52e95941e42575dd8d449484b9a7f6ae6a9571b95466530e339cd40dff`
and candidate-lock SHA-256
`01b6d9461899e52be2b7fa4c0345e3c6d9f7d6628b434514abe3c1f1e5df45bd`.
No family met every noncompensatory calibration gate. The locked D0 fallback
had recall 0.84, false alarms/day 1.7484 and median delay 9.5; D7 had recall
0.14 and false alarms/day 0.0450. No gate was weakened.

The new population contract SHA-256 is
`98cee81fca87ec6e77c3a2340e909932d84045eaf28ce522552ccaf79a2db7d6`.
Construction failed before publication at ordinal 17, cause
`BUDGET_EXHAUSTION`, severity 0.44, because the frozen causal validity check
reported that budget did not become unavailable. Seventeen completed shard
checkpoints and staging state SHA-256
`551c3bc05f8388e9feff0526720e05f25c0f53d12df4889c5660b8ac71d043d1`
are preserved. Retry is forbidden in this run. No E1-v3 population was
published, no ledger/result was created, and validation was not accessed.
Consequently E1-v3 one-shot evaluation is scientifically blocked.

## Leakage, provenance and limitations

All E0-E9 result manifests state `final_splits_accessed=false`. Campaign-role
hashes bind train, dev, calibration, policy and challenge partitions, and the
master audit reports zero protected-split access. E6's leakage-audit SHA-256 is
`051d7a8780e36abcf861ac5f6eb416d5dd26f57633b9459437d1cdeeefee93e4`.
E7 records zero temporal leaks. E1-v3 records validation access as false at
every completed boundary.

The global evidence verifier is intentionally `HOLD`, not PASS. It reports no
missing artifact, no empty PASS artifact and exactly one legacy mismatch:
`E1:src/ad_diag/detectors.py`. The original E1 snapshot records detector hash
`9c38df9707eb5db0a3f3ff41eb218194b59f2120318f1ed88b0d4e54143566c2`,
whereas later committed detector corrections produce
`86bf546cd7323d663fc018374d706293c97505e189acd0dfee10f86c31caf855`.
The provenance was not falsely rebound or regenerated. E1 is already ITERATE,
and its authenticated E1-v2 archive plus separate E1-v3 protocol remain the
authoritative evidence.

All results are public-data-calibrated semi-synthetic development evidence,
not production telemetry or a claim of real-world lift. Several nominally
PASS stages contain scientifically negative comparisons; PASS denotes contract
completion, not superiority. E1-v3 cannot advance without a newly authorized
prospective protocol decision addressing the failed population cell.

## Reproducibility and release verification

The authenticated GPU stack is Python 3.10, Torch 2.7.1+cu128, CUDA 12.8,
NCCL 2.26.2-1+cuda12.8, and source-built LightGBM 4.7.0 for compute capability
8.9. Native LightGBM SHA-256 is
`301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`.
Detailed clean-install commands are in `REPRODUCIBILITY.md`.

Release checks at the audited snapshot:

- full source-tree pytest, no deselection: 479 passed in 410.88 seconds;
- targeted provenance/leakage/cache audit: 48 passed;
- E1-v3 focused freeze/recovery tests: 20 passed;
- Ruff format: 106 files formatted; Ruff lint: PASS;
- mypy: 69 source files, PASS;
- wheel and sdist: PASS;
- isolated installed-wheel console and frozen-source identity smoke: PASS;
- source-tree versus installed console entry points: byte-identical identities;
- secret signature scan: zero matching tracked files;
- tracked files above 5 MiB: zero.

Final build hashes are:

- wheel `cb2be4caa18dde875d129df46a7adbd790254b9b74797781534989713cb55542`;
- sdist `ca4680df7c291d68a884e4a9573d05b14bc4c44197593d6bf4462d2bbd48bf61`.

The normal hosted CI uses the CPU-safe `ci` dependency group and runs the full
suite, Ruff format/lint, mypy, and package build. GPU scientific evidence is
accepted only from the separately pinned WSL/CUDA environment. No artifact was
published, pushed, or sent to a remote.
