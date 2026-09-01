# AD-DIAG update recovery ledger

Repository identity: `C:\Users\bjw-0\Downloads\ad-diag` / `/mnt/c/Users/bjw-0/Downloads/ad-diag`

Recovery basis: content hashes, completion markers, identity manifests, and task-owned process inspection. No E10 or E11 artifact was accessed.

| Artifact | Stage | SHA-256 | Validation | Reuse | Reason |
|---|---:|---|---|---|---|
| `data/raw/criteo/criteo_attribution_dataset.zip` | E0 | `242acae50d9eadda739da1dab7c5fec6f4aee3e4e17b315e2c42c2d42f339d09` | VERIFIED | yes | Exact 653,128,946-byte archive hash matches the data lock; preserve and do not download. |
| `artifacts/anchors/criteo_profile.json` | E0 | `6be7be5b95f2d70edf36257b8b7297a49dc1e65cbdfdb3603dc9a719b6abb701` | COMPLETE | yes | EOF, 16,468,027 rows, source identity, and completion marker recorded by the profile/data locks. |
| `artifacts/telemetry/normal_twin.parquet` | E0 | `9b48fa8c3e88d553a053ed5a7d2743d01c63df34e58b9563b8180325d9edfc63` | COMPLETE | yes | Recomputed hash matches manifest; 1,344,000 rows and disjoint chronological splits. |
| `artifacts/experiments/E1/fault_trajectories.parquet` | E1 | `468a7eff3e6685a9e4763decb55a8293f30da7a0f3cb406e4561c0584ca79c26` | COMPLETE | yes | Recomputed hash matches manifest; 50 known-onset 15-minute trajectories with D0-D5 metrics. |
| `artifacts/experiments/E4/agent_outputs.parquet` | E4 | `992368331b472291a18e1e66d94305bb7a70145aae84ad33bace03a5401a45da` | COMPLETE | yes | Recomputed hash and 900/900 Qwen identity match the verified E4 manifest. |
| `artifacts/experiments/E6/meta_train_agent_reliability.parquet` | E6 | `e640de531cb23f57b2e073c5a8d0824ff135b58722a710e17b2ef83b3256a9a3` | COMPLETE | yes | Recomputed hash matches the 600-row train manifest. |
| `artifacts/experiments/E6/meta_calibration_agent_reliability.parquet` | E6 | `5d6676a4f993bf7940f82482511607fc2b83250e342d0d39090cbcc4fdbd723b` | COMPLETE | yes | Recomputed hash matches the 600-row calibration manifest. |
| `artifacts/experiments/E6/policy_agent_reliability.parquet` | E6 | `4191566607663a6d1bb3b99116a0282602898dc05097523690d276535a29df8f` | COMPLETE | yes | Recomputed hash matches the 600-row policy manifest. |
| `artifacts/experiments/E7/downstream_evaluation.parquet` | E7 | `560d1eaf7b0b519b803284e186e79cee4bd4852e38ce8524f2a4ecf041258f61` | COMPLETE | yes | Recomputed hash matches downstream manifest; CUDA device identity recorded. |
| `artifacts/experiments/E8/chronological_memory.parquet` | E8 | `07b6092d47e8f2adefee6764c8b23af12c42f3a262ca0aefd6644318ab616fb2` | COMPLETE | yes | Recomputed hash; four governed signature lifecycles and frozen policy evidence. |
| `artifacts/experiments/E9/policy_replay_v2.parquet` | E9 | `4e0e938d142ee6108638fbf0d572e8fdbc659f8f7336f01d6afff8237493c216` | COMPLETE | yes | The cache-aware recovery completed 1,200 policy rows and atomically finalized the artifact. Its Qwen identity and output hash are recorded in `e9_agent_policy.json`. |

Process recovery: no WSL command line containing the repository path and no NVIDIA compute process was running after the update. The interrupted E9 process was terminated and was resumed once through its identity-validated cache-aware runner; the recovered result is now COMPLETE.

Power-driver recovery: Windows reports `ACPI\VPC2004\0` status OK with driver `15.11.30.11` from `oem4.inf`. The post-update tensor and native LightGBM CUDA smokes passed on `cuda:0`; see `artifacts/manifests/power_recovery_verification.json`. No driver mutation was performed.

Git recovery: baseline checkpoint `2349639fa67e25f3b8710fabd53c11cbb715223c`; documentation checkpoint `da581421be3bfdc3bed316b88ce1d598f6d89a7b`; post-update recovery checkpoint `d2f6996a51399f0efdd9be0162f93381bd16989b`; completed E0-E9 remediation checkpoint `871c28a01cb6becae8ab2829e226d758220bc88e`.
