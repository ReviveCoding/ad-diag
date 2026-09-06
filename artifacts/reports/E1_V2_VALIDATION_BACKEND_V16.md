# E1-v2 v16 LightGBM backend amendment

## Scope

V16 corrects only the native LightGBM library lookup used by the frozen v15 production backend
verifier. The v15 evaluator imported `find_lib_path`, a public-looking name that the pinned
LightGBM 4.7.0 layout does not export. That caused the separately authorized evaluation preflight
to stop before ledger creation and before validation access.

The v15 source, ledger ordering, result schema semantics, candidate lock, 36 fitted models,
features, thresholds, seeds, population, predictions, metrics, bootstrap, gates, and final
disposition rules remain unchanged. V16 delegates evaluation to the byte-identical v15 runtime and
supplies only the corrected backend inspector. The inherited v15 ledger and result schemas remain
authoritative because their semantics did not change.

No production one-shot evaluation was executed while this amendment was authored or tested. No
validation record was opened or inspected, and no production ledger or result was created. E10 and
E11 were not accessed.

## Corrected native-library identity

The pinned runtime exposes its already loaded `ctypes.CDLL` as `lightgbm.libpath._LIB`. V16 reads
the loaded object's `_name`, requires an absolute path, rejects every symlink component, requires a
regular file inside the repository `.venv`, and normalizes it with a strict filesystem resolution.

V16 also calls the installed `_find_lib_path()` implementation. Exactly one discovered library is
required, it is subjected to the same path checks, and its resolved identity must equal the loaded
CDLL path. Missing, multiple, substituted, external, symlinked, or non-regular identities fail
closed.

The frozen environment resolves:

- LightGBM version: `4.7.0`
- package: `/mnt/c/Users/bjw-0/Downloads/ad-diag/.venv/lib/python3.10/site-packages/lightgbm/__init__.py`
- package SHA-256: `ebdcaed150dcbec52107d6c0e696031dfd5120c7231d05c9ad5fdf7ce21ff94e`
- libpath module: `/mnt/c/Users/bjw-0/Downloads/ad-diag/.venv/lib/python3.10/site-packages/lightgbm/libpath.py`
- libpath SHA-256: `5a330bae64674386a611349a7bb7e505914d05227f63c500c08b1bfb086857cb`
- loaded native library: `/mnt/c/Users/bjw-0/Downloads/ad-diag/.venv/lib/python3.10/site-packages/lightgbm/lib/lib_lightgbm.so`
- native-library SHA-256: `301c2199de0bc2d5e40dfd45bcdeb0241ff3a7c32a26dccc8835d368b4e42cb9`

The actual prediction backend remains `cpu_native_tree_traversal`. CUDA is an identity of the
trained artifacts and required environment, not a false claim about prediction execution.

## Verification boundary

Focused regression tests cover the exact v15 import failure, the real pinned layout, CDLL/discovery
agreement, package and native hashes, missing/ambiguous/substituted/non-regular/symlinked identities,
wrong versions and locations, the inherited 36-model check, backend failure before ledger creation,
v15 ledger-before-read ordering, fixed CLI dispatch, and absence of validation/E10/E11 operations.

All evaluation fixtures are synthetic. The `evaluate --execute` command was not invoked. At freeze:

- focused v16 regression tests: 16 passed
- phase-aware E1-v2 suite: 367 passed, 3 historical pre-production assertions deselected
- Ruff format and lint: passed
- mypy: passed for 66 source files
- Draft 2020-12 amendment schema validation: passed
- wheel build, isolated dependency installation, `pip check`, and installed CLI smoke tests: passed
- source/wheel runner and runtime byte parity: passed
- wheel SHA-256: `421e445a7ae7f5aea6a01ed06fe52a6af88161be2eabec5397649d27639e9f69`

- validation records accessed: false
- production one-shot ledger created: false
- E1-v2 result created: false
- model fitting, tuning, recalibration, or reselection: 0
- E10 accessed: false
- E11 accessed: false
