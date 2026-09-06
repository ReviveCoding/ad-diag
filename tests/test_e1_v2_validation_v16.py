from __future__ import annotations

import argparse
import hashlib
import inspect
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from ad_diag import e1_v2_terminal_audit_v17 as terminal_audit
from ad_diag import e1_v2_validation_v15 as v15
from ad_diag import e1_v2_validation_v15_runtime as v15_runtime
from ad_diag import e1_v2_validation_v16 as command
from ad_diag import e1_v2_validation_v16_runtime as runtime
from ad_diag.util import ROOT, load_json, sha


def _fake_layout(tmp_path: Path) -> tuple[Path, ModuleType, ModuleType, Path]:
    prefix = tmp_path / ".venv"
    package = prefix / "lib/python3.10/site-packages/lightgbm"
    library = package / "lib/lib_lightgbm.so"
    library.parent.mkdir(parents=True)
    module_path = package / "__init__.py"
    libpath_path = package / "libpath.py"
    module_path.write_bytes(b"package")
    libpath_path.write_bytes(b"libpath")
    library.write_bytes(b"native-library")
    lightgbm = ModuleType("lightgbm")
    lightgbm.__file__ = str(module_path)
    lightgbm.__version__ = "4.7.0"
    libpath = ModuleType("lightgbm.libpath")
    libpath.__file__ = str(libpath_path)
    libpath._LIB = SimpleNamespace(_name=str(library))
    libpath._find_lib_path = lambda: [str(library)]
    return prefix, lightgbm, libpath, library


def _fake_identity(tmp_path: Path) -> dict[str, object]:
    prefix, lightgbm, libpath, library = _fake_layout(tmp_path)
    return runtime.inspect_lightgbm_identity(
        lightgbm,
        libpath,
        prefix,
        required_library_sha256=sha(library),
        required_package_sha256=sha(Path(str(lightgbm.__file__))),
        required_libpath_sha256=sha(Path(str(libpath.__file__))),
    )


def test_v15_import_error_is_reproduced_by_pinned_layout() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", "from lightgbm.libpath import find_lib_path"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "ImportError" in completed.stderr and "find_lib_path" in completed.stderr


def test_v16_contract_is_closed_draft_2020_12_and_binds_v15() -> None:
    payload = command.load_amendment_contract()
    schema = load_json(command.AMENDMENT_SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    assert schema["additionalProperties"] is False
    assert payload["parent_v15_commit"] == command.PARENT_V15_COMMIT
    assert payload["scope"]["evaluation_semantics_changed"] is False


def test_pinned_lightgbm_layout_resolves_loaded_library_and_hash() -> None:
    import lightgbm
    from lightgbm import libpath

    library = runtime.resolve_loaded_library(libpath, ROOT / ".venv")
    identity = runtime.inspect_lightgbm_identity(lightgbm, libpath, ROOT / ".venv")
    assert str(library) == identity["lightgbm_library"]
    assert identity["lightgbm_version"] == "4.7.0"
    assert identity["lightgbm_library_sha256"] == v15_runtime.REQUIRED_LIGHTGBM_LIBRARY_SHA256
    assert identity["loaded_library_matches_discovery"] is True


def test_loaded_library_identity_uses_cdll_name(tmp_path: Path) -> None:
    identity = _fake_identity(tmp_path)
    assert Path(str(identity["lightgbm_library"])).name == "lib_lightgbm.so"
    assert identity["loaded_library_matches_discovery"] is True


@pytest.mark.parametrize("missing", ["loaded", "finder"])
def test_missing_loaded_or_discovery_identity_is_rejected(tmp_path: Path, missing: str) -> None:
    prefix, _, libpath, _ = _fake_layout(tmp_path)
    if missing == "loaded":
        del libpath._LIB
    else:
        del libpath._find_lib_path
    with pytest.raises((RuntimeError, TypeError)):
        runtime.resolve_loaded_library(libpath, prefix)


def test_ambiguous_or_substituted_library_is_rejected(tmp_path: Path) -> None:
    prefix, _, libpath, library = _fake_layout(tmp_path)
    second = library.with_name("lib_lightgbm_other.so")
    second.write_bytes(b"other")
    libpath._find_lib_path = lambda: [str(library), str(second)]
    with pytest.raises(RuntimeError, match="ambiguous"):
        runtime.resolve_loaded_library(libpath, prefix)
    libpath._find_lib_path = lambda: [str(second)]
    with pytest.raises(RuntimeError, match="do not agree"):
        runtime.resolve_loaded_library(libpath, prefix)


def test_nonregular_and_symlink_library_are_rejected(tmp_path: Path) -> None:
    prefix, _, libpath, library = _fake_layout(tmp_path)
    directory = library.with_name("directory")
    directory.mkdir()
    libpath._LIB = SimpleNamespace(_name=str(directory))
    libpath._find_lib_path = lambda: [str(directory)]
    with pytest.raises(RuntimeError, match="regular file"):
        runtime.resolve_loaded_library(libpath, prefix)
    symlink = library.with_name("linked.so")
    try:
        symlink.symlink_to(library)
    except OSError:
        pytest.skip("symlinks unavailable")
    libpath._LIB = SimpleNamespace(_name=str(symlink))
    libpath._find_lib_path = lambda: [str(symlink)]
    with pytest.raises(RuntimeError, match="symlink"):
        runtime.resolve_loaded_library(libpath, prefix)


def test_wrong_version_package_location_and_hash_are_rejected(tmp_path: Path) -> None:
    prefix, lightgbm, libpath, library = _fake_layout(tmp_path)
    lightgbm.__version__ = "4.6.0"
    with pytest.raises(RuntimeError, match="identity mismatch"):
        runtime.inspect_lightgbm_identity(
            lightgbm,
            libpath,
            prefix,
            required_library_sha256=sha(library),
            required_package_sha256=sha(Path(str(lightgbm.__file__))),
            required_libpath_sha256=sha(Path(str(libpath.__file__))),
        )
    lightgbm.__version__ = "4.7.0"
    with pytest.raises(RuntimeError, match="identity mismatch"):
        runtime.inspect_lightgbm_identity(
            lightgbm,
            libpath,
            prefix,
            required_library_sha256="0" * 64,
            required_package_sha256=sha(Path(str(lightgbm.__file__))),
            required_libpath_sha256=sha(Path(str(libpath.__file__))),
        )
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"outside")
    lightgbm.__file__ = str(outside)
    with pytest.raises(RuntimeError, match="outside"):
        runtime.inspect_lightgbm_identity(lightgbm, libpath, prefix)


def test_v16_verifier_preserves_36_model_and_no_access_attestations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        v15,
        "verify_evaluation",
        lambda: {"validated_model_artifacts": 36, "validation_records_accessed": False},
    )
    monkeypatch.setattr(
        runtime,
        "inspect_backend",
        lambda repository: {
            "lightgbm_version": "4.7.0",
            "lightgbm_module": str(repository / ".venv/lightgbm/__init__.py"),
            "lightgbm_library": str(repository / ".venv/lightgbm/lib_lightgbm.so"),
            "lightgbm_library_sha256": v15_runtime.REQUIRED_LIGHTGBM_LIBRARY_SHA256,
            "prediction_backend": "cpu_native_tree_traversal",
        },
    )
    summary = command.verify_evaluation()
    assert summary["validated_model_artifacts"] == 36
    assert summary["validation_records_accessed"] is False
    assert summary["production_ledger_created"] is False
    assert summary["production_result_created"] is False


def test_backend_mismatch_fails_before_ledger_or_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = v15_runtime.EvaluationRoots(
        repository=tmp_path,
        population=tmp_path / "population",
        population_manifest=tmp_path / "manifest.json",
        candidate_lock=tmp_path / "candidate_lock.json",
        candidate_marker=tmp_path / "candidate_run.json",
        ledger=tmp_path / "cache/one_shot_ledger.json",
        result=tmp_path / "experiments/result.json",
    )
    source = inspect.getsource(v15_runtime.execute_one_shot)
    assert source.index("backend_inspector") < source.index("claim_one_shot")
    assert source.index("claim_one_shot") < source.index("evaluate_stream")

    @contextmanager
    def singleton(repository: Path):
        del repository
        yield

    monkeypatch.setattr(v15_runtime, "evaluation_singleton", singleton)
    monkeypatch.setattr(v15_runtime, "_git_head", lambda repository: "f" * 40)
    monkeypatch.setattr(
        v15_runtime.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=""),
    )
    monkeypatch.setattr(
        v15_runtime, "verify_population_manifest_only", lambda *args: {"inventory": []}
    )
    monkeypatch.setattr(v15_runtime, "verify_candidate_lock", lambda roots: ({}, []))
    monkeypatch.setattr(
        v15_runtime,
        "_locked_representatives",
        lambda lock: {family: {} for family in v15_runtime.FAMILIES},
    )

    def fail_backend(repository: Path) -> dict[str, object]:
        del repository
        raise RuntimeError("backend mismatch")

    with pytest.raises(RuntimeError, match="backend mismatch"):
        v15_runtime.execute_one_shot(
            roots,
            freeze_commit="f" * 40,
            evaluator_identities={"freeze_commit": "f" * 40},
            evaluation_manifest={},
            population_manifest_schema=v15.V14_POPULATION_SCHEMA_PATH,
            record_schema=v15.RECORD_SCHEMA_PATH,
            ledger_schema=v15.LEDGER_SCHEMA_PATH,
            result_schema=v15.RESULT_SCHEMA_PATH,
            backend_inspector=fail_backend,
            booster_loader=lambda roots, lock: pytest.fail("booster load must not occur"),
            bootstrap=False,
        )
    assert not roots.ledger.exists()
    assert not roots.result.exists()


def test_v16_dispatches_to_frozen_v15_evaluator_with_corrected_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identities = command.evaluator_identities()
    options = argparse.Namespace(
        execute=True,
        acknowledge_one_shot=True,
        freeze_commit=identities["freeze_commit"],
        runner_sha256=identities["runner_sha256"],
        runtime_sha256=identities["runtime_sha256"],
        amendment_manifest_sha256=identities["amendment_manifest_sha256"],
        amendment_schema_sha256=identities["amendment_schema_sha256"],
        inherited_evaluation_manifest_sha256=identities["inherited_evaluation_manifest_sha256"],
        inherited_evaluation_schema_sha256=identities["inherited_evaluation_schema_sha256"],
        inherited_ledger_schema_sha256=identities["inherited_ledger_schema_sha256"],
        inherited_result_schema_sha256=identities["inherited_result_schema_sha256"],
    )
    captured: dict[str, object] = {}

    def execute(*args: object, **kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"status": "COMPLETE", "counters": {"validation_access_count": 1}}

    monkeypatch.setattr(v15_runtime, "execute_one_shot", execute)
    result = command.evaluate_production(options)
    assert result["status"] == "COMPLETE"
    assert captured["backend_inspector"] is runtime.inspect_backend
    assert captured["ledger_schema"] == v15.LEDGER_SCHEMA_PATH
    assert captured["result_schema"] == v15.RESULT_SCHEMA_PATH


def test_v15_files_and_one_shot_semantics_remain_unchanged() -> None:
    contract = command.load_amendment_contract()
    inherited = contract["inherited_v15_identities"]
    assert inherited["runner_sha256"] == sha(Path(v15.__file__))
    assert inherited["runtime_sha256"] == sha(Path(v15_runtime.__file__))
    scope = contract["scope"]
    assert scope["ledger_ordering_changed"] is False
    assert scope["result_schema_semantics_changed"] is False
    assert scope["candidate_or_model_changed"] is False
    assert scope["population_changed"] is False


def test_cli_and_installed_module_surface_only_frozen_operations() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "ad_diag.e1_v2_validation_v16", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "verify-evaluation" in completed.stdout
    assert "evaluate" in completed.stdout
    assert "construct" not in completed.stdout
    evaluation = (
        next(
            action
            for action in command._parser()._actions
            if isinstance(action, command.argparse._SubParsersAction)
        )
        .choices["evaluate"]
        .format_help()
    )
    assert "--execute" in evaluation
    assert "--acknowledge-one-shot" in evaluation


def test_production_evaluation_is_immutable_and_complete() -> None:
    roots = v15_runtime.production_roots(ROOT)
    verified = terminal_audit.verify_terminal()
    assert verified == {
        "status": "VERIFIED",
        "disposition": "ITERATE",
        "validation_access_count": 1,
        "ledger_chain": ["IN_PROGRESS", "ACCESS_CLAIMED", "COMPLETE"],
        "family_results_sha256": terminal_audit.EXPECTED["family_results_sha256"],
        "run_identity": "a1bf5597982c670b6274f39aa4ab4752479a92f7dea8b20b738fcfcddd6b6c80",
        "implementation_defect_count": 2,
        "validation_records_opened_by_audit": False,
        "E10_accessed": False,
        "E11_accessed": False,
    }
    complete = roots.ledger.with_name(f"{roots.ledger.name}.complete.json")
    assert sha(complete) == terminal_audit.EXPECTED["complete_ledger_sha256"]
    assert sha(roots.result) == terminal_audit.EXPECTED["result_sha256"]
    assert sha(roots.population_manifest) == terminal_audit.EXPECTED["population_manifest_sha256"]
    assert sha(roots.candidate_lock) == terminal_audit.EXPECTED["candidate_lock_sha256"]
    assert not list(roots.ledger.parent.glob(f".{roots.ledger.name}.*.tmp"))
    assert not list(roots.result.parent.glob(f".{roots.result.name}.*.tmp"))
    source = Path(runtime.__file__).read_text(encoding="utf-8")
    assert "population.jsonl" not in source
    assert "artifacts/experiments/E10" not in source
    assert "artifacts/experiments/E11" not in source


def test_frozen_library_hash_literal_is_exact() -> None:
    assert runtime.REQUIRED_LIGHTGBM_PACKAGE_SHA256 == (
        "ebdcaed150dcbec52107d6c0e696031dfd5120c7231d05c9ad5fdf7ce21ff94e"
    )
    assert runtime.REQUIRED_LIGHTGBM_LIBPATH_SHA256 == (
        "5a330bae64674386a611349a7bb7e505914d05227f63c500c08b1bfb086857cb"
    )
    assert len(hashlib.sha256(b"identity").hexdigest()) == 64
