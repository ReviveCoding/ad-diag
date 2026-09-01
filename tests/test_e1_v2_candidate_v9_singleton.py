from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

import pytest

from ad_diag import e1_v2_candidate_v9 as v9
from ad_diag import e1_v2_candidate_v9_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]


def test_bash_parent_with_full_execute_text_is_not_a_competing_executor() -> None:
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    python = ROOT / ".venv/bin/python"
    probe = """\
import os
import psutil
import ad_diag.e1_v2_candidate_v9 as v9
from ad_diag.e1_v2_candidate_v9_runtime import production_singleton
matches = []
parent = psutil.Process(os.getppid())
parent_command = " ".join(parent.cmdline())
assert "ad_diag.e1_v2_candidate_v9" in parent_command
assert "execute" in parent_command
assert parent.cwd() == str(v9.ROOT)
for process in psutil.process_iter(["pid", "cmdline", "cwd"]):
    if process.info["pid"] == os.getpid():
        continue
    command = " ".join(process.info.get("cmdline") or [])
    if (
        "ad_diag.e1_v2_candidate_v9" in command
        and "execute" in command
        and process.info.get("cwd") == str(v9.ROOT)
    ):
        matches.append(process.info["pid"])
assert matches, "the bash -lc regression fixture did not expose the parent command"
assert os.getppid() in matches
with production_singleton(v9.ROOT):
    pass
"""
    command = (
        f"cd {shlex.quote(str(ROOT))}; "
        "invocation='python -m ad_diag.e1_v2_candidate_v9 execute "
        "--frozen-commit 54c255d81c795ca6877c4c85ee121371d0b891af'; "
        f"{shlex.quote(str(python))} -c {shlex.quote(probe)}; "
        "rc=$?; sleep 0.1; exit $rc"
    )
    result = subprocess.run(
        ["bash", "-lc", command],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _holder_code(seconds: float = 30.0) -> str:
    return f"""\
import sys
import time
from pathlib import Path
from ad_diag.e1_v2_candidate_v9_runtime import production_singleton
with production_singleton(Path(sys.argv[1])):
    print("READY", flush=True)
    time.sleep({seconds!r})
"""


def _start_holder(repository: Path) -> subprocess.Popen[str]:
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    process = subprocess.Popen(
        [str(ROOT / ".venv/bin/python"), "-c", _holder_code(), str(repository)],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "READY"
    return process


def _stop(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
    process.wait(timeout=10)


def test_current_process_and_stale_lock_path_do_not_block(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    path = runtime.singleton_lock_path(repository)
    with runtime.production_singleton(repository) as binding:
        assert binding["repository_identity"] == runtime.singleton_repository_identity(repository)
        assert path.is_file()
    assert path.is_file()
    with runtime.production_singleton(repository):
        pass


def test_parent_grandparent_and_unrelated_text_do_not_block(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    code = """\
import sys
from pathlib import Path
from ad_diag.e1_v2_candidate_v9_runtime import production_singleton
with production_singleton(Path(sys.argv[1])):
    pass
"""
    unrelated = "documentation ad_diag.e1_v2_candidate_v9 execute"
    command = (
        f"cd {shlex.quote(str(ROOT))}; note={shlex.quote(unrelated)}; "
        "bash -lc "
        + shlex.quote(
            f"{shlex.quote(str(ROOT / '.venv/bin/python'))} -c "
            f"{shlex.quote(code)} {shlex.quote(str(repository))}"
        )
        + '; rc=$?; : "$note"; exit $rc'
    )
    result = subprocess.run(
        ["bash", "-lc", command],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_live_executor_blocks_second_and_releases_normally(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    holder = _start_holder(repository)
    try:
        with (
            pytest.raises(RuntimeError, match="holds the advisory lock"),
            runtime.production_singleton(repository),
        ):
            pass
    finally:
        _stop(holder)
    with runtime.production_singleton(repository):
        pass


def test_second_executor_fails_before_import_or_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(runtime, "_production_protected_guard", lambda roots: calls.append("guard"))
    monkeypatch.setattr(
        runtime, "execute_internal", lambda *args, **kwargs: calls.append("execute")
    )
    with (
        runtime.production_singleton(v9.ROOT),
        pytest.raises(RuntimeError, match="holds the advisory lock"),
    ):
        runtime.execute_production(object())
    assert calls == []


def test_exception_completion_releases_lock(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    with pytest.raises(LookupError), runtime.production_singleton(repository):
        raise LookupError("injected")
    with runtime.production_singleton(repository):
        pass


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="requires POSIX SIGKILL")
def test_sigkill_releases_advisory_lock(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    holder = _start_holder(repository)
    holder.send_signal(signal.SIGKILL)
    holder.wait(timeout=10)
    with runtime.production_singleton(repository):
        pass


def test_concurrent_race_has_exactly_one_winner(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    start_at = time.time() + 1.0
    code = """\
import sys
import time
from pathlib import Path
from ad_diag.e1_v2_candidate_v9_runtime import production_singleton
while time.time() < float(sys.argv[2]):
    time.sleep(0.001)
try:
    with production_singleton(Path(sys.argv[1])):
        print("WIN", flush=True)
        time.sleep(1.0)
except RuntimeError:
    print("BLOCK", flush=True)
"""
    command = [str(ROOT / ".venv/bin/python"), "-c", code, str(repository), str(start_at)]
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    processes = [
        subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    outputs = [process.communicate(timeout=10)[0].strip() for process in processes]
    assert sorted(outputs) == ["BLOCK", "WIN"]


def test_repository_identity_separates_locks(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    assert runtime.singleton_lock_path(first) != runtime.singleton_lock_path(second)
    with runtime.production_singleton(first), runtime.production_singleton(second):
        pass


def test_symlink_and_special_lock_objects_fail_closed(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    path = runtime.singleton_lock_path(repository)
    if os.path.lexists(path):
        path.unlink()
    target = tmp_path / "target"
    target.write_text("do not follow", encoding="utf8")
    path.symlink_to(target)
    try:
        with (
            pytest.raises(RuntimeError, match="unsafe or unavailable"),
            runtime.production_singleton(repository),
        ):
            pass
    finally:
        path.unlink()
    os.mkfifo(path)
    try:
        with (
            pytest.raises(RuntimeError, match="safe owned regular file"),
            runtime.production_singleton(repository),
        ):
            pass
    finally:
        path.unlink()


def test_singleton_contract_binds_location_and_implementation() -> None:
    assert runtime.singleton_lock_binding(ROOT) == {
        "contract_sha256": v9.canonical_hash(v9.SINGLETON_LOCK_CONTRACT),
        "implementation_identity": "e1-v2-v9-fcntl-singleton-v1",
        "location_derivation_sha256": v9.canonical_hash(v9.LOCK_LOCATION_DERIVATION),
        "repository_identity": runtime.singleton_repository_identity(ROOT),
        "authoritative_primitive": "fcntl.flock(LOCK_EX|LOCK_NB)",
        "acquired_before_mutation": True,
        "held_through_cleanup": True,
    }
