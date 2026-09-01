import json
from pathlib import Path

import pytest

from ad_diag.util import atomic_json, load_json


def test_atomic_json_publishes_parseable_artifact(tmp_path: Path) -> None:
    target = tmp_path / "result.json"
    atomic_json(target, {"status": "PASS", "rows": 10})
    assert load_json(target) == {"rows": 10, "status": "PASS"}
    assert not list(tmp_path.glob(".tmp-*.json"))


def test_interrupted_temp_does_not_replace_checkpoint(tmp_path: Path) -> None:
    target = tmp_path / "result.json"
    atomic_json(target, {"status": "CHECKPOINT"})
    (tmp_path / ".tmp-interrupted.json").write_text('{"status":')
    assert json.loads(target.read_text())["status"] == "CHECKPOINT"


def test_final_split_loader_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    from ad_diag import pipeline

    def forbidden_path_access(_path: Path) -> bool:
        raise AssertionError("protected request reached the filesystem")

    monkeypatch.setattr(Path, "exists", forbidden_path_access)
    with pytest.raises(PermissionError):
        pipeline.load_incidents("full", {"final_iid"})


def test_unscoped_full_loader_is_rejected_before_cache_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ad_diag import pipeline

    def forbidden_path_access(_path: Path) -> bool:
        raise AssertionError("unscoped request reached the filesystem")

    monkeypatch.setattr(Path, "exists", forbidden_path_access)
    with pytest.raises(PermissionError):
        pipeline.load_incidents("full")
