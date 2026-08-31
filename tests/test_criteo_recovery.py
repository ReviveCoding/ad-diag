import hashlib
import json
import zipfile
from pathlib import Path

import pytest

import ad_diag.criteo_profile as profiler
from ad_diag.criteo_profile import _atomic_json, verify_archive


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _archive(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as bundle:
        for name, value in members.items():
            bundle.writestr(name, value)


def test_verify_archive_rejects_hash_and_member_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "source.zip"
    _archive(path, {"payload": b"abcdef"})
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_archive(path, path.stat().st_size, "0" * 64, {"payload"})
    with pytest.raises(RuntimeError, match="member-set"):
        verify_archive(path, path.stat().st_size, _digest(path), {"other"})


def test_verify_archive_detects_crc_corruption(tmp_path: Path) -> None:
    path = tmp_path / "source.zip"
    _archive(path, {"payload": b"abcdef"})
    damaged = bytearray(path.read_bytes())
    offset = damaged.index(b"abcdef")
    damaged[offset] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(RuntimeError, match="CRC failure"):
        verify_archive(path, path.stat().st_size, _digest(path), {"payload"})


def test_atomic_json_never_replaces_valid_target_on_write_failure(tmp_path: Path) -> None:
    target = tmp_path / "profile.json"
    target.write_text('{"status":"old"}\n', encoding="utf-8")
    with pytest.raises(TypeError):
        _atomic_json(target, {"not_serializable": {1}})
    assert json.loads(target.read_text()) == {"status": "old"}
    assert target.with_suffix(".json.tmp").exists()


def test_failed_profile_records_partial_manifest_without_final_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(profiler, "ROOT", tmp_path)
    monkeypatch.setattr(profiler, "ARCHIVE", tmp_path / "missing.zip")
    with pytest.raises(FileNotFoundError):
        profiler.profile_criteo()
    manifest = json.loads((tmp_path / "artifacts/manifests/criteo_profile_run.json").read_text())
    assert manifest["status"] == "FAILED"
    assert manifest["partial"] is True
    assert manifest["successful_completion"] is False
    assert manifest["source_eof_reached"] is False
    assert not (tmp_path / "artifacts/anchors/criteo_profile.json").exists()
