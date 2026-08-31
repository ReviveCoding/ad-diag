from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.cwd()


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf8") as f:
        json.dump(data, f, indent=2, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def mode() -> str:
    value = os.environ.get("AD_DIAG_RUN_MODE", "full").lower()
    if value not in {"smoke", "standard", "full", "locked"}:
        raise ValueError(f"Invalid AD_DIAG_RUN_MODE: {value}")
    return value


def artifact_manifest(kind: str, status: str, **extra):
    return {
        "kind": kind,
        "status": status,
        "run_mode": mode(),
        "created_at": now(),
        "platform": platform.platform(),
        **extra,
    }
