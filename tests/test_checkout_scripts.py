"""Check launcher paths without importing the benchmark or starting a workload."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="WSL2/Linux launchers")
@pytest.mark.parametrize("launcher", ["run_full.sh", "run_logged.sh"])
def test_launcher_uses_its_own_checkout(tmp_path: Path, launcher: str) -> None:
    root = tmp_path / "local checkout"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / launcher, scripts / launcher)
    link = tmp_path / "launch.sh"
    link.symlink_to(scripts / launcher)
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$PYTHONPATH" "$@"\n')
    python.chmod(0o700)

    result = subprocess.run(
        ["bash", "launch.sh", "one argument", "--flag"],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "/extra"},
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout
    if launcher == "run_logged.sh":
        output = (root / "artifacts/logs/last_command.log").read_text()
    assert output.splitlines() == [
        str(root),
        f"{root}/src:/extra",
        "-m",
        "ad_diag.cli",
        "one argument",
        "--flag",
    ]
