from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "ci" / "hosted_pytest_profile.json"
JUNIT_PATH = ROOT / "build" / "ci" / "pytest.xml"


def main() -> int:
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    ignored = profile["ignored_files"]
    deselected = profile["deselected_tests"]

    missing = [path for path in ignored if not (ROOT / path).is_file()]
    if missing:
        raise SystemExit(f"hosted CI profile names missing tests: {missing}")

    print(f"Hosted pytest profile: {profile['profile']}")
    print("No live CUDA, production-data, or validation evaluation is performed.")
    for path, reason in sorted(ignored.items()):
        print(f"EXCLUDED FILE {path}: {reason}")
    for node_id, reason in sorted(deselected.items()):
        print(f"DESELECTED TEST {node_id}: {reason}")

    JUNIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    args = ["-q", f"--junitxml={JUNIT_PATH}"]
    args.extend(f"--ignore={path}" for path in sorted(ignored))
    args.extend(f"--deselect={node_id}" for node_id in sorted(deselected))
    return int(pytest.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
