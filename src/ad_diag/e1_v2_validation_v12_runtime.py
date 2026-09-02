"""v12 physical-integrity publisher and read-only population verifier.

This module deliberately imports no model, CUDA, or evaluator code.  Its only
scientific dependency is the frozen v11 record generator, which remains the
sole definition of validation simulation semantics.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from uuid import uuid4

from jsonschema import Draft202012Validator, FormatChecker

from ad_diag import e1_v2_validation_science_v10 as science
from ad_diag import e1_v2_validation_v11_runtime as v11

INVENTORY_ALGORITHM = "ad-diag-e1-v2-canonical-file-inventory-v1"
INVENTORY_VERSION = 1
RECORD_MAX_BYTES = 1_000_000
CAMPAIGNS = 120
INTERVALS = 28 * 96
ROWS = CAMPAIGNS * INTERVALS
CAUSES = tuple(science.CANONICAL_LABELS)
CAUSE_COUNTS = (14, 14, 14, 13, 13, 13, 13, 13, 13)


@dataclass(frozen=True)
class Expectations:
    campaigns: int = CAMPAIGNS
    intervals: int = INTERVALS
    rows: int = ROWS
    causes: tuple[str, ...] = CAUSES
    cause_counts: tuple[int, ...] = CAUSE_COUNTS
    severity_count_each: int = 6
    severity_levels: int = 20


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r} is forbidden")


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def strict_json_line(raw: bytes) -> dict[str, object]:
    if not raw or raw in (b"\n", b"\r\n"):
        raise ValueError("blank JSONL record")
    if len(raw) > RECORD_MAX_BYTES:
        raise ValueError("JSONL record exceeds frozen maximum encoded length")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_duplicate_object,
            parse_constant=_reject_constant,
        )
    except UnicodeDecodeError as exc:
        raise ValueError("JSONL record is not strict UTF-8") from exc
    if not isinstance(value, dict):
        raise TypeError("JSONL record must be an object")
    return value


def _lstat_regular(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"population artifact is not a regular file: {path.name}")
    return info


def _normalized_relative(root: Path, path: Path) -> str:
    relative = path.relative_to(root)
    parts = relative.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("invalid population relative path")
    rendered = PurePosixPath(*parts).as_posix()
    if rendered.startswith("/") or "\\" in rendered or rendered != relative.as_posix():
        raise ValueError("non-canonical population relative path")
    return rendered


def canonical_inventory(root: Path) -> tuple[list[dict[str, object]], str, int]:
    """Read-only recursive inventory; every component is lstat-checked first."""
    root_info = root.lstat()
    if not stat.S_ISDIR(root_info.st_mode):
        raise ValueError("population root must be a real directory")
    entries: list[dict[str, object]] = []
    stack = [root]
    while stack:
        directory = stack.pop()
        for item in os.scandir(directory):
            path = Path(item.path)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise ValueError("symlinked population path is forbidden")
            if stat.S_ISDIR(info.st_mode):
                stack.append(path)
            elif stat.S_ISREG(info.st_mode):
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                entries.append(
                    {
                        "path": _normalized_relative(root, path),
                        "size": info.st_size,
                        "sha256": digest.hexdigest(),
                    }
                )
            else:
                raise ValueError("special population filesystem object is forbidden")
    entries.sort(key=lambda entry: str(entry["path"]).encode("utf-8"))
    names = [str(entry["path"]) for entry in entries]
    if len(names) != len(set(names)) or len({name.casefold() for name in names}) != len(names):
        raise ValueError("duplicate or case-colliding population path")
    encoded = canonical_json(entries)
    return (
        entries,
        sha256_bytes(encoded),
        sum(_integer(entry["size"], "inventory size") for entry in entries),
    )


def _schema(schema_path: Path) -> Draft202012Validator:
    payload = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(payload)
    return Draft202012Validator(payload, format_checker=FormatChecker())


def _require_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    return value


def _finite_number(value: object, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{field} must be finite")
    return float(value)


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    return value


def _validate_record_invariants(
    record: Mapping[str, object], visible: set[str], hidden: set[str]
) -> None:
    if not visible.issubset(record) or not hidden.issubset(record):
        raise ValueError("record misses frozen visible or hidden fields")
    if visible & hidden:
        raise ValueError("detector visible and hidden field contracts overlap")
    for field in ("impressions", "I_true", "Click_true", "Conversion_true", "A_true"):
        value = record.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{field} must be a nonnegative integer")
    for field in ("Spend_true", "RB_true", "actual_spend"):
        if _finite_number(record.get(field), field) < 0:
            raise ValueError(f"{field} must be nonnegative")
    for field in (
        "win_rate",
        "pacing_multiplier",
        "deal_match_rate",
        "targeting_coverage",
        "ctr",
        "cvr",
    ):
        number = _finite_number(record.get(field), field)
        if not 0 <= number <= 1:
            raise ValueError(f"{field} lies outside [0,1]")


def _validate_campaign(
    campaign: list[dict[str, object]], expected_intervals: int
) -> tuple[str, float, int, int]:
    if len(campaign) != expected_intervals:
        raise ValueError("campaign does not contain the frozen number of intervals")
    first = campaign[0]
    identifier = str(first["campaign_identity"])
    cause = str(first["canonical_cause_label"])
    severity = _finite_number(first["severity"], "severity")
    onset = _integer(first["fault_onset"], "fault_onset")
    end = _integer(first["fault_end_exclusive"], "fault_end_exclusive")
    if end - onset != 96:
        raise ValueError("fault duration is not 96 intervals")
    previous: datetime | None = None
    for row in campaign:
        if (
            str(row["campaign_identity"]),
            str(row["canonical_cause_label"]),
            _finite_number(row["severity"], "severity"),
            _integer(row["fault_onset"], "fault_onset"),
            _integer(row["fault_end_exclusive"], "fault_end_exclusive"),
        ) != (identifier, cause, severity, onset, end):
            raise ValueError("campaign fault assignment changed within campaign")
        stamp = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
        if previous is not None and stamp - previous != timedelta(minutes=15):
            raise ValueError("campaign interval continuity failure")
        previous = stamp
    fault = campaign[onset:end]
    if len(fault) != 96:
        raise ValueError("fault window is outside campaign")
    if cause == "BUDGET_EXHAUSTION" and not any(
        _integer(row["A_true"], "A_true") == 0 for row in fault
    ):
        raise ValueError("budget exhaustion does not exhaust availability")
    if cause == "PACING_THROTTLE" and not all(
        _finite_number(row["RB_true"], "RB_true") > 0 for row in fault
    ):
        raise ValueError("pacing throttle exhausted budget in scoring window")
    if cause == "PERFORMANCE_REGIME_SHIFT" and any(
        _integer(row["I_true"], "I_true") != _integer(row["baseline_I_true"], "baseline_I_true")
        for row in fault
    ):
        raise ValueError("performance shift altered true impressions")
    if cause == "TELEMETRY_CORRUPTION":
        if any(
            _integer(row["I_true"], "I_true") != _integer(row["baseline_I_true"], "baseline_I_true")
            for row in fault
        ):
            raise ValueError("telemetry corruption altered latent impressions")
        if not any(bool(row["affected_telemetry_channels"]) for row in fault):
            raise ValueError("telemetry corruption has no reported effect")
    return cause, severity, onset, end


def verify_population(
    population_root: Path,
    manifest_path: Path,
    *,
    record_schema: Path,
    manifest_schema: Path,
    execution_manifest: Mapping[str, object],
    expectations: Expectations = Expectations(),
) -> dict[str, object]:
    """Pure read-only verifier; callers must provide explicit roots and schemas."""
    _lstat_regular(manifest_path)
    manifest = _require_mapping(strict_json_line(manifest_path.read_bytes()), "completion manifest")
    _schema(manifest_schema).validate(manifest)
    if manifest.get("status") != "COMPLETE" or manifest.get("atomic_completion") is not True:
        raise ValueError("completion manifest is not atomically complete")
    declared = manifest.get("inventory")
    if not isinstance(declared, list):
        raise TypeError("completion manifest lacks canonical inventory")
    inventory, inventory_hash, total_bytes = canonical_inventory(population_root)
    if inventory != declared or inventory_hash != manifest.get("inventory_sha256"):
        raise ValueError("manifest-bound physical inventory mismatch")
    if manifest.get("population_sha256_algorithm") != "ad-diag-e1-v2-canonical-jsonl-v11":
        raise ValueError("unexpected logical population hash algorithm")
    validator = _schema(record_schema)
    science_manifest = science.validate_manifest()
    obs = _require_mapping(science_manifest["observability_contract"], "observability contract")
    raw_visible = obs.get("detector_visible_fields")
    raw_hidden = obs.get("detector_hidden_ground_truth")
    if not isinstance(raw_visible, Sequence) or isinstance(raw_visible, (str, bytes)):
        raise TypeError("visible field contract must be an array")
    if not isinstance(raw_hidden, Sequence) or isinstance(raw_hidden, (str, bytes)):
        raise TypeError("hidden field contract must be an array")
    visible = {str(value) for value in raw_visible}
    hidden = {str(value) for value in raw_hidden}
    logical = hashlib.sha256()
    rows = 0
    completed_campaigns: set[str] = set()
    current_identifier: str | None = None
    current_rows: list[dict[str, object]] = []
    causes: Counter[str] = Counter()
    severities: Counter[float] = Counter()
    starts: list[datetime] = []
    ends: list[datetime] = []

    def finalize_current() -> None:
        if not current_rows:
            return
        cause, severity, _, _ = _validate_campaign(current_rows, expectations.intervals)
        causes[cause] += 1
        severities[severity] += 1
        starts.append(
            datetime.fromisoformat(str(current_rows[0]["timestamp"]).replace("Z", "+00:00"))
        )
        ends.append(
            datetime.fromisoformat(str(current_rows[-1]["timestamp"]).replace("Z", "+00:00"))
        )

    for entry in inventory:
        path = population_root / str(entry["path"])
        with path.open("rb") as handle:
            for raw in handle:
                record = strict_json_line(raw)
                validator.validate(record)
                _validate_record_invariants(record, visible, hidden)
                canonical = canonical_json(record) + b"\n"
                if raw != canonical:
                    raise ValueError("JSONL record is not canonically encoded")
                logical.update(canonical)
                campaign = str(record["campaign_identity"])
                if not campaign.startswith("E1V2V10_1_"):
                    raise ValueError("non-validation campaign namespace")
                if current_identifier is None:
                    current_identifier = campaign
                elif campaign != current_identifier:
                    finalize_current()
                    completed_campaigns.add(current_identifier)
                    if campaign in completed_campaigns:
                        raise ValueError("campaign records are non-contiguous or duplicated")
                    current_identifier = campaign
                    current_rows = []
                current_rows.append(record)
                rows += 1
    finalize_current()
    if rows != expectations.rows or len(completed_campaigns) + 1 != expectations.campaigns:
        raise ValueError("population row or campaign aggregate mismatch")
    if tuple(causes[label] for label in expectations.causes) != expectations.cause_counts:
        raise ValueError("frozen nine-family allocation mismatch")
    if any(count != expectations.severity_count_each for count in severities.values()):
        raise ValueError("frozen severity allocation mismatch")
    if len(severities) != expectations.severity_levels:
        raise ValueError("frozen severity grid cardinality mismatch")
    if len(set(starts)) != 1 or len(set(ends)) != 1 or starts[0].weekday() != 0:
        raise ValueError("validation temporal alignment mismatch")
    if logical.hexdigest() != manifest.get("population_sha256"):
        raise ValueError("logical population hash mismatch")
    campaigns = len(completed_campaigns) + 1
    if manifest.get("rows") != rows or manifest.get("campaigns") != campaigns:
        raise ValueError("completion counts do not bind streamed evidence")
    bindings = _require_mapping(manifest.get("frozen_bindings"), "frozen bindings")
    if bindings != _require_mapping(
        execution_manifest.get("frozen_bindings"), "execution bindings"
    ):
        raise ValueError("completion manifest frozen binding mismatch")
    return {
        "status": "VERIFIED",
        "inventory_sha256": inventory_hash,
        "population_sha256": logical.hexdigest(),
        "file_count": len(inventory),
        "total_bytes": total_bytes,
        "rows": rows,
        "campaigns": campaigns,
        "cause_counts": [causes[label] for label in expectations.causes],
        "severity_count_each": expectations.severity_count_each,
        "start": starts[0].isoformat(),
        "end": ends[0].isoformat(),
        "validation_evaluated": False,
        "fitting_count": 0,
        "inference_count": 0,
        "E10_accessed": False,
        "E11_accessed": False,
    }


def write_v12_population_for_test(
    root: Path,
    records: Iterable[Mapping[str, object]],
    manifest_path: Path,
    manifest: Mapping[str, object],
) -> None:
    """Test-only helper.  Production construction is intentionally separate."""
    root.mkdir(parents=True)
    data = root / "population.jsonl"
    with data.open("wb") as handle:
        for record in records:
            handle.write(canonical_json(record) + b"\n")
    manifest_path.write_bytes(canonical_json(manifest))


def fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def v12_roots(repository: Path) -> tuple[Path, Path]:
    return (
        repository / "data/prepared/e1_v2_validation",
        repository / "data/prepared/e1_v2_validation_manifest.json",
    )


def publish_v12_population(
    repository: Path,
    allocations: Sequence[v11.Allocation],
    anchors: Mapping[str, v11.AnchorProfile],
    start: datetime,
    *,
    completion_manifest: Mapping[str, object],
    record_schema: Path,
    manifest_schema: Path,
) -> Mapping[str, object]:
    """Future production publisher; stages, self-verifies, then atomically publishes.

    This routine has no retry or repair path.  An interrupted staging directory
    is retained as forensic evidence but is never represented as complete.
    """
    population, external_manifest = v12_roots(repository)
    if population.exists() or external_manifest.exists():
        raise FileExistsError("v12 production destination already exists")
    parent = population.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".e1-v12-stage-", dir=parent))
    try:
        data = stage / "population.jsonl"
        logical = hashlib.sha256()
        row_count = 0
        with data.open("wb") as handle:
            for allocation in allocations:
                campaign = list(
                    v11.campaign_records(anchors[allocation.campaign_id], allocation, start)
                )
                v11.validate_no_op(campaign, allocation)
                for record in campaign:
                    # These two ground-truth-only fields were already required by
                    # v10 observability; v12 makes their serialization explicit.
                    record["named_random_stream_ids"] = [
                        f"ad-diag:e1-v2:v10:{name}:{allocation.campaign_id}"
                        for name in (
                            "supply",
                            "targeting",
                            "deal",
                            "pacing",
                            "auction_win",
                            "render",
                            "click",
                            "conversion",
                        )
                    ]
                    record["telemetry_corruption_indicator"] = (
                        allocation.cause == "TELEMETRY_CORRUPTION"
                    )
                    encoded = canonical_json(record) + b"\n"
                    handle.write(encoded)
                    logical.update(encoded)
                    row_count += 1
            handle.flush()
            os.fsync(handle.fileno())
        if row_count != ROWS:
            raise ValueError("v12 generated row count mismatch")
        inventory, inventory_hash, _ = canonical_inventory(stage)
        manifest = dict(completion_manifest)
        manifest.update(
            {
                "rows": row_count,
                "campaigns": CAMPAIGNS,
                "incidents": CAMPAIGNS,
                "allocation_counts": list(CAUSE_COUNTS),
                "population_sha256": logical.hexdigest(),
                "inventory_algorithm": INVENTORY_ALGORITHM,
                "inventory": inventory,
                "inventory_sha256": inventory_hash,
                "status": "COMPLETE",
                "atomic_completion": True,
                "validation_generated": True,
                "validation_evaluated": False,
                "one_shot_ledger_created": False,
                "E10_accessed": False,
                "E11_accessed": False,
            }
        )
        _schema(manifest_schema).validate(manifest)
        temporary_manifest = parent / f".e1-v12-verification-manifest-{uuid4().hex}.json"
        temporary_manifest.write_bytes(canonical_json(manifest))
        fsync_file(temporary_manifest)
        # Verifies every staged file and every streamed record before publication.
        verify_population(
            stage,
            temporary_manifest,
            record_schema=record_schema,
            manifest_schema=manifest_schema,
            execution_manifest={"frozen_bindings": manifest["frozen_bindings"]},
        )
        temporary_manifest.unlink()
        fsync_directory(stage)
        os.replace(stage, population)
        fsync_directory(parent)
        external_temporary = external_manifest.with_name(f".{external_manifest.name}.tmp")
        external_temporary.write_bytes(canonical_json(manifest))
        fsync_file(external_temporary)
        os.replace(external_temporary, external_manifest)
        fsync_directory(parent)
        return manifest
    finally:
        # Staging remains forensic evidence after an interrupted publication.
        pass
