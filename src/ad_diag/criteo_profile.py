from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import signal
import socket
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/raw/criteo/criteo_attribution_dataset.zip"
MEMBER = "criteo_attribution_dataset.tsv.gz"
EXPECTED_MEMBERS = {"Experiments.ipynb", "README.md", MEMBER}
EXPECTED_SHA256 = "242acae50d9eadda739da1dab7c5fec6f4aee3e4e17b315e2c42c2d42f339d09"
EXPECTED_SIZE = 653_128_946
EXPECTED_ROWS = 16_468_027
EXPECTED_TIMESTAMP_MIN = 0
EXPECTED_TIMESTAMP_MAX = 2_671_199
EXPECTED_CAMPAIGNS = 675
CHUNK_ROWS = 200_000
PROFILER_VERSION = "2.0.0"
EXPECTED_COLUMNS = [
    "timestamp",
    "uid",
    "campaign",
    "conversion",
    "conversion_timestamp",
    "conversion_id",
    "attribution",
    "click",
    "click_pos",
    "click_nb",
    "cost",
    "cpo",
    "time_since_last_click",
    *[f"cat{i}" for i in range(1, 10)],
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def _config() -> dict[str, Any]:
    return {
        "archive_bytes": EXPECTED_SIZE,
        "archive_sha256": EXPECTED_SHA256,
        "campaign_count": EXPECTED_CAMPAIGNS,
        "chunk_rows": CHUNK_ROWS,
        "columns": EXPECTED_COLUMNS,
        "member": MEMBER,
        "members": sorted(EXPECTED_MEMBERS),
        "profiler_version": PROFILER_VERSION,
        "rows": EXPECTED_ROWS,
        "timestamp_max": EXPECTED_TIMESTAMP_MAX,
        "timestamp_min": EXPECTED_TIMESTAMP_MIN,
    }


def verify_archive(
    path: Path,
    expected_size: int = EXPECTED_SIZE,
    expected_sha256: str = EXPECTED_SHA256,
    expected_members: set[str] | frozenset[str] = frozenset(EXPECTED_MEMBERS),
) -> list[dict[str, int | str]]:
    if path.stat().st_size != expected_size:
        raise RuntimeError("Criteo archive size mismatch")
    if _sha256(path) != expected_sha256:
        raise RuntimeError("Criteo archive SHA-256 mismatch")
    with zipfile.ZipFile(path) as bundle:
        if set(bundle.namelist()) != set(expected_members):
            raise RuntimeError("Criteo archive member-set validation failed")
        bad_member = bundle.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Criteo archive CRC failure: {bad_member}")
        return [
            {
                "name": item.filename,
                "compressed_size": item.compress_size,
                "size": item.file_size,
                "crc32": f"{item.CRC:08x}",
            }
            for item in bundle.infolist()
        ]


def _run_manifest_base(run_id: str, started_at: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "status": "RUNNING",
        "partial": True,
        "successful_completion": False,
        "source_archive": str(ARCHIVE),
        "source_member": MEMBER,
        "archive_sha256": EXPECTED_SHA256,
        "profiler_version": PROFILER_VERSION,
        "profiler_code_sha256": _sha256(Path(__file__)),
        "config_sha256": _json_hash(_config()),
        "started_at_utc": started_at,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "platform": platform.platform(),
    }


def _summary(state: dict[str, float], count: int) -> dict[str, float | int]:
    return {
        "count": count,
        "min": state["min"],
        "max": state["max"],
        "sum": state["sum"],
        "mean": state["sum"] / count,
        "nonzero_count": int(state["nonzero"]),
    }


def _validate_totals(rows: int, minimum: int, maximum: int, campaigns: int) -> None:
    actual = (rows, minimum, maximum, campaigns)
    expected = (EXPECTED_ROWS, EXPECTED_TIMESTAMP_MIN, EXPECTED_TIMESTAMP_MAX, EXPECTED_CAMPAIGNS)
    if actual != expected:
        raise RuntimeError(
            f"Criteo full-scan totals mismatch: actual={actual}, expected={expected}"
        )


def validate_completed_profile(path: Path) -> dict[str, Any]:
    profile = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "run_id",
        "status",
        "partial",
        "successful_completion",
        "source_eof_reached",
        "archive_sha256",
        "source_member",
        "profiler_version",
        "profiler_code_sha256",
        "config_sha256",
        "started_at_utc",
        "completed_at_utc",
        "rows",
        "expected_schema",
        "timestamp_min",
        "timestamp_max",
        "campaign_count",
        "anchor_sha256",
    }
    missing = required - profile.keys()
    if missing:
        raise RuntimeError(f"incomplete Criteo profile fields: {sorted(missing)}")
    if not (
        profile["status"] == "COMPLETE"
        and profile["successful_completion"] is True
        and profile["partial"] is False
        and profile["source_eof_reached"] is True
    ):
        raise RuntimeError("Criteo profile is not explicitly complete")
    if profile["archive_sha256"] != EXPECTED_SHA256 or profile["source_member"] != MEMBER:
        raise RuntimeError("Criteo profile source identity mismatch")
    if profile["expected_schema"] != EXPECTED_COLUMNS:
        raise RuntimeError("Criteo profile schema/order mismatch")
    _validate_totals(
        profile["rows"],
        profile["timestamp_min"],
        profile["timestamp_max"],
        profile["campaign_count"],
    )
    for name, expected_hash in profile["anchor_sha256"].items():
        anchor = path.parent / name
        if not anchor.is_file() or _sha256(anchor) != expected_hash:
            raise RuntimeError(f"Criteo anchor identity mismatch: {name}")
    return profile


def profile_criteo() -> dict[str, Any]:
    started_at = _utc_now()
    run_id = f"criteo-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{os.getpid()}"
    manifest_path = ROOT / "artifacts/manifests/criteo_profile_run.json"
    run_manifest_path = ROOT / f"artifacts/manifests/criteo_profile_runs/{run_id}.json"
    manifest = _run_manifest_base(run_id, started_at)
    _atomic_json(manifest_path, manifest)
    _atomic_json(run_manifest_path, manifest)
    started_clock = time.monotonic()

    try:
        verify_archive(ARCHIVE)
        with zipfile.ZipFile(ARCHIVE) as bundle:
            member_info = bundle.getinfo(MEMBER)

        rows = click_sum = conversion_rows = attribution_sum = 0
        minimum: int | None = None
        maximum: int | None = None
        prior_last: int | None = None
        ordered = True
        campaigns: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        hourly: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        weekday: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        missing = {name: 0 for name in EXPECTED_COLUMNS}
        categories: dict[str, set[str]] = {f"cat{i}": set() for i in range(1, 10)}
        conversion_ids: set[str] = set()
        numeric = {
            name: {"min": float("inf"), "max": float("-inf"), "sum": 0.0, "nonzero": 0.0}
            for name in ("cost", "cpo")
        }
        source_eof_reached = False

        with (
            zipfile.ZipFile(ARCHIVE) as bundle,
            bundle.open(MEMBER) as compressed,
            gzip.GzipFile(fileobj=compressed) as stream,
        ):
            for frame in pd.read_csv(stream, sep="\t", chunksize=CHUNK_ROWS):
                if list(frame.columns) != EXPECTED_COLUMNS:
                    raise RuntimeError(f"unexpected schema: {list(frame.columns)}")
                rows += len(frame)
                click_sum += int(frame["click"].sum())
                conversion_rows += int(frame["conversion"].sum())
                attribution_sum += int(frame["attribution"].sum())
                valid_ids = frame.loc[frame["conversion_id"] != -1, "conversion_id"]
                conversion_ids.update(valid_ids.astype(str).unique())
                chunk_min = int(frame["timestamp"].min())
                chunk_max = int(frame["timestamp"].max())
                ordered = ordered and (prior_last is None or chunk_min >= prior_last)
                prior_last = chunk_max
                minimum = chunk_min if minimum is None else min(minimum, chunk_min)
                maximum = chunk_max if maximum is None else max(maximum, chunk_max)
                for name in EXPECTED_COLUMNS:
                    missing[name] += int(frame[name].isna().sum())
                for name, categorical_values in categories.items():
                    categorical_values.update(frame[name].astype(str).unique())
                for name, state in numeric.items():
                    column = frame[name]
                    state["min"] = min(state["min"], float(column.min()))
                    state["max"] = max(state["max"], float(column.max()))
                    state["sum"] += float(column.sum())
                    state["nonzero"] += int((column != 0).sum())
                work = frame.assign(
                    hour=(frame["timestamp"] // 3600) % 24,
                    weekday=(frame["timestamp"] // 86400) % 7,
                )
                for campaign, group in work.groupby("campaign", sort=False):
                    target = campaigns[str(campaign)]
                    target["impressions"] += len(group)
                    target["clicks"] += float(group["click"].sum())
                    target["conversions"] += float(group["conversion"].sum())
                    target["cost_sum"] += float(group["cost"].sum())
                    target["cost_sq_sum"] += float((group["cost"] ** 2).sum())
                for field, store in (("hour", hourly), ("weekday", weekday)):
                    grouped = work.groupby(field).agg(
                        impressions=("timestamp", "size"),
                        clicks=("click", "sum"),
                        conversions=("conversion", "sum"),
                        cost_sum=("cost", "sum"),
                    )
                    for key, record in grouped.iterrows():
                        for metric, value in record.items():
                            store[int(key)][metric] += float(value)
            if stream.read(1) != b"":
                raise RuntimeError("unexpected trailing source bytes")
            source_eof_reached = True

        if minimum is None or maximum is None:
            raise RuntimeError("Criteo source contained no rows")
        _validate_totals(rows, minimum, maximum, len(campaigns))
        if not ordered:
            raise RuntimeError("Criteo timestamps are not chronological")

        campaign_rows: list[dict[str, Any]] = []
        for campaign, campaign_values in campaigns.items():
            count = campaign_values["impressions"]
            mean_cost = campaign_values["cost_sum"] / count
            variance = max(0.0, campaign_values["cost_sq_sum"] / count - mean_cost**2)
            campaign_rows.append(
                {
                    "campaign": campaign,
                    **campaign_values,
                    "ctr": campaign_values["clicks"] / count,
                    "cvr_per_impression": campaign_values["conversions"] / count,
                    "mean_cost": mean_cost,
                    "cost_std": variance**0.5,
                }
            )
        anchor_dir = ROOT / "artifacts/anchors"
        anchor_frames = {
            "criteo_campaign_anchors.parquet": pd.DataFrame(campaign_rows).sort_values("campaign"),
            "criteo_intraday_anchors.parquet": pd.DataFrame(
                [{"hour": key, **value} for key, value in hourly.items()]
            ).sort_values("hour"),
            "criteo_weekday_anchors.parquet": pd.DataFrame(
                [{"weekday": key, **value} for key, value in weekday.items()]
            ).sort_values("weekday"),
        }
        for name, frame in anchor_frames.items():
            _atomic_parquet(anchor_dir / name, frame)
        anchor_hashes = {name: _sha256(anchor_dir / name) for name in anchor_frames}
        completed_at = _utc_now()
        profile = {
            **manifest,
            "status": "COMPLETE",
            "partial": False,
            "successful_completion": True,
            "source_eof_reached": source_eof_reached,
            "completed_at_utc": completed_at,
            "duration_seconds": time.monotonic() - started_clock,
            "archive": str(ARCHIVE.relative_to(ROOT)),
            "source_archive_resolved": str(ARCHIVE.resolve()),
            "archive_bytes": EXPECTED_SIZE,
            "archive_member_crc32": f"{member_info.CRC:08x}",
            "archive_member_compressed_bytes": member_info.compress_size,
            "archive_member_bytes": member_info.file_size,
            "archive_crc_valid": True,
            "archive_member_set": sorted(EXPECTED_MEMBERS),
            "rows": rows,
            "expected_schema": EXPECTED_COLUMNS,
            "schema_valid": True,
            "timestamp_min": minimum,
            "timestamp_max": maximum,
            "temporal_span_seconds": maximum - minimum,
            "temporal_span_days": (maximum - minimum) / 86400,
            "nominal_coverage_days": 30,
            "timestamp_sorted": ordered,
            "campaign_count": len(campaigns),
            "conversion_row_count": conversion_rows,
            "unique_conversion_count": len(conversion_ids),
            "attributed_conversion_row_count": attribution_sum,
            "click_count": click_sum,
            "missing_values": missing,
            "categorical_fields": list(categories),
            "categorical_cardinality": {key: len(value) for key, value in categories.items()},
            "numeric_summary": {
                "cost": _summary(numeric["cost"], rows),
                "cpo": _summary(numeric["cpo"], rows),
            },
            "cost_cpo_assumption": (
                "cost and cpo are anonymized transformed values, not real prices; "
                "only relative empirical anchoring is supported"
            ),
            "chunk_rows": CHUNK_ROWS,
            "anchor_files": list(anchor_frames),
            "anchor_sha256": anchor_hashes,
        }
        _atomic_json(anchor_dir / "criteo_profile.json", profile)
        validate_completed_profile(anchor_dir / "criteo_profile.json")
        manifest = {
            **manifest,
            "status": "COMPLETE",
            "partial": False,
            "successful_completion": True,
            "source_eof_reached": True,
            "completed_at_utc": completed_at,
            "duration_seconds": profile["duration_seconds"],
            "profile_sha256": _sha256(anchor_dir / "criteo_profile.json"),
            "anchor_sha256": anchor_hashes,
        }
        _atomic_json(manifest_path, manifest)
        _atomic_json(run_manifest_path, manifest)
        return profile
    except BaseException as error:
        failed = {
            **manifest,
            "status": "INTERRUPTED"
            if isinstance(error, (KeyboardInterrupt, InterruptedError))
            else "FAILED",
            "partial": True,
            "successful_completion": False,
            "source_eof_reached": False,
            "ended_at_utc": _utc_now(),
            "duration_seconds": time.monotonic() - started_clock,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        _atomic_json(manifest_path, failed)
        _atomic_json(run_manifest_path, failed)
        raise


def main() -> None:
    def interrupted(signum: int, _frame: Any) -> None:
        raise InterruptedError(f"received signal {signum}")

    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    profile_criteo()


if __name__ == "__main__":
    main()
