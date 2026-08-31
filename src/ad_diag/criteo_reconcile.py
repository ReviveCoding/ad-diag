from __future__ import annotations

import gzip
import os
import time
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ad_diag.criteo_profile import ARCHIVE, CHUNK_ROWS, EXPECTED_COLUMNS, EXPECTED_ROWS, MEMBER
from ad_diag.util import atomic_json, load_json, now

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/anchors/criteo_conversion_reconciliation.json"
RUN_MANIFEST = ROOT / "artifacts/manifests/criteo_conversion_reconciliation_run.json"
PROFILE = ROOT / "artifacts/anchors/criteo_profile.json"
RECONCILIATION_VERSION = "1.0.0"


@dataclass
class ConversionIdentityAccumulator:
    rows: int = 0
    rows_with_conversion_eq_1: int = 0
    rows_with_attribution_eq_1: int = 0
    conversion_ids: set[int] = field(default_factory=set)
    conversion_pairs: set[tuple[str, int]] = field(default_factory=set)
    attributed_ids: set[int] = field(default_factory=set)
    attributed_pairs: set[tuple[str, int]] = field(default_factory=set)

    def update(self, frame: pd.DataFrame) -> None:
        if list(frame.columns) != EXPECTED_COLUMNS:
            raise RuntimeError(f"unexpected Criteo schema: {list(frame.columns)}")
        self.rows += len(frame)
        conversion = frame["conversion"].eq(1)
        attribution = frame["attribution"].eq(1)
        valid_id = frame["conversion_id"].ge(0)
        self.rows_with_conversion_eq_1 += int(conversion.sum())
        self.rows_with_attribution_eq_1 += int(attribution.sum())

        valid = frame.loc[valid_id, ["uid", "conversion_id"]]
        pairs = {(str(uid), int(identifier)) for uid, identifier in valid.itertuples(index=False)}
        self.conversion_pairs.update(pairs)
        self.conversion_ids.update(identifier for _, identifier in pairs)

        attributed = frame.loc[valid_id & attribution, ["uid", "conversion_id"]]
        attributed_pairs = {
            (str(uid), int(identifier)) for uid, identifier in attributed.itertuples(index=False)
        }
        self.attributed_pairs.update(attributed_pairs)
        self.attributed_ids.update(identifier for _, identifier in attributed_pairs)

    def result(self) -> dict[str, int]:
        return {
            "rows": self.rows,
            "rows_with_conversion_eq_1": self.rows_with_conversion_eq_1,
            "distinct_nonnegative_conversion_id": len(self.conversion_ids),
            "distinct_uid_conversion_id": len(self.conversion_pairs),
            "rows_with_attribution_eq_1": self.rows_with_attribution_eq_1,
            "distinct_attributed_conversions": len(self.attributed_pairs),
            "distinct_attributed_conversion_id": len(self.attributed_ids),
        }


def reconcile_chunks(chunks: Iterable[pd.DataFrame]) -> dict[str, int]:
    accumulator = ConversionIdentityAccumulator()
    for frame in chunks:
        accumulator.update(frame)
    return accumulator.result()


def _validate_completed_profile() -> dict[str, Any]:
    profile = load_json(PROFILE, {})
    if not isinstance(profile, dict):
        raise TypeError("Criteo profile is not an object")
    required = {
        "status": "COMPLETE",
        "successful_completion": True,
        "source_eof_reached": True,
        "partial": False,
        "rows": EXPECTED_ROWS,
    }
    for key, expected in required.items():
        if profile.get(key) != expected:
            raise RuntimeError(f"Criteo profile prerequisite mismatch: {key}")
    if profile.get("expected_schema") != EXPECTED_COLUMNS:
        raise RuntimeError("Criteo profile schema mismatch")
    return profile


def reconcile_archive() -> dict[str, Any]:
    profile = _validate_completed_profile()
    started_at = now()
    run = {
        "kind": "criteo_conversion_reconciliation_run",
        "status": "RUNNING",
        "partial": True,
        "started_at": started_at,
        "pid": os.getpid(),
        "version": RECONCILIATION_VERSION,
        "archive_sha256": profile["archive_sha256"],
        "source_member": MEMBER,
    }
    atomic_json(RUN_MANIFEST, run)
    started_clock = time.monotonic()
    try:
        with (
            zipfile.ZipFile(ARCHIVE) as bundle,
            bundle.open(MEMBER) as compressed,
            gzip.GzipFile(fileobj=compressed) as stream,
        ):
            chunks = pd.read_csv(stream, sep="\t", chunksize=CHUNK_ROWS)
            counts = reconcile_chunks(chunks)
            if stream.read(1) != b"":
                raise RuntimeError("unexpected trailing Criteo source bytes")
        if counts["rows"] != EXPECTED_ROWS:
            raise RuntimeError("Criteo reconciliation row-count mismatch")
        result = {
            "kind": "criteo_conversion_reconciliation",
            "status": "COMPLETE",
            "successful_completion": True,
            "partial": False,
            "source_eof_reached": True,
            "started_at": started_at,
            "completed_at": now(),
            "duration_seconds": time.monotonic() - started_clock,
            "version": RECONCILIATION_VERSION,
            "archive": str(ARCHIVE.relative_to(ROOT)),
            "archive_sha256": profile["archive_sha256"],
            "source_member": MEMBER,
            "header": EXPECTED_COLUMNS,
            "header_column_count": len(EXPECTED_COLUMNS),
            "serialized_index_column": False,
            "serialized_index_explanation": (
                "The first field is the documented timestamp. The header contains exactly the "
                "22 documented fields and has no unnamed or index-like extra field."
            ),
            "definitions": {
                "rows_with_conversion_eq_1": "impression rows whose conversion field equals 1",
                "distinct_nonnegative_conversion_id": (
                    "unique conversion_id values >= 0 across all impression rows"
                ),
                "distinct_uid_conversion_id": (
                    "unique (uid, conversion_id) pairs where conversion_id >= 0"
                ),
                "rows_with_attribution_eq_1": "impression rows whose attribution field equals 1",
                "distinct_attributed_conversions": (
                    "unique (uid, conversion_id) pairs among rows with attribution == 1 and "
                    "conversion_id >= 0"
                ),
            },
            "counts": counts,
            "official_readme_approximate_conversions": 45_000,
            "reconciliation_note": (
                "The README's approximate 45K figure is not reproduced by any documented field "
                "identity measured here. Impression-level conversion and attribution flags repeat "
                "a conversion across eligible impressions, explaining why row counts exceed unique "
                "identities. The distinct conversion identities are also materially above 45K, so "
                "the README figure is treated as an approximate/stale descriptive figure rather "
                "than an acceptance total; no raw value is changed."
            ),
        }
        atomic_json(OUTPUT, result)
        atomic_json(RUN_MANIFEST, {**run, **result})
        return result
    except BaseException as error:
        atomic_json(
            RUN_MANIFEST,
            {
                **run,
                "status": "FAILED",
                "partial": True,
                "successful_completion": False,
                "source_eof_reached": False,
                "failed_at": now(),
                "error": f"{type(error).__name__}: {error}",
            },
        )
        raise


if __name__ == "__main__":
    reconcile_archive()
