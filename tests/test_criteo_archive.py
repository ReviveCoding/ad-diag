import hashlib
import zipfile
from pathlib import Path

import pytest

ARCHIVE = Path("data/raw/criteo/criteo_attribution_dataset.zip")
EXPECTED_HASH = "242acae50d9eadda739da1dab7c5fec6f4aee3e4e17b315e2c42c2d42f339d09"
EXPECTED_MEMBERS = {"Experiments.ipynb", "README.md", "criteo_attribution_dataset.tsv.gz"}


@pytest.mark.skipif(not ARCHIVE.exists(), reason="raw Criteo archive not installed")
def test_verified_criteo_archive_identity_and_crc() -> None:
    assert ARCHIVE.stat().st_size == 653_128_946
    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    assert digest.hexdigest() == EXPECTED_HASH
    with zipfile.ZipFile(ARCHIVE) as bundle:
        assert set(bundle.namelist()) == EXPECTED_MEMBERS
        assert bundle.testzip() is None
