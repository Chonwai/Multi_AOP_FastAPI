"""Tests for the lazy known-label hit index (no database required)."""

from __future__ import annotations

import csv
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.services.known_dataset import (
    COMBINED_CSV_PATH,
    CONFLICT_HIT,
    KnownDatasetHitIndex,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COMBINED_CSV = REPO_ROOT / "data" / "combined" / "combined_data.csv"


def _expected_hits():
    labels = {}
    with COMBINED_CSV.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            sequence = row["SEQUENCE"].strip().upper()
            labels.setdefault(sequence, set()).add(row["label"].strip())
    return labels


def test_combined_dataset_path_is_the_real_source_file():
    assert COMBINED_CSV_PATH == COMBINED_CSV


def test_lookup_matches_every_combined_sequence_and_merges_labels():
    labels = _expected_hits()
    assert len(labels) == 3249
    conflicts = [seq for seq, values in labels.items() if len(values) > 1]
    assert len(conflicts) == 156

    index = KnownDatasetHitIndex(COMBINED_CSV)
    assert index._hits is None
    for sequence, values in labels.items():
        expected = (
            CONFLICT_HIT
            if len(values) > 1
            else f"combined:{next(iter(values))}"
        )
        assert index.lookup(sequence) == expected
    for sequence in conflicts:
        assert index.lookup(sequence.lower()) == CONFLICT_HIT
    assert index._hits is not None


def test_lookup_handles_pure_positive_negative_conflict_and_absent():
    index = KnownDatasetHitIndex(COMBINED_CSV)
    assert index.lookup("LRGIKNYRVAVL") == "combined:1"
    assert index.lookup("THL") == "combined:0"
    assert index.lookup("DAQ") == CONFLICT_HIT
    assert index.lookup("ACDEFGHIKLMNPQRSTVWY") is None
    assert index.lookup("  daq  ") == CONFLICT_HIT
    assert index.lookup("") is None
    assert index.lookup(None) is None


def test_index_is_loaded_once_under_concurrent_lookups():
    index = KnownDatasetHitIndex(COMBINED_CSV)
    original_loader = index._load_index
    calls = 0
    counter_lock = threading.Lock()

    def slow_loader():
        nonlocal calls
        with counter_lock:
            calls += 1
        time.sleep(0.05)
        return original_loader()

    index._load_index = slow_loader
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(index.lookup, ["DAQ"] * 8))
    assert results == [CONFLICT_HIT] * 8
    assert calls == 1


def test_missing_csv_degrades_to_no_hits_with_one_warning(tmp_path, caplog):
    index = KnownDatasetHitIndex(tmp_path / "missing.csv")
    with caplog.at_level(logging.WARNING):
        assert index.lookup("DAQ") is None
        assert index.lookup("WL") is None
    warnings = [
        record
        for record in caplog.records
        if "Known dataset hit index unavailable" in record.message
    ]
    assert len(warnings) == 1


def test_malformed_csv_degrades_to_no_hits(tmp_path, caplog):
    path = tmp_path / "bad.csv"
    path.write_text("name,SEQUENCE\nx,DAQ\n", encoding="utf-8")
    index = KnownDatasetHitIndex(path)
    with caplog.at_level(logging.WARNING):
        assert index.lookup("DAQ") is None
    assert any(
        "Known dataset hit index unavailable" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "contents",
    [
        "name,SEQUENCE,label\nx,DAQ,maybe\n",
        "name,SEQUENCE,label\nx,,1\n",
        "not a csv at all\n",
    ],
)
def test_invalid_rows_do_not_raise(tmp_path, contents):
    path = tmp_path / "bad_rows.csv"
    path.write_text(contents, encoding="utf-8")
    index = KnownDatasetHitIndex(path)
    assert index.lookup("DAQ") is None
