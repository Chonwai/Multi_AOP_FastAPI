"""Lazy, thread-safe index of known labels in the combined benchmark data.

The combined CSV is the single source for the ``known_dataset_hit`` feature.
Rows are deduplicated by uppercased sequence: a consistent label returns
``combined:1`` or ``combined:0``; sequences that appear with both labels return
``CONFLICT``. Missing or malformed files degrade to no hits (``None``) after a
warning so FastAPI startup is never blocked by optional benchmark metadata.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Dict, Optional, Set

from app.utils.logging_config import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMBINED_CSV_PATH = PROJECT_ROOT / "data" / "combined" / "combined_data.csv"
CONFLICT_HIT = "CONFLICT"
REQUIRED_COLUMNS = ("SEQUENCE", "label")


class KnownDatasetHitIndex:
    """In-memory mapping from normalized sequence to known-label provenance."""

    def __init__(self, csv_path: Optional[Path] = None) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else COMBINED_CSV_PATH
        self._hits: Optional[Dict[str, str]] = None
        self._lock = threading.Lock()

    def lookup(self, sequence: str) -> Optional[str]:
        if not isinstance(sequence, str):
            return None
        normalized = sequence.strip().upper()
        if not normalized:
            return None
        return self._get_index().get(normalized)

    def _get_index(self) -> Dict[str, str]:
        index = self._hits
        if index is not None:
            return index
        with self._lock:
            if self._hits is None:
                self._hits = self._load_index()
            return self._hits

    def _load_index(self) -> Dict[str, str]:
        try:
            labels_by_sequence: Dict[str, Set[str]] = {}
            with self.csv_path.open("r", encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                fieldnames = set(reader.fieldnames or ())
                if not set(REQUIRED_COLUMNS).issubset(fieldnames):
                    raise ValueError("combined CSV is missing required columns")
                for row in reader:
                    sequence = (row.get("SEQUENCE") or "").strip().upper()
                    label = (row.get("label") or "").strip()
                    if not sequence:
                        raise ValueError("combined CSV contains an empty sequence")
                    if label not in {"0", "1"}:
                        raise ValueError("combined CSV contains a non-binary label")
                    labels_by_sequence.setdefault(sequence, set()).add(label)
            hits: Dict[str, str] = {}
            for sequence, labels in labels_by_sequence.items():
                if len(labels) > 1:
                    hits[sequence] = CONFLICT_HIT
                else:
                    hits[sequence] = f"combined:{next(iter(labels))}"
            return hits
        except (OSError, UnicodeError, csv.Error, ValueError) as exc:
            logger.warning(
                "Known dataset hit index unavailable (%s): %s",
                type(exc).__name__,
                exc,
            )
            return {}


_index_lock = threading.Lock()
_index: Optional[KnownDatasetHitIndex] = None


def get_known_dataset_hit_index() -> KnownDatasetHitIndex:
    global _index
    if _index is None:
        with _index_lock:
            if _index is None:
                _index = KnownDatasetHitIndex()
    return _index


def reset_known_dataset_hit_index() -> None:
    """Test helper: drop the process-wide cached index."""
    global _index
    with _index_lock:
        _index = None
