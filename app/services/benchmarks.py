"""Build the public benchmark payload from the CSV result files and manifest.

The two source files use different column names: ``result_Sep12_mean.csv``
has ``accuracy`` and ``specificity``, while ``seq_model_mean.csv`` has ``acc``
and no specificity column. Both are normalized to ``accuracy`` and
``specificity`` (null when unavailable). Dataset-size and conflict statistics
come from ``data/v2/manifest.json`` as the single source of truth.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_BENCHMARK_SOURCES = (
    {
        "source": "result_Sep12_mean",
        "file": "result/result_Sep12_mean.csv",
        "required": (
            "dataset",
            "model",
            "accuracy",
            "precision",
            "sensitivity",
            "specificity",
            "mcc",
        ),
        "accuracy_column": "accuracy",
        "has_specificity": True,
    },
    {
        "source": "seq_model_mean",
        "file": "result/seq_model_mean.csv",
        "required": (
            "dataset",
            "model",
            "mcc",
            "acc",
            "precision",
            "sensitivity",
        ),
        "accuracy_column": "acc",
        "has_specificity": False,
    },
)


class BenchmarkDataError(RuntimeError):
    """Raised when a benchmark CSV or manifest cannot be read or parsed."""


def _finite_float(value: Any, column: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BenchmarkDataError(
            f"Benchmark column {column!r} is not numeric"
        ) from exc
    if not math.isfinite(number):
        raise BenchmarkDataError(
            f"Benchmark column {column!r} is not finite"
        )
    return number


def _load_source(root: Path, spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    path = root / spec["file"]
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing = set(spec["required"]) - fieldnames
            if missing:
                raise BenchmarkDataError(
                    f"Benchmark CSV {spec['file']} is missing columns: "
                    f"{sorted(missing)}"
                )
            records: List[Dict[str, Any]] = []
            for row in reader:
                accuracy = _finite_float(
                    row.get(spec["accuracy_column"]), spec["accuracy_column"]
                )
                specificity = (
                    _finite_float(row.get("specificity"), "specificity")
                    if spec["has_specificity"]
                    else None
                )
                records.append(
                    {
                        "source": spec["source"],
                        "dataset": str(row.get("dataset", "")).strip(),
                        "model": str(row.get("model", "")).strip(),
                        "accuracy": accuracy,
                        "precision": _finite_float(
                            row.get("precision"), "precision"
                        ),
                        "sensitivity": _finite_float(
                            row.get("sensitivity"), "sensitivity"
                        ),
                        "specificity": specificity,
                        "mcc": _finite_float(row.get("mcc"), "mcc"),
                    }
                )
            return records
    except BenchmarkDataError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise BenchmarkDataError(
            f"Cannot read benchmark CSV {spec['file']}"
        ) from exc


def _load_manifest(root: Path) -> Dict[str, Any]:
    path = root / "data" / "v2" / "manifest.json"
    try:
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError("manifest root must be an object")

        input_info = manifest["input"]
        clean = manifest["clean"]
        conflict_rule = manifest["conflict_rule"]
        external = manifest["external"]
        dataset_summary = {
            "raw_rows": int(input_info["rows"]),
            "unique_sequences": int(input_info["unique_sequences"]),
            "duplicate_rows": int(input_info["excess_rows"]),
            "multi_row_sequences": int(input_info["multi_row_sequences"]),
            "conflicting_sequences": int(input_info["conflict_sequences"]),
            "conflicting_rows": int(input_info["conflict_rows"]),
            "pure_sequences": int(input_info["pure_sequences"]),
            "clean_rows": int(clean["rows"]),
            "clean_positive": int(clean["positive"]),
            "clean_negative": int(clean["negative"]),
            "conflict_policy": str(conflict_rule["policy"]),
            "source_counts": {
                str(key): int(value)
                for key, value in input_info["source_counts"].items()
            },
        }
        external_validation = {
            "rows": int(external["rows"]),
            "positive": int(external["positive"]),
            "unique_sequences": int(external["unique_sequences"]),
            "recall_only": bool(external["recall_only"]),
            "recall_only_reason": str(external["recall_only_reason"]),
            "overlap_with_combined": int(external["overlap_with_combined"]),
            "le50": int(external["le50"]),
            "gt50": int(external["gt50"]),
            "length_min": int(external["length_min"]),
            "length_max": int(external["length_max"]),
        }
        return {
            "dataset_summary": dataset_summary,
            "external_validation": external_validation,
        }
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise BenchmarkDataError(
            "Cannot read benchmark manifest"
        ) from exc


def build_benchmarks_response(
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    records: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    for spec in _BENCHMARK_SOURCES:
        source_records = _load_source(root, spec)
        records.extend(source_records)
        sources.append(
            {
                "source": spec["source"],
                "file": spec["file"],
                "rows": len(source_records),
                "accuracy_column": spec["accuracy_column"],
                "specificity_available": spec["has_specificity"],
            }
        )
    manifest = _load_manifest(root)
    summary = manifest["dataset_summary"]
    external = manifest["external_validation"]
    notes = [
        (
            f"{summary['raw_rows']} raw rows collapse to "
            f"{summary['unique_sequences']} unique sequences "
            f"({summary['duplicate_rows']} duplicate rows across "
            f"{summary['multi_row_sequences']} multi-row sequences). "
            f"{summary['conflicting_sequences']} sequences "
            f"({summary['conflicting_rows']} rows) carry both labels 0 and 1; "
            f"policy '{summary['conflict_policy']}' excludes them, leaving "
            f"{summary['clean_rows']} clean sequences "
            f"({summary['clean_positive']} positive, "
            f"{summary['clean_negative']} negative)."
        ),
        (
            "accuracy is the unified field: result_Sep12_mean.csv uses "
            "'accuracy' and seq_model_mean.csv uses 'acc'. The latter has no "
            "specificity column, so its specificity values are null."
        ),
        (
            f"The external validation set contains {external['rows']} "
            f"all-positive sequences and is recall-only: "
            f"{external['recall_only_reason']}"
        ),
    ]
    return {
        "benchmarks": records,
        "dataset_summary": summary,
        "external_validation": external,
        "sources": sources,
        "notes": notes,
    }
