"""Build the clean v2 dataset, identity-grouped 5-CV, and external audit.

Run from ``Multi_AOP_FastAPI``:
    .venv311/bin/python -m reproduce.v2.prepare_data
"""

import hashlib
import json
import math
import platform
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from reproduce.v2.encoding import STANDARD_AAS, SEQ_LENGTH, window_spans

FASTAPI_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMBINED = FASTAPI_ROOT / "data/combined/combined_data.csv"
DEFAULT_EXTERNAL = FASTAPI_ROOT / "final_model/external_aop.csv"
DEFAULT_OUTPUT = FASTAPI_ROOT / "data/v2"

EXPECTED_COMBINED_SHA256 = "f4ef313fdbd7692a2b0ed5c24e639ef18f3a5369075c474e74ba92ff6a3e6578"
EXPECTED_EXTERNAL_SHA256 = "5757afbb661f553deb5bf6806dedf23c7b4c626dd841f5a4ca481e1c434087f3"

N_SPLITS = 5
SPLIT_SEED = 42
IDENTITY_THRESHOLD = 0.90


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_source(name):
    name = str(name)
    if name.startswith("AntioxidantTrain"):
        return "AOPP"
    if name.startswith("AnOxP_") or name.startswith("non-"):
        return "AnOxPP"
    if name.isdigit():
        return "AnOxPePred"
    return "unknown"


def levenshtein_distance(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def build_identity_clusters(sequences, threshold=IDENTITY_THRESHOLD):
    """Connected components of pairs with normalized Levenshtein >= threshold."""
    n = len(sequences)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    pairs_checked = 0
    links = 0
    for i in range(n):
        a = sequences[i]
        la = len(a)
        for j in range(i + 1, n):
            b = sequences[j]
            lb = len(b)
            max_len = max(la, lb)
            if max_len < 10:
                continue
            max_distance = math.floor((1.0 - threshold) * max_len + 1e-12)
            if abs(la - lb) > max_distance:
                continue
            pairs_checked += 1
            distance = levenshtein_distance(a, b)
            if distance <= max_distance:
                union(i, j)
                links += 1

    root_to_cluster = {}
    components = []
    cluster_ids = np.empty(n, dtype=int)
    for i in range(n):
        root = find(i)
        if root not in root_to_cluster:
            root_to_cluster[root] = len(components)
            components.append([])
        cluster_id = root_to_cluster[root]
        cluster_ids[i] = cluster_id
        components[cluster_id].append(i)

    return cluster_ids, components, {"pairs_checked": pairs_checked, "links": links}


def conflict_rule_summary(df):
    """Quantify the chosen exclusion rule and the main majority alternatives."""
    rules = {
        "exclude_all_conflicts": {"total": 0, "positive": 0, "negative": 0},
        "majority_ties_excluded": {"total": 0, "positive": 0, "negative": 0},
        "majority_ties_positive": {"total": 0, "positive": 0, "negative": 0},
        "majority_ties_negative": {"total": 0, "positive": 0, "negative": 0},
    }
    for _, labels in df.groupby("SEQUENCE")["label"]:
        pos = int((labels == 1).sum())
        neg = int((labels == 0).sum())

        def add(rule, label):
            rules[rule]["total"] += 1
            rules[rule]["positive" if label == 1 else "negative"] += 1

        if pos == 0 or neg == 0:
            add("exclude_all_conflicts", 1 if pos else 0)
        if pos > neg:
            add("majority_ties_excluded", 1)
        elif neg > pos:
            add("majority_ties_excluded", 0)
        if pos >= neg:
            add("majority_ties_positive", 1)
        else:
            add("majority_ties_positive", 0)
        if pos > neg:
            add("majority_ties_negative", 1)
        else:
            add("majority_ties_negative", 0)
    return rules


def prepare_all(combined_path=DEFAULT_COMBINED, external_path=DEFAULT_EXTERNAL, output_dir=DEFAULT_OUTPUT):
    combined_path = Path(combined_path)
    external_path = Path(external_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_sha = sha256_file(combined_path)
    external_sha = sha256_file(external_path)
    if combined_sha != EXPECTED_COMBINED_SHA256:
        raise ValueError(f"combined_data.csv hash changed: {combined_sha}")
    if external_sha != EXPECTED_EXTERNAL_SHA256:
        raise ValueError(f"external_aop.csv hash changed: {external_sha}")

    df = pd.read_csv(combined_path)
    required = {"name", "SEQUENCE", "label", "SEQUENCE_space"}
    if set(df.columns) != required:
        raise ValueError(f"unexpected combined columns: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("combined_data.csv contains nulls")
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("combined labels must be 0/1")
    if not set("".join(df["SEQUENCE"].astype(str))).issubset(STANDARD_AAS):
        raise ValueError("combined contains non-standard amino acids")
    expected_space = df["SEQUENCE"].astype(str).map(lambda seq: " ".join(seq))
    if (df["SEQUENCE_space"].astype(str) != expected_space).any():
        raise ValueError("SEQUENCE_space is inconsistent with SEQUENCE")

    label_sizes = df.groupby("SEQUENCE")["label"].agg(["nunique", "size"])
    conflict_sequences = set(label_sizes[label_sizes["nunique"] > 1].index)
    first = df.drop_duplicates("SEQUENCE", keep="first")
    pure = first[~first["SEQUENCE"].isin(conflict_sequences)].copy().reset_index(drop=True)

    input_rows = len(df)
    input_unique = int(df["SEQUENCE"].nunique())
    multi_row_sequences = int((label_sizes["size"] > 1).sum())
    conflict_count = len(conflict_sequences)
    pure_positive = int((pure["label"] == 1).sum())
    pure_negative = int((pure["label"] == 0).sum())
    if (len(pure), pure_positive, pure_negative) != (3093, 1262, 1831):
        raise RuntimeError(
            f"unexpected clean counts: {(len(pure), pure_positive, pure_negative)}"
        )
    if (input_rows, input_unique, multi_row_sequences, conflict_count) != (5235, 3249, 1596, 156):
        raise RuntimeError("unexpected input audit counts")

    source = df["name"].map(infer_source)
    if (source == "unknown").any():
        raise ValueError("unrecognized sample name prefix")
    source_all = (
        df.assign(source=source)
        .groupby("SEQUENCE")["source"]
        .agg(lambda values: "|".join(sorted(set(values))))
    )
    n_rows = df.groupby("SEQUENCE").size()
    pure["source"] = pure["name"].map(infer_source)
    pure["sources"] = pure["SEQUENCE"].map(source_all)
    pure["n_rows"] = pure["SEQUENCE"].map(n_rows).astype(int)

    sequences = pure["SEQUENCE"].astype(str).tolist()
    labels = pure["label"].to_numpy()
    cluster_ids, components, cluster_stats = build_identity_clusters(sequences)
    cluster_sizes = [len(component) for component in components]
    pure["cluster_id"] = cluster_ids
    pure["cluster_size"] = [cluster_sizes[cid] for cid in cluster_ids]

    fold_assignment = np.full(len(pure), -1, dtype=int)
    fold_rows = []
    overlap_counts = []
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SPLIT_SEED
    )
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(sequences, labels, cluster_ids)
    ):
        fold_assignment[test_idx] = fold
        train_clusters = set(cluster_ids[train_idx].tolist())
        test_clusters = set(cluster_ids[test_idx].tolist())
        overlap = len(train_clusters & test_clusters)
        if overlap:
            raise RuntimeError(f"cluster leakage in fold {fold}: {overlap}")
        overlap_counts.append(overlap)
        fold_rows.append(
            {
                "fold": fold,
                "train_n": int(len(train_idx)),
                "test_n": int(len(test_idx)),
                "test_positive": int(labels[test_idx].sum()),
                "test_negative": int(len(test_idx) - labels[test_idx].sum()),
                "test_clusters": len(test_clusters),
                "overlap": overlap,
            }
        )
    if (fold_assignment < 0).any():
        raise RuntimeError("some sequences were not assigned to a fold")
    if sorted(np.bincount(fold_assignment).tolist()) != [618, 618, 619, 619, 619]:
        raise RuntimeError("unexpected fold sizes")
    pure["fold"] = fold_assignment

    cluster_rows = []
    for cid, component in enumerate(components):
        member_folds = {int(fold_assignment[idx]) for idx in component}
        if len(member_folds) != 1:
            raise RuntimeError(f"cluster {cid} spans folds: {member_folds}")
        cluster_rows.append(
            {
                "cluster_id": cid,
                "cluster_size": len(component),
                "n_positive": int(sum(labels[idx] == 1 for idx in component)),
                "n_negative": int(sum(labels[idx] == 0 for idx in component)),
                "fold": int(next(iter(member_folds))),
                "sequences": "|".join(sequences[idx] for idx in component),
            }
        )
    cluster_df = pd.DataFrame(cluster_rows)

    clean_columns = [
        "name",
        "SEQUENCE",
        "label",
        "SEQUENCE_space",
        "source",
        "sources",
        "n_rows",
        "cluster_id",
        "cluster_size",
        "fold",
    ]
    clean = pure[clean_columns].copy()
    clean_path = output_dir / "combined_v2_clean.csv"
    clean.to_csv(clean_path, index=False)
    cluster_path = output_dir / "identity_clusters.csv"
    cluster_df.to_csv(cluster_path, index=False)

    folds_payload = {
        "n_splits": N_SPLITS,
        "seed": SPLIT_SEED,
        "method": "StratifiedGroupKFold(shuffle=True, random_state=42)",
        "identity_metric": "1 - levenshtein(a,b)/max(len(a),len(b))",
        "identity_threshold": f"{IDENTITY_THRESHOLD:.2f}",
        "clusters": len(components),
        "cluster_overlap": overlap_counts,
        "leakage_pass": all(value == 0 for value in overlap_counts),
        "folds": fold_rows,
    }
    folds_path = output_dir / "folds.json"
    folds_path.write_text(json.dumps(folds_payload, indent=2, sort_keys=True) + "\n")

    ext = pd.read_csv(external_path)
    if set(ext.columns) != required:
        raise ValueError(f"unexpected external columns: {list(ext.columns)}")
    if ext.isna().any().any():
        raise ValueError("external_aop.csv contains nulls")
    if len(ext) != 53 or ext["SEQUENCE"].nunique() != 53 or ext["name"].nunique() != 53:
        raise ValueError("external must have 53 unique sequences and names")
    if set(ext["label"].unique()) != {1}:
        raise ValueError("external must be all-positive")
    if set(ext["SEQUENCE"]) & set(df["SEQUENCE"]):
        raise ValueError("external overlaps combined")
    ext_lengths = ext["SEQUENCE"].astype(str).str.len()
    if (int(ext_lengths.min()), int(ext_lengths.max())) != (11, 68):
        raise ValueError("unexpected external length range")
    long_rows = ext.loc[ext_lengths > SEQ_LENGTH, ["name", "SEQUENCE"]].copy()
    long_rows["length"] = long_rows["SEQUENCE"].str.len()
    long_rows = long_rows.sort_values(["length", "name"], ascending=[False, True])
    if long_rows["name"].tolist() != ["AP01373", "FMDB728", "FMDB722", "FMDB729"]:
        raise ValueError(f"unexpected >50 AA names: {long_rows['name'].tolist()}")

    spans = [window_spans(sequence, SEQ_LENGTH, 25) for sequence in ext["SEQUENCE"]]
    ext_audit = ext[["name", "SEQUENCE", "label"]].copy()
    ext_audit["length"] = ext_lengths
    ext_audit["le50"] = ext_lengths <= SEQ_LENGTH
    ext_audit["gt50"] = ext_lengths > SEQ_LENGTH
    ext_audit["n_windows"] = [len(item) for item in spans]
    ext_audit["windows"] = [
        "|".join(f"{start}:{end}" for start, end in item) for item in spans
    ]
    ext_audit_path = output_dir / "external_aop_audit.csv"
    ext_audit.to_csv(ext_audit_path, index=False)
    frozen_path = output_dir / "external_aop_frozen.csv"
    shutil.copyfile(external_path, frozen_path)
    if sha256_file(frozen_path) != EXPECTED_EXTERNAL_SHA256:
        raise RuntimeError("frozen external copy hash mismatch")

    manifest = {
        "schema": "multi-aop-v2-dataset/1",
        "input": {
            "rows": input_rows,
            "unique_sequences": input_unique,
            "multi_row_sequences": multi_row_sequences,
            "conflict_sequences": conflict_count,
            "conflict_rows": int(df["SEQUENCE"].isin(conflict_sequences).sum()),
            "excess_rows": input_rows - input_unique,
            "pure_sequences": len(pure),
            "pure_positive": pure_positive,
            "pure_negative": pure_negative,
            "raw_label_counts": {
                str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()
            },
            "conflict_patterns": {
                str(k): int(v)
                for k, v in df[df["SEQUENCE"].isin(conflict_sequences)]
                .groupby("SEQUENCE")["label"]
                .apply(lambda values: ",".join(str(int(v)) for v in sorted(values)))
                .value_counts()
                .sort_index()
                .items()
            },
            "source_counts": {
                str(k): int(v) for k, v in source.value_counts().sort_index().items()
            },
        },
        "conflict_rule": {
            "policy": "exclude_all_conflicts",
            "description": "Exclude every sequence whose input rows disagree on label; do not infer a label.",
            "dropped_sequences": conflict_count,
            "dropped_rows": int(df["SEQUENCE"].isin(conflict_sequences).sum()),
            "retained": len(pure),
            "alternatives": conflict_rule_summary(df),
            "source_priority": "not used as primary; undocumented provenance and unstable label flips",
        },
        "clean": {
            "rows": len(clean),
            "positive": pure_positive,
            "negative": pure_negative,
            "csv": clean_path.name,
            "sha256": sha256_file(clean_path),
        },
        "identity": {
            "metric": "normalized_levenshtein",
            "threshold": IDENTITY_THRESHOLD,
            "algorithm": "connected_components on pairwise identity >= threshold",
            "pairs_checked": cluster_stats["pairs_checked"],
            "links": cluster_stats["links"],
            "clusters": len(components),
            "singletons": int(sum(1 for size in cluster_sizes if size == 1)),
            "multi_member": int(sum(1 for size in cluster_sizes if size > 1)),
            "largest": int(max(cluster_sizes)),
            "size_distribution": {
                str(k): int(v) for k, v in sorted(Counter(cluster_sizes).items())
            },
            "mixed_label_clusters": int(
                sum(1 for component in components if len({labels[i] for i in component}) > 1)
            ),
        },
        "cv": folds_payload,
        "external": {
            "rows": int(len(ext)),
            "unique_sequences": int(ext["SEQUENCE"].nunique()),
            "unique_names": int(ext["name"].nunique()),
            "positive": int((ext["label"] == 1).sum()),
            "overlap_with_combined": 0,
            "length_min": int(ext_lengths.min()),
            "length_max": int(ext_lengths.max()),
            "le50": int((ext_lengths <= SEQ_LENGTH).sum()),
            "gt50": int((ext_lengths > SEQ_LENGTH).sum()),
            "gt50_sequences": long_rows[["name", "length"]].to_dict(orient="records"),
            "recall_only": True,
            "recall_only_reason": "All 53 external labels are 1; accuracy/MCC/ROC-AUC are undefined or uninformative.",
            "truncation_handling": "never silent: <=50 subset recall; all-53 windowed recall (window 50, stride 25, end-anchored, max); 4-long N-terminal truncation sensitivity",
            "frozen_csv": frozen_path.name,
            "audit_csv": ext_audit_path.name,
            "frozen_sha256": sha256_file(frozen_path),
        },
        "immutable_inputs": {
            "combined_path": "data/combined/combined_data.csv",
            "combined_sha256": combined_sha,
            "external_path": "final_model/external_aop.csv",
            "external_sha256": external_sha,
        },
        "artifacts": {
            path.name: sha256_file(path)
            for path in [clean_path, cluster_path, folds_path, ext_audit_path, frozen_path]
        },
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "rdkit": __import__("rdkit").__version__,
        },
        "command": ".venv311/bin/python -m reproduce.v2.prepare_data",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    manifest = prepare_all()
    print(json.dumps({
        "clean_rows": manifest["clean"]["rows"],
        "positive": manifest["clean"]["positive"],
        "negative": manifest["clean"]["negative"],
        "clusters": manifest["identity"]["clusters"],
        "folds": manifest["cv"]["folds"],
        "external_gt50": manifest["external"]["gt50"],
        "manifest": str(DEFAULT_OUTPUT / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
