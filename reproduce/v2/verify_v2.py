"""End-to-end verification for the T09 v2 data/model/evaluation delivery."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

FASTAPI_ROOT = Path(__file__).resolve().parents[2]
if str(FASTAPI_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTAPI_ROOT))

from rdkit import Chem

from reproduce.v2.encoding import (
    AA_ORDER,
    AA_TO_INDEX,
    AA_TO_SMILES,
    PAD_IDX,
    VOCAB_SIZE,
    encode_sequence,
    peptide_smiles,
)
from reproduce.v2.metrics import binary_metrics
from reproduce.v2.model_def import CombinedModel

EXPECTED_COMBINED_SHA = "f4ef313fdbd7692a2b0ed5c24e639ef18f3a5369075c474e74ba92ff6a3e6578"
EXPECTED_EXTERNAL_SHA = "5757afbb661f553deb5bf6806dedf23c7b4c626dd841f5a4ca481e1c434087f3"
EXPECTED_V1_PREDICT_SHA = "f6fe42e27ab48e0d1cc2247d79405136b7a07e1c2469fb1c85f907864be35576"
EXPECTED_V1_FINAL_SHA = "916fa08b7de552fc622ccee91789fc011a395e7206d795a8847996cf2db90dd1"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    data_dir = FASTAPI_ROOT / "data/v2"
    results_dir = FASTAPI_ROOT / "reproduce/v2/results"
    artifacts_dir = FASTAPI_ROOT / "reproduce/v2/artifacts"
    reports_dir = FASTAPI_ROOT / "reproduce/v2/reports"

    manifest = json.loads((data_dir / "manifest.json").read_text())
    clean = pd.read_csv(data_dir / "combined_v2_clean.csv")
    check(manifest["clean"]["rows"] == 3093, "clean rows must be 3093")
    check(manifest["clean"]["positive"] == 1262, "clean positives must be 1262")
    check(manifest["clean"]["negative"] == 1831, "clean negatives must be 1831")
    check(len(clean) == 3093 and clean["SEQUENCE"].nunique() == 3093, "clean CSV shape")
    check(manifest["conflict_rule"]["policy"] == "exclude_all_conflicts", "conflict policy")
    check(manifest["input"]["unique_sequences"] == 3249, "input unique count")
    check(manifest["cv"]["leakage_pass"] is True, "leakage flag must pass")
    check(manifest["cv"]["cluster_overlap"] == [0, 0, 0, 0, 0], "fold overlap must be zero")
    for fold in range(5):
        test_clusters = set(clean.loc[clean["fold"] == fold, "cluster_id"])
        train_clusters = set(clean.loc[clean["fold"] != fold, "cluster_id"])
        check(not (test_clusters & train_clusters), f"leakage in fold {fold}")
    check(clean.groupby("cluster_id")["fold"].nunique().max() == 1, "cluster spans folds")
    check(sha256_file(FASTAPI_ROOT / "data/combined/combined_data.csv") == EXPECTED_COMBINED_SHA, "combined input changed")
    check(sha256_file(FASTAPI_ROOT / "final_model/external_aop.csv") == EXPECTED_EXTERNAL_SHA, "external input changed")
    check(sha256_file(FASTAPI_ROOT / "predict/model/best_model_Oct13.pth") == EXPECTED_V1_PREDICT_SHA, "v1 predict weight changed")
    check(sha256_file(FASTAPI_ROOT / "final_model/best_combined_model.pth") == EXPECTED_V1_FINAL_SHA, "v1 final weight changed")

    check(PAD_IDX == 0 and VOCAB_SIZE == 21, "vocab contract")
    check(set(AA_TO_INDEX.values()) == set(range(1, 21)), "AA ids must be 1..20")
    check(encode_sequence("A")[0] == 1, "A must not be padding")
    check(AA_TO_SMILES["I"] == "CCC(C)C(N)C(=O)O", "I SMILES")
    check(AA_TO_SMILES["L"] == "CC(C)CC(N)C(=O)O", "L SMILES")
    for aa in AA_ORDER:
        check(Chem.MolFromSmiles(AA_TO_SMILES[aa]) is not None, f"invalid free SMILES {aa}")
        check(Chem.MolFromSmiles(peptide_smiles(aa)) is not None, f"invalid peptide SMILES {aa}")
    check(Chem.MolToSmiles(Chem.MolFromSmiles(AA_TO_SMILES["I"])) != Chem.MolToSmiles(Chem.MolFromSmiles(AA_TO_SMILES["L"])), "I/L collide")

    artifact_manifest = json.loads((artifacts_dir / "v2_default_manifest.json").read_text())
    check(artifact_manifest["training"]["external_used_for_training"] is False, "external used for training")
    check(artifact_manifest["training"]["external_used_for_selection"] is False, "external used for selection")
    for name, info in artifact_manifest["artifacts"].items():
        path = artifacts_dir / name
        check(path.exists(), f"missing artifact {name}")
        check(path.stat().st_size == info["bytes"], f"size mismatch {name}")
        check(sha256_file(path) == info["sha256"], f"sha mismatch {name}")
    pt_path = artifacts_dir / "v2_default_state_dict.pt"
    sf_path = artifacts_dir / "v2_default.safetensors"
    state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
    check(all(torch.is_tensor(value) for value in state_dict.values()), "state_dict has non-tensors")
    check(torch.load(pt_path, map_location="cpu", weights_only=True).keys() == state_dict.keys(), "weights_only load")
    safetensors_state = load_file(sf_path)
    check(set(safetensors_state) == set(state_dict), "safetensors keys")
    model = CombinedModel()
    model.load_state_dict(state_dict, strict=True)
    sample = encode_sequence("ACDEFGHIKLMNPQRSTVWY")
    seq = torch.tensor([sample], dtype=torch.long)
    from reproduce.v2.data_utils import sequence_to_graph

    graph = sequence_to_graph("ACDEFGHIKLMNPQRSTVWY", artifact_manifest["mode"])
    with torch.no_grad():
        output = model(seq, graph.x, graph.edge_index, graph.edge_attr, torch.zeros(graph.x.size(0), dtype=torch.long))[-1]
    check(output.shape == (1, 1) and torch.isfinite(output).all(), "artifact forward pass")

    metrics = json.loads((results_dir / "cv_metrics.json").read_text())
    default_model = metrics["ablation"]["default_model"]
    default_mode = metrics["ablation"]["default_mode"]
    check(default_mode == artifact_manifest["mode"], "artifact mode must equal default mode")
    for metric in ("accuracy", "mcc", "pr_auc", "roc_auc"):
        check(metric in metrics["models"][default_model]["summary"], f"missing metric {metric}")
        check("mean" in metrics["models"][default_model]["summary"][metric], f"missing mean {metric}")
    oof = pd.read_csv(results_dir / f"oof_v2_{default_mode}.csv")
    check(len(oof) == 3093, "OOF coverage")
    recomputed = binary_metrics(oof["label"], oof["prob"])
    stored = metrics["models"][default_model]["pooled"]
    for metric in ("accuracy", "mcc", "pr_auc", "roc_auc"):
        check(abs(recomputed[metric] - stored[metric]) < 1e-9, f"metric mismatch {metric}")
    check(len(metrics["models"][default_model]["per_fold"]) == 5, "5 folds required")
    check(metrics["leakage"]["pass"] is True, "metrics leakage flag")

    external = json.loads((results_dir / "external_metrics.json").read_text())
    check(external["external_set"]["recall_only"] is True, "external recall-only flag")
    for key in ("v2_default", "v1_checkpoint"):
        item = external[key]
        check("accuracy" not in item and "mcc" not in item, "external accuracy/MCC must not be reported")
        check(item["n_all"] == 53 and item["n_le50"] == 49 and item["n_gt50"] == 4, "external counts")
        check(0.0 <= item["recall_le50"] <= 1.0, "recall_le50 range")
        check(0.0 <= item["recall_windowed_all53"] <= 1.0, "recall_windowed_all53 range")
        check(0.0 <= item["n_terminal_truncation_sensitivity_recall_4_long"] <= 1.0, "4-long sensitivity range")
    check(external["v1_checkpoint"]["contaminated"] is True, "v1 external must be marked contaminated")
    check(external["v2_default"]["contaminated"] is False, "v2 external must not be contaminated")

    check((results_dir / "calibration.csv").exists(), "missing calibration.csv")
    check((results_dir / "cv_summary.csv").exists(), "missing cv_summary.csv")
    check((reports_dir / "calibration_curve.png").exists(), "missing calibration plot")
    check((reports_dir / "v2_evaluation_report.md").exists(), "missing evaluation report")
    check((reports_dir / "v2_data_encoding_report.md").exists(), "missing t3 report")
    for source_name in ("train_v2.py", "train_final.py"):
        text = (FASTAPI_ROOT / "reproduce/v2" / source_name).read_text()
        check("external_aop" not in text, f"{source_name} references external data")
    proposal = reports_dir / "coreadapter_dual_track_proposal.md"
    if metrics["non_inferiority"]["clearly_non_inferior"]:
        check(proposal.exists(), "non-inferior v2 requires CoreAdapter proposal")
    else:
        check(not proposal.exists(), "no proposal allowed when v2 is not clearly non-inferior")

    print(json.dumps({
        "data_rows": len(clean),
        "clusters": manifest["identity"]["clusters"],
        "leakage_pass": manifest["cv"]["leakage_pass"],
        "default_mode": default_mode,
        "default_metrics": {
            metric: round(metrics["models"][default_model]["summary"][metric]["mean"], 4)
            for metric in ("accuracy", "mcc", "pr_auc", "roc_auc")
        },
        "clearly_non_inferior": metrics["non_inferiority"]["clearly_non_inferior"],
        "external_v2_recall_le50": external["v2_default"]["recall_le50"],
        "external_v2_recall_windowed_all53": external["v2_default"]["recall_windowed_all53"],
        "artifacts_ok": True,
    }, indent=2))


if __name__ == "__main__":
    main()
