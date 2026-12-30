"""Evaluate v1 checkpoint and v2 CV modes on identical clean folds."""

import json
import os
import tempfile
from pathlib import Path

import matplotlib

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "multi-aop-mpl"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reproduce.v2.data_utils import (
    dataset_from_frame,
    load_clean_frame,
    load_v1_model,
    predict_dataset,
)
from reproduce.v2.metrics import binary_metrics, calibration_bins, summarize

FASTAPI_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = FASTAPI_ROOT / "reproduce/v2/results"
REPORTS_DIR = FASTAPI_ROOT / "reproduce/v2/reports"
MODES = ("free_aa", "peptide_bond")
PRIMARY_METRICS = ("accuracy", "mcc", "pr_auc", "roc_auc")
NON_INFERIORITY_MARGIN = 0.02


def load_v2_oof(mode):
    frames = []
    for fold in range(5):
        path = RESULTS_DIR / f"oof_{mode}_fold{fold}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        if set(frame["fold"].unique()) != {fold}:
            raise ValueError(f"unexpected fold values in {path}")
        frames.append(frame)
    oof = pd.concat(frames, ignore_index=True)
    if len(oof) != 3093 or oof["SEQUENCE"].nunique() != 3093:
        raise ValueError(f"{mode} OOF coverage mismatch: {len(oof)}")
    return oof.sort_values(["fold", "name"]).reset_index(drop=True)


def evaluate_oof(oof):
    per_fold = {}
    for fold in range(5):
        part = oof[oof["fold"] == fold]
        per_fold[str(fold)] = binary_metrics(part["label"], part["prob"])
    pooled = binary_metrics(oof["label"], oof["prob"])
    summary = {
        metric: summarize([per_fold[str(fold)][metric] for fold in range(5)])
        for metric in ("accuracy", "mcc", "pr_auc", "roc_auc", "brier", "ece", "precision", "recall", "specificity")
    }
    return {"per_fold": per_fold, "summary": summary, "pooled": pooled}


def build_v1_oof(frame):
    dataset = dataset_from_frame(frame, encoding="v1")
    model = load_v1_model(FASTAPI_ROOT / "predict/model/best_model_Oct13.pth")
    rows = []
    for fold in range(5):
        indices = frame.index[frame["fold"] == fold].tolist()
        y_true, probs = predict_dataset(model, dataset, indices, batch_size=64)
        if not np.array_equal(y_true.astype(int), frame.loc[indices, "label"].to_numpy()):
            raise RuntimeError(f"v1 label mismatch in fold {fold}")
        part = frame.loc[indices, ["name", "SEQUENCE", "label", "fold"]].copy()
        part["prob"] = probs
        rows.append(part)
    oof = pd.concat(rows, ignore_index=True)
    return oof.sort_values(["fold", "name"]).reset_index(drop=True)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_clean_frame()
    manifest = json.loads((FASTAPI_ROOT / "data/v2/manifest.json").read_text())

    v1_oof = build_v1_oof(frame)
    v1_oof.to_csv(RESULTS_DIR / "oof_v1.csv", index=False)
    models = {
        "v1_checkpoint": {
            "contaminated": True,
            "contamination_reason": (
                "v1 checkpoint was trained on the full combined data (including these sequences) "
                "and selected on external_aop.csv; v1 5-CV metrics are optimistic, not held-out."
            ),
            **evaluate_oof(v1_oof),
        }
    }
    oofs = {"v1_checkpoint": v1_oof}
    for mode in MODES:
        oof = load_v2_oof(mode)
        oof.to_csv(RESULTS_DIR / f"oof_v2_{mode}.csv", index=False)
        oofs[f"v2_{mode}"] = oof
        models[f"v2_{mode}"] = {
            "contaminated": False,
            "contamination_reason": None,
            **evaluate_oof(oof),
        }

    # Default mode selection uses CV only (MCC primary, then PR-AUC / ROC-AUC / accuracy).
    candidates = [f"v2_{mode}" for mode in MODES]
    default_model = max(
        candidates,
        key=lambda name: (
            models[name]["summary"]["mcc"]["mean"],
            models[name]["summary"]["pr_auc"]["mean"],
            models[name]["summary"]["roc_auc"]["mean"],
            models[name]["summary"]["accuracy"]["mean"],
        ),
    )
    default_mode = default_model.removeprefix("v2_")
    leakage_pass = bool(manifest["cv"]["leakage_pass"])
    v1_summary = models["v1_checkpoint"]["summary"]
    v2_summary = models[default_model]["summary"]
    margin_check = {
        metric: bool(v2_summary[metric]["mean"] >= v1_summary[metric]["mean"] - NON_INFERIORITY_MARGIN)
        for metric in PRIMARY_METRICS
    }
    clearly_non_inferior = bool(leakage_pass and all(margin_check.values()))

    calibration_rows = []
    for name, oof in oofs.items():
        _, bins = calibration_bins(oof["label"], oof["prob"])
        for row in bins:
            calibration_rows.append({"model": name, **row})
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(RESULTS_DIR / "calibration.csv", index=False)

    summary_rows = []
    for name, result in models.items():
        for metric, values in result["summary"].items():
            summary_rows.append({"model": name, "metric": metric, **values})
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "cv_summary.csv", index=False)

    ablation = {
        "models": candidates,
        "selection_metric": "mean MCC (CV only), tie-break PR-AUC, ROC-AUC, accuracy",
        "default_mode": default_mode,
        "default_model": default_model,
        "results": {
            name: {
                metric: models[name]["summary"][metric]
                for metric in ("accuracy", "mcc", "pr_auc", "roc_auc", "brier", "ece")
            }
            for name in candidates
        },
    }
    non_inferiority = {
        "comparator": "v1_checkpoint (contaminated/optimistic reference)",
        "candidate": default_model,
        "margin": NON_INFERIORITY_MARGIN,
        "primary_metrics": list(PRIMARY_METRICS),
        "margin_check": margin_check,
        "leakage_pass": leakage_pass,
        "clearly_non_inferior": clearly_non_inferior,
        "note": (
            "v1 is an optimistic reference; v2 must not fall more than 0.02 below v1 mean "
            "on every primary metric. External is never used for selection."
        ),
    }
    payload = {
        "config": {
            "cv_folds": 5,
            "threshold": 0.5,
            "v1_checkpoint": "predict/model/best_model_Oct13.pth",
            "clean_rows": int(len(frame)),
        },
        "models": models,
        "ablation": ablation,
        "non_inferiority": non_inferiority,
        "leakage": {
            "pass": leakage_pass,
            "cluster_overlap": manifest["cv"]["cluster_overlap"],
            "clusters": manifest["identity"]["clusters"],
        },
    }
    (RESULTS_DIR / "cv_metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    fig, ax = plt.subplots(figsize=(6, 6))
    for name, oof in oofs.items():
        series = calibration[
            (calibration["model"] == name) & (calibration["count"] > 0)
        ].sort_values("bin")
        ax.plot(series["mean_pred"], series["frac_pos"], marker="o", label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Calibration curves (pooled OOF)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    print(json.dumps({
        "default_model": default_model,
        "modes": {
            name: {metric: round(models[name]["summary"][metric]["mean"], 4) for metric in PRIMARY_METRICS}
            for name in models
        },
        "clearly_non_inferior": clearly_non_inferior,
        "margin_check": margin_check,
        "leakage_pass": leakage_pass,
    }, indent=2))


if __name__ == "__main__":
    main()
