"""Evaluate v1 and v2 on the all-positive external recall-only set."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from reproduce.v2.data_utils import (
    build_dataset,
    load_v1_model,
    predict_dataset,
)
from reproduce.v2.encoding import SEQ_LENGTH, window_spans
from reproduce.v2.model_def import CombinedModel
from reproduce.v2.metrics import recall_at_threshold

FASTAPI_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = FASTAPI_ROOT / "reproduce/v2/artifacts"
RESULTS_DIR = FASTAPI_ROOT / "reproduce/v2/results"


def load_v2(model_path):
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model = CombinedModel()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def windows_for_frame(ext):
    rows = []
    for seq_index, row in ext.iterrows():
        spans = window_spans(row["SEQUENCE"], SEQ_LENGTH, 25)
        for start, end in spans:
            rows.append(
                {
                    "seq_index": seq_index,
                    "name": row["name"],
                    "window": row["SEQUENCE"][start:end],
                    "start": start,
                    "end": end,
                }
            )
    return pd.DataFrame(rows)


def evaluate_model(model, ext, mode, encoding):
    window_frame = windows_for_frame(ext)
    dataset = build_dataset(
        window_frame["window"].astype(str).tolist(),
        [1] * len(window_frame),
        encoding=encoding,
        smiles_mode=mode,
    )
    _, probs = predict_dataset(model, dataset, batch_size=64)
    window_frame["prob"] = probs
    aggregated = window_frame.groupby("seq_index")["prob"].max().reindex(ext.index)
    probs_windowed = aggregated.to_numpy()

    first50 = ext["SEQUENCE"].str.slice(0, SEQ_LENGTH).tolist()
    trunc_dataset = build_dataset(
        first50,
        [1] * len(first50),
        encoding=encoding,
        smiles_mode=mode,
    )
    _, probs_trunc = predict_dataset(model, trunc_dataset, batch_size=64)

    le50 = ext["length"].to_numpy() <= SEQ_LENGTH
    gt50 = ~le50
    result = {
        "model": mode,
        "encoding": encoding,
        "threshold": 0.5,
        "n_all": int(len(ext)),
        "n_le50": int(le50.sum()),
        "n_gt50": int(gt50.sum()),
        "recall_le50": recall_at_threshold(probs_windowed[le50]),
        "recall_windowed_all53": recall_at_threshold(probs_windowed),
        "n_terminal_truncation_sensitivity_recall_4_long": recall_at_threshold(
            probs_trunc[gt50]
        ),
        "positive_predictions_le50": int((probs_windowed[le50] >= 0.5).sum()),
        "positive_predictions_all53": int((probs_windowed >= 0.5).sum()),
        "positive_predictions_trunc_4_long": int((probs_trunc[gt50] >= 0.5).sum()),
        "per_sequence": [],
    }
    for idx, row in ext.iterrows():
        result["per_sequence"].append(
            {
                "name": row["name"],
                "length": int(row["length"]),
                "le50": bool(row["length"] <= SEQ_LENGTH),
                "prob_windowed": float(probs_windowed[idx]),
                "prob_nterm_truncated": float(probs_trunc[idx]),
                "windows": window_frame.loc[
                    window_frame["seq_index"] == idx, ["start", "end", "prob"]
                ].to_dict(orient="records"),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["free_aa", "peptide_bond"], required=True)
    parser.add_argument("--artifact", default="v2_default_state_dict.pt")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ext = pd.read_csv(FASTAPI_ROOT / "data/v2/external_aop_audit.csv")
    if len(ext) != 53 or set(ext["label"]) != {1}:
        raise ValueError("external audit must be 53 all-positive rows")

    v2_model = load_v2(ARTIFACTS_DIR / args.artifact)
    v1_model = load_v1_model(FASTAPI_ROOT / "predict/model/best_model_Oct13.pth")
    v2_result = evaluate_model(v2_model, ext, args.mode, "v2")
    v2_result["contaminated"] = False
    v2_result["contamination_note"] = (
        "v2 model trained on clean 5-CV/training data only; external never used for training or selection."
    )
    v1_result = evaluate_model(v1_model, ext, "free_aa", "v1")
    v1_result["contaminated"] = True
    v1_result["contamination_note"] = (
        "v1 checkpoint was selected on external_aop.csv via val_acc; recall is optimistic and not held-out."
    )
    payload = {
        "external_set": {
            "rows": int(len(ext)),
            "all_positive": True,
            "recall_only": True,
            "length_min": int(ext["length"].min()),
            "length_max": int(ext["length"].max()),
            "gt50": int((ext["length"] > SEQ_LENGTH).sum()),
        },
        "v2_default": v2_result,
        "v1_checkpoint": v1_result,
    }
    (RESULTS_DIR / "external_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    rows = []
    for model_name, result in (("v2_default", v2_result), ("v1_checkpoint", v1_result)):
        for item in result["per_sequence"]:
            rows.append({"model": model_name, **{k: v for k, v in item.items() if k != "windows"}})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "external_predictions.csv", index=False)
    print(json.dumps({
        "v2": {
            "recall_le50": v2_result["recall_le50"],
            "recall_windowed_all53": v2_result["recall_windowed_all53"],
            "trunc_4_long": v2_result["n_terminal_truncation_sensitivity_recall_4_long"],
        },
        "v1": {
            "recall_le50": v1_result["recall_le50"],
            "recall_windowed_all53": v1_result["recall_windowed_all53"],
            "trunc_4_long": v1_result["n_terminal_truncation_sensitivity_recall_4_long"],
            "contaminated": True,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
