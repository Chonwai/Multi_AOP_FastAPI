"""Train one leakage-free v2 CV fold (fixed epochs, no external selection)."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from reproduce.v2.data_utils import (
    collate_fn,
    dataset_from_frame,
    load_clean_frame,
    predict_dataset,
)
from reproduce.v2.metrics import binary_metrics, summarize
from reproduce.v2.model_def import CombinedModel

FASTAPI_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = FASTAPI_ROOT / "reproduce/v2/results"

EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 3e-3
SEED = 221316


def train_fold(frame, mode, fold, epochs, batch_size, seed, threads=10):
    torch.set_num_threads(threads)
    random.seed(seed + fold)
    np.random.seed(seed + fold)
    torch.manual_seed(seed + fold)
    device = torch.device("cpu")

    dataset = dataset_from_frame(frame, encoding="v2", smiles_mode=mode)
    train_idx = frame.index[frame["fold"] != fold].tolist()
    test_idx = frame.index[frame["fold"] == fold].tolist()
    generator = torch.Generator().manual_seed(seed + fold)
    loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_fn,
    )

    model = CombinedModel().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = []
    started = time.time()
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad()
            outputs = model(
                batch["sequences"].to(device),
                batch["x"].to(device),
                batch["edge_index"].to(device),
                batch["edge_attr"].to(device),
                batch["batch"].to(device),
            )[-1].reshape(-1)
            loss = criterion(outputs, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses))})
        print(
            f"[{mode} fold {fold}] epoch {epoch + 1}/{epochs} "
            f"train_loss={history[-1]['train_loss']:.4f} elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    y_true, probs = predict_dataset(model, dataset, test_idx, batch_size=64, device=device)
    metrics = binary_metrics(y_true, probs)
    metrics["fold"] = fold
    metrics["mode"] = mode
    metrics["epochs"] = epochs
    metrics["elapsed_sec"] = round(time.time() - started, 1)
    oof = frame.loc[test_idx, ["name", "SEQUENCE", "label", "fold"]].copy()
    oof["prob"] = probs
    oof["mode"] = mode
    return metrics, history, oof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["free_aa", "peptide_bond"], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    frame = load_clean_frame()
    metrics, history, oof = train_fold(
        frame,
        args.mode,
        args.fold,
        args.epochs,
        args.batch_size,
        args.seed,
        threads=args.threads,
    )
    stem = f"cv_{args.mode}_fold{args.fold}"
    result = {
        "config": {
            "mode": args.mode,
            "fold": args.fold,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed": args.seed,
            "threads": args.threads,
            "threshold": 0.5,
            "model_selection": "fixed epochs; no test-fold or external selection",
        },
        "metrics": metrics,
        "history": history,
    }
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    oof.to_csv(RESULTS_DIR / f"oof_{args.mode}_fold{args.fold}.csv", index=False)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
