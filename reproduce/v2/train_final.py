"""Train the all-clean-data v2 model and export load-safe artifacts."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from reproduce.v2.data_utils import (
    collate_fn,
    dataset_from_frame,
    load_clean_frame,
)
from reproduce.v2.model_def import CombinedModel

FASTAPI_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = FASTAPI_ROOT / "reproduce/v2/artifacts"
RESULTS_DIR = FASTAPI_ROOT / "reproduce/v2/results"

EPOCHS = 4
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 3e-3
SEED = 221316


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_all(frame, mode, epochs, batch_size, seed, threads=10):
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    dataset = dataset_from_frame(frame, encoding="v2", smiles_mode=mode)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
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
            f"[final {mode}] epoch {epoch + 1}/{epochs} "
            f"train_loss={history[-1]['train_loss']:.4f} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    return model, history, round(time.time() - started, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["free_aa", "peptide_bond"], required=True)
    parser.add_argument("--stem", default="v2_default")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    frame = load_clean_frame()
    model, history, elapsed = train_all(
        frame, args.mode, args.epochs, args.batch_size, args.seed, args.threads
    )
    state_dict = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    if not all(torch.is_tensor(value) for value in state_dict.values()):
        raise RuntimeError("state_dict values must all be tensors")

    pt_path = ARTIFACTS_DIR / f"{args.stem}_state_dict.pt"
    sf_path = ARTIFACTS_DIR / f"{args.stem}.safetensors"
    torch.save(state_dict, pt_path)
    save_file(state_dict, sf_path)

    loaded_pt = torch.load(pt_path, map_location="cpu", weights_only=True)
    loaded_sf = load_file(sf_path)
    strict_model = CombinedModel()
    strict_result = strict_model.load_state_dict(loaded_pt, strict=True)
    if set(loaded_pt) != set(loaded_sf) or set(loaded_pt) != set(state_dict):
        raise RuntimeError("artifact key mismatch")
    if not all(torch.equal(loaded_pt[k], state_dict[k]) for k in state_dict):
        raise RuntimeError("state_dict round-trip mismatch")
    if not all(torch.equal(loaded_sf[k], state_dict[k]) for k in state_dict):
        raise RuntimeError("safetensors round-trip mismatch")

    manifest = {
        "model": "v2_CombinedModel",
        "mode": args.mode,
        "stem": args.stem,
        "training": {
            "rows": int(len(frame)),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed": args.seed,
            "threads": args.threads,
            "elapsed_sec": elapsed,
            "external_used_for_training": False,
            "external_used_for_selection": False,
            "selection": "all clean rows; fixed epochs; external untouched",
        },
        "history": history,
        "artifacts": {
            pt_path.name: {
                "sha256": sha256_file(pt_path),
                "bytes": pt_path.stat().st_size,
                "load_weights_only": True,
                "strict_load": True,
            },
            sf_path.name: {
                "sha256": sha256_file(sf_path),
                "bytes": sf_path.stat().st_size,
                "load_safetensors": True,
                "strict_load": True,
            },
        },
        "strict_load_missing_keys": list(strict_result.missing_keys),
        "strict_load_unexpected_keys": list(strict_result.unexpected_keys),
    }
    manifest_path = ARTIFACTS_DIR / f"{args.stem}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["artifacts"], indent=2))
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
