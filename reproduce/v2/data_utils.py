"""Dataset, encoding, and prediction helpers for v2 and v1 baselines."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset, Subset
from torch_geometric.data import Batch

from reproduce.v2.encoding import (
    AA_TO_SMILES,
    STANDARD_AAS,
    encode_sequence,
    mol_to_graph,
    normalize_sequence,
    sequence_to_graph,
)
from reproduce.v2.model_def import CombinedModel

# v1 encoding: A=0 collides with padding; I reuses the leucine SMILES.
V1_AA_ORDER = "ARNDCEQGHILKMFPSTWYV"
V1_AA_TO_INDEX = {aa: idx for idx, aa in enumerate(V1_AA_ORDER)}
V1_AA_TO_SMILES = dict(AA_TO_SMILES)
V1_AA_TO_SMILES["I"] = V1_AA_TO_SMILES["L"]
V1_PREDICT_SHA256 = "f6fe42e27ab48e0d1cc2247d79405136b7a07e1c2469fb1c85f907864be35576"


def encode_sequence_v1(sequence, seq_length=50, truncate=True):
    seq = str(sequence).strip().upper()
    unknown = sorted(set(seq) - STANDARD_AAS)
    if unknown:
        raise ValueError(f"non-standard amino acids: {unknown}")
    if len(seq) > seq_length:
        if not truncate:
            raise ValueError(f"v1 sequence exceeds {seq_length}")
        seq = seq[:seq_length]
    ids = [V1_AA_TO_INDEX[aa] for aa in seq]
    return ids + [0] * (seq_length - len(ids))


def free_aa_smiles_v1(sequence):
    seq = normalize_sequence(sequence)
    return ".".join(V1_AA_TO_SMILES[aa] for aa in seq)


def sequence_to_graph_v1(sequence):
    mol = Chem.MolFromSmiles(free_aa_smiles_v1(sequence))
    if mol is None:
        raise ValueError(f"RDKit rejected v1 SMILES for {sequence}")
    return mol_to_graph(mol)


class EncodedDataset(Dataset):
    def __init__(self, sequences, labels, graphs):
        self.sequences = sequences
        self.labels = labels
        self.graphs = graphs

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "sequence": self.sequences[index],
            "label": self.labels[index],
            "graph": self.graphs[index],
        }


def collate_fn(batch):
    graphs = [item["graph"] for item in batch]
    batched = Batch.from_data_list(graphs)
    return {
        "sequences": torch.stack([item["sequence"] for item in batch]),
        "labels": torch.stack([item["label"] for item in batch]),
        "x": batched.x,
        "edge_index": batched.edge_index,
        "edge_attr": batched.edge_attr,
        "batch": batched.batch,
    }


def build_dataset(sequences, labels, encoding="v2", smiles_mode="free_aa"):
    if encoding == "v2":
        sequence_tensors = [
            torch.tensor(encode_sequence(seq, truncate=False), dtype=torch.long)
            for seq in sequences
        ]
        graphs = [sequence_to_graph(seq, smiles_mode) for seq in sequences]
    elif encoding == "v1":
        sequence_tensors = [
            torch.tensor(encode_sequence_v1(seq), dtype=torch.long) for seq in sequences
        ]
        graphs = [sequence_to_graph_v1(seq) for seq in sequences]
    else:
        raise ValueError(f"unknown encoding: {encoding}")
    labels_t = [torch.tensor(float(label), dtype=torch.float32) for label in labels]
    return EncodedDataset(sequence_tensors, labels_t, graphs)


def load_clean_frame():
    root = Path(__file__).resolve().parents[2]
    return pd.read_csv(root / "data/v2/combined_v2_clean.csv")


def dataset_from_frame(frame, encoding="v2", smiles_mode="free_aa"):
    return build_dataset(
        frame["SEQUENCE"].astype(str).tolist(),
        frame["label"].astype(int).tolist(),
        encoding=encoding,
        smiles_mode=smiles_mode,
    )


def predict_dataset(model, dataset, indices=None, batch_size=64, device="cpu"):
    if indices is None:
        subset = dataset
    else:
        subset = Subset(dataset, list(indices))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch["sequences"].to(device),
                batch["x"].to(device),
                batch["edge_index"].to(device),
                batch["edge_attr"].to(device),
                batch["batch"].to(device),
            )[-1]
            all_probs.append(outputs.detach().cpu().numpy().reshape(-1))
            all_labels.append(batch["labels"].numpy().reshape(-1))
    return np.concatenate(all_labels), np.concatenate(all_probs)


def convert_v1_state_dict(state_dict):
    """Convert cuda-backend sLSTM internal kernels to vanilla backend layout."""
    converted = {}
    for key, value in state_dict.items():
        if key.endswith("_recurrent_kernel_") and value.ndim == 3:
            heads, head_dim, gates_times_dim = value.shape
            gates = gates_times_dim // head_dim
            value = value.reshape(heads, head_dim, gates, head_dim).permute(0, 2, 3, 1).reshape(
                heads, gates * head_dim, head_dim
            )
        converted[key] = value
    return converted


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_v1_model(checkpoint_path, device="cpu", expected_sha256=V1_PREDICT_SHA256):
    """Load v1 only after its pinned SHA-256 matches, before unpickling."""
    actual_sha256 = sha256_file(checkpoint_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "v1 checkpoint SHA-256 mismatch: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = convert_v1_state_dict(ckpt["model_state_dict"])
    model = CombinedModel()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model
