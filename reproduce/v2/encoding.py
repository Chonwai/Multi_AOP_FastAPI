"""V2 amino-acid, SMILES, and graph encoding.

This module is intentionally independent from the v1 ``predict/`` package:
v1 maps alanine to 0 and collides with padding, and maps isoleucine to the
leucine SMILES.  V2 reserves 0 for padding and maps the 20 standard amino
acids to 1..20.
"""

from functools import lru_cache

import torch
from rdkit import Chem
from torch_geometric.data import Data

PAD_IDX = 0
VOCAB_SIZE = 21
SEQ_LENGTH = 50

# Keep the v1 amino-acid order, shifted by one so 0 is padding-only.
AA_ORDER = (
    "A", "R", "N", "D", "C", "E", "Q", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V",
)
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_ORDER, start=1)}
INDEX_TO_AA = {idx: aa for aa, idx in AA_TO_INDEX.items()}
STANDARD_AAS = frozenset(AA_ORDER)

# 19 SMILES are the v1 values verified with RDKit; I is corrected from the
# v1 leucine copy to isoleucine.
AA_TO_SMILES = {
    "A": "CC(N)C(=O)O",
    "R": "NC(=N)NCCCC(N)C(=O)O",
    "N": "NC(=O)CC(N)C(=O)O",
    "D": "OC(=O)CC(N)C(=O)O",
    "C": "SC(C(N)C(=O)O)",
    "E": "OC(=O)CCC(N)C(=O)O",
    "Q": "NC(=O)CCC(N)C(=O)O",
    "G": "NCC(=O)O",
    "H": "NC(Cc1c[nH]cn1)C(=O)O",
    "I": "CCC(C)C(N)C(=O)O",
    "L": "CC(C)CC(N)C(=O)O",
    "K": "NCCCCC(N)C(=O)O",
    "M": "CSCCC(N)C(=O)O",
    "F": "NC(Cc1ccccc1)C(=O)O",
    "P": "O=C(O)C1CCCN1",
    "S": "OCC(N)C(=O)O",
    "T": "CC(O)C(N)C(=O)O",
    "W": "NC(Cc1c[nH]c2ccccc12)C(=O)O",
    "Y": "NC(Cc1ccc(O)cc1)C(=O)O",
    "V": "CC(C)C(N)C(=O)O",
}
SMILES_MODES = ("free_aa", "peptide_bond")


def normalize_sequence(sequence):
    """Return an upper-case standard-AA sequence or raise on invalid input."""
    seq = str(sequence).strip().upper()
    if not seq:
        raise ValueError("sequence must not be empty")
    unknown = sorted(set(seq) - STANDARD_AAS)
    if unknown:
        raise ValueError(f"non-standard amino acids: {unknown}")
    return seq


def aa_to_indices(sequence):
    """Map a standard-AA sequence to 1-based token ids (no padding)."""
    seq = normalize_sequence(sequence)
    return [AA_TO_INDEX[aa] for aa in seq]


def encode_sequence(sequence, seq_length=SEQ_LENGTH, truncate=False):
    """Encode to a fixed padded id list; never silently truncate by default."""
    if seq_length <= 0:
        raise ValueError("seq_length must be positive")
    seq = normalize_sequence(sequence)
    if len(seq) > seq_length:
        if not truncate:
            raise ValueError(
                f"sequence length {len(seq)} exceeds seq_length={seq_length}; "
                "use windowing or pass truncate=True explicitly"
            )
        seq = seq[:seq_length]
    ids = [AA_TO_INDEX[aa] for aa in seq]
    return ids + [PAD_IDX] * (seq_length - len(ids))


def decode_indices(indices):
    """Decode 1..20 token ids, dropping padding 0."""
    out = []
    for value in indices:
        idx = int(value)
        if idx == PAD_IDX:
            continue
        if idx not in INDEX_TO_AA:
            raise ValueError(f"invalid token id: {idx}")
        out.append(INDEX_TO_AA[idx])
    return "".join(out)


def window_spans(sequence, window=SEQ_LENGTH, stride=25):
    """Return 50-AA window spans, including an end-anchored final window."""
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    seq = normalize_sequence(sequence)
    n = len(seq)
    if n <= window:
        return [(0, n)]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    return [(start, start + window) for start in starts]


def sliding_windows(sequence, window=SEQ_LENGTH, stride=25):
    """Return the window strings matching :func:`window_spans`."""
    seq = normalize_sequence(sequence)
    return [seq[start:end] for start, end in window_spans(seq, window, stride)]


@lru_cache(maxsize=8192)
def free_aa_smiles(sequence):
    """Dot-joined free amino-acid SMILES (v1 ablation baseline)."""
    seq = normalize_sequence(sequence)
    return ".".join(AA_TO_SMILES[aa] for aa in seq)


@lru_cache(maxsize=8192)
def peptide_smiles(sequence):
    """RDKit peptide with real amide bonds, one connected molecule."""
    seq = normalize_sequence(sequence)
    mol = Chem.MolFromSequence(seq)
    if mol is None:
        raise ValueError(f"RDKit could not build peptide for {seq}")
    return Chem.MolToSmiles(mol)


def sequence_smiles(sequence, mode="free_aa"):
    """Return free-AA or real-peptide-bond SMILES for ablation."""
    if mode == "free_aa":
        return free_aa_smiles(sequence)
    if mode == "peptide_bond":
        return peptide_smiles(sequence)
    raise ValueError(f"unknown SMILES mode: {mode!r}; expected {SMILES_MODES}")


def get_atom_features(atom):
    """Atom feature vector compatible with the v1 MPNN input width (12)."""
    return [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetNumRadicalElectrons(),
        atom.GetIsAromatic(),
        int(atom.GetHybridization()),
        atom.GetNumImplicitHs(),
        int(atom.GetChiralTag()),
        len(atom.GetNeighbors()),
        atom.IsInRing(),
        atom.GetMass(),
        atom.GetTotalValence(),
    ]


def mol_to_graph(mol):
    """Convert an RDKit molecule to a PyG Data object."""
    if mol is None:
        raise ValueError("mol must not be None")
    x = torch.tensor([get_atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)
    edges = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges.append([i, j])
        edges.append([j, i])
        feature = [
            bond.GetBondTypeAsDouble(),
            bond.GetIsConjugated(),
            bond.GetIsAromatic(),
        ]
        edge_features.extend([feature, feature])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 3), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def sequence_to_graph(sequence, mode="free_aa"):
    """Build the v2 molecular graph for a sequence in the selected mode."""
    mol = Chem.MolFromSmiles(sequence_smiles(sequence, mode))
    if mol is None:
        raise ValueError(f"RDKit rejected {mode} SMILES for {sequence}")
    return mol_to_graph(mol)
