"""Physicochemical descriptors for standard amino-acid sequences.

All calculations are pure Python lookup tables plus a lightweight RDKit
molecular-weight cross-check; no PyTorch model or inference is involved.

References:
- Average residue masses (Da) follow IUPAC average atomic weights as used by
  RDKit 2022.09.5 (C 12.011, H 1.008, N 14.007, O 15.999, S 32.067); free
  water is 18.015 Da. ``molecular_weight`` is cross-checked against
  ``Chem.MolFromSequence`` + ``Descriptors.MolWt`` within 0.05 Da.
- pKa values and terminal corrections: Bjellqvist et al., Electrophoresis 14
  (1993) 1023-1031 (the ExPASy/Biopython pI model).
- GRAVY: Kyte & Doolittle, J. Mol. Biol. 157 (1982) 105-132.
- Instability index: Guruprasad et al., Protein Eng. 4 (1990) 155-161 (DIWV).
- Aliphatic index: Ikai, J. Biochem. 88 (1980) 1895-1898.
- Hydrophobic moment: Eisenberg et al., J. Mol. Biol. 179 (1984) 125-142,
  consensus scale and alpha-helix angle delta = 100 degrees.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Mapping, Optional

from app.utils import validators
from app.utils.logging_config import get_logger

logger = get_logger(__name__)

STANDARD_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
MIN_SEQUENCE_LENGTH = 2
MAX_SEQUENCE_LENGTH = 200
OUT_OF_DOMAIN_LENGTH = 30
MW_CROSS_CHECK_TOLERANCE_DA = 0.05

# Average residue masses in Da (free amino acid minus H2O), aligned with the
# RDKit 2022.09.5 periodic table so residue-sum + water matches MolWt.
RESIDUE_MASSES_DA: Dict[str, float] = {
    "A": 71.079,
    "C": 103.146,
    "D": 115.088,
    "E": 129.115,
    "F": 147.177,
    "G": 57.052,
    "H": 137.142,
    "I": 113.160,
    "K": 128.175,
    "L": 113.160,
    "M": 131.200,
    "N": 114.104,
    "P": 97.117,
    "Q": 128.131,
    "R": 156.189,
    "S": 87.078,
    "T": 101.105,
    "V": 99.133,
    "W": 186.214,
    "Y": 163.176,
}
WATER_MASS_DA = 18.015

# Kyte & Doolittle (1982) hydrophobicity scale, dimensionless hydropathy units.
KYTE_DOOLITTLE: Dict[str, float] = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}

# Bjellqvist et al. (1993) pKa values at 25 C, dimensionless pH units.
POSITIVE_PKA: Dict[str, float] = {"Nterm": 7.5, "K": 10.0, "R": 12.0, "H": 5.98}
NEGATIVE_PKA: Dict[str, float] = {
    "Cterm": 3.55,
    "D": 4.05,
    "E": 4.45,
    "C": 9.0,
    "Y": 10.0,
}
N_TERMINAL_ADJUSTED_PKA: Dict[str, float] = {
    "A": 7.59,
    "M": 7.0,
    "S": 6.93,
    "P": 8.36,
    "T": 6.82,
    "V": 7.44,
    "E": 7.7,
}
C_TERMINAL_ADJUSTED_PKA: Dict[str, float] = {"D": 4.55, "E": 4.75}

# Eisenberg et al. (1984) normalized consensus hydrophobicity scale.
EISENBERG_HYDROPHOBICITY: Dict[str, float] = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.9,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.4,
    "I": 1.38,
    "L": 1.06,
    "K": -1.5,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}

# Guruprasad et al. (1990) DIWV instability weights, 20 x 20 in AA order.
_DIW_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_DIW_ROWS = [
    [1.0, 44.94, -7.49, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # A
    [1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 33.6, 1.0, 1.0, 20.26, 33.6, 1.0, 20.26, -6.54, 1.0, 1.0, 33.6, -6.54, 24.68, 1.0],  # C
    [1.0, 1.0, 1.0, 1.0, -6.54, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, -6.54, 20.26, -14.03, 1.0, 1.0, 1.0],  # D
    [1.0, 44.94, 20.26, 33.6, 1.0, 1.0, -6.54, 20.26, 1.0, 1.0, 1.0, 1.0, 20.26, 20.26, 1.0, 20.26, 1.0, 1.0, -14.03, 1.0],  # E
    [1.0, 1.0, 13.34, 1.0, 1.0, 1.0, 1.0, 1.0, -14.03, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 33.601],  # F
    [-7.49, 1.0, 1.0, -6.54, 1.0, 13.34, 1.0, -7.49, -7.49, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, 13.34, -7.49],  # G
    [1.0, 1.0, 1.0, 1.0, -9.37, -9.37, 1.0, 44.94, 24.68, 1.0, 1.0, 24.68, -1.88, 1.0, 1.0, 1.0, -6.54, 1.0, -1.88, 44.94],  # H
    [1.0, 1.0, 1.0, 44.94, 1.0, 1.0, 13.34, 1.0, -7.49, 20.26, 1.0, 1.0, -1.88, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0],  # I
    [1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, -7.49, 1.0, -7.49, 33.6, 1.0, -6.54, 24.64, 33.6, 1.0, 1.0, -7.49, 1.0, 1.0],  # K
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 20.26, 33.6, 20.26, 1.0, 1.0, 1.0, 24.68, 1.0],  # L
    [13.34, 1.0, 1.0, 1.0, 1.0, 1.0, 58.28, 1.0, 1.0, 1.0, -1.88, 1.0, 44.94, -6.54, -6.54, 44.94, -1.88, 1.0, 1.0, 24.68],  # M
    [1.0, -1.88, 1.0, 1.0, -14.03, -14.03, 1.0, 44.94, 24.68, 1.0, 1.0, 1.0, -1.88, -6.54, 1.0, 1.0, -7.49, 1.0, -9.37, 1.0],  # N
    [20.26, -6.54, -6.54, 18.38, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, -6.54, 1.0, 20.26, 20.26, -6.54, 20.26, 1.0, 20.26, -1.88, 1.0],  # P
    [1.0, -6.54, 20.26, 20.26, -6.54, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20.26, 20.26, 1.0, 44.94, 1.0, -6.54, 1.0, -6.54],  # Q
    [1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 20.26, 1.0, 1.0, 1.0, 1.0, 13.34, 20.26, 20.26, 58.28, 44.94, 1.0, 1.0, 58.28, -6.54],  # R
    [1.0, 33.6, 1.0, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 44.94, 20.26, 20.26, 20.26, 1.0, 1.0, 1.0, 1.0],  # S
    [1.0, 1.0, 1.0, 20.26, 13.34, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, -14.03, 1.0, -6.54, 1.0, 1.0, 1.0, 1.0, -14.03, 1.0],  # T
    [1.0, 1.0, -14.03, 1.0, 1.0, -7.49, 1.0, 1.0, -1.88, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, -6.54],  # V
    [-14.03, 1.0, 1.0, 1.0, 1.0, -9.37, 24.68, 1.0, 1.0, 13.34, 24.68, 13.34, 1.0, 1.0, 1.0, 1.0, -14.03, -7.49, 1.0, 1.0],  # W
    [24.68, 1.0, 24.68, -6.54, 1.0, -7.49, 13.34, 1.0, 1.0, 1.0, 44.94, 1.0, 13.34, 1.0, -15.91, 1.0, -7.49, 1.0, -9.37, 13.34],  # Y
]
DIWV: Dict[str, Dict[str, float]] = {
    aa: dict(zip(_DIW_ORDER, row))
    for aa, row in zip(_DIW_ORDER, _DIW_ROWS)
}

METRIC_FIELDS = (
    "molecular_weight",
    "isoelectric_point",
    "net_charge_ph7_4",
    "gravy",
    "aromaticity",
    "instability_index",
    "aliphatic_index",
    "hydrophobic_moment",
    "aa_counts",
)


def descriptor_metrics(computed: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the metric-only subset stored with predictions and history."""
    return {field: computed[field] for field in METRIC_FIELDS}


class DescriptorService:
    """Compute physicochemical descriptors for standard 20-AA peptides."""

    def normalize_sequence(self, sequence: str) -> str:
        is_valid, error_msg, normalized = validators.validate_sequence(
            sequence,
            min_length=MIN_SEQUENCE_LENGTH,
            max_length=MAX_SEQUENCE_LENGTH,
        )
        if not is_valid:
            raise ValueError(error_msg)
        return normalized

    @staticmethod
    def rdkit_molecular_weight(sequence: str) -> Optional[float]:
        """Return RDKit average molecular weight (Da), or None if unavailable."""
        normalized = str(sequence).strip().upper()
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors
        except ImportError:
            return None
        molecule = Chem.MolFromSequence(normalized)
        if molecule is None:
            return None
        return float(Descriptors.MolWt(molecule))

    @staticmethod
    def _charge_at_ph(
        counts: Mapping[str, int], first: str, last: str, ph: float
    ) -> float:
        positive_pka = dict(POSITIVE_PKA)
        negative_pka = dict(NEGATIVE_PKA)
        if first in N_TERMINAL_ADJUSTED_PKA:
            positive_pka["Nterm"] = N_TERMINAL_ADJUSTED_PKA[first]
        if last in C_TERMINAL_ADJUSTED_PKA:
            negative_pka["Cterm"] = C_TERMINAL_ADJUSTED_PKA[last]

        positive = 1.0 / (1.0 + 10 ** (ph - positive_pka["Nterm"]))
        for aa in ("H", "K", "R"):
            positive += counts.get(aa, 0) / (
                1.0 + 10 ** (ph - positive_pka[aa])
            )
        negative = 1.0 / (1.0 + 10 ** (negative_pka["Cterm"] - ph))
        for aa in ("C", "D", "E", "Y"):
            negative += counts.get(aa, 0) / (
                1.0 + 10 ** (negative_pka[aa] - ph)
            )
        return positive - negative

    def net_charge_at_ph(self, sequence: str, ph: float = 7.4) -> float:
        """Henderson-Hasselbalch net charge at the given pH (elementary charge)."""
        normalized = self.normalize_sequence(sequence)
        counts = Counter(normalized)
        return self._charge_at_ph(counts, normalized[0], normalized[-1], ph)

    def isoelectric_point(self, sequence: str) -> float:
        """Bisection pH where net charge is zero (dimensionless pH units)."""
        normalized = self.normalize_sequence(sequence)
        counts = Counter(normalized)
        low, high = 0.0, 14.0
        for _ in range(80):
            mid = (low + high) / 2.0
            charge = self._charge_at_ph(
                counts, normalized[0], normalized[-1], mid
            )
            if charge > 0.0:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0

    @staticmethod
    def _gravy(counts: Mapping[str, int], length: int) -> float:
        total = math.fsum(
            KYTE_DOOLITTLE[aa] * counts.get(aa, 0)
            for aa in STANDARD_AMINO_ACIDS
        )
        return total / length

    @staticmethod
    def _instability_index(sequence: str) -> float:
        pair_sum = math.fsum(
            DIWV[sequence[index]][sequence[index + 1]]
            for index in range(len(sequence) - 1)
        )
        return pair_sum / len(sequence) * 100.0

    @staticmethod
    def _aliphatic_index(counts: Mapping[str, int], length: int) -> float:
        # Ikai (1980): 100 * (X_A + 2.9 X_V + 3.9 (X_I + X_L)), X as fractions.
        return 100.0 * (
            counts.get("A", 0)
            + 2.9 * counts.get("V", 0)
            + 3.9 * (counts.get("I", 0) + counts.get("L", 0))
        ) / length

    @staticmethod
    def _hydrophobic_moment(sequence: str) -> float:
        delta = math.radians(100.0)
        sin_sum = math.fsum(
            EISENBERG_HYDROPHOBICITY[aa] * math.sin(delta * index)
            for index, aa in enumerate(sequence)
        )
        cos_sum = math.fsum(
            EISENBERG_HYDROPHOBICITY[aa] * math.cos(delta * index)
            for index, aa in enumerate(sequence)
        )
        return math.hypot(sin_sum, cos_sum) / len(sequence)

    def compute(self, sequence: str) -> Dict[str, Any]:
        normalized = self.normalize_sequence(sequence)
        counts = Counter(normalized)
        length = len(normalized)
        aa_counts = {
            aa: int(counts.get(aa, 0)) for aa in STANDARD_AMINO_ACIDS
        }

        molecular_weight = round(
            math.fsum(
                RESIDUE_MASSES_DA[aa] for aa in normalized
            )
            + WATER_MASS_DA,
            3,
        )
        rdkit_molecular_weight = self.rdkit_molecular_weight(normalized)
        if (
            rdkit_molecular_weight is not None
            and abs(molecular_weight - rdkit_molecular_weight)
            > MW_CROSS_CHECK_TOLERANCE_DA
        ):
            raise RuntimeError(
                "Molecular weight cross-check against RDKit exceeded "
                f"{MW_CROSS_CHECK_TOLERANCE_DA} Da"
            )

        return {
            "sequence": normalized,
            "length": length,
            "is_out_of_domain": length > OUT_OF_DOMAIN_LENGTH,
            "molecular_weight": molecular_weight,
            "isoelectric_point": self.isoelectric_point(normalized),
            "net_charge_ph7_4": self.net_charge_at_ph(normalized, 7.4),
            "gravy": self._gravy(counts, length),
            "aromaticity": sum(
                1 for aa in normalized if aa in "FWY"
            )
            / length,
            "instability_index": self._instability_index(normalized),
            "aliphatic_index": self._aliphatic_index(counts, length),
            "hydrophobic_moment": self._hydrophobic_moment(normalized),
            "aa_counts": aa_counts,
        }


_descriptor_service = DescriptorService()


def get_descriptor_service() -> DescriptorService:
    return _descriptor_service
