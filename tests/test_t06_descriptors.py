"""Unit tests for T06 physicochemical descriptors (no database required)."""

from __future__ import annotations

import math

import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from app.services.descriptors import (
    DIWV,
    EISENBERG_HYDROPHOBICITY,
    STANDARD_AMINO_ACIDS,
    DescriptorService,
    descriptor_metrics,
)

RDLogger.DisableLog("rdApp.*")

PEPTIDES = ["WL", "GP", "ACDEFGH", "KKK", "DDD", "LLL"]


@pytest.fixture
def service():
    return DescriptorService()


def test_molecular_weight_matches_rdkit_for_known_peptides(service):
    for sequence in PEPTIDES:
        computed = service.compute(sequence)
        rdkit_mass = Descriptors.MolWt(Chem.MolFromSequence(sequence))
        assert abs(computed["molecular_weight"] - rdkit_mass) <= 0.05
        assert abs(computed["molecular_weight"] - rdkit_mass) < 0.001


@pytest.mark.parametrize(
    ("sequence", "molecular_weight", "pi", "charge"),
    [
        ("WL", 317.389, 5.525, -0.442547),
        ("GP", 172.184, 5.525, -0.442547),
        ("ACDEFGH", 777.814, 4.353188, -2.378507),
        ("KKK", 402.540, 10.302056, 2.549936),
        ("DDD", 363.279, 3.670433, -3.439938),
        ("LLL", 357.495, 5.525, -0.442547),
    ],
)
def test_molecular_weight_pi_and_net_charge_reference_values(
    service, sequence, molecular_weight, pi, charge
):
    computed = service.compute(sequence)
    assert computed["molecular_weight"] == pytest.approx(molecular_weight, abs=1e-3)
    assert computed["isoelectric_point"] == pytest.approx(pi, abs=1e-4)
    assert computed["net_charge_ph7_4"] == pytest.approx(charge, abs=1e-4)


def test_pi_and_charge_direction(service):
    basic = service.compute("KKK")
    acidic = service.compute("DDD")
    assert basic["isoelectric_point"] > 7.4
    assert basic["net_charge_ph7_4"] > 0
    assert acidic["isoelectric_point"] < 7.4
    assert acidic["net_charge_ph7_4"] < 0
    assert service.isoelectric_point("KKK") > service.isoelectric_point("DDD")


@pytest.mark.parametrize(
    ("sequence", "gravy", "aromaticity", "aliphatic", "instability", "moment"),
    [
        ("WL", 1.45, 0.5, 195.0, 667.0, 0.6085867541506197),
        ("GP", -1.0, 0.0, 0.0, 50.0, 0.23706314028796718),
        (
            "ACDEFGH",
            -0.5,
            1.0 / 7.0,
            100.0 / 7.0,
            988.5714285714287,
            0.45727412710488047,
        ),
        ("KKK", -3.9, 0.0, 0.0, 66.66666666666666, 0.32635182233306964),
        ("DDD", -3.5, 0.0, 0.0, 66.66666666666666, 0.19581109339984182),
        ("LLL", 3.8, 0.0, 390.0, 66.66666666666666, 0.2306219544487026),
    ],
)
def test_gravy_aromaticity_aliphatic_instability_and_moment(
    service, sequence, gravy, aromaticity, aliphatic, instability, moment
):
    computed = service.compute(sequence)
    assert computed["gravy"] == pytest.approx(gravy, abs=1e-9)
    assert computed["aromaticity"] == pytest.approx(aromaticity, abs=1e-9)
    assert computed["aliphatic_index"] == pytest.approx(aliphatic, abs=1e-9)
    assert computed["instability_index"] == pytest.approx(instability, abs=1e-6)
    assert computed["hydrophobic_moment"] == pytest.approx(moment, abs=1e-9)


def test_hydrophobic_moment_matches_eisenberg_alpha_helix_sum(service):
    sequence = "WL"
    delta = math.radians(100.0)
    sin_sum = sum(
        EISENBERG_HYDROPHOBICITY[aa] * math.sin(delta * index)
        for index, aa in enumerate(sequence)
    )
    cos_sum = sum(
        EISENBERG_HYDROPHOBICITY[aa] * math.cos(delta * index)
        for index, aa in enumerate(sequence)
    )
    expected = math.hypot(sin_sum, cos_sum) / len(sequence)
    assert service.compute(sequence)["hydrophobic_moment"] == pytest.approx(
        expected, abs=1e-12
    )


def test_diwv_table_is_complete_and_contains_reference_pairs():
    assert len(DIWV) == 20
    assert all(set(DIWV[aa]) == set(STANDARD_AMINO_ACIDS) for aa in DIWV)
    assert sum(len(row) for row in DIWV.values()) == 400
    assert DIWV["A"]["C"] == pytest.approx(44.94)
    assert DIWV["W"]["L"] == pytest.approx(13.34)
    assert DIWV["D"]["T"] == pytest.approx(-14.03)
    assert DIWV["F"]["Y"] == pytest.approx(33.601)
    assert DIWV["K"]["Q"] == pytest.approx(24.64)


def test_aa_counts_cover_all_twenty_and_sum_to_length(service):
    for sequence in PEPTIDES + ["ACDEFGHIKLMNPQRSTVWY" * 10]:
        computed = service.compute(sequence)
        counts = computed["aa_counts"]
        assert set(counts) == set(STANDARD_AMINO_ACIDS)
        assert all(isinstance(value, int) and value >= 0 for value in counts.values())
        assert sum(counts.values()) == computed["length"] == len(sequence)
    counts = service.compute("ACDEFGH")["aa_counts"]
    assert {aa: counts[aa] for aa in "ACDEFGH"} == {
        aa: 1 for aa in "ACDEFGH"
    }


def test_normalization_and_domain_flag(service):
    normalized = service.compute("  wL  ")
    assert normalized["sequence"] == "WL"
    assert normalized["length"] == 2
    assert normalized["is_out_of_domain"] is False
    assert service.compute("A" * 30)["is_out_of_domain"] is False
    assert service.compute("A" * 31)["is_out_of_domain"] is True
    longest = service.compute("ACDEFGHIKLMNPQRSTVWY" * 10)
    assert longest["length"] == 200
    assert longest["is_out_of_domain"] is True


@pytest.mark.parametrize("bad", ["", "A", "AX", "A" * 201, " A C ", 123])
def test_invalid_sequences_raise_value_error(service, bad):
    with pytest.raises(ValueError):
        service.compute(bad)


def test_descriptor_metrics_contains_only_stored_metric_fields(service):
    metrics = descriptor_metrics(service.compute("WL"))
    assert set(metrics) == {
        "molecular_weight",
        "isoelectric_point",
        "net_charge_ph7_4",
        "gravy",
        "aromaticity",
        "instability_index",
        "aliphatic_index",
        "hydrophobic_moment",
        "aa_counts",
    }
