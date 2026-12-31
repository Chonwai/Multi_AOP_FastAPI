"""API tests for T06 descriptor and benchmark endpoints (no database required)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from t04_helpers import (  # noqa: E402
    FakeModelManager,
    FakePredictionService,
    SigningIdentity,
    build_app,
    generate_rsa_keypair,
    install_verifier,
)

from app.api.dependencies import (  # noqa: E402
    get_model_manager,
    get_prediction_service,
)
from app.api.rate_limit import reset_rate_limiter  # noqa: E402
from app.api.v1 import routes as routes_module  # noqa: E402
from app.config import settings  # noqa: E402
from app.services import benchmarks as benchmark_service  # noqa: E402
from app.services.known_dataset import KnownDatasetHitIndex  # noqa: E402

RDLogger.DisableLog("rdApp.*")
REPO_ROOT = Path(__file__).resolve().parents[1]
DESCRIPTOR_KEYS = {
    "sequence",
    "length",
    "is_out_of_domain",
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


@pytest.fixture
def client():
    app = build_app()
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_descriptors_endpoint_works_when_model_is_not_loaded():
    app = build_app()
    predictor = FakePredictionService()
    app.dependency_overrides[get_model_manager] = lambda: FakeModelManager(
        loaded=False
    )
    app.dependency_overrides[get_prediction_service] = lambda: predictor
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            assert client.get("/api/v1/model/info").status_code == 503
            response = client.post(
                "/api/v1/descriptors",
                json={"sequences": [" wl ", "kkk"]},
            )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["total"] == 2
        assert [item["sequence"] for item in body["results"]] == ["WL", "KKK"]
        assert [item["length"] for item in body["results"]] == [2, 3]
        assert body["results"][0]["molecular_weight"] == pytest.approx(317.389)
        assert body["results"][1]["molecular_weight"] == pytest.approx(402.540)
        assert body["results"][1]["isoelectric_point"] > 7.4
        assert body["results"][1]["net_charge_ph7_4"] > 0
        assert body["results"][0]["aa_counts"]["W"] == 1
        assert body["results"][0]["aa_counts"]["L"] == 1
        assert all(set(item) == DESCRIPTOR_KEYS for item in body["results"])
        for item in body["results"]:
            rdkit_mass = Descriptors.MolWt(
                Chem.MolFromSequence(item["sequence"])
            )
            assert abs(item["molecular_weight"] - rdkit_mass) <= 0.05
        assert predictor.calls == 0
    finally:
        app.dependency_overrides.clear()


def test_descriptors_accepts_two_and_two_hundred_length_and_max_batch(client):
    response = client.post(
        "/api/v1/descriptors",
        json={"sequences": ["AC", "A" * 200] + ["WL"] * 98},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 100
    assert body["results"][0]["length"] == 2
    assert body["results"][1]["length"] == 200
    assert body["results"][1]["is_out_of_domain"] is True
    assert body["results"][0]["is_out_of_domain"] is False
    assert sum(body["results"][1]["aa_counts"].values()) == 200


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"sequences": "WL"},
        {"sequences": []},
        {"sequences": ["A"]},
        {"sequences": ["AX"]},
        {"sequences": ["A" * 201]},
        {"sequences": ["WL"] * 101},
    ],
)
def test_descriptors_rejects_invalid_payloads(client, payload):
    response = client.post("/api/v1/descriptors", json=payload)
    assert response.status_code == 422, response.text


def test_descriptors_accepts_optional_jwt():
    app = build_app()
    private_key, public_key = generate_rsa_keypair()
    identity = SigningIdentity(private_key, public_key)
    install_verifier(app, public_key)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            guest = client.post(
                "/api/v1/descriptors", json={"sequences": ["WL"]}
            )
            authed = client.post(
                "/api/v1/descriptors",
                json={"sequences": ["WL"]},
                headers={
                    "Authorization": f"Bearer {identity.token()}"
                },
            )
            invalid = client.post(
                "/api/v1/descriptors",
                json={"sequences": ["WL"]},
                headers={"Authorization": "Bearer invalid"},
            )
        assert guest.status_code == 200, guest.text
        assert authed.status_code == 200, authed.text
        assert invalid.status_code == 401
        assert invalid.json()["detail"] == "Not authenticated"
    finally:
        app.dependency_overrides.clear()


def test_descriptors_endpoint_uses_optional_rate_limit(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ANON_PER_MINUTE", 1)
    reset_rate_limiter()
    app = build_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        first = client.post(
            "/api/v1/descriptors", json={"sequences": ["WL"]}
        )
        second = client.post(
            "/api/v1/descriptors", json={"sequences": ["WL"]}
        )
    assert first.status_code == 200, first.text
    assert second.status_code == 429
    assert second.headers.get("retry-after")


def test_guest_prediction_responses_include_descriptors_and_known_hits():
    app = build_app()
    app.dependency_overrides[get_model_manager] = lambda: FakeModelManager()
    app.dependency_overrides[get_prediction_service] = (
        lambda: FakePredictionService()
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            single = client.post(
                "/api/v1/predict/single", json={"sequence": " wl "}
            )
            batch = client.post(
                "/api/v1/predict/batch",
                json={
                    "sequences": [
                        "LRGIKNYRVAVL",
                        "THL",
                        "ACDEFGHIKLMNPQRSTVWY",
                    ]
                },
            )
        assert single.status_code == 200, single.text
        body = single.json()
        assert body["persisted"] is False
        assert body["sequence"] == "WL"
        assert body["known_dataset_hit"] == "combined:1"
        assert body["descriptors"]["molecular_weight"] == pytest.approx(317.389)
        assert set(body["descriptors"]) == DESCRIPTOR_KEYS - {
            "sequence",
            "length",
            "is_out_of_domain",
        }

        assert batch.status_code == 200, batch.text
        batch_body = batch.json()
        assert batch_body["persisted"] is False
        assert [item["known_dataset_hit"] for item in batch_body["results"]] == [
            "combined:1",
            "combined:0",
            None,
        ]
        assert all(
            isinstance(item["descriptors"], dict)
            and item["descriptors"]["aa_counts"]
            for item in batch_body["results"]
        )
    finally:
        app.dependency_overrides.clear()


def test_prediction_still_works_when_known_dataset_csv_is_missing(
    monkeypatch, tmp_path
):
    missing_index = KnownDatasetHitIndex(tmp_path / "missing.csv")
    monkeypatch.setattr(
        routes_module,
        "get_known_dataset_hit_index",
        lambda: missing_index,
    )
    app = build_app()
    app.dependency_overrides[get_model_manager] = lambda: FakeModelManager()
    app.dependency_overrides[get_prediction_service] = (
        lambda: FakePredictionService()
    )
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/api/v1/predict/single", json={"sequence": "WL"}
            )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["known_dataset_hit"] is None
        assert body["descriptors"]["molecular_weight"] == pytest.approx(317.389)
    finally:
        app.dependency_overrides.clear()


def _load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_benchmarks_schema_and_values_match_source_csv(client):
    response = client.get("/api/v1/benchmarks")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "benchmarks",
        "dataset_summary",
        "external_validation",
        "sources",
        "notes",
    }
    expected = []
    first_rows = _load_csv(REPO_ROOT / "result" / "result_Sep12_mean.csv")
    for row in first_rows:
        expected.append(
            {
                "source": "result_Sep12_mean",
                "dataset": row["dataset"],
                "model": row["model"],
                "accuracy": float(row["accuracy"]),
                "precision": float(row["precision"]),
                "sensitivity": float(row["sensitivity"]),
                "specificity": float(row["specificity"]),
                "mcc": float(row["mcc"]),
            }
        )
    second_rows = _load_csv(REPO_ROOT / "result" / "seq_model_mean.csv")
    for row in second_rows:
        expected.append(
            {
                "source": "seq_model_mean",
                "dataset": row["dataset"],
                "model": row["model"],
                "accuracy": float(row["acc"]),
                "precision": float(row["precision"]),
                "sensitivity": float(row["sensitivity"]),
                "specificity": None,
                "mcc": float(row["mcc"]),
            }
        )
    assert len(expected) == 19
    assert len(body["benchmarks"]) == len(expected)
    for actual, wanted in zip(body["benchmarks"], expected):
        assert set(actual) == {
            "source",
            "dataset",
            "model",
            "accuracy",
            "precision",
            "sensitivity",
            "specificity",
            "mcc",
        }
        assert "acc" not in actual
        assert actual["source"] == wanted["source"]
        assert actual["dataset"] == wanted["dataset"]
        assert actual["model"] == wanted["model"]
        for field in ("accuracy", "precision", "sensitivity", "mcc"):
            assert actual[field] == pytest.approx(wanted[field])
        if wanted["specificity"] is None:
            assert actual["specificity"] is None
        else:
            assert actual["specificity"] == pytest.approx(
                wanted["specificity"]
            )

    summary = body["dataset_summary"]
    assert summary == {
        "raw_rows": 5235,
        "unique_sequences": 3249,
        "duplicate_rows": 1986,
        "multi_row_sequences": 1596,
        "conflicting_sequences": 156,
        "conflicting_rows": 402,
        "pure_sequences": 3093,
        "clean_rows": 3093,
        "clean_positive": 1262,
        "clean_negative": 1831,
        "conflict_policy": "exclude_all_conflicts",
        "source_counts": {
            "AOPP": 2416,
            "AnOxPP": 1696,
            "AnOxPePred": 1123,
        },
    }
    external = body["external_validation"]
    assert external["rows"] == 53
    assert external["positive"] == 53
    assert external["unique_sequences"] == 53
    assert external["recall_only"] is True
    assert external["overlap_with_combined"] == 0
    assert external["le50"] == 49
    assert external["gt50"] == 4
    assert external["length_min"] == 11
    assert external["length_max"] == 68
    assert "accuracy/MCC/ROC-AUC" in external["recall_only_reason"]

    assert body["sources"] == [
        {
            "source": "result_Sep12_mean",
            "file": "result/result_Sep12_mean.csv",
            "rows": 7,
            "accuracy_column": "accuracy",
            "specificity_available": True,
        },
        {
            "source": "seq_model_mean",
            "file": "result/seq_model_mean.csv",
            "rows": 12,
            "accuracy_column": "acc",
            "specificity_available": False,
        },
    ]
    notes = "\n".join(body["notes"])
    assert "5235" in notes and "3249" in notes
    assert "156 sequences" in notes and "3093 clean" in notes
    assert "53 all-positive" in notes and "recall-only" in notes
    assert "accuracy" in notes and "acc" in notes and "specificity" in notes


def test_benchmarks_endpoint_is_public(client):
    response = client.get(
        "/api/v1/benchmarks", headers={"Authorization": "Bearer garbage"}
    )
    assert response.status_code == 200, response.text


def test_benchmarks_csv_read_failure_returns_sanitized_500(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(benchmark_service, "PROJECT_ROOT", tmp_path)
    app = build_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/benchmarks")
    assert response.status_code == 500
    body = response.json()
    assert body == {
        "detail": "Benchmark data temporarily unavailable",
        "error_type": "HTTPException",
        "status_code": 500,
    }
    assert str(tmp_path) not in response.text
    assert "No such file" not in response.text
    assert "Traceback" not in response.text
