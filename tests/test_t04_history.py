"""T04 history, claim, bookmark, rate-limit and degradation tests (Postgres)."""

from __future__ import annotations

import base64
import hashlib
import sys
import uuid
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from t04_helpers import (
    DB_URL,
    USER_A,
    USER_B,
    FakeModelManager,
    FakePredictionService,
    SigningIdentity,
    build_app,
    db_counts,
    ensure_main_schema,
    fetch_bookmarks,
    fetch_items,
    fetch_run,
    generate_rsa_keypair,
    install_verifier,
    truncate_history,
)

from app.api.dependencies import get_model_manager, get_prediction_service
from app.api.rate_limit import reset_rate_limiter
from app.auth.jwt import reset_jwt_verifier
from app.config import settings
from app.db.session import reset_engine_cache
from app.models import request as request_module
from app.services.history import compute_input_hash

EMPTY_DB = {"prediction_runs": 0, "prediction_items": 0, "bookmarks": 0}
AP01373 = "AELRCMCIKTTSGIHPKNIQSLEVIGKGTHCNQVEVIATLKDGRKICLDPDAPRIKKIVQKKLAGDES"


@pytest.fixture(scope="session", autouse=True)
def _schema_ready():
    ensure_main_schema()
    yield


@pytest.fixture(autouse=True)
def _clean_tables(_schema_ready):
    truncate_history()
    yield


@pytest.fixture
def env(monkeypatch):
    for name in (
        "SUPABASE_URL",
        "SUPABASE_JWKS_URL",
        "SUPABASE_JWT_ISSUER",
    ):
        monkeypatch.setattr(settings, name, None)
    monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated")
    monkeypatch.setattr(settings, "DATABASE_URL", DB_URL)
    monkeypatch.setattr(settings, "RATE_LIMIT_ANON_PER_MINUTE", 500)
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTHED_PER_MINUTE", 500)
    monkeypatch.setattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 60)
    reset_engine_cache()
    reset_rate_limiter()

    private_key, public_key = generate_rsa_keypair()
    identity = SigningIdentity(private_key, public_key)
    app = build_app()
    verifier, fake_client = install_verifier(app, public_key)
    service = FakePredictionService()
    manager = FakeModelManager()
    app.dependency_overrides[get_prediction_service] = lambda: service
    app.dependency_overrides[get_model_manager] = lambda: manager
    client = TestClient(app, raise_server_exceptions=False)

    def headers(sub=USER_A, **token_overrides):
        return {
            "Authorization": f"Bearer {identity.token(sub, **token_overrides)}"
        }

    def create_single(seq="AC", sub=USER_A, **payload):
        response = client.post(
            "/api/v1/predict/single",
            json={"sequence": seq, **payload},
            headers=headers(sub),
        )
        assert response.status_code == 200, response.text
        return response.json()["run_id"]

    def create_batch(sequences, sub=USER_A, **payload):
        response = client.post(
            "/api/v1/predict/batch",
            json={"sequences": sequences, **payload},
            headers=headers(sub),
        )
        assert response.status_code == 200, response.text
        return response.json()["run_id"]

    namespace = SimpleNamespace(
        app=app,
        client=client,
        identity=identity,
        verifier=verifier,
        fake_client=fake_client,
        service=service,
        manager=manager,
        headers=headers,
        create_single=create_single,
        create_batch=create_batch,
    )
    yield namespace
    app.dependency_overrides.clear()


def _claim(client, headers, runs):
    return client.post(
        "/api/v1/history/claim", json={"runs": runs}, headers=headers
    )


# ---------------------------------------------------------------- predictions


def test_guest_predictions_never_persist(env):
    single = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": "AC"},
    )
    assert single.status_code == 200, single.text
    body = single.json()
    assert body["persisted"] is False
    assert uuid.UUID(body["run_id"])
    assert body["is_out_of_domain"] is False
    assert body["model_version"] == "v2"

    batch = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": ["AC", "MKLL"]},
    )
    assert batch.status_code == 200, batch.text
    batch_body = batch.json()
    assert batch_body["persisted"] is False
    assert uuid.UUID(batch_body["run_id"])
    assert [item["is_out_of_domain"] for item in batch_body["results"]] == [
        False,
        False,
    ]
    assert db_counts() == EMPTY_DB


def test_authed_single_persists_server_verified(env):
    response = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": " ac "},
        headers=env.headers(USER_A),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["persisted"] is True
    assert uuid.UUID(body["run_id"])
    assert body["sequence"] == "AC"
    assert body["model_version"] == "v2"
    assert body["is_out_of_domain"] is False
    assert body["prediction"] == 1 and body["is_aop"] is True
    assert body["probability"] == pytest.approx(0.9)
    assert body["confidence"] == "high"
    assert body["message"] == "Prediction completed successfully"

    run = fetch_run(body["run_id"])
    assert run is not None
    assert str(run["user_id"]) == str(USER_A)
    assert run["origin"] == "server_verified"
    assert run["mode"] == "single"
    assert run["title"] == "Single prediction"
    assert run["status"] == "completed"
    assert run["client_claim_id"] is None
    assert run["input_count"] == 1
    assert run["aop_count"] == 1
    assert float(run["threshold"]) == pytest.approx(0.5)
    assert run["model_version"] == "v2"
    assert run["model_sha256"] == "a" * 64
    assert run["input_hash"] == hashlib.sha256(b"AC").hexdigest()
    assert run["processing_ms"] is not None and run["processing_ms"] >= 0
    assert run["error_message"] is None
    assert run["created_at"] is not None

    items = fetch_items(body["run_id"])
    assert len(items) == 1
    item = items[0]
    assert item["seq_index"] == 0
    assert item["sequence"] == "AC"
    assert item["length"] == 2
    assert float(item["probability"]) == pytest.approx(0.9)
    assert item["prediction"] == 1
    assert item["is_aop"] is True
    assert item["confidence"] == "high"
    assert item["is_out_of_domain"] is False
    assert item["known_dataset_hit"] == "combined:0"
    assert item["descriptors"]["molecular_weight"] == pytest.approx(192.240)
    assert item["descriptors"]["aa_counts"]["A"] == 1

    detail = env.client.get(
        f"/api/v1/history/{body['run_id']}", headers=env.headers(USER_A)
    )
    assert detail.status_code == 200, detail.text
    data = detail.json()
    assert data["id"] == body["run_id"]
    assert data["origin"] == "server_verified"
    assert len(data["items"]) == 1
    assert data["items"][0]["sequence"] == "AC"


def test_authed_long_sequence_is_out_of_domain(env):
    env.service.probability = 0.2
    sequence = "A" * 31
    response = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": sequence},
        headers=env.headers(USER_A),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["persisted"] is True
    assert body["is_out_of_domain"] is True
    assert body["prediction"] == 0 and body["is_aop"] is False
    run = fetch_run(body["run_id"])
    assert run["aop_count"] == 0
    item = fetch_items(body["run_id"])[0]
    assert item["length"] == 31
    assert item["is_out_of_domain"] is True
    assert item["prediction"] == 0
    assert item["confidence"] == "high"


def test_authed_save_false_is_not_persisted(env):
    single = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": "AC", "save": False},
        headers=env.headers(USER_A),
    )
    assert single.status_code == 200
    assert single.json()["persisted"] is False
    assert uuid.UUID(single.json()["run_id"])
    batch = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": ["AC"], "save": False},
        headers=env.headers(USER_A),
    )
    assert batch.status_code == 200
    assert batch.json()["persisted"] is False
    assert db_counts() == EMPTY_DB


def test_authed_batch_persists_items_and_default_title(env):
    response = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": ["ac", "MKLL", "A" * 31]},
        headers=env.headers(USER_A),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["persisted"] is True
    assert uuid.UUID(body["run_id"])
    assert body["total"] == 3
    assert body["model_version"] == "v2"
    assert body["processing_time_seconds"] == pytest.approx(0.123)
    assert [r["is_out_of_domain"] for r in body["results"]] == [
        False,
        False,
        True,
    ]
    assert all(r["model_version"] == "v2" for r in body["results"])

    run = fetch_run(body["run_id"])
    assert run["mode"] == "batch"
    assert run["title"] == "Batch 3 peptides"
    assert run["input_count"] == 3 and run["aop_count"] == 3
    assert run["origin"] == "server_verified"
    assert run["processing_ms"] == 123
    expected_sequences = ["AC", "MKLL", "A" * 31]
    assert run["input_hash"] == hashlib.sha256(
        "\n".join(sorted(expected_sequences)).encode("utf-8")
    ).hexdigest()
    assert run["input_hash"] == compute_input_hash(expected_sequences)

    items = fetch_items(body["run_id"])
    assert [item["seq_index"] for item in items] == [0, 1, 2]
    assert [item["sequence"] for item in items] == expected_sequences
    assert [item["length"] for item in items] == [2, 4, 31]
    assert [item["is_out_of_domain"] for item in items] == [False, False, True]


def test_authed_predictions_persist_descriptors_and_known_hits(env):
    single = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": "DAQ"},
        headers=env.headers(USER_A),
    )
    assert single.status_code == 200, single.text
    single_body = single.json()
    assert single_body["persisted"] is True
    assert single_body["known_dataset_hit"] == "CONFLICT"
    assert set(single_body["descriptors"]) == {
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
    assert single_body["descriptors"]["molecular_weight"] == pytest.approx(332.313)

    single_detail = env.client.get(
        f"/api/v1/history/{single_body['run_id']}", headers=env.headers(USER_A)
    )
    assert single_detail.status_code == 200, single_detail.text
    single_item = single_detail.json()["items"][0]
    assert single_item["sequence"] == "DAQ"
    assert single_item["known_dataset_hit"] == "CONFLICT"
    assert single_item["descriptors"] == single_body["descriptors"]

    batch_sequences = ["LRGIKNYRVAVL", "THL", "ACDEFGHIKLMNPQRSTVWY"]
    batch = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": batch_sequences},
        headers=env.headers(USER_A),
    )
    assert batch.status_code == 200, batch.text
    batch_body = batch.json()
    assert batch_body["persisted"] is True
    assert [item["known_dataset_hit"] for item in batch_body["results"]] == [
        "combined:1",
        "combined:0",
        None,
    ]
    assert all(
        isinstance(item["descriptors"], dict) and item["descriptors"]["aa_counts"]
        for item in batch_body["results"]
    )
    batch_detail = env.client.get(
        f"/api/v1/history/{batch_body['run_id']}", headers=env.headers(USER_A)
    )
    assert batch_detail.status_code == 200, batch_detail.text
    stored_items = batch_detail.json()["items"]
    assert [item["sequence"] for item in stored_items] == batch_sequences
    assert [item["known_dataset_hit"] for item in stored_items] == [
        "combined:1",
        "combined:0",
        None,
    ]
    assert [item["descriptors"] for item in stored_items] == [
        item["descriptors"] for item in batch_body["results"]
    ]


def test_authed_batch_custom_title_and_title_validation(env):
    custom = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": ["AC"], "title": "  My batch  "},
        headers=env.headers(USER_A),
    )
    assert custom.status_code == 200, custom.text
    assert fetch_run(custom.json()["run_id"])["title"] == "My batch"

    blank = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": ["AC"], "title": "   "},
        headers=env.headers(USER_A),
    )
    assert blank.status_code == 200
    assert fetch_run(blank.json()["run_id"])["title"] == "Batch 1 peptides"

    too_long = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": ["AC"], "title": "x" * 201},
        headers=env.headers(USER_A),
    )
    assert too_long.status_code == 422
    assert db_counts()["prediction_runs"] == 2


def test_authed_persistence_fails_closed_without_model_sha(env):
    env.manager._sha = None
    response = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": "AC"},
        headers=env.headers(USER_A),
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Persistence unavailable"
    assert db_counts() == EMPTY_DB


# ------------------------------------------------------------------- history


def test_history_cursor_pagination_and_order(env):
    created = [env.create_single() for _ in range(5)]

    full = env.client.get(
        "/api/v1/history",
        params={"limit": 100},
        headers=env.headers(USER_A),
    )
    assert full.status_code == 200, full.text
    full_body = full.json()
    assert full_body["limit"] == 100
    assert full_body["next_cursor"] is None
    full_ids = [item["id"] for item in full_body["items"]]
    assert set(full_ids) == set(created)
    timestamps = [item["created_at"] for item in full_body["items"]]
    assert timestamps == sorted(timestamps, reverse=True)

    paged_ids = []
    page1 = env.client.get(
        "/api/v1/history",
        params={"limit": 2},
        headers=env.headers(USER_A),
    ).json()
    assert len(page1["items"]) == 2
    assert page1["next_cursor"]
    paged_ids.extend(item["id"] for item in page1["items"])

    page2 = env.client.get(
        "/api/v1/history",
        params={"limit": 2, "cursor": page1["next_cursor"]},
        headers=env.headers(USER_A),
    ).json()
    assert len(page2["items"]) == 2
    assert page2["next_cursor"]
    paged_ids.extend(item["id"] for item in page2["items"])

    page3 = env.client.get(
        "/api/v1/history",
        params={"limit": 2, "cursor": page2["next_cursor"]},
        headers=env.headers(USER_A),
    ).json()
    assert len(page3["items"]) == 1
    assert page3["next_cursor"] is None
    paged_ids.extend(item["id"] for item in page3["items"])

    assert paged_ids == full_ids
    assert len(set(paged_ids)) == 5


def test_history_mode_and_q_filters_with_like_escape(env):
    first = env.create_batch(["MKLL", "GG"], title="Special 100%_plan")
    second = env.create_batch(["WW"], title="Special 100X plan")
    single = env.create_single("AC")

    def ids(**params):
        response = env.client.get(
            "/api/v1/history",
            params={"limit": 100, **params},
            headers=env.headers(USER_A),
        )
        assert response.status_code == 200, response.text
        return [item["id"] for item in response.json()["items"]]

    assert ids(q="100%_") == [first]
    assert ids(q="_") == [first]
    assert ids(q="%") == [first]
    assert ids(q="mkll") == [first]
    assert set(ids(q="  Special  ")) == {first, second}
    assert set(ids(q="Special")) == {first, second}
    assert set(ids(q="   ")) == {first, second, single}
    assert ids(q="AC") == [single]
    assert set(ids(mode="batch")) == {first, second}
    assert ids(mode="single") == [single]
    assert ids(mode="sliding_window") == []

    too_long_q = env.client.get(
        "/api/v1/history",
        params={"q": "a" * 101},
        headers=env.headers(USER_A),
    )
    assert too_long_q.status_code == 422
    for bad_limit in (0, 101):
        response = env.client.get(
            "/api/v1/history",
            params={"limit": bad_limit},
            headers=env.headers(USER_A),
        )
        assert response.status_code == 422


def test_history_is_scoped_to_the_authenticated_user(env):
    run_a = env.create_single(sub=USER_A)
    run_b = env.create_single(sub=USER_B)

    list_a = env.client.get(
        "/api/v1/history", headers=env.headers(USER_A)
    ).json()
    list_b = env.client.get(
        "/api/v1/history", headers=env.headers(USER_B)
    ).json()
    assert [item["id"] for item in list_a["items"]] == [run_a]
    assert [item["id"] for item in list_b["items"]] == [run_b]


def test_history_invalid_cursor_returns_422(env):
    bad_payloads = [
        "not-a-cursor",
        base64.urlsafe_b64encode(b"{}").decode("ascii"),
        base64.urlsafe_b64encode(
            b'{"created_at":"2027-01-01T00:00:00Z","id":"not-a-uuid"}'
        ).decode("ascii"),
        base64.urlsafe_b64encode(b"[]").decode("ascii"),
    ]
    for cursor in bad_payloads:
        response = env.client.get(
            "/api/v1/history",
            params={"cursor": cursor},
            headers=env.headers(USER_A),
        )
        assert response.status_code == 422, cursor
        assert response.json()["detail"] == "Invalid cursor"

    valid_cursor = base64.urlsafe_b64encode(
        (
            '{"created_at":"2027-01-01T00:00:00Z","id":"%s"}'
            % uuid.uuid4()
        ).encode("utf-8")
    ).decode("ascii")
    ok = env.client.get(
        "/api/v1/history",
        params={"cursor": valid_cursor},
        headers=env.headers(USER_A),
    )
    assert ok.status_code == 200
    assert ok.json()["items"] == []


def test_history_detail_patch_delete_lifecycle(env):
    run_id = env.create_batch(["AC", "MKLL", "GG"])
    detail = env.client.get(
        f"/api/v1/history/{run_id}", headers=env.headers(USER_A)
    )
    assert detail.status_code == 200, detail.text
    data = detail.json()
    assert data["id"] == run_id
    assert data["mode"] == "batch"
    assert data["title"] == "Batch 3 peptides"
    assert data["model_version"] == "v2"
    assert [item["seq_index"] for item in data["items"]] == [0, 1, 2]
    assert [item["sequence"] for item in data["items"]] == ["AC", "MKLL", "GG"]

    patched = env.client.patch(
        f"/api/v1/history/{run_id}",
        json={"title": "  Renamed run  ", "ignored": "value"},
        headers=env.headers(USER_A),
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["title"] == "Renamed run"
    assert fetch_run(run_id)["title"] == "Renamed run"

    for bad_body in (
        {"title": "   "},
        {"title": ""},
        {"title": "x" * 201},
        {"title": 123},
        {},
    ):
        bad = env.client.patch(
            f"/api/v1/history/{run_id}",
            json=bad_body,
            headers=env.headers(USER_A),
        )
        assert bad.status_code == 422, bad_body
    assert fetch_run(run_id)["title"] == "Renamed run"

    deleted = env.client.delete(
        f"/api/v1/history/{run_id}", headers=env.headers(USER_A)
    )
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert fetch_run(run_id) is None
    assert fetch_items(run_id) == []

    missing = env.client.get(
        f"/api/v1/history/{run_id}", headers=env.headers(USER_A)
    )
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Run not found"
    again = env.client.delete(
        f"/api/v1/history/{run_id}", headers=env.headers(USER_A)
    )
    assert again.status_code == 404


def test_history_idor_other_user_gets_404_everywhere(env):
    run_id = env.create_single(sub=USER_A)
    original = fetch_run(run_id)
    for method, kwargs in (
        ("get", {}),
        ("patch", {"json": {"title": "hijack"}}),
        ("delete", {}),
    ):
        response = getattr(env.client, method)(
            f"/api/v1/history/{run_id}",
            headers=env.headers(USER_B),
            **kwargs,
        )
        assert response.status_code == 404, (method, response.status_code)
        assert response.json()["detail"] == "Run not found"
    still_there = fetch_run(run_id)
    assert still_there is not None
    assert still_there["title"] == original["title"] == "Single prediction"
    assert len(fetch_items(run_id)) == 1
    assert env.client.get(
        "/api/v1/history", headers=env.headers(USER_B)
    ).json()["items"] == []


def test_history_bad_or_unknown_run_id_returns_404(env):
    for bad_id in ("not-a-uuid", "123", str(uuid.uuid4())):
        for method, kwargs in (
            ("get", {}),
            ("patch", {"json": {"title": "x"}}),
            ("delete", {}),
        ):
            response = getattr(env.client, method)(
                f"/api/v1/history/{bad_id}",
                headers=env.headers(USER_A),
                **kwargs,
            )
            assert response.status_code == 404, (bad_id, method)
            assert response.json()["detail"] == "Run not found"


# --------------------------------------------------------------------- claim


def test_claim_imports_idempotently_with_client_claimed_origin(env):
    payload_runs = [
        {
            "client_claim_id": "guest-1",
            "items": [
                {
                    "sequence": " ac ",
                    "probability": 0.9,
                    "prediction": 1,
                    "confidence": "high",
                    "is_aop": True,
                    "is_out_of_domain": False,
                    "origin": "server_verified",
                    "descriptors": {"mw": 123.4},
                }
            ],
        },
        {
            "client_claim_id": "guest-2",
            "mode": "batch",
            "title": "  My imported batch  ",
            "threshold": 0.7,
            "model_version": "v2-local",
            "items": [
                {
                    "seq_index": 0,
                    "sequence": "MKLL",
                    "probability": 0.2,
                    "prediction": 0,
                },
                {
                    "seq_index": 1,
                    "sequence": "A" * 31,
                    "probability": 0.3,
                    "prediction": 0,
                },
            ],
        },
    ]
    first = _claim(env.client, env.headers(USER_A), payload_runs)
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["received"] == 2
    assert body["created"] == 2
    assert body["skipped"] == 0
    assert [r["client_claim_id"] for r in body["runs"]] == [
        "guest-1",
        "guest-2",
    ]
    assert [r["status"] for r in body["runs"]] == ["created", "created"]
    run_1, run_2 = [r["run_id"] for r in body["runs"]]
    uuid.UUID(run_1)
    uuid.UUID(run_2)
    assert run_1 != run_2

    stored_1 = fetch_run(run_1)
    assert stored_1["origin"] == "client_claimed"
    assert stored_1["client_claim_id"] == "guest-1"
    assert stored_1["mode"] == "single"
    assert stored_1["title"] == "Single prediction"
    assert stored_1["status"] == "completed"
    assert stored_1["model_version"] == "unknown"
    assert stored_1["model_sha256"] == "unknown"
    assert stored_1["input_count"] == 1
    assert stored_1["aop_count"] == 1
    assert float(stored_1["threshold"]) == pytest.approx(0.5)
    assert stored_1["processing_ms"] is None
    assert stored_1["input_hash"] == hashlib.sha256(b"AC").hexdigest()
    items_1 = fetch_items(run_1)
    assert len(items_1) == 1
    assert items_1[0]["sequence"] == "AC"
    assert items_1[0]["length"] == 2
    assert items_1[0]["confidence"] == "high"
    assert items_1[0]["is_out_of_domain"] is False
    assert items_1[0]["descriptors"] is None

    stored_2 = fetch_run(run_2)
    assert stored_2["origin"] == "client_claimed"
    assert stored_2["mode"] == "batch"
    assert stored_2["title"] == "My imported batch"
    assert stored_2["threshold"] == pytest.approx(0.7)
    assert stored_2["model_version"] == "v2-local"
    assert stored_2["model_sha256"] == "unknown"
    assert stored_2["input_count"] == 2
    assert stored_2["aop_count"] == 0
    assert stored_2["input_hash"] == compute_input_hash(
        ["MKLL", "A" * 31]
    )
    items_2 = fetch_items(run_2)
    assert [item["seq_index"] for item in items_2] == [0, 1]
    assert [item["sequence"] for item in items_2] == ["MKLL", "A" * 31]
    assert [item["is_out_of_domain"] for item in items_2] == [False, True]
    assert [item["confidence"] for item in items_2] == ["high", "medium"]
    assert all(item["prediction"] == 0 for item in items_2)

    counts_before_retry = db_counts()
    assert counts_before_retry == {
        "prediction_runs": 2,
        "prediction_items": 3,
        "bookmarks": 0,
    }

    retry = _claim(env.client, env.headers(USER_A), payload_runs)
    assert retry.status_code == 200, retry.text
    retry_body = retry.json()
    assert retry_body["received"] == 2
    assert retry_body["created"] == 0
    assert retry_body["skipped"] == 2
    assert [r["status"] for r in retry_body["runs"]] == [
        "existing",
        "existing",
    ]
    assert [r["run_id"] for r in retry_body["runs"]] == [run_1, run_2]
    assert db_counts() == counts_before_retry

    history = env.client.get(
        "/api/v1/history", headers=env.headers(USER_A)
    ).json()
    assert set(item["id"] for item in history["items"]) == {run_1, run_2}


def test_claim_same_client_claim_id_is_independent_per_user(env):
    runs = [
        {
            "client_claim_id": "shared-claim",
            "items": [
                {"sequence": "AC", "probability": 0.9, "prediction": 1}
            ],
        }
    ]
    first = _claim(env.client, env.headers(USER_A), runs)
    second = _claim(env.client, env.headers(USER_B), runs)
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["created"] == 1
    assert second.json()["created"] == 1
    run_a = first.json()["runs"][0]["run_id"]
    run_b = second.json()["runs"][0]["run_id"]
    assert run_a != run_b
    assert str(fetch_run(run_a)["user_id"]) == str(USER_A)
    assert str(fetch_run(run_b)["user_id"]) == str(USER_B)
    assert db_counts() == {
        "prediction_runs": 2,
        "prediction_items": 2,
        "bookmarks": 0,
    }


def _item(**overrides):
    item = {"sequence": "AC", "probability": 0.9, "prediction": 1}
    item.update(overrides)
    return item


def _run(**overrides):
    run = {"client_claim_id": "claim-1", "items": [_item()]}
    run.update(overrides)
    return run


INVALID_CLAIM_RUNS = [
    pytest.param([], id="empty-runs"),
    pytest.param(
        [_run(client_claim_id=f"claim-{i}") for i in range(51)],
        id="more-than-50-runs",
    ),
    pytest.param([_run(items=[])], id="empty-items"),
    pytest.param(
        [_run(items=[_item() for _ in range(101)])], id="more-than-100-items"
    ),
    pytest.param([_run(items=[_item(probability=1.5)])], id="probability-above-1"),
    pytest.param([_run(items=[_item(probability=-0.1)])], id="probability-below-0"),
    pytest.param([_run(items=[_item(probability="0.5")])], id="probability-string"),
    pytest.param([_run(items=[_item(probability=True)])], id="probability-bool"),
    pytest.param([_run(items=[_item(prediction=2)])], id="prediction-not-binary"),
    pytest.param([_run(items=[_item(prediction=True)])], id="prediction-bool"),
    pytest.param([_run(items=[_item(prediction=0)])], id="prediction-mismatch"),
    pytest.param([_run(items=[_item(confidence="low")])], id="confidence-mismatch"),
    pytest.param([_run(items=[_item(confidence="extreme")])], id="confidence-invalid"),
    pytest.param([_run(items=[_item(is_aop=False)])], id="is-aop-mismatch"),
    pytest.param([_run(items=[_item(is_out_of_domain=True)])], id="ood-mismatch"),
    pytest.param([_run(items=[_item(seq_index=1)])], id="seq-index-mismatch"),
    pytest.param([_run(items=[_item(sequence="X")])], id="sequence-invalid-char"),
    pytest.param([_run(items=[_item(sequence="A")])], id="sequence-too-short"),
    pytest.param([_run(items=[_item(sequence="A" * 201)])], id="sequence-too-long"),
    pytest.param(
        [_run(items=[{"probability": 0.9, "prediction": 1}])],
        id="sequence-missing",
    ),
    pytest.param([_run(threshold=1.5)], id="threshold-above-1"),
    pytest.param([_run(threshold=-0.1)], id="threshold-below-0"),
    pytest.param([_run(title="x" * 201)], id="title-too-long"),
    pytest.param([_run(model_version="v" * 33)], id="model-version-too-long"),
    pytest.param([_run(client_claim_id="")], id="claim-id-empty"),
    pytest.param([{"items": [_item()]}], id="claim-id-missing"),
    pytest.param(
        [_run(client_claim_id="dup"), _run(client_claim_id="dup")],
        id="duplicate-claim-id",
    ),
]


@pytest.mark.parametrize("runs", INVALID_CLAIM_RUNS)
def test_claim_rejects_invalid_payloads(env, runs):
    response = _claim(env.client, env.headers(USER_A), runs)
    assert response.status_code == 422, response.text
    assert db_counts() == EMPTY_DB


def test_claim_rejects_non_finite_probability(env):
    raw = (
        '{"runs":[{"client_claim_id":"nan-1","items":['
        '{"sequence":"AC","probability":NaN,"prediction":1}]}]}'
    )
    headers = {
        **env.headers(USER_A),
        "Content-Type": "application/json",
    }
    response = env.client.post(
        "/api/v1/history/claim", content=raw.encode("utf-8"), headers=headers
    )
    assert response.status_code == 422, response.text
    assert db_counts() == EMPTY_DB


# ----------------------------------------------------------------- bookmarks


def test_bookmarks_lifecycle_and_isolation(env):
    first = env.client.post(
        "/api/v1/bookmarks",
        json={
            "sequence": " acd ",
            "note": "candidate",
            "wet_lab_label": "unknown",
        },
        headers=env.headers(USER_A),
    )
    assert first.status_code == 201, first.text
    body = first.json()
    assert uuid.UUID(body["id"])
    assert body["sequence"] == "ACD"
    assert body["note"] == "candidate"
    assert body["wet_lab_label"] == "unknown"
    assert body["created_at"].endswith("Z")

    duplicate = env.client.post(
        "/api/v1/bookmarks",
        json={"sequence": "ACD"},
        headers=env.headers(USER_A),
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "Bookmark already exists"

    second = env.client.post(
        "/api/v1/bookmarks",
        json={"sequence": "MKLL", "note": "second"},
        headers=env.headers(USER_A),
    )
    assert second.status_code == 201, second.text

    listing_a = env.client.get(
        "/api/v1/bookmarks", headers=env.headers(USER_A)
    )
    assert listing_a.status_code == 200
    data_a = listing_a.json()
    assert data_a["total"] == 2
    assert {item["sequence"] for item in data_a["items"]} == {"ACD", "MKLL"}
    created = [item["created_at"] for item in data_a["items"]]
    assert created == sorted(created, reverse=True)

    listing_b = env.client.get(
        "/api/v1/bookmarks", headers=env.headers(USER_B)
    ).json()
    assert listing_b == {"items": [], "total": 0}

    other_delete = env.client.delete(
        "/api/v1/bookmarks",
        params={"sequence": "ACD"},
        headers=env.headers(USER_B),
    )
    assert other_delete.status_code == 404
    assert other_delete.json()["detail"] == "Bookmark not found"
    assert len(fetch_bookmarks(USER_A)) == 2

    deleted = env.client.delete(
        "/api/v1/bookmarks",
        params={"sequence": " acd "},
        headers=env.headers(USER_A),
    )
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert [b["sequence"] for b in fetch_bookmarks(USER_A)] == ["MKLL"]
    again = env.client.delete(
        "/api/v1/bookmarks",
        params={"sequence": "ACD"},
        headers=env.headers(USER_A),
    )
    assert again.status_code == 404


def test_bookmarks_validation_errors(env):
    cases = [
        {"json": {"sequence": "X"}},
        {"json": {"sequence": "A"}},
        {"json": {"sequence": "A" * 201}},
        {"json": {"sequence": "AC", "wet_lab_label": "maybe"}},
        {"json": {"sequence": "AC", "note": "x" * 1001}},
        {"json": {"note": "missing sequence"}},
    ]
    for kwargs in cases:
        response = env.client.post(
            "/api/v1/bookmarks",
            headers=env.headers(USER_A),
            **kwargs,
        )
        assert response.status_code == 422, kwargs
    assert env.client.delete(
        "/api/v1/bookmarks",
        params={"sequence": "X"},
        headers=env.headers(USER_A),
    ).status_code == 422
    assert env.client.delete(
        "/api/v1/bookmarks", headers=env.headers(USER_A)
    ).status_code == 422
    assert db_counts()["bookmarks"] == 0


# ---------------------------------------------------------------- rate limit


def test_rate_limit_anonymous_quota_and_xff_spoof(env, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ANON_PER_MINUTE", 2)
    for index in range(2):
        ok = env.client.post(
            "/api/v1/predict/single",
            json={"sequence": "AC"},
            headers={"X-Forwarded-For": f"10.0.0.{index}"},
        )
        assert ok.status_code == 200
    blocked = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": "AC"},
        headers={"X-Forwarded-For": "203.0.113.9"},
    )
    assert blocked.status_code == 429
    assert blocked.headers.get("retry-after") is not None
    assert int(blocked.headers["retry-after"]) >= 1
    body = blocked.json()
    assert body["status_code"] == 429
    assert body["error_type"] == "HTTPException"
    assert "Rate limit exceeded" in body["detail"]
    assert db_counts() == EMPTY_DB

    reset_rate_limiter()
    recovered = env.client.post(
        "/api/v1/predict/single", json={"sequence": "AC"}
    )
    assert recovered.status_code == 200


def test_rate_limit_authed_quota_is_separate_from_anon(env, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ANON_PER_MINUTE", 1)
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTHED_PER_MINUTE", 2)
    assert env.client.post(
        "/api/v1/predict/single", json={"sequence": "AC"}
    ).status_code == 200
    assert env.client.post(
        "/api/v1/predict/single", json={"sequence": "AC"}
    ).status_code == 429

    for _ in range(2):
        authed = env.client.post(
            "/api/v1/predict/single",
            json={"sequence": "AC"},
            headers=env.headers(USER_A),
        )
        assert authed.status_code == 200, authed.text
    third = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": "AC"},
        headers=env.headers(USER_A),
    )
    assert third.status_code == 429
    assert db_counts()["prediction_runs"] == 2


def test_invalid_token_does_not_consume_anon_quota(env, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ANON_PER_MINUTE", 1)
    for _ in range(4):
        response = env.client.post(
            "/api/v1/predict/single",
            json={"sequence": "AC"},
            headers={"Authorization": "Bearer broken"},
        )
        assert response.status_code == 401
    guest = env.client.post(
        "/api/v1/predict/single", json={"sequence": "AC"}
    )
    assert guest.status_code == 200
    assert guest.json()["persisted"] is False


def test_rate_limit_applies_to_history_routes(env, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_AUTHED_PER_MINUTE", 2)
    for _ in range(2):
        response = env.client.get(
            "/api/v1/history", headers=env.headers(USER_A)
        )
        assert response.status_code == 200
    blocked = env.client.get(
        "/api/v1/history", headers=env.headers(USER_A)
    )
    assert blocked.status_code == 429
    assert blocked.headers.get("retry-after")


# -------------------------------------------------------------- degradation


def _reset_runtime_config(monkeypatch):
    for name in (
        "DATABASE_URL",
        "SUPABASE_URL",
        "SUPABASE_JWKS_URL",
        "SUPABASE_JWT_ISSUER",
    ):
        monkeypatch.setattr(settings, name, None)
    monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated")
    reset_engine_cache()
    reset_jwt_verifier()
    reset_rate_limiter()


def test_graceful_degradation_without_db_or_auth(monkeypatch):
    _reset_runtime_config(monkeypatch)
    from app.main import app as main_app

    main_app.dependency_overrides.clear()
    service = FakePredictionService()
    manager = FakeModelManager()
    main_app.dependency_overrides[get_prediction_service] = lambda: service
    main_app.dependency_overrides[get_model_manager] = lambda: manager
    client = TestClient(main_app, raise_server_exceptions=False)
    try:
        assert client.get("/health").status_code == 200
        info = client.get("/api/v1/model/info")
        assert info.status_code == 200, info.text
        assert info.json()["model_version"] == "v2"

        for headers in ({}, {"Authorization": "Bearer whatever"}):
            single = client.post(
                "/api/v1/predict/single",
                json={"sequence": "AC"},
                headers=headers,
            )
            assert single.status_code == 200, single.text
            body = single.json()
            assert body["persisted"] is False
            uuid.UUID(body["run_id"])
            batch = client.post(
                "/api/v1/predict/batch",
                json={"sequences": ["AC"]},
                headers=headers,
            )
            assert batch.status_code == 200
            assert batch.json()["persisted"] is False

        headers = {"Authorization": "Bearer whatever"}
        run_id = str(uuid.uuid4())
        protected = [
            ("get", "/api/v1/history", {}),
            (
                "post",
                "/api/v1/history/claim",
                {
                    "json": {
                        "runs": [
                            {
                                "client_claim_id": "x",
                                "items": [
                                    {
                                        "sequence": "AC",
                                        "probability": 0.9,
                                        "prediction": 1,
                                    }
                                ],
                            }
                        ]
                    }
                },
            ),
            ("get", f"/api/v1/history/{run_id}", {}),
            ("patch", f"/api/v1/history/{run_id}", {"json": {"title": "x"}}),
            ("delete", f"/api/v1/history/{run_id}", {}),
            ("post", "/api/v1/bookmarks", {"json": {"sequence": "AC"}}),
            ("get", "/api/v1/bookmarks", {}),
            ("delete", "/api/v1/bookmarks", {"params": {"sequence": "AC"}}),
        ]
        for method, path, kwargs in protected:
            response = getattr(client, method)(path, headers=headers, **kwargs)
            assert response.status_code == 503, (method, path, response.text)
            body = response.json()
            assert body["detail"] == "Authentication is not configured"
            assert body["error_type"] == "HTTPException"
            assert "www-authenticate" not in response.headers
    finally:
        main_app.dependency_overrides.clear()


def test_auth_configured_without_db_fails_closed(monkeypatch):
    _reset_runtime_config(monkeypatch)
    private_key, public_key = generate_rsa_keypair()
    identity = SigningIdentity(private_key, public_key)
    app = build_app()
    install_verifier(app, public_key)
    service = FakePredictionService()
    manager = FakeModelManager()
    app.dependency_overrides[get_prediction_service] = lambda: service
    app.dependency_overrides[get_model_manager] = lambda: manager
    client = TestClient(app, raise_server_exceptions=False)
    run_id = str(uuid.uuid4())
    try:
        protected = [
            ("get", "/api/v1/history", {}),
            (
                "post",
                "/api/v1/history/claim",
                {
                    "json": {
                        "runs": [
                            {
                                "client_claim_id": "x",
                                "items": [
                                    {
                                        "sequence": "AC",
                                        "probability": 0.9,
                                        "prediction": 1,
                                    }
                                ],
                            }
                        ]
                    }
                },
            ),
            ("get", f"/api/v1/history/{run_id}", {}),
            ("patch", f"/api/v1/history/{run_id}", {"json": {"title": "x"}}),
            ("delete", f"/api/v1/history/{run_id}", {}),
            ("post", "/api/v1/bookmarks", {"json": {"sequence": "AC"}}),
            ("get", "/api/v1/bookmarks", {}),
            ("delete", "/api/v1/bookmarks", {"params": {"sequence": "AC"}}),
        ]
        # Auth first: no token -> 401, even though the DB is not configured.
        for method, path, kwargs in protected:
            response = getattr(client, method)(path, **kwargs)
            assert response.status_code == 401, (method, path, response.text)
            assert response.headers.get("www-authenticate") == "Bearer"
        # Valid token without DB -> 503 Database is not configured.
        headers = {"Authorization": f"Bearer {identity.token(USER_A)}"}
        for method, path, kwargs in protected:
            response = getattr(client, method)(path, headers=headers, **kwargs)
            assert response.status_code == 503, (method, path, response.text)
            assert response.json()["detail"] == "Database is not configured"

        service.calls = 0
        authed_single = client.post(
            "/api/v1/predict/single",
            json={"sequence": "AC"},
            headers=headers,
        )
        assert authed_single.status_code == 503
        assert authed_single.json()["detail"] == "Persistence unavailable"
        assert service.calls == 0

        authed_batch = client.post(
            "/api/v1/predict/batch",
            json={"sequences": ["AC"]},
            headers=headers,
        )
        assert authed_batch.status_code == 503
        assert authed_batch.json()["detail"] == "Persistence unavailable"
        assert service.calls == 0

        unsaved = client.post(
            "/api/v1/predict/single",
            json={"sequence": "AC", "save": False},
            headers=headers,
        )
        assert unsaved.status_code == 200
        assert unsaved.json()["persisted"] is False
        assert service.calls == 1

        unsaved_batch = client.post(
            "/api/v1/predict/batch",
            json={"sequences": ["AC"], "save": False},
            headers=headers,
        )
        assert unsaved_batch.status_code == 200
        assert unsaved_batch.json()["persisted"] is False

        guest = client.post("/api/v1/predict/single", json={"sequence": "AC"})
        assert guest.status_code == 200
        assert guest.json()["persisted"] is False

        expired = identity.token(USER_A, exp_delta=-timedelta(minutes=1))
        invalid = client.post(
            "/api/v1/predict/single",
            json={"sequence": "AC"},
            headers={"Authorization": f"Bearer {expired}"},
        )
        assert invalid.status_code == 401
        assert invalid.headers.get("www-authenticate") == "Bearer"
    finally:
        app.dependency_overrides.clear()


# ------------------------------------------------------------------ v2 track


def test_v2_68aa_windowed_prediction_persists_and_reads_back(env, monkeypatch):
    monkeypatch.setattr(
        request_module,
        "settings",
        SimpleNamespace(
            MODEL_VERSION="v2",
            V2_MAX_INPUT_LENGTH=200,
            SEQ_LENGTH=50,
            MAX_BATCH_SIZE=100,
        ),
    )
    assert len(AP01373) == 68
    env.service.probability = 0.6531767845153809

    single = env.client.post(
        "/api/v1/predict/single",
        json={"sequence": AP01373},
        headers=env.headers(USER_A),
    )
    assert single.status_code == 200, single.text
    body = single.json()
    assert body["persisted"] is True
    assert body["model_version"] == "v2"
    assert body["is_out_of_domain"] is True
    assert body["sequence"] == AP01373
    assert body["probability"] == pytest.approx(0.6531767845153809)
    assert body["prediction"] == 1 and body["is_aop"] is True
    assert body["confidence"] == "medium"

    detail = env.client.get(
        f"/api/v1/history/{body['run_id']}", headers=env.headers(USER_A)
    )
    assert detail.status_code == 200, detail.text
    data = detail.json()
    assert data["model_version"] == "v2"
    assert data["origin"] == "server_verified"
    item = data["items"][0]
    assert item["sequence"] == AP01373
    assert item["length"] == 68
    assert item["is_out_of_domain"] is True
    assert item["probability"] == pytest.approx(0.6531767845153809)
    assert item["prediction"] == 1
    assert item["confidence"] == "medium"

    batch = env.client.post(
        "/api/v1/predict/batch",
        json={"sequences": [AP01373], "title": "v2 68AA"},
        headers=env.headers(USER_A),
    )
    assert batch.status_code == 200, batch.text
    batch_body = batch.json()
    assert batch_body["persisted"] is True
    assert batch_body["model_version"] == "v2"
    assert batch_body["results"][0]["is_out_of_domain"] is True
    batch_items = fetch_items(batch_body["run_id"])
    assert batch_items[0]["length"] == 68
    assert fetch_run(batch_body["run_id"])["title"] == "v2 68AA"

    guest = env.client.post(
        "/api/v1/predict/single", json={"sequence": AP01373}
    )
    assert guest.status_code == 200
    assert guest.json()["persisted"] is False
    assert guest.json()["model_version"] == "v2"
    assert guest.json()["is_out_of_domain"] is True
    assert db_counts()["prediction_runs"] == 2
    assert db_counts()["prediction_items"] == 2


# --------------------------------------------------------------------- CORS


def test_cors_rejects_unknown_origin_and_allows_configured_origin():
    from app.main import app as main_app

    client = TestClient(main_app, raise_server_exceptions=False)
    evil = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers

    allowed = client.get(
        "/health", headers={"Origin": "http://localhost:3000"}
    )
    assert allowed.headers.get("access-control-allow-origin") == (
        "http://localhost:3000"
    )
    assert allowed.headers.get("access-control-allow-origin") != "*"
    assert allowed.headers.get("access-control-allow-credentials") == "true"

    preflight = client.options(
        "/api/v1/predict/single",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in preflight.headers
