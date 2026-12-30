"""Lightweight unit tests for the T01/S1 backend P0 hardening."""

from __future__ import annotations

import hashlib
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError as PydanticValidationError
from torch_geometric.data import Data

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.adapters import core_adapter as core_adapter_module
from app.adapters.core_adapter import CoreAdapter
from app.adapters.exceptions import ModelAdaptationError
from app.api.dependencies import get_model_manager, get_prediction_service
from app.api.middleware import register_exception_handlers
from app.api.v1.routes import router
from app.config import Settings
from app.core.data.dataloader import create_in_memory_loader
from app.models.request import BatchPredictionRequest, SinglePredictionRequest
from app.services import model_manager as model_manager_module
from app.services.model_manager import ModelManager
from app.utils import validators
from app.utils.exceptions import ModelLoadError, PredictionError


@pytest.fixture
def api_app():
    test_app = FastAPI()
    register_exception_handlers(test_app)
    test_app.include_router(router)
    yield test_app
    test_app.dependency_overrides.clear()


@pytest.fixture
def api_client(api_app):
    with TestClient(api_app, raise_server_exceptions=False) as client:
        yield client


def test_default_cors_origins_are_concrete(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    configured = Settings(_env_file=None)

    assert configured.CORS_ORIGINS
    assert "*" not in configured.CORS_ORIGINS


def test_production_rejects_wildcard_cors_with_credentials():
    with pytest.raises(PydanticValidationError, match="CORS_ORIGINS"):
        Settings(
            _env_file=None,
            ENVIRONMENT="production",
            CORS_ORIGINS=[" * "],
            CORS_ALLOW_CREDENTIALS=True,
        )


def test_production_accepts_concrete_cors_whitelist():
    configured = Settings(
        _env_file=None,
        ENVIRONMENT="production",
        CORS_ORIGINS=["https://app.example.com"],
        CORS_ALLOW_CREDENTIALS=True,
    )

    assert configured.CORS_ORIGINS == ["https://app.example.com"]


def test_model_sha256_is_normalized_and_validated():
    digest = "AB" * 32

    configured = Settings(_env_file=None, MODEL_SHA256=f"  {digest}  ")

    assert configured.MODEL_SHA256 == digest.lower()
    with pytest.raises(PydanticValidationError, match="MODEL_SHA256"):
        Settings(_env_file=None, MODEL_SHA256="not-a-sha")


def test_render_blueprint_does_not_allow_wildcard_cors():
    lines = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8").splitlines()
    key_index = next(
        index
        for index, line in enumerate(lines)
        if line.strip() == "- key: CORS_ORIGINS"
    )
    value_line = next(line for line in lines[key_index + 1 :] if line.strip())

    assert '"*"' not in value_line and "'*'" not in value_line


class _UnloadedModelManager:
    def is_loaded(self) -> bool:
        return False


class _LoadedModelManager:
    def is_loaded(self) -> bool:
        return True

    def get_model_path(self) -> Path:
        return Path("predict/model/best_model_Oct13.pth")

    def get_device(self) -> str:
        return "cpu"

    def get_loaded_at(self) -> str:
        return "2026-12-31T00:00:00Z"

    def get_model_sha256(self) -> str:
        return "a" * 64


def test_model_info_unloaded_returns_503(api_app, api_client):
    api_app.dependency_overrides[get_model_manager] = lambda: _UnloadedModelManager()

    response = api_client.get("/api/v1/model/info")

    assert response.status_code == 503
    assert response.json()["error_type"] == "HTTPException"


def test_model_info_loaded_includes_sha256_and_training_range(api_app, api_client):
    api_app.dependency_overrides[get_model_manager] = lambda: _LoadedModelManager()

    response = api_client.get("/api/v1/model/info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_sha256"] == "a" * 64
    assert body["train_length_range"] == [2, 30]
    assert body["is_loaded"] is True


class _RaisingPredictionService:
    def __init__(self, exc: Exception):
        self._exc = exc

    def predict_single(self, sequence):
        raise self._exc

    def predict_batch(self, sequences):
        raise self._exc


@pytest.mark.parametrize(
    ("path", "payload", "exc", "marker", "error_type"),
    [
        (
            "/api/v1/predict/single",
            {"sequence": "AC"},
            RuntimeError("SECRET_RUNTIME_MARKER"),
            "SECRET_RUNTIME_MARKER",
            "InternalServerError",
        ),
        (
            "/api/v1/predict/batch",
            {"sequences": ["AC"]},
            PredictionError("SECRET_PREDICTION_MARKER"),
            "SECRET_PREDICTION_MARKER",
            "PredictionError",
        ),
    ],
)
def test_500_does_not_leak_internal_exception(
    api_app, api_client, path, payload, exc, marker, error_type
):
    service = _RaisingPredictionService(exc)
    api_app.dependency_overrides[get_prediction_service] = lambda: service

    response = api_client.post(path, json=payload)

    assert response.status_code == 500
    assert response.json()["error_type"] == error_type
    assert marker not in response.text
    assert "Traceback" not in response.text


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/v1/predict/single", {"sequence": "AC"}),
        ("/api/v1/predict/batch", {"sequences": ["AC"]}),
    ],
)
def test_model_load_error_returns_503_without_internal_detail(
    api_app, api_client, monkeypatch, path, payload
):
    marker = "SECRET_MODEL_LOAD_DETAIL"
    secret_path = "/secret/checkpoint/path.pth"
    manager = ModelManager()

    def _raise_model_load_error():
        raise ModelLoadError(marker, secret_path)

    monkeypatch.setattr(manager, "get_model", _raise_model_load_error)
    api_app.dependency_overrides[get_model_manager] = lambda: manager

    response = api_client.post(path, json=payload)

    assert response.status_code == 503
    assert response.json()["error_type"] == "ModelLoadError"
    assert marker not in response.text
    assert secret_path not in response.text
    assert "Traceback" not in response.text


def test_model_load_error_handler_returns_generic_503_and_logs_detail(caplog):
    marker = "SECRET_INTERNAL_CHECKPOINT_DETAIL"
    probe_app = FastAPI()
    register_exception_handlers(probe_app)

    @probe_app.get("/_test/model-load-error")
    async def _raise_model_load_error():
        raise ModelLoadError(marker, "SECRET_MODEL_PATH")

    caplog.set_level(logging.ERROR, logger="app.api.middleware")
    with TestClient(probe_app, raise_server_exceptions=False) as client:
        response = client.get("/_test/model-load-error")

    assert response.status_code == 503
    body = response.json()
    assert body["error_type"] == "ModelLoadError"
    assert body["detail"] == "Model is temporarily unavailable. Please try again later."
    assert marker not in response.text
    assert "SECRET_MODEL_PATH" not in response.text
    assert marker in caplog.text


@pytest.mark.parametrize(
    ("value", "expected_valid", "expected_normalized"),
    [
        ("AC", True, "AC"),
        (" ac ", True, "AC"),
        ("A" * 50, True, "A" * 50),
        ("A", False, None),
        ("A" * 51, False, None),
        ("A X", False, None),
        ("A1", False, None),
        (" a ", False, None),
        ("", False, None),
        ("   ", False, None),
    ],
)
def test_single_validation_parity(value, expected_valid, expected_normalized):
    is_valid, _, normalized = validators.validate_sequence(value)
    assert is_valid is expected_valid
    if expected_valid:
        assert normalized == expected_normalized

    try:
        request = SinglePredictionRequest(sequence=value)
    except PydanticValidationError:
        assert not expected_valid
    else:
        assert expected_valid
        assert request.sequence == expected_normalized


@pytest.mark.parametrize(
    ("values", "expected_valid"),
    [
        (["AC"], True),
        ([" ac "], True),
        (["AC"] * 100, True),
        ([], False),
        (["AC"] * 101, False),
        (["AC", "AX"], False),
        (["AC", ""], False),
    ],
)
def test_batch_validation_parity(values, expected_valid):
    is_valid, _, normalized = validators.validate_sequences(values)
    assert is_valid is expected_valid

    try:
        request = BatchPredictionRequest(sequences=values)
    except PydanticValidationError:
        assert not expected_valid
    else:
        assert expected_valid
        assert request.sequences == normalized


def _graph(num_nodes: int, edges):
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    return Data(
        x=torch.zeros((num_nodes, 2)),
        edge_index=edge_index,
        edge_attr=torch.zeros((len(edges), 3)),
    )


def test_collate_uses_running_offset_including_zero_edge_graphs():
    items = [
        {"sequence": torch.tensor([1, 2]), "graph": _graph(2, []), "label": torch.tensor(0.0)},
        {
            "sequence": torch.tensor([1, 2]),
            "graph": _graph(3, [[0, 1], [1, 2]]),
            "label": torch.tensor(0.0),
        },
        {"sequence": torch.tensor([1, 2]), "graph": _graph(1, []), "label": torch.tensor(0.0)},
        {
            "sequence": torch.tensor([1, 2]),
            "graph": _graph(2, [[0, 1], [1, 0]]),
            "label": torch.tensor(0.0),
        },
    ]
    loader = create_in_memory_loader(["AC"] * 4, batch_size=4, seq_length=5)

    batch = loader.collate_fn(items)

    assert batch["batch"].tolist() == [0, 0, 1, 1, 1, 2, 3, 3]
    assert batch["edge_index"].tolist() == [[2, 3, 6, 7], [3, 4, 7, 6]]
    assert batch["x"].shape[0] == 8
    assert batch["edge_attr"].shape[0] == 4


class _FakeModel:
    def __init__(self, state_shapes):
        self._state_shapes = state_shapes
        self.loaded_state = None
        self.moved_to = None
        self.was_eval = False

    def state_dict(self):
        return {
            name: torch.zeros(shape)
            for name, shape in self._state_shapes.items()
        }

    def load_state_dict(self, state_dict, strict=False):
        self.loaded_state = dict(state_dict)
        missing_keys = [
            name for name in self._state_shapes if name not in state_dict
        ]
        unexpected_keys = [
            name for name in state_dict if name not in self._state_shapes
        ]
        return SimpleNamespace(
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
        )

    def to(self, device):
        self.moved_to = device
        return self

    def eval(self):
        self.was_eval = True
        return self


def _patch_adapter_settings(monkeypatch, *, environment="development", sha256=None):
    monkeypatch.setattr(
        core_adapter_module,
        "settings",
        SimpleNamespace(ENVIRONMENT=environment, MODEL_SHA256=sha256),
    )


def test_model_sha256_mismatch_fails_before_torch_load(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pth"
    model_file.write_bytes(b"not-the-expected-model")
    _patch_adapter_settings(monkeypatch, environment="development", sha256="0" * 64)

    def unexpected_load(*args, **kwargs):
        raise AssertionError("torch.load must not run after a SHA-256 mismatch")

    monkeypatch.setattr(core_adapter_module.torch, "load", unexpected_load)
    adapter = CoreAdapter()

    with pytest.raises(ModelAdaptationError, match="SHA-256 mismatch"):
        adapter.load_model(str(model_file), torch.device("cpu"))


def test_load_records_anomalies_and_loads_in_development(
    tmp_path, monkeypatch, caplog
):
    model_file = tmp_path / "model.pth"
    model_file.write_bytes(b"checkpoint-bytes")
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    _patch_adapter_settings(
        monkeypatch, environment="development", sha256=digest.upper()
    )
    fake_model = _FakeModel(
        {"matched": (1,), "shape_mismatch": (2,), "absent": (1,)}
    )
    checkpoint = {
        "model_state_dict": {
            "matched": torch.zeros(1),
            "shape_mismatch": torch.zeros(3),
            "extra": torch.zeros(1),
        },
        "val_metrics": {"f1": 0.9},
    }
    load_calls = {}

    def fake_load(path, map_location=None, **kwargs):
        load_calls["kwargs"] = kwargs
        return checkpoint

    monkeypatch.setattr(core_adapter_module.torch, "load", fake_load)
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model
    caplog.set_level(logging.WARNING, logger="app.adapters.core_adapter")

    loaded = adapter.load_model(str(model_file), torch.device("cpu"))

    assert loaded is fake_model
    assert load_calls["kwargs"].get("weights_only") is False
    assert fake_model.moved_to == torch.device("cpu")
    assert fake_model.was_eval is True
    assert set(fake_model.loaded_state) == {"matched", "extra"}
    metadata = adapter.last_load_metadata
    assert metadata["model_sha256"] == digest
    assert metadata["skipped_keys"] == ["shape_mismatch"]
    assert set(metadata["missing_keys"]) == {"shape_mismatch", "absent"}
    assert metadata["unexpected_keys"] == ["extra"]
    assert "shape_mismatch" in caplog.text
    assert "absent" in caplog.text
    assert "extra" in caplog.text


def test_production_fails_closed_on_shape_mismatch(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pth"
    model_file.write_bytes(b"checkpoint-bytes")
    _patch_adapter_settings(monkeypatch, environment="production")
    fake_model = _FakeModel({"matched": (1,), "shape_mismatch": (2,)})
    monkeypatch.setattr(
        core_adapter_module.torch,
        "load",
        lambda *args, **kwargs: {
            "model_state_dict": {
                "matched": torch.zeros(1),
                "shape_mismatch": torch.zeros(3),
            }
        },
    )
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model

    with pytest.raises(ModelAdaptationError, match="incompatible"):
        adapter.load_model(str(model_file), torch.device("cpu"))

    assert adapter.last_load_metadata["skipped_keys"] == ["shape_mismatch"]
    assert fake_model.was_eval is False
    assert fake_model.moved_to is None


def test_production_fails_closed_on_missing_keys(tmp_path, monkeypatch):
    model_file = tmp_path / "model.pth"
    model_file.write_bytes(b"checkpoint-bytes")
    _patch_adapter_settings(monkeypatch, environment="production")
    fake_model = _FakeModel({"matched": (1,), "needed": (1,)})
    monkeypatch.setattr(
        core_adapter_module.torch,
        "load",
        lambda *args, **kwargs: {
            "model_state_dict": {"matched": torch.zeros(1)}
        },
    )
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model

    with pytest.raises(ModelAdaptationError, match="incompatible"):
        adapter.load_model(str(model_file), torch.device("cpu"))

    assert adapter.last_load_metadata["missing_keys"] == ["needed"]
    assert fake_model.was_eval is False
    assert fake_model.moved_to is None


def test_predict_uses_inference_mode():
    observed = {}

    class _ProbeModel:
        def __call__(self, sequences, x, edge_index, edge_attr, batch):
            observed["inference_mode"] = torch.is_inference_mode_enabled()
            return None, None, None, None, None, torch.tensor([[0.75]])

    adapter = CoreAdapter()
    output = adapter.predict(
        _ProbeModel(),
        torch.zeros((1, 5), dtype=torch.long),
        torch.zeros((2, 2)),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, 2)),
        torch.zeros((2,), dtype=torch.long),
        torch.device("cpu"),
    )

    assert observed["inference_mode"] is True
    assert torch.allclose(output, torch.tensor([[0.75]]))


class _ReloadFakeAdapter:
    def __init__(self):
        self.calls = 0
        self.fail = False
        self.last_load_metadata = {"model_sha256": "a" * 64}

    def load_model(self, model_path, device):
        self.calls += 1
        if self.fail:
            raise RuntimeError("fake adapter failure")
        return SimpleNamespace(name="fake-model")


def _fresh_manager(monkeypatch, adapter):
    monkeypatch.setattr(model_manager_module, "get_core_adapter", lambda: adapter)
    monkeypatch.setattr(ModelManager, "_instance", None)
    return ModelManager()


def test_reload_model_does_not_deadlock(tmp_path, monkeypatch):
    model_file = tmp_path / "dummy.pth"
    model_file.write_bytes(b"x")
    fake_adapter = _ReloadFakeAdapter()
    manager = _fresh_manager(monkeypatch, fake_adapter)
    result = {}

    def _reload():
        try:
            result["model"] = manager.reload_model(str(model_file), "cpu")
        except BaseException as exc:  # pragma: no cover - failure diagnostic
            result["error"] = exc

    thread = threading.Thread(target=_reload, daemon=True)
    thread.start()
    thread.join(2.0)

    assert not thread.is_alive(), "reload_model deadlocked"
    assert "error" not in result
    assert manager.is_loaded()
    assert manager.get_model() is result["model"]
    assert manager.get_model_sha256() == "a" * 64
    assert fake_adapter.calls == 1


def test_reload_failure_clears_loaded_state(tmp_path, monkeypatch):
    model_file = tmp_path / "dummy.pth"
    model_file.write_bytes(b"x")
    fake_adapter = _ReloadFakeAdapter()
    manager = _fresh_manager(monkeypatch, fake_adapter)
    manager.reload_model(str(model_file), "cpu")
    fake_adapter.fail = True

    with pytest.raises(ModelLoadError):
        manager.reload_model(str(model_file), "cpu")

    assert not manager.is_loaded()
    assert manager.get_loaded_at() is None
    assert manager.get_model_sha256() is None
    assert manager.get_device() is None


def test_docker_cmd_runs_uvicorn_directly():
    content = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    cmd_lines = [
        line.strip()
        for line in content.splitlines()
        if line.startswith("CMD ")
    ]

    assert len(cmd_lines) == 1
    assert "/opt/conda/envs/app/bin/uvicorn" in cmd_lines[0]
    assert "${PORT:-8000}" in cmd_lines[0]
    assert "conda run" not in cmd_lines[0]


def test_dev_requirements_are_separate_from_production():
    dev_requirements = (REPO_ROOT / "requirements-dev.txt").read_text(
        encoding="utf-8"
    ).lower()
    production_requirements = (REPO_ROOT / "requirements.txt").read_text(
        encoding="utf-8"
    ).lower()

    assert "pytest" in dev_requirements
    assert "httpx" in dev_requirements
    assert "pytest" not in production_requirements
    assert "httpx" not in production_requirements
