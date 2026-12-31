"""Dual-track v1/v2 contract tests for T01b."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError as PydanticValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.adapters import core_adapter as core_adapter_module
from app.adapters.core_adapter import CoreAdapter, resolve_model_spec
from app.adapters.exceptions import ModelAdaptationError
from app.api.dependencies import get_model_manager, get_prediction_service
from app.api.middleware import register_exception_handlers
from app.api.v1.routes import router
from app.config import Settings
from app.core.data import v2_encoding as enc
from app.models import request as request_module
from app.models.request import BatchPredictionRequest, SinglePredictionRequest
from app.models.response import PredictionResult, SinglePredictionResponse

EXPECTED_V2_SHA = "60b634ff7a81784e5a668ce2194cd3aaaeffe267d93963d428d309bc0b360b28"
AP01373 = "AELRCMCIKTTSGIHPKNIQSLEVIGKGTHCNQVEVIATLKDGRKICLDPDAPRIKKIVQKKLAGDES"
EXPECTED_AP01373_PROB = 0.6531767845153809
PROBE = Path(__file__).with_name("dual_track_prod_probe.py")


@pytest.fixture
def api_app():
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(router)
    yield app
    app.dependency_overrides.clear()


def _write_model(tmp_path: Path, name: str = "model.bin") -> tuple[Path, str]:
    path = tmp_path / name
    payload = b"dual-track-model-bytes"
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def _settings(**overrides) -> SimpleNamespace:
    values = {
        "ENVIRONMENT": "development",
        "MODEL_VERSION": "v2",
        "MODEL_SHA256": None,
        "V2_MODEL_SHA256": None,
        "V2_GRAPH_MODE": "free_aa",
        "V2_MAX_INPUT_LENGTH": 200,
        "SEQ_LENGTH": 50,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_core_settings(monkeypatch, **overrides):
    monkeypatch.setattr(core_adapter_module, "settings", _settings(**overrides))


class _StrictFakeModel:
    def __init__(self, state_shapes):
        self._state_shapes = dict(state_shapes)
        self.loaded_state = None
        self.strict = None
        self.moved_to = None
        self.was_eval = False

    def state_dict(self):
        return {name: torch.zeros(shape) for name, shape in self._state_shapes.items()}

    def load_state_dict(self, state_dict, strict=False):
        self.loaded_state = dict(state_dict)
        self.strict = strict
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    def to(self, device):
        self.moved_to = device
        return self

    def eval(self):
        self.was_eval = True
        return self


def _fake_load(payload, calls: dict | None = None):
    def _load(path, map_location=None, **kwargs):
        if calls is not None:
            calls.update({"map_location": map_location, **kwargs})
        return payload

    return _load


def _production_v2_env():
    env = os.environ.copy()
    for key in (
        "V2_MODEL_PATH",
        "V2_GRAPH_MODE",
        "V2_MAX_INPUT_LENGTH",
        "MODEL_SHA256",
    ):
        env.pop(key, None)
    env.update(
        {
            "ENVIRONMENT": "production",
            "MODEL_VERSION": "v2",
            "V2_MODEL_SHA256": EXPECTED_V2_SHA,
        }
    )
    return env


def test_config_defaults_keep_v1_track(monkeypatch):
    for key in ("MODEL_VERSION", "V2_MODEL_SHA256", "V2_MODEL_PATH", "V2_GRAPH_MODE", "V2_MAX_INPUT_LENGTH"):
        monkeypatch.delenv(key, raising=False)

    configured = Settings(_env_file=None)

    assert configured.MODEL_VERSION == "v1"
    assert configured.SEQ_LENGTH == 50
    assert configured.V2_MODEL_PATH == "reproduce/v2/artifacts/v2_default_state_dict.pt"
    assert configured.V2_MODEL_SHA256 is None
    assert configured.V2_GRAPH_MODE == "free_aa"
    assert configured.V2_MAX_INPUT_LENGTH == 200
    assert configured.get_max_input_length() == 50


def test_config_v2_sha_is_normalized_and_validated():
    digest = "AB" * 32
    configured = Settings(
        _env_file=None,
        MODEL_VERSION="v2",
        V2_MODEL_SHA256=f"  {digest}  ",
        V2_GRAPH_MODE="peptide_bond",
        V2_MAX_INPUT_LENGTH=120,
    )

    assert configured.V2_MODEL_SHA256 == digest.lower()
    assert configured.V2_GRAPH_MODE == "peptide_bond"
    assert configured.get_max_input_length() == 120
    assert configured.get_model_path().as_posix().endswith(
        "/reproduce/v2/artifacts/v2_default_state_dict.pt"
    )

    with pytest.raises(PydanticValidationError, match="V2_MODEL_SHA256"):
        Settings(_env_file=None, V2_MODEL_SHA256="not-a-sha")


def test_v2_encoder_has_no_v1_or_reproduce_imports():
    tree = ast.parse(
        (REPO_ROOT / "app/core/data/v2_encoding.py").read_text(encoding="utf-8")
    )
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(
        name.startswith(("predict", "reproduce")) for name in imported
    ), imported


def test_v2_encoder_alanine_is_not_padding():
    assert enc.PAD_IDX == 0
    assert enc.AA_TO_INDEX["A"] == 1
    assert set(enc.AA_TO_INDEX.values()) == set(range(1, 21))
    assert enc.encode_sequence("A", seq_length=5) == [1, 0, 0, 0, 0]


def test_v2_encoder_isoleucine_and_leucine_are_distinct():
    assert enc.AA_TO_SMILES["I"] == "CCC(C)C(N)C(=O)O"
    assert enc.sequence_smiles("I") != enc.sequence_smiles("L")

    graph_i = enc.sequence_to_graph("I")
    graph_l = enc.sequence_to_graph("L")
    assert graph_i.x.shape == graph_l.x.shape
    assert not (
        torch.equal(graph_i.x, graph_l.x)
        and torch.equal(graph_i.edge_index, graph_l.edge_index)
    )


def test_v2_encoder_graph_modes_switch():
    free_graph = enc.sequence_to_graph("AC", "free_aa")
    peptide_graph = enc.sequence_to_graph("AC", "peptide_bond")

    assert enc.sequence_smiles("AC", "free_aa") != enc.sequence_smiles(
        "AC", "peptide_bond"
    )
    assert free_graph.x.shape[0] > peptide_graph.x.shape[0]
    with pytest.raises(ValueError, match="unknown SMILES mode"):
        enc.sequence_smiles("AC", "unsupported")


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        (49, [(0, 49)]),
        (50, [(0, 50)]),
        (51, [(0, 50), (1, 51)]),
        (53, [(0, 50), (3, 53)]),
        (68, [(0, 50), (18, 68)]),
        (100, [(0, 50), (25, 75), (50, 100)]),
    ],
)
def test_v2_window_spans_include_end_anchored_window(length, expected):
    assert enc.window_spans("a" * length) == expected


@pytest.mark.parametrize("length", [49, 50, 51, 53, 68, 100])
def test_v2_sliding_windows_match_spans_and_reference(length):
    from reproduce.v2.encoding import (
        sliding_windows as reference_sliding_windows,
        window_spans as reference_window_spans,
    )

    sequence = ("acdefghiklmnpqrstvwy" * 5)[:length]
    normalized = sequence.upper()
    spans = enc.window_spans(sequence)

    assert spans == reference_window_spans(sequence)
    expected = [normalized[start:end] for start, end in spans]
    assert enc.sliding_windows(sequence) == expected
    assert enc.sliding_windows(sequence) == reference_sliding_windows(sequence)


def test_v2_sliding_windows_validate_like_window_spans():
    with pytest.raises(ValueError, match="window and stride must be positive"):
        enc.sliding_windows("ACDEFG", window=0)
    with pytest.raises(ValueError, match="window and stride must be positive"):
        enc.sliding_windows("ACDEFG", stride=0)
    with pytest.raises(ValueError, match="sequence must not be empty"):
        enc.sliding_windows("   ")
    with pytest.raises(ValueError, match="non-standard amino acids"):
        enc.sliding_windows("ACX")


def test_v2_encoder_never_silently_truncates():
    with pytest.raises(ValueError, match="exceeds seq_length"):
        enc.encode_sequence("A" * 51, seq_length=50)


def test_model_spec_dispatch_is_explicit():
    assert resolve_model_spec(_settings(MODEL_VERSION="v1")).version == "v1"
    v2_spec = resolve_model_spec(
        _settings(MODEL_VERSION="v2", V2_GRAPH_MODE="peptide_bond")
    )
    assert v2_spec.version == "v2"
    assert v2_spec.encoding_version == "v2"
    assert v2_spec.graph_mode == "peptide_bond"
    assert v2_spec.strict_load is True

    with pytest.raises(ModelAdaptationError, match="Unsupported MODEL_VERSION"):
        resolve_model_spec(_settings(MODEL_VERSION="v9"))


def test_v2_load_uses_weights_only_strict_and_metadata(tmp_path, monkeypatch):
    model_file, digest = _write_model(tmp_path, "neutral_name.bin")
    _patch_core_settings(
        monkeypatch,
        MODEL_VERSION="v2",
        V2_MODEL_SHA256=f"  {digest.upper()}  ",
    )
    state_dict = {"a": torch.zeros(2), "b": torch.zeros(1)}
    calls = {}
    monkeypatch.setattr(
        core_adapter_module.torch, "load", _fake_load(state_dict, calls)
    )
    fake_model = _StrictFakeModel({"a": (2,), "b": (1,)})
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model

    loaded = adapter.load_model(str(model_file), torch.device("cpu"))

    assert loaded is fake_model
    assert calls["weights_only"] is True
    assert calls["map_location"] == torch.device("cpu")
    assert fake_model.strict is True
    assert fake_model.moved_to == torch.device("cpu")
    assert fake_model.was_eval is True
    assert adapter.last_load_metadata == {
        "model_version": "v2",
        "model_sha256": digest,
        "encoding_version": "v2",
        "graph_mode": "free_aa",
        "strict_load": True,
        "skipped_keys": [],
        "missing_keys": [],
        "unexpected_keys": [],
    }
    assert adapter.aa_to_int("A") == [1]


def test_v2_graph_mode_is_bound_into_metadata_and_encoding(tmp_path, monkeypatch):
    model_file, digest = _write_model(tmp_path)
    _patch_core_settings(
        monkeypatch,
        MODEL_VERSION="v2",
        V2_MODEL_SHA256=digest,
        V2_GRAPH_MODE="peptide_bond",
    )
    state_dict = {"a": torch.zeros(2), "b": torch.zeros(1)}
    monkeypatch.setattr(
        core_adapter_module.torch, "load", _fake_load(state_dict)
    )
    fake_model = _StrictFakeModel({"a": (2,), "b": (1,)})
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model

    adapter.load_model(str(model_file), torch.device("cpu"))

    assert adapter.last_load_metadata["graph_mode"] == "peptide_bond"
    assert adapter.aa_to_smiles("AC") == enc.sequence_smiles(
        "AC", "peptide_bond"
    )


def test_v2_real_artifact_loads_with_strict_production_cpu(tmp_path, monkeypatch):
    source_artifact = (
        REPO_ROOT / "reproduce/v2/artifacts/v2_default_state_dict.pt"
    )
    assert source_artifact.is_file(), source_artifact
    artifact = tmp_path / "neutral_model.bin"
    shutil.copyfile(source_artifact, artifact)
    assert artifact.name == "neutral_model.bin"
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == EXPECTED_V2_SHA
    _patch_core_settings(
        monkeypatch,
        ENVIRONMENT="production",
        MODEL_VERSION="v2",
        V2_MODEL_SHA256=EXPECTED_V2_SHA,
    )
    real_torch_load = core_adapter_module.torch.load
    torch_load_calls = {}

    def _spy_torch_load(path, map_location=None, **kwargs):
        torch_load_calls.update({"map_location": map_location, **kwargs})
        return real_torch_load(path, map_location=map_location, **kwargs)

    monkeypatch.setattr(
        core_adapter_module.torch, "load", _spy_torch_load
    )
    state_load_calls = {}
    real_load_state_dict = core_adapter_module.CombinedModel.load_state_dict

    def _spy_load_state_dict(self, state_dict, strict=True, *args, **kwargs):
        state_load_calls["strict"] = strict
        return real_load_state_dict(
            self, state_dict, strict=strict, *args, **kwargs
        )

    monkeypatch.setattr(
        core_adapter_module.CombinedModel,
        "load_state_dict",
        _spy_load_state_dict,
    )
    adapter = CoreAdapter()
    model = adapter.load_model(str(artifact), torch.device("cpu"))

    assert isinstance(model, torch.nn.Module)
    assert torch_load_calls["weights_only"] is True
    assert torch_load_calls["map_location"] == torch.device("cpu")
    assert state_load_calls["strict"] is True
    metadata = adapter.last_load_metadata
    assert metadata["model_version"] == "v2"
    assert metadata["model_sha256"] == EXPECTED_V2_SHA
    assert metadata["encoding_version"] == "v2"
    assert metadata["graph_mode"] == "free_aa"
    assert metadata["strict_load"] is True
    assert metadata["skipped_keys"] == []
    assert metadata["missing_keys"] == []
    assert metadata["unexpected_keys"] == []
    assert adapter.aa_to_int("A") == [1]


def test_v1_load_uses_explicit_config_not_v2_filename(tmp_path, monkeypatch):
    model_file, digest = _write_model(tmp_path, "v2_default_state_dict.pt")
    _patch_core_settings(
        monkeypatch,
        MODEL_VERSION="v1",
        MODEL_SHA256=digest,
        V2_MODEL_SHA256=None,
    )
    payload = {
        "model_state_dict": {"a": torch.zeros(2), "b": torch.zeros(1)},
        "val_metrics": {"f1": 0.9},
    }
    calls = {}
    monkeypatch.setattr(
        core_adapter_module.torch, "load", _fake_load(payload, calls)
    )
    fake_model = _StrictFakeModel({"a": (2,), "b": (1,)})
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model

    adapter.load_model(str(model_file), torch.device("cpu"))

    assert calls["weights_only"] is False
    assert adapter.last_load_metadata["model_version"] == "v1"
    assert adapter.last_load_metadata["encoding_version"] == "v1"
    assert adapter.last_load_metadata["strict_load"] is False
    assert adapter.last_load_metadata["graph_mode"] == "free_aa"
    assert adapter.last_load_metadata["skipped_keys"] == []
    assert adapter.last_load_metadata["missing_keys"] == []
    assert adapter.last_load_metadata["unexpected_keys"] == []
    assert adapter.aa_to_int("A") == [0]


def test_loaded_track_controls_encoding_after_settings_change(tmp_path, monkeypatch):
    model_file, digest = _write_model(tmp_path)
    _patch_core_settings(
        monkeypatch, MODEL_VERSION="v1", MODEL_SHA256=digest
    )
    payload = {"model_state_dict": {"a": torch.zeros(2), "b": torch.zeros(1)}}
    monkeypatch.setattr(
        core_adapter_module.torch, "load", _fake_load(payload)
    )
    fake_model = _StrictFakeModel({"a": (2,), "b": (1,)})
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model
    adapter.load_model(str(model_file), torch.device("cpu"))

    monkeypatch.setattr(
        core_adapter_module, "settings", _settings(MODEL_VERSION="v2")
    )

    assert adapter.get_active_spec().version == "v1"
    assert adapter.aa_to_int("A") == [0]
    assert CoreAdapter().aa_to_int("A") == [1]


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("environment", ["development", "production"])
def test_sha256_mismatch_fails_before_torch_load(
    tmp_path, monkeypatch, version, environment
):
    model_file, _ = _write_model(tmp_path)
    overrides = {
        "ENVIRONMENT": environment,
        "MODEL_VERSION": version,
        "MODEL_SHA256": "0" * 64 if version == "v1" else None,
        "V2_MODEL_SHA256": "0" * 64 if version == "v2" else None,
    }
    _patch_core_settings(monkeypatch, **overrides)

    def _unexpected_load(*args, **kwargs):
        raise AssertionError("torch.load must not run after a SHA-256 mismatch")

    monkeypatch.setattr(core_adapter_module.torch, "load", _unexpected_load)
    adapter = CoreAdapter()

    with pytest.raises(ModelAdaptationError, match="SHA-256 mismatch"):
        adapter.load_model(str(model_file), torch.device("cpu"))


def test_v2_production_requires_sha_before_torch_load(tmp_path, monkeypatch):
    model_file, _ = _write_model(tmp_path)
    _patch_core_settings(
        monkeypatch,
        ENVIRONMENT="production",
        MODEL_VERSION="v2",
        V2_MODEL_SHA256=None,
    )

    def _unexpected_load(*args, **kwargs):
        raise AssertionError("torch.load must not run without a required v2 pin")

    monkeypatch.setattr(core_adapter_module.torch, "load", _unexpected_load)
    adapter = CoreAdapter()

    with pytest.raises(ModelAdaptationError, match="V2_MODEL_SHA256"):
        adapter.load_model(str(model_file), torch.device("cpu"))


@pytest.mark.parametrize("environment", ["development", "production"])
@pytest.mark.parametrize("anomaly", ["missing", "unexpected", "shape"])
def test_v2_key_and_shape_anomalies_fail_closed_in_all_envs(
    tmp_path, monkeypatch, environment, anomaly
):
    model_file, digest = _write_model(tmp_path)
    _patch_core_settings(
        monkeypatch,
        ENVIRONMENT=environment,
        MODEL_VERSION="v2",
        V2_MODEL_SHA256=digest,
    )
    if anomaly == "missing":
        state_dict = {"a": torch.zeros(2)}
    elif anomaly == "unexpected":
        state_dict = {
            "a": torch.zeros(2),
            "b": torch.zeros(1),
            "c": torch.zeros(1),
        }
    else:
        state_dict = {"a": torch.zeros(3), "b": torch.zeros(1)}

    monkeypatch.setattr(
        core_adapter_module.torch, "load", _fake_load(state_dict)
    )
    fake_model = _StrictFakeModel({"a": (2,), "b": (1,)})
    adapter = CoreAdapter()
    adapter._model_class = lambda: fake_model

    with pytest.raises(ModelAdaptationError, match="incompatible"):
        adapter.load_model(str(model_file), torch.device("cpu"))

    assert fake_model.loaded_state is None
    assert fake_model.moved_to is None
    assert fake_model.was_eval is False
    metadata = adapter.last_load_metadata
    assert metadata["model_version"] == "v2"
    if anomaly == "missing":
        assert metadata["missing_keys"] == ["b"]
    elif anomaly == "unexpected":
        assert metadata["unexpected_keys"] == ["c"]
    else:
        assert metadata["skipped_keys"] == ["a"]


def test_processors_use_active_track_encoding(monkeypatch):
    from app.core.data import processors

    monkeypatch.setattr(
        core_adapter_module, "settings", _settings(MODEL_VERSION="v1")
    )
    v1_tensor, _ = processors.process_sequence("A", 50)
    assert v1_tensor[0].item() == 0

    monkeypatch.setattr(
        core_adapter_module, "settings", _settings(MODEL_VERSION="v2")
    )
    v2_tensor, v2_graph = processors.process_sequence("A", 50)
    assert v2_tensor[0].item() == 1
    assert v2_graph.x.shape[0] > 0


def test_request_validators_follow_active_track_limit(monkeypatch):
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

    SinglePredictionRequest(sequence=AP01373)
    BatchPredictionRequest(sequences=[AP01373, "ac"])
    with pytest.raises(PydanticValidationError):
        SinglePredictionRequest(sequence="A" * 201)
    with pytest.raises(PydanticValidationError):
        BatchPredictionRequest(sequences=["A" * 201])

    monkeypatch.setattr(
        request_module,
        "settings",
        SimpleNamespace(
            MODEL_VERSION="v1", SEQ_LENGTH=50, MAX_BATCH_SIZE=100
        ),
    )
    with pytest.raises(PydanticValidationError):
        SinglePredictionRequest(sequence=AP01373)


def test_v2_single_ap01373_infers_both_windows_and_takes_max(monkeypatch):
    from app.services.predictor import PredictionService

    manager = SimpleNamespace(
        get_model_version=lambda: "v2",
        get_max_input_length=lambda: 200,
        get_model=lambda: object(),
        get_device=lambda: torch.device("cpu"),
    )
    service = PredictionService(model_manager=manager)
    observed = {}

    def fake_infer(windows, model, device):
        observed["windows"] = list(windows)
        return [0.302331805229187, 0.6531767845153809]

    monkeypatch.setattr(service, "_infer_window_probabilities", fake_infer)
    result = service.predict_single(AP01373)

    assert observed["windows"] == [AP01373[:50], AP01373[18:68]]
    assert result["sequence"] == AP01373
    assert result["probability"] == pytest.approx(
        max([0.302331805229187, 0.6531767845153809]), abs=1e-12
    )
    assert result["prediction"] == 1
    assert result["is_aop"] is True
    assert result["model_version"] == "v2"


def test_v1_api_still_rejects_more_than_50(api_app, monkeypatch):
    monkeypatch.setattr(
        request_module,
        "settings",
        SimpleNamespace(
            MODEL_VERSION="v1", SEQ_LENGTH=50, MAX_BATCH_SIZE=100
        ),
    )
    with TestClient(api_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/predict/single", json={"sequence": "A" * 51}
        )
    assert response.status_code == 422


class _V2LoadedManager:
    def is_loaded(self):
        return True

    def get_model_path(self):
        return Path("reproduce/v2/artifacts/v2_default_state_dict.pt")

    def get_device(self):
        return "cpu"

    def get_loaded_at(self):
        return "2026-12-31T00:00:00Z"

    def get_model_sha256(self):
        return EXPECTED_V2_SHA

    def get_model_version(self):
        return "v2"

    def get_encoding_version(self):
        return "v2"

    def get_graph_mode(self):
        return "free_aa"

    def get_max_input_length(self):
        return 200

    def get_seq_length(self):
        return 50


class _ProvenanceService:
    def predict_single(self, sequence):
        return {
            "sequence": sequence.upper(),
            "prediction": 1,
            "probability": 0.9,
            "confidence": "high",
            "is_aop": True,
            "model_version": "v2",
        }

    def predict_batch(self, sequences):
        return {
            "total": len(sequences),
            "results": [
                {
                    "sequence": sequence.upper(),
                    "prediction": 1,
                    "probability": 0.9,
                    "confidence": "high",
                    "is_aop": True,
                    "model_version": "v2",
                }
                for sequence in sequences
            ],
            "processing_time_seconds": 0.01,
            "model_version": "v2",
        }


def test_model_info_reports_v2_provenance(api_app):
    api_app.dependency_overrides[get_model_manager] = lambda: _V2LoadedManager()
    with TestClient(api_app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/model/info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "v2"
    assert body["model_sha256"] == EXPECTED_V2_SHA
    assert body["encoding_version"] == "v2"
    assert body["max_input_length"] == 200
    assert body["graph_mode"] == "free_aa"
    assert body["seq_length"] == 50
    assert body["is_loaded"] is True


def test_single_and_batch_responses_carry_model_version(api_app):
    api_app.dependency_overrides[get_prediction_service] = lambda: _ProvenanceService()
    with TestClient(api_app, raise_server_exceptions=False) as client:
        single = client.post(
            "/api/v1/predict/single", json={"sequence": "ac"}
        )
        batch = client.post(
            "/api/v1/predict/batch", json={"sequences": ["ac", "MKLL"]}
        )

    assert single.status_code == 200
    assert single.json()["model_version"] == "v2"
    assert batch.status_code == 200
    assert batch.json()["model_version"] == "v2"
    assert all(
        item["model_version"] == "v2" for item in batch.json()["results"]
    )


def test_prediction_response_models_require_model_version():
    base = {
        "sequence": "AC",
        "prediction": 1,
        "probability": 0.9,
        "confidence": "high",
        "is_aop": True,
    }

    with pytest.raises(PydanticValidationError):
        PredictionResult(**base)
    with pytest.raises(PydanticValidationError):
        SinglePredictionResponse(**base)

    assert PredictionResult(**base, model_version="v2").model_version == "v2"
    assert (
        SinglePredictionResponse(**base, model_version="v2").model_version
        == "v2"
    )


def test_production_v2_real_artifact_end_to_end():
    process = subprocess.run(
        [sys.executable, str(PROBE)],
        cwd=str(REPO_ROOT),
        env=_production_v2_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert process.returncode == 0, (
        f"probe failed (exit {process.returncode})\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    lines = [
        line
        for line in process.stdout.splitlines()
        if line.startswith("T01B_PROBE_JSON=")
    ]
    assert lines, process.stdout
    payload = json.loads(lines[-1].split("=", 1)[1])
    assert payload["model_version"] == "v2"
    assert payload["model_sha256"] == EXPECTED_V2_SHA
    assert payload["single_ap01373_probability"] == pytest.approx(
        EXPECTED_AP01373_PROB, abs=1e-5
    )
    assert payload["batch_total"] == 3
    assert payload["too_long_status"] == 422


def test_production_v2_api_accepts_51_and_200_aa():
    script = "\n".join(
        [
            "import json",
            "from fastapi.testclient import TestClient",
            "from app.main import app",
            "pattern = 'acdefghiklmnpqrstvwy' * 10",
            "out = {}",
            "with TestClient(app) as client:",
            "    for length in (51, 200):",
            "        seq = pattern[:length]",
            "        resp = client.post('/api/v1/predict/single', json={'sequence': seq})",
            "        assert resp.status_code == 200, (length, resp.status_code, resp.text)",
            "        body = resp.json()",
            "        assert body['sequence'] == seq.upper(), body",
            "        assert len(body['sequence']) == length, body",
            "        assert body['model_version'] == 'v2', body",
            "        out[str(length)] = {'status': resp.status_code, 'length': len(body['sequence'])}",
            "print('T01B_51_200_JSON=' + json.dumps(out, sort_keys=True))",
        ]
    )
    process = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=_production_v2_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert process.returncode == 0, (
        f"51/200 probe failed (exit {process.returncode})\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    lines = [
        line
        for line in process.stdout.splitlines()
        if line.startswith("T01B_51_200_JSON=")
    ]
    assert lines, process.stdout
    payload = json.loads(lines[-1].split("=", 1)[1])
    assert payload["51"]["status"] == 200
    assert payload["51"]["length"] == 51
    assert payload["200"]["status"] == 200
    assert payload["200"]["length"] == 200


def test_dockerfile_has_safe_optional_v2_download():
    content = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")

    assert 'ARG V2_MODEL_URL=""' in content
    assert 'ARG V2_MODEL_SHA256=""' in content
    assert 'if [ -n "${V2_MODEL_URL}" ]' in content
    assert "sha256sum -c -" in content
    assert "/app/reproduce/v2/artifacts/v2_default_state_dict.pt" in content
    assert "exit 1" in content
    download_block = content.split('ARG V2_MODEL_URL=""', 1)[1].split(
        "# Set permissions", 1
    )[0]
    assert "http://" not in download_block and "https://" not in download_block
    assert "COPY reproduce" not in content
