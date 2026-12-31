#!/usr/bin/env python3
"""Production-environment acceptance probe for the T01b v2 track.

Run with ENVIRONMENT=production, MODEL_VERSION=v2 and the pinned
V2_MODEL_SHA256. It uses the real FastAPI app and local v2 artifact.
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_SHA = "60b634ff7a81784e5a668ce2194cd3aaaeffe267d93963d428d309bc0b360b28"
AP01373 = "AELRCMCIKTTSGIHPKNIQSLEVIGKGTHCNQVEVIATLKDGRKICLDPDAPRIKKIVQKKLAGDES"
EXPECTED_AP_PROB = 0.6531767845153809
MARKER = "T01B_PROBE_JSON="


def _expect(response, status=200):
    if response.status_code != status:
        raise AssertionError(
            f"{response.request.method} {response.request.url.path}: "
            f"expected HTTP {status}, got {response.status_code}: {response.text}"
        )
    return response.json()


def main() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        health = _expect(client.get("/health"))
        assert health["status"] == "healthy", health
        assert health["model_loaded"] is True, health
        assert health["environment"] == "production", health

        info = _expect(client.get("/api/v1/model/info"))
        assert info["model_version"] == "v2", info
        assert info["model_sha256"] == EXPECTED_SHA, info
        assert info["encoding_version"] == "v2", info
        assert info["max_input_length"] == 200, info
        assert info["graph_mode"] == "free_aa", info
        assert info["seq_length"] == 50, info
        assert info["is_loaded"] is True, info
        assert info["model_path"].replace("\\", "/").endswith(
            "reproduce/v2/artifacts/v2_default_state_dict.pt"
        ), info

        lower_single = _expect(
            client.post("/api/v1/predict/single", json={"sequence": "ac"})
        )
        assert lower_single["sequence"] == "AC", lower_single
        assert lower_single["model_version"] == "v2", lower_single
        assert 0.0 <= lower_single["probability"] <= 1.0, lower_single

        short_peptide = "MKLLVVVFCLVLAAP"
        short_single = _expect(
            client.post(
                "/api/v1/predict/single", json={"sequence": short_peptide}
            )
        )
        assert short_single["sequence"] == short_peptide, short_single
        assert short_single["model_version"] == "v2", short_single

        long_single = _expect(
            client.post("/api/v1/predict/single", json={"sequence": AP01373})
        )
        assert long_single["sequence"] == AP01373, long_single
        assert len(long_single["sequence"]) == 68, long_single
        assert long_single["model_version"] == "v2", long_single
        assert abs(long_single["probability"] - EXPECTED_AP_PROB) <= 1e-5, long_single
        assert long_single["prediction"] == 1 and long_single["is_aop"] is True, long_single

        batch = _expect(
            client.post(
                "/api/v1/predict/batch",
                json={"sequences": ["ac", AP01373, short_peptide]},
            )
        )
        assert batch["total"] == 3, batch
        assert batch["model_version"] == "v2", batch
        assert [item["sequence"] for item in batch["results"]] == [
            "AC",
            AP01373,
            short_peptide,
        ], batch
        assert all(
            item["model_version"] == "v2" for item in batch["results"]
        ), batch
        assert abs(batch["results"][0]["probability"] - lower_single["probability"]) <= 1e-5, batch
        assert abs(batch["results"][1]["probability"] - long_single["probability"]) <= 1e-5, batch
        assert abs(batch["results"][2]["probability"] - short_single["probability"]) <= 1e-5, batch

        too_long = client.post(
            "/api/v1/predict/single", json={"sequence": "A" * 201}
        )
        assert too_long.status_code == 422, too_long.text

    print(
        MARKER
        + json.dumps(
            {
                "health_status": health["status"],
                "model_version": info["model_version"],
                "model_sha256": info["model_sha256"],
                "encoding_version": info["encoding_version"],
                "max_input_length": info["max_input_length"],
                "graph_mode": info["graph_mode"],
                "single_lowercase_status": 200,
                "single_lowercase_sequence": lower_single["sequence"],
                "single_ap01373_probability": long_single["probability"],
                "batch_total": batch["total"],
                "too_long_status": too_long.status_code,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
