"""Shared helpers for the T04 auth/history/alembic tests (not a test module).

Local Postgres is used for DB-backed tests; the default scratch database is
``multi_aop_t04_test`` and can be overridden with ``T04_TEST_DATABASE_URL``.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import jwt as pyjwt
import psycopg
from cryptography.hazmat.primitives.asymmetric import rsa
from psycopg.rows import dict_row

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DB_URL = os.environ.get(
    "T04_TEST_DATABASE_URL",
    "postgresql+psycopg://chonwai@localhost:5432/multi_aop_t04_test",
)
ISSUER = "https://t04-test.supabase.co/auth/v1"
AUDIENCE = "authenticated"
KID = "t04-test-key"
USER_A = uuid.UUID("11111111-1111-4111-8111-111111111111")
USER_B = uuid.UUID("22222222-2222-4222-8222-222222222222")


def psycopg_dsn(url: str = DB_URL) -> str:
    """Convert a SQLAlchemy URL into a plain libpq DSN for test inspection."""
    return url.replace("postgresql+psycopg://", "postgresql://")


def maintenance_dsn() -> str:
    return psycopg_dsn(DB_URL).rsplit("/", 1)[0] + "/postgres"


def temp_db_url(name: str) -> str:
    return DB_URL.rsplit("/", 1)[0] + "/" + name


def connect_db(url: str = DB_URL):
    return psycopg.connect(
        psycopg_dsn(url), row_factory=dict_row, autocommit=True
    )


def generate_rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


@dataclass
class SigningIdentity:
    """Test signing keypair with helper token creation."""

    private_key: Any
    public_key: Any
    kid: str = KID

    def token(self, sub=None, **overrides) -> str:
        return make_token(self.private_key, sub, kid=self.kid, **overrides)


def make_token(
    private_key,
    sub=None,
    *,
    iss: Optional[str] = ISSUER,
    aud: Optional[str] = AUDIENCE,
    exp_delta: timedelta = timedelta(minutes=10),
    include_exp: bool = True,
    include_iss: bool = True,
    include_aud: bool = True,
    include_sub: bool = True,
    kid: Optional[str] = KID,
    algorithm: str = "RS256",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "iat": now,
        "email": "tester@example.com",
        "role": "authenticated",
    }
    if include_exp:
        payload["exp"] = now + exp_delta
    if include_iss and iss is not None:
        payload["iss"] = iss
    if include_aud and aud is not None:
        payload["aud"] = aud
    if include_sub:
        payload["sub"] = str(sub if sub is not None else uuid.uuid4())
    if extra:
        payload.update(extra)
    headers = {"kid": kid} if kid else None
    return pyjwt.encode(
        payload, private_key, algorithm=algorithm, headers=headers
    )


def alg_none_token(sub=USER_A) -> str:
    header = {"alg": "none", "typ": "JWT", "kid": KID}
    payload = {
        "sub": str(sub),
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": int(
            (datetime.now(timezone.utc) + timedelta(minutes=5)).timestamp()
        ),
    }
    return (
        f"{b64url(json.dumps(header).encode('utf-8'))}."
        f"{b64url(json.dumps(payload).encode('utf-8'))}."
    )


def rsa_jwk(public_key, kid: str = KID) -> Dict[str, Any]:
    jwk = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(public_key))
    jwk.update({"kid": kid, "use": "sig", "alg": "RS256"})
    return jwk


@dataclass
class _SigningKey:
    key: Any


class FakeJwkClient:
    """Injectable JWKS client returning a fixed public key."""

    def __init__(self, public_key: Any) -> None:
        self.public_key = public_key
        self.calls = 0

    def get_signing_key_from_jwt(self, token: str):
        self.calls += 1
        return _SigningKey(self.public_key)


def build_app():
    from fastapi import FastAPI

    from app.api.middleware import register_exception_handlers
    from app.api.v1.routes import router

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(router)
    return app


def install_verifier(
    app,
    public_key,
    *,
    issuer: str = ISSUER,
    audience: str = AUDIENCE,
):
    from app.auth.dependencies import get_jwt_verifier
    from app.auth.jwt import JwtVerifier

    fake_client = FakeJwkClient(public_key)
    verifier = JwtVerifier(
        jwks_url="https://t04-test.invalid/auth/v1/.well-known/jwks.json",
        issuer=issuer,
        audience=audience,
        jwk_client=fake_client,
    )
    app.dependency_overrides[get_jwt_verifier] = lambda: verifier
    return verifier, fake_client


class FakeModelManager:
    """Loaded-model double exposing the fields the API reads."""

    def __init__(
        self,
        version: str = "v2",
        sha256: str = "a" * 64,
        loaded: bool = True,
    ) -> None:
        self._version = version
        self._sha = sha256
        self._loaded = loaded

    def is_loaded(self) -> bool:
        return self._loaded

    def get_model_path(self):
        return Path("fake/model.pt")

    def get_device(self) -> str:
        return "cpu"

    def get_loaded_at(self) -> str:
        return "2027-01-01T00:00:00Z"

    def get_model_sha256(self):
        return self._sha

    def get_model_version(self) -> str:
        return self._version

    def get_encoding_version(self) -> str:
        return self._version

    def get_graph_mode(self) -> str:
        return "free_aa"

    def get_max_input_length(self) -> int:
        return 200 if self._version == "v2" else 50

    def get_seq_length(self) -> int:
        return 50


class FakePredictionService:
    """Deterministic prediction double (no torch) with call counting."""

    def __init__(self, probability: float = 0.9, model_version: str = "v2"):
        self.probability = probability
        self.model_version = model_version
        self.calls = 0

    def _result(self, sequence: str) -> Dict[str, Any]:
        from app.models.history import derive_confidence

        probability = float(self.probability)
        prediction = 1 if probability > 0.5 else 0
        return {
            "sequence": str(sequence).strip().upper(),
            "prediction": prediction,
            "probability": probability,
            "confidence": derive_confidence(probability),
            "is_aop": prediction == 1,
            "model_version": self.model_version,
        }

    def predict_single(self, sequence: str) -> Dict[str, Any]:
        self.calls += 1
        return self._result(sequence)

    def predict_batch(self, sequences: List[str]) -> Dict[str, Any]:
        self.calls += 1
        results = [self._result(sequence) for sequence in sequences]
        return {
            "total": len(results),
            "results": results,
            "processing_time_seconds": 0.123,
            "model_version": self.model_version,
        }


def run_alembic(database_url: str, *args: str, cwd: Path = REPO_ROOT):
    env = os.environ.copy()
    env["DATABASE_URL"] = database_url
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


def run_alembic_ok(database_url: str, *args: str):
    result = run_alembic(database_url, *args)
    assert result.returncode == 0, (
        f"alembic {' '.join(args)} failed (exit {result.returncode})\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result


def ensure_main_schema(url: str = DB_URL) -> None:
    run_alembic_ok(url, "upgrade", "head")


def truncate_history(url: str = DB_URL) -> None:
    with connect_db(url) as conn:
        conn.execute(
            "TRUNCATE TABLE prediction_items, prediction_runs, bookmarks "
            "RESTART IDENTITY CASCADE"
        )


def db_counts(url: str = DB_URL) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    with connect_db(url) as conn:
        for table in ("prediction_runs", "prediction_items", "bookmarks"):
            counts[table] = conn.execute(
                f"SELECT count(*) AS c FROM {table}"
            ).fetchone()["c"]
    return counts


def fetch_run(run_id, url: str = DB_URL) -> Optional[Dict[str, Any]]:
    with connect_db(url) as conn:
        return conn.execute(
            "SELECT * FROM prediction_runs WHERE id = %s",
            (uuid.UUID(str(run_id)),),
        ).fetchone()


def fetch_items(run_id, url: str = DB_URL) -> List[Dict[str, Any]]:
    with connect_db(url) as conn:
        return conn.execute(
            "SELECT * FROM prediction_items WHERE run_id = %s "
            "ORDER BY seq_index",
            (uuid.UUID(str(run_id)),),
        ).fetchall()


def fetch_bookmarks(user_id, url: str = DB_URL) -> List[Dict[str, Any]]:
    with connect_db(url) as conn:
        return conn.execute(
            "SELECT * FROM bookmarks WHERE user_id = %s "
            "ORDER BY created_at DESC, id DESC",
            (uuid.UUID(str(user_id)),),
        ).fetchall()
