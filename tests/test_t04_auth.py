"""T04 auth tests: PyJWT JWKS verification, 401 matrix and degradation."""

from __future__ import annotations

import json
import hashlib
import hmac
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization
from fastapi.testclient import TestClient

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from t04_helpers import (
    AUDIENCE,
    ISSUER,
    KID,
    REPO_ROOT,
    USER_A,
    USER_B,
    SigningIdentity,
    alg_none_token,
    build_app,
    generate_rsa_keypair,
    install_verifier,
    make_token,
    rsa_jwk,
    b64url,
)

from app.auth.dependencies import OptionalUserDep, RequiredUserDep
from app.auth.jwt import (
    JwtVerifier,
    TokenVerificationError,
    get_jwt_verifier,
    reset_jwt_verifier,
)
from app.config import settings


@pytest.fixture
def rsa_identity():
    private_key, public_key = generate_rsa_keypair()
    return SigningIdentity(private_key, public_key)


def _add_probe_routes(app):
    @app.get("/_test/me")
    def _me(user: RequiredUserDep):
        return {"id": str(user.id), "email": user.email}

    @app.get("/_test/whoami")
    def _whoami(user: OptionalUserDep):
        return {"id": str(user.id) if user is not None else None}

    return app


@pytest.fixture
def auth_env(rsa_identity, monkeypatch):
    for name in ("DATABASE_URL", "SUPABASE_URL", "SUPABASE_JWKS_URL", "SUPABASE_JWT_ISSUER"):
        monkeypatch.setattr(settings, name, None)
    monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated")
    app = _add_probe_routes(build_app())
    verifier, fake_client = install_verifier(app, rsa_identity.public_key)
    client = TestClient(app, raise_server_exceptions=False)
    yield SimpleNamespace(
        app=app,
        client=client,
        identity=rsa_identity,
        verifier=verifier,
        fake_client=fake_client,
    )
    app.dependency_overrides.clear()


@pytest.fixture
def bad_authorizations(rsa_identity):
    identity = rsa_identity
    other_private, _ = generate_rsa_keypair()
    public_pem = identity.public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    payload = {
        "sub": str(USER_A),
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": int(
            (datetime.now(timezone.utc) + timedelta(minutes=5)).timestamp()
        ),
    }
    hs_header = {"alg": "HS256", "typ": "JWT", "kid": KID}
    signing_input = (
        f"{b64url(json.dumps(hs_header).encode('utf-8'))}."
        f"{b64url(json.dumps(payload).encode('utf-8'))}"
    ).encode("ascii")
    signature = hmac.new(public_pem, signing_input, hashlib.sha256).digest()
    hs256 = signing_input.decode("ascii") + "." + b64url(signature)
    return {
        "malformed": "Bearer not-a-jwt",
        "two-part": "Bearer abc.def",
        "empty-token": "Bearer",
        "empty-bearer": "Bearer ",
        "non-bearer": f"Basic {identity.token(USER_A)}",
        "expired": "Bearer "
        + identity.token(USER_A, exp_delta=-timedelta(minutes=1)),
        "missing-exp": "Bearer " + identity.token(USER_A, include_exp=False),
        "wrong-issuer": "Bearer "
        + identity.token(USER_A, iss="https://evil.example/auth/v1"),
        "wrong-audience": "Bearer "
        + identity.token(USER_A, aud="some-other-aud"),
        "missing-issuer": "Bearer "
        + identity.token(USER_A, include_iss=False),
        "missing-audience": "Bearer "
        + identity.token(USER_A, include_aud=False),
        "missing-subject": "Bearer "
        + identity.token(USER_A, include_sub=False),
        "non-uuid-subject": "Bearer " + identity.token("not-a-uuid"),
        "alg-none": "Bearer " + alg_none_token(USER_A),
        "wrong-signature": "Bearer " + make_token(other_private, USER_A),
        "hs256-confusion": "Bearer " + hs256,
        "missing-kid": "Bearer "
        + make_token(identity.private_key, USER_A, kid=None),
    }


BAD_CASES = [
    "malformed",
    "two-part",
    "empty-token",
    "empty-bearer",
    "non-bearer",
    "expired",
    "missing-exp",
    "wrong-issuer",
    "wrong-audience",
    "missing-issuer",
    "missing-audience",
    "missing-subject",
    "non-uuid-subject",
    "alg-none",
    "wrong-signature",
    "hs256-confusion",
    "missing-kid",
]


@pytest.mark.parametrize("case", BAD_CASES)
def test_invalid_tokens_are_rejected_with_401(
    auth_env, bad_authorizations, case
):
    response = auth_env.client.get(
        "/_test/me", headers={"Authorization": bad_authorizations[case]}
    )
    assert response.status_code == 401, (case, response.status_code, response.text)
    assert response.headers.get("www-authenticate") == "Bearer"
    body = response.json()
    assert body["status_code"] == 401
    assert body["error_type"] == "HTTPException"
    assert "Traceback" not in response.text
    assert bad_authorizations[case] not in response.text


def test_missing_authorization_returns_401_with_challenge(auth_env):
    response = auth_env.client.get("/_test/me")
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"
    assert response.json()["detail"] == "Not authenticated"


def test_alg_none_and_hs256_rejected_before_key_lookup(
    auth_env, bad_authorizations
):
    for case in ("alg-none", "hs256-confusion"):
        auth_env.fake_client.calls = 0
        response = auth_env.client.get(
            "/_test/me", headers={"Authorization": bad_authorizations[case]}
        )
        assert response.status_code == 401
        assert auth_env.fake_client.calls == 0


def test_valid_token_returns_verified_identity(auth_env):
    token = auth_env.identity.token(USER_A, extra={"custom": "claim"})
    response = auth_env.client.get(
        "/_test/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert response.json()["id"] == str(USER_A)
    assert response.json()["email"] == "tester@example.com"

    lowercase = auth_env.client.get(
        "/_test/me", headers={"Authorization": f"bearer {token}"}
    )
    assert lowercase.status_code == 200


def test_optional_user_semantics(auth_env):
    assert auth_env.client.get("/_test/whoami").json() == {"id": None}
    token = auth_env.identity.token(USER_B)
    ok = auth_env.client.get(
        "/_test/whoami", headers={"Authorization": f"Bearer {token}"}
    )
    assert ok.status_code == 200
    assert ok.json() == {"id": str(USER_B)}
    bad = auth_env.client.get(
        "/_test/whoami", headers={"Authorization": "Bearer broken"}
    )
    assert bad.status_code == 401
    assert bad.headers.get("www-authenticate") == "Bearer"


def test_protected_routes_require_auth_before_db(auth_env, monkeypatch):
    monkeypatch.setattr(settings, "DATABASE_URL", None)
    run_id = str(uuid.uuid4())
    requests = [
        ("get", "/api/v1/history", {}),
        (
            "post",
            "/api/v1/history/claim",
            {
                "json": {
                    "runs": [
                        {
                            "client_claim_id": "c1",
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
    for method, path, kwargs in requests:
        response = getattr(auth_env.client, method)(path, **kwargs)
        assert response.status_code == 401, (method, path, response.text)
        assert response.headers.get("www-authenticate") == "Bearer"


def test_unconfigured_auth_returns_503_and_optional_is_guest(monkeypatch):
    for name in (
        "DATABASE_URL",
        "SUPABASE_URL",
        "SUPABASE_JWKS_URL",
        "SUPABASE_JWT_ISSUER",
    ):
        monkeypatch.setattr(settings, name, None)
    reset_jwt_verifier()
    app = _add_probe_routes(build_app())
    client = TestClient(app, raise_server_exceptions=False)

    me = client.get(
        "/_test/me", headers={"Authorization": "Bearer whatever"}
    )
    assert me.status_code == 503
    assert me.json()["detail"] == "Authentication is not configured"
    assert "www-authenticate" not in me.headers

    # Optional auth ignores any Authorization header while auth is unconfigured.
    whoami = client.get(
        "/_test/whoami", headers={"Authorization": "Bearer whatever"}
    )
    assert whoami.status_code == 200
    assert whoami.json() == {"id": None}


def test_jwks_url_without_issuer_is_treated_as_unconfigured(monkeypatch):
    monkeypatch.setattr(settings, "SUPABASE_URL", None)
    monkeypatch.setattr(settings, "SUPABASE_JWT_ISSUER", None)
    monkeypatch.setattr(
        settings, "SUPABASE_JWKS_URL", "https://example.test/jwks.json"
    )
    reset_jwt_verifier()
    assert get_jwt_verifier() is None


def test_real_pyjwkclient_fetches_and_caches_jwks(monkeypatch, rsa_identity):
    jwks = {"keys": [rsa_jwk(rsa_identity.public_key)]}
    hits = {"count": 0, "paths": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            hits["count"] += 1
            hits["paths"].append(self.path)
            body = json.dumps(jwks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        monkeypatch.setattr(settings, "SUPABASE_URL", base)
        monkeypatch.setattr(settings, "SUPABASE_JWKS_URL", None)
        monkeypatch.setattr(settings, "SUPABASE_JWT_ISSUER", None)
        monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated")
        reset_jwt_verifier()

        app = _add_probe_routes(build_app())
        client = TestClient(app, raise_server_exceptions=False)
        first = client.get(
            "/_test/me",
            headers={
                "Authorization": f"Bearer {rsa_identity.token(USER_A, iss=base + '/auth/v1')}"
            },
        )
        second = client.get(
            "/_test/me",
            headers={
                "Authorization": f"Bearer {rsa_identity.token(USER_B, iss=base + '/auth/v1')}"
            },
        )
        assert first.status_code == 200, first.text
        assert first.json()["id"] == str(USER_A)
        assert second.status_code == 200, second.text
        assert second.json()["id"] == str(USER_B)
        # JWKS fetched once and cached across tokens/requests.
        assert hits["count"] == 1
        assert hits["paths"][0].endswith(
            "/auth/v1/.well-known/jwks.json"
        )
        assert get_jwt_verifier() is get_jwt_verifier()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_verifier_raises_token_error_not_500(rsa_identity):
    verifier = JwtVerifier(
        jwks_url="https://unused.invalid/jwks.json",
        issuer=ISSUER,
        audience=AUDIENCE,
    )
    with pytest.raises(TokenVerificationError):
        verifier.verify("not-a-jwt")


def test_python_jose_and_insecure_verify_flags_absent():
    requirements = (REPO_ROOT / "requirements.txt").read_text(
        encoding="utf-8"
    ).lower()
    assert "python-jose" not in requirements
    assert "jose" not in requirements
    assert "pyjwt" in requirements
    for path in (REPO_ROOT / "app").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "python-jose" not in text, path
        assert "from jose" not in text, path
        assert "import jose" not in text, path
        assert "verify_signature=False" not in text, path
        assert "verify_signature = False" not in text, path
