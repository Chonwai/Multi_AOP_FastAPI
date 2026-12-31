"""JWKS-backed JWT verification for Supabase Auth tokens.

Only asymmetric algorithms are accepted (ES256/RS256). Signature, expiry,
issuer, audience and subject are always verified; ``alg: none`` and HMAC
tokens are rejected before any signing key is fetched.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jwt
from jwt import PyJWKClient

from app.config import settings

ALLOWED_ALGORITHMS = ("ES256", "RS256")


class TokenVerificationError(Exception):
    """Raised when a bearer token must be rejected (mapped to HTTP 401)."""


@dataclass
class CurrentUser:
    """Authenticated user derived exclusively from verified token claims."""

    id: uuid.UUID
    email: Optional[str]
    claims: Dict[str, Any]


def _setting(name: str) -> Optional[str]:
    value = getattr(settings, name, None)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def resolve_jwks_url() -> Optional[str]:
    explicit = _setting("SUPABASE_JWKS_URL")
    if explicit:
        return explicit
    base = _setting("SUPABASE_URL")
    if base:
        return f"{base.rstrip('/')}/auth/v1/.well-known/jwks.json"
    return None


def resolve_issuer() -> Optional[str]:
    explicit = _setting("SUPABASE_JWT_ISSUER")
    if explicit:
        return explicit
    base = _setting("SUPABASE_URL")
    if base:
        return f"{base.rstrip('/')}/auth/v1"
    return None


def auth_configured() -> bool:
    """Auth is usable only when both a JWKS URL and an issuer can be resolved."""
    return bool(resolve_jwks_url() and resolve_issuer())


_jwk_clients: Dict[str, PyJWKClient] = {}
_verifiers: Dict[Tuple[str, str, str], "JwtVerifier"] = {}
_cache_lock = threading.Lock()


def get_jwks_client(jwks_url: str) -> PyJWKClient:
    """Return the process-wide caching PyJWKClient for a JWKS URL."""
    client = _jwk_clients.get(jwks_url)
    if client is None:
        with _cache_lock:
            client = _jwk_clients.get(jwks_url)
            if client is None:
                client = PyJWKClient(
                    jwks_url, cache_keys=True, lifespan=300, timeout=10
                )
                _jwk_clients[jwks_url] = client
    return client


class JwtVerifier:
    """Verify Supabase JWTs against a JWKS endpoint and fixed issuer/audience."""

    def __init__(
        self,
        jwks_url: Optional[str],
        issuer: str,
        audience: str,
        algorithms: Tuple[str, ...] = ALLOWED_ALGORITHMS,
        jwk_client: Any = None,
        timeout: int = 10,
    ) -> None:
        self.jwks_url = jwks_url
        self.issuer = issuer
        self.audience = audience
        self.algorithms = tuple(algorithms)
        self._jwk_client = jwk_client
        self.timeout = timeout

    @property
    def jwk_client(self) -> Any:
        if self._jwk_client is None:
            if not self.jwks_url:
                raise TokenVerificationError("JWKS URL is not configured")
            self._jwk_client = get_jwks_client(self.jwks_url)
        return self._jwk_client

    def verify(self, token: str) -> CurrentUser:
        try:
            header = jwt.get_unverified_header(token)
            alg = header.get("alg")
            if alg not in self.algorithms or not header.get("kid"):
                raise TokenVerificationError("Unsupported token header")
            signing_key = self.jwk_client.get_signing_key_from_jwt(token)
            key = getattr(signing_key, "key", signing_key)
            claims = jwt.decode(
                token,
                key,
                algorithms=list(self.algorithms),
                audience=self.audience,
                issuer=self.issuer,
                options={
                    "require": ["exp", "iss", "aud", "sub"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
                leeway=0,
            )
            user_id = uuid.UUID(str(claims.get("sub")))
            email = claims.get("email")
            return CurrentUser(
                id=user_id,
                email=email if isinstance(email, str) else None,
                claims=dict(claims),
            )
        except TokenVerificationError:
            raise
        except Exception as exc:  # PyJWTError, ValueError, KeyError, PyJWKClientError
            raise TokenVerificationError("Invalid token") from exc


def get_jwt_verifier() -> Optional[JwtVerifier]:
    """FastAPI dependency: cached verifier, or None when auth is unconfigured."""
    jwks_url = resolve_jwks_url()
    issuer = resolve_issuer()
    if not jwks_url or not issuer:
        return None
    audience = _setting("SUPABASE_JWT_AUDIENCE") or "authenticated"
    key = (jwks_url, issuer, audience)
    verifier = _verifiers.get(key)
    if verifier is None:
        with _cache_lock:
            verifier = _verifiers.get(key)
            if verifier is None:
                verifier = JwtVerifier(
                    jwks_url=jwks_url, issuer=issuer, audience=audience
                )
                _verifiers[key] = verifier
    return verifier


def reset_jwt_verifier() -> None:
    """Test helper: clear cached verifiers and JWKS clients."""
    with _cache_lock:
        _verifiers.clear()
        _jwk_clients.clear()
