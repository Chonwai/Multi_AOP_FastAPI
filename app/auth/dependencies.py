"""FastAPI auth dependencies: optional user (guest-capable) and required user."""

from __future__ import annotations

from typing import Annotated, Optional

from fastapi import Depends, Header, HTTPException, status

from app.auth.jwt import (
    CurrentUser,
    JwtVerifier,
    TokenVerificationError,
    get_jwt_verifier,
)


def _unauthorized(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _parse_bearer(authorization: str) -> str:
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise _unauthorized()
    return parts[1]


def get_optional_user(
    authorization: Optional[str] = Header(default=None),
    verifier: Optional[JwtVerifier] = Depends(get_jwt_verifier),
) -> Optional[CurrentUser]:
    """Return the verified user, or None for guests / unconfigured auth.

    Unconfigured auth ignores any Authorization header (guest mode). Once auth
    is configured, a present but invalid token is rejected with 401.
    """
    if verifier is None:
        return None
    if authorization is None:
        return None
    token = _parse_bearer(authorization)
    try:
        return verifier.verify(token)
    except TokenVerificationError:
        raise _unauthorized()


def get_required_user(
    authorization: Optional[str] = Header(default=None),
    verifier: Optional[JwtVerifier] = Depends(get_jwt_verifier),
) -> CurrentUser:
    """Fail-closed protected-endpoint dependency (503 unconfigured, 401 invalid)."""
    if verifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured",
        )
    if authorization is None:
        raise _unauthorized()
    token = _parse_bearer(authorization)
    try:
        return verifier.verify(token)
    except TokenVerificationError:
        raise _unauthorized()


OptionalUserDep = Annotated[Optional[CurrentUser], Depends(get_optional_user)]
RequiredUserDep = Annotated[CurrentUser, Depends(get_required_user)]
