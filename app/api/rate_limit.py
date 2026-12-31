"""Lightweight in-process fixed-window rate limiting (anon vs authed quotas).

Single-process memory only; this is a basic abuse guard for v2.0. The client
IP is taken from ``request.client.host`` and never from X-Forwarded-For, so a
spoofed header cannot reset an anonymous quota. Known limit: behind a reverse
proxy all anonymous callers share the proxy address.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status

from app.auth.dependencies import OptionalUserDep, RequiredUserDep
from app.auth.jwt import CurrentUser
from app.config import settings


class FixedWindowRateLimiter:
    """Per-key fixed-window counter with periodic expiry pruning."""

    def __init__(self) -> None:
        self._entries: Dict[str, Tuple[float, int]] = {}
        self._lock = threading.Lock()
        self._next_prune = 0.0

    def check(self, key: str, limit: int, window_seconds: int) -> Tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            if now >= self._next_prune:
                self._entries = {
                    entry_key: entry
                    for entry_key, entry in self._entries.items()
                    if now - entry[0] < window_seconds
                }
                self._next_prune = now + max(1.0, window_seconds / 2)
            start, count = self._entries.get(key, (now, 0))
            if now - start >= window_seconds:
                start, count = now, 0
            if count >= limit:
                retry_after = max(1, math.ceil(window_seconds - (now - start)))
                return False, retry_after
            self._entries[key] = (start, count + 1)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self._next_prune = 0.0


_limiter = FixedWindowRateLimiter()


def reset_rate_limiter() -> None:
    """Test helper: clear all counters."""
    _limiter.reset()


def _enforce(user: Optional[CurrentUser], request: Request) -> None:
    if user is not None:
        limit = int(getattr(settings, "RATE_LIMIT_AUTHED_PER_MINUTE", 120))
        key = f"user:{user.id}"
    else:
        limit = int(getattr(settings, "RATE_LIMIT_ANON_PER_MINUTE", 30))
        host = request.client.host if request.client else "unknown"
        key = f"ip:{host}"
    window = int(getattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 60))
    allowed, retry_after = _limiter.check(key, limit, window)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again later.",
            headers={"Retry-After": str(max(1, retry_after))},
        )


def rate_limit_optional(user: OptionalUserDep, request: Request) -> None:
    """Quota keyed by user id when authenticated, otherwise by client IP."""
    _enforce(user, request)


def rate_limit_required(user: RequiredUserDep, request: Request) -> None:
    """Quota for endpoints that already require a valid user."""
    _enforce(user, request)
