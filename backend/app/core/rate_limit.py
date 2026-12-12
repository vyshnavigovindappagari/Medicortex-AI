"""Thread-safe in-memory sliding-window rate limiter dependency for FastAPI routes."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from threading import Lock
import time

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Per-key sliding-window request rate limiter."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._events: dict[str, deque[float]] = {}

    def check(self, key: str, max_requests: int, window_seconds: int) -> None:
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            bucket = self._events.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                retry_after = max(1, int(bucket[0] + float(window_seconds) - now) + 1)
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please retry later.",
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

    def reset(self) -> None:
        """Clear tracked request history (used in automated tests)."""
        with self._lock:
            self._events.clear()


rate_limiter = SlidingWindowRateLimiter()


def rate_limit(
    scope: str,
    *,
    max_requests: int = 60,
    window_seconds: int = 60,
) -> Callable[[Request], None]:
    """Build a FastAPI dependency enforcing sliding-window rate limits per client."""

    def _dependency(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        auth_header = request.headers.get("authorization", "")
        # Differentiate authenticated callers without storing raw tokens in logs
        caller_key = f"{scope}:{client_host}:{hash(auth_header)}"
        rate_limiter.check(caller_key, max_requests=max_requests, window_seconds=window_seconds)

    return _dependency
