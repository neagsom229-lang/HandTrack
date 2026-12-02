"""Short-lived HMAC-signed websocket tokens and secret validation.

Tokens are returned by ``POST /auth/token`` and sent as a WebSocket
subprotocol or the first text message. Tokens and passwords are never logged.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field

KNOWN_WEAK = {
    "", "retrolens", "changeme", "change-me", "password", "secret", "admin",
    "test", "test-key", "secret-pass", "letmein", "default", "1234567890123456",
    "change-me-default", "changemeplease", "password1234567890", "admin1234567890",
}
MIN_SECRET_LENGTH = 16


def _b64(data: bytes) -> str:
    """URL-safe base64 without padding."""
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


@dataclass
class TokenManager:
    """Issue and validate expiring tokens; refuses weak configuration."""

    password: str = field(default_factory=lambda: os.getenv("AUTH_PASSWORD", ""))
    secret: bytes = field(default_factory=lambda: os.getenv("TOKEN_SECRET", "").encode("utf-8"))
    ttl_seconds: int = field(default_factory=lambda: int(os.getenv("TOKEN_TTL", "600")))

    def __post_init__(self) -> None:
        """Fail fast when secrets are missing, short or known defaults."""
        secret_text = self.secret.decode("utf-8", "replace")
        for name, value in (("AUTH_PASSWORD", self.password), ("TOKEN_SECRET", secret_text)):
            if not value:
                raise RuntimeError(
                    f"{name} must be set. Add {name} to your environment (or .env) as a random string "
                    f"of at least {MIN_SECRET_LENGTH} characters. Generate one with: "
                    f"python -c \"import secrets; print(secrets.token_hex(24))\""
                )
            if len(value) < MIN_SECRET_LENGTH:
                raise RuntimeError(
                    f"{name} must be at least {MIN_SECRET_LENGTH} characters (got {len(value)}). "
                    f"Generate a strong secret with: python -c \"import secrets; print(secrets.token_hex(24))\""
                )
            if value.lower() in KNOWN_WEAK:
                raise RuntimeError(
                    f"{name} is set to a known default/weak value. "
                    f"Generate a strong secret with: python -c \"import secrets; print(secrets.token_hex(24))\""
                )

    def issue(self) -> tuple[str, int]:
        """Return ``(token, ttl)``."""
        payload = _b64(json.dumps({
            "exp": time.time() + self.ttl_seconds,
            "nonce": secrets.token_hex(8),
        }, separators=(",", ":")).encode("utf-8"))
        signature = hmac.new(self.secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload}.{signature}", self.ttl_seconds

    def validate(self, token: str | None) -> bool:
        """Constant-time validation; never logs the token value."""
        if not token or "." not in token:
            return False
        payload, signature = token.rsplit(".", 1)
        expected = hmac.new(self.secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return False
        try:
            padded = payload + "=" * (-len(payload) % 4)
            claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
        except (ValueError, TypeError):
            return False
        return float(claims.get("exp", 0)) > time.time()


class LoginLimiter:
    """Five attempts/minute per IP, then exponential backoff."""

    def __init__(self, max_attempts: int = 5, window: float = 60.0, max_backoff: float = 300.0) -> None:
        self.max_attempts = max_attempts
        self.window = window
        self.max_backoff = max_backoff
        self._attempts: dict[str, list[float]] = {}
        self._failures: dict[str, int] = {}
        self._locked_until: dict[str, float] = {}

    def reset(self) -> None:
        """Clear all state (used by tests)."""
        self._attempts.clear()
        self._failures.clear()
        self._locked_until.clear()

    def check(self, ip: str) -> tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        locked = self._locked_until.get(ip, 0.0)
        if now < locked:
            return False, max(0.0, locked - now)
        attempts = [stamp for stamp in self._attempts.get(ip, []) if now - stamp <= self.window]
        self._attempts[ip] = attempts
        if len(attempts) >= self.max_attempts:
            failures = self._failures.get(ip, 0) + 1
            self._failures[ip] = failures
            backoff = min(self.max_backoff, 2.0 ** failures)
            self._locked_until[ip] = now + backoff
            self._attempts[ip] = []
            return False, backoff
        return True, 0.0

    def record(self, ip: str, success: bool) -> None:
        """Count one attempt; a bad password triggers backoff after the limit."""
        now = time.monotonic()
        self._attempts.setdefault(ip, []).append(now)
        if success:
            self._attempts.pop(ip, None)
            self._failures.pop(ip, None)
            self._locked_until.pop(ip, None)
            return
        if len(self._attempts[ip]) >= self.max_attempts:
            failures = self._failures.get(ip, 0) + 1
            self._failures[ip] = failures
            backoff = min(self.max_backoff, 2.0 ** failures)
            self._locked_until[ip] = now + backoff
            self._attempts[ip] = []
