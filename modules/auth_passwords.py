"""Shared password hashing helpers for ParkAI authentication."""

from __future__ import annotations

import hashlib
import hmac
import secrets


PBKDF2_ITERATIONS = 310_000
PASSWORD_SALT_BYTES = 16


def hash_password(password: str) -> tuple[str, str]:
    """Return the existing ParkAI PBKDF2-SHA256 hash and hex salt format."""
    salt = secrets.token_bytes(PASSWORD_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS).hex()
    return digest, salt.hex()


def verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    """Verify a password against the persisted ParkAI hash and salt fields."""
    try:
        salt = bytes.fromhex(salt_hex)
        if len(salt) != PASSWORD_SALT_BYTES:
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
        ).hex()
    except (AttributeError, TypeError, ValueError):
        return False
    return hmac.compare_digest(candidate, expected_hash)
