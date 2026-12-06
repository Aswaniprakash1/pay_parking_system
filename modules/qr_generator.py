"""Generate database-backed, signed QR codes for parking slots and access passes."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import qrcode

from config import DATA_DIR, QR_CODES_DIR
from modules.database import database

_SLOT_ID_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,63}$")


def _secret() -> bytes:
    configured = os.getenv("QR_SIGNING_SECRET", "").strip()
    insecure_placeholders = {
        "replace-with-a-long-random-secret",
        "local-demo-only-change-this-before-deployment",
    }
    if len(configured.encode("utf-8")) >= 32 and configured not in insecure_placeholders:
        return configured.encode("utf-8")
    # Keep a random local signing key across restarts instead of relying on a
    # public demo fallback. Deployments can override this through the env var.
    key_path = DATA_DIR / ".qr_signing_secret"
    try:
        with key_path.open("xb") as file:
            file.write(secrets.token_hex(48).encode("ascii"))
    except FileExistsError:
        pass
    return key_path.read_bytes()


def slot_ids() -> list[str]:
    """Return active slots from the database, never from a hardcoded list."""
    ids = [str(slot["slot_id"]) for slot in database.list_slots()]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate active parking slot IDs exist in the database.")
    return ids


def make_slot_qr_payload(slot_id: str) -> str:
    """Create a stable signed slot identity; occupancy does not affect its QR."""
    if not _SLOT_ID_PATTERN.fullmatch(slot_id) or slot_id not in set(slot_ids()):
        raise ValueError(f"Unknown or inactive parking slot: {slot_id}")
    body = f"s1.{slot_id}"
    signature = hmac.new(_secret(), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def unwrap_slot_qr_payload(payload: str) -> str:
    """Verify a slot QR signature and ensure the referenced slot remains active."""
    parts = (payload or "").split(".")
    if len(parts) != 3 or parts[0] != "s1" or not _SLOT_ID_PATTERN.fullmatch(parts[1]):
        raise ValueError("The parking-slot QR is malformed.")
    body = f"s1.{parts[1]}"
    expected = hmac.new(_secret(), body.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(parts[2], expected):
        raise ValueError("The parking-slot QR signature is invalid.")
    if parts[1] not in set(slot_ids()):
        raise ValueError("The QR refers to a slot that is no longer active.")
    return parts[1]


def _slot_qr_bytes(slot_id: str) -> bytes:
    payload = make_slot_qr_payload(slot_id)
    image = qrcode.make(payload)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def generate_slot_qr(slot_id: str) -> Path:
    if slot_id not in set(slot_ids()):
        raise ValueError(f"Unknown parking slot: {slot_id}")
    QR_CODES_DIR.mkdir(parents=True, exist_ok=True)
    destination = QR_CODES_DIR / f"{slot_id}.png"
    content = _slot_qr_bytes(slot_id)
    if not destination.is_file() or destination.read_bytes() != content:
        destination.write_bytes(content)
    return destination


def generate_all_slot_qrs() -> list[Path]:
    return [generate_slot_qr(slot_id) for slot_id in slot_ids()]


def make_slot_qr_zip() -> bytes:
    """Build a ZIP on demand from the current active database slot records."""
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for slot_id in slot_ids():
            archive.writestr(f"{slot_id}.png", _slot_qr_bytes(slot_id))
    return output.getvalue()


def make_access_qr_payload(raw_token: str, booking_id: str) -> str:
    """Sign the opaque one-time token so gate scanners can reject altered payloads."""
    body = f"p1.{booking_id}.{raw_token}"
    signature = hmac.new(_secret(), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def unwrap_access_qr_payload(payload: str) -> tuple[str, str | None]:
    """Verify new signed passes and preserve compatibility with older raw-token QR codes."""
    if not payload.startswith("p1."):
        if not payload or len(payload) > 256:
            raise ValueError("The QR pass is invalid.")
        return payload, None
    parts = payload.split(".")
    if len(parts) != 4:
        raise ValueError("The signed QR pass is malformed.")
    _, booking_id, token, supplied = parts
    body = f"p1.{booking_id}.{token}"
    expected = hmac.new(_secret(), body.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(supplied, expected):
        raise ValueError("The QR pass signature is invalid.")
    return token, booking_id
