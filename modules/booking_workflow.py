"""Server-side helpers for CAPTCHA-gated, database-backed parking bookings."""

from __future__ import annotations

import hmac
import secrets
import time
import uuid
from io import BytesIO
from math import ceil
from typing import Any

import cv2
import numpy as np

from modules.dashboard import slot_overview
from modules.database import ParkingDatabase, database
from modules.platform_features import PlatformFeatures, platform
from modules.parking_timing import calculate_end_time
from utils.helpers import now_local
from utils.validators import validate_booking_times, validate_email, validate_indian_booking_details

CAPTCHA_TTL_SECONDS = 300
_CAPTCHA_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def checkout_payment_authorized(
    role: str, checkout_ready: bool, verified_until: float | int | None,
    now: float | None = None,
) -> bool:
    """Require checkout plus a live CAPTCHA for users; keep admin workflow unchanged."""
    if not checkout_ready:
        return False
    if role == "admin":
        return True
    if role != "user":
        return False
    current = time.time() if now is None else float(now)
    try:
        return current < float(verified_until or 0.0)
    except (TypeError, ValueError):
        return False


def user_slot_display_status(slot: dict[str, Any], active_hold_ids: set[str] | None = None) -> str:
    """Map validated slot and reservation state to the customer-facing status."""
    slot_id = str(slot.get("slot_id") or "")
    status = str(slot.get("status") or "Unverified")
    physical_status = str(slot.get("physical_status") or "")
    held = slot_id in (active_hold_ids or set())
    if status == "Occupied" or physical_status == "Occupied":
        return "Occupied"
    if held or status in {"Reserved", "Scheduled", "Temporarily Reserved"}:
        return "Reserved"
    if status == "Available":
        return "Available"
    return "Unverified"


def user_slot_short_label(slot_id: str) -> str:
    """Show a compact P01-style label while retaining the canonical slot ID."""
    suffix = str(slot_id).rsplit("-", 1)[-1]
    return f"P{int(suffix):02d}" if suffix.isdigit() else str(slot_id)


def create_booking_captcha(now: float | None = None) -> dict[str, Any]:
    """Create an image challenge whose answer remains only in server session state."""
    answer = "".join(secrets.choice(_CAPTCHA_ALPHABET) for _ in range(6))
    image = np.full((118, 340, 3), 247, dtype=np.uint8)
    for _ in range(32):
        color = tuple(int(value) for value in np.random.randint(130, 220, size=3))
        start = tuple(int(value) for value in np.random.randint([0, 0], [340, 118]))
        end = tuple(int(value) for value in np.random.randint([0, 0], [340, 118]))
        cv2.line(image, start, end, color, 1, cv2.LINE_AA)
    for index, character in enumerate(answer):
        x = 20 + index * 51 + int(np.random.randint(-3, 4))
        y = 82 + int(np.random.randint(-8, 9))
        color = tuple(int(value) for value in np.random.randint(15, 90, size=3))
        cv2.putText(image, character, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.55, color, 3, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not render a CAPTCHA image.")
    created = time.time() if now is None else float(now)
    return {
        "id": uuid.uuid4().hex,
        "answer": answer,
        "image": BytesIO(encoded.tobytes()).getvalue(),
        "expires_at": created + CAPTCHA_TTL_SECONDS,
        "attempts": 0,
    }


def verify_booking_captcha(
    challenge: dict[str, Any] | None, entered: str, now: float | None = None,
) -> bool:
    """Validate a CAPTCHA on the server and reject missing or expired challenges."""
    current = time.time() if now is None else float(now)
    if not challenge or current >= float(challenge.get("expires_at", 0)):
        return False
    supplied = (entered or "").strip().upper()
    answer = str(challenge.get("answer", ""))
    return bool(answer) and hmac.compare_digest(supplied, answer)


def available_booking_slots(db: ParkingDatabase = database, account_id: str | None = None) -> list[dict[str, Any]]:
    """Return only currently Available slots from database booking and occupancy state."""
    features = platform if db.path.resolve() == platform.path.resolve() else PlatformFeatures(db.path)
    held = features.active_hold_slots(exclude_account_id=account_id)
    return [slot for slot in slot_overview(db)
            if slot.get("status") == "Available" and slot["slot_id"] not in held]


def require_available_slot(slot_id: str, db: ParkingDatabase = database,
                           account_id: str | None = None) -> dict[str, Any]:
    """Refresh slot state before checkout; the booking insert checks it again transactionally."""
    selected = next((slot for slot in available_booking_slots(db, account_id) if slot["slot_id"] == slot_id), None)
    if selected is None:
        raise ValueError(f"{slot_id} is no longer available. Refresh the slot list and choose another bay.")
    return selected


def require_linked_booking_user(role: str, user_id: int | None) -> int | None:
    """Reject user checkout when the authenticated account has no customer identity link."""
    if role == "user" and user_id is None:
        raise ValueError(
            "This login is not linked to a customer record. No payment or booking was created. "
            "Ask an administrator to link this login to the customer record with the same verified phone number."
        )
    return int(user_id) if role == "user" else None


def demo_fee_for_minutes(minutes: int) -> int:
    """Return the currently enabled configured demo tariff for a duration."""
    return int(platform.quote(minutes)["amount_minor"])


def quote_booking(
    name: str,
    phone: str,
    registration: str,
    vehicle_type: str,
    start,
    duration: str,
    custom_minutes: int | None = None,
    email: str | None = None,
) -> dict[str, Any]:
    """Validate customer inputs and calculate the existing configured demo fee."""
    validate_indian_booking_details(name, phone, registration, vehicle_type)
    validate_email(email)
    end = calculate_end_time(start, duration, custom_minutes=custom_minutes)
    validate_booking_times(start, end, now_local())
    minutes = int((end - start).total_seconds() // 60)
    hours = max(1, ceil(minutes / 60))
    pricing = platform.quote(minutes)
    amount_minor = int(pricing["amount_minor"])
    return {
        "start": start,
        "end": end,
        "duration_minutes": minutes,
        "started_hours": hours,
        "amount_minor": amount_minor,
        "tariff_slab": pricing["slab"],
        "currency": "INR",
    }

