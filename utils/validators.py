"""Input validation shared by forms and booking services."""

import re
from datetime import datetime


def normalize_phone_number(phone: str) -> str:
    """Remove common formatting while preserving an optional international + prefix."""
    return re.sub(r"[\s()-]", "", phone.strip())


def validate_registration(
    name: str, phone: str, vehicle_number: str, vehicle_type: str
) -> None:
    if not name.strip():
        raise ValueError("User name is required.")
    if not re.fullmatch(r"[+]?[0-9][0-9\s()-]{7,17}", phone.strip()):
        raise ValueError("Enter a valid phone number (8–18 digits and common separators).")
    if not re.fullmatch(r"[A-Za-z0-9 -]{4,15}", vehicle_number.strip()):
        raise ValueError("Vehicle registration must contain 4–15 letters or numbers.")
    if vehicle_type not in {"Car", "Bus", "Truck", "Motorcycle"}:
        raise ValueError("Select a supported vehicle type.")


def validate_email(email: str | None) -> None:
    """Accept an optional email and reject malformed non-empty values."""
    value = (email or "").strip()
    if value and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
        raise ValueError("Enter a valid email address or leave it blank.")


def validate_indian_booking_details(
    name: str, phone: str, vehicle_number: str, vehicle_type: str,
) -> None:
    """Validate the customer booking form's Indian mobile and vehicle plate."""
    if not name.strip():
        raise ValueError("Full name is required.")
    if not re.fullmatch(r"[0-9]{10}", phone.strip()):
        raise ValueError("Enter a 10-digit mobile number without country code or spaces.")
    plate = re.sub(r"[\s-]", "", vehicle_number).upper()
    standard_plate = re.fullmatch(r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}", plate)
    bharat_plate = re.fullmatch(r"[0-9]{2}BH[0-9]{4}[A-Z]{1,2}", plate)
    if not (standard_plate or bharat_plate):
        raise ValueError("Enter a valid Indian vehicle number, such as KL01AB1234 or 22BH1234AA.")
    if vehicle_type not in {"Car", "Bus", "Truck", "Motorcycle"}:
        raise ValueError("Select a supported vehicle type.")


def validate_booking_times(start: datetime, end: datetime, now: datetime) -> None:
    if start.tzinfo is None or end.tzinfo is None or now.tzinfo is None:
        raise ValueError("Booking times must include a timezone.")
    if start < now:
        raise ValueError("Bookings cannot start in the past.")
    if end <= start:
        raise ValueError("Parking end time must be later than start time.")
