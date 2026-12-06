"""Parking duration and end-time calculations."""

from datetime import datetime, timedelta

from utils.validators import validate_booking_times

DURATION_MINUTES = {
    "5 Minutes": 5,
    "10 Minutes": 10,
    "30 Minutes": 30,
    "1 Hour": 60,
    "1.5 Hours": 90,
    "2 Hours": 120,
    "3 Hours": 180,
    "4 Hours": 240,
    "5 Hours": 300,
    "1 Day": 1440,
    "8 Hours": 480,
    "Half Day": 12 * 60,
    "Full Day": 24 * 60,
}


def calculate_end_time(start: datetime, duration: str, custom_minutes: int | None = None) -> datetime:
    if duration == "Custom Duration":
        if custom_minutes is None or custom_minutes <= 0:
            raise ValueError("Custom duration must be greater than zero minutes.")
        minutes = custom_minutes
    else:
        try:
            minutes = DURATION_MINUTES[duration]
        except KeyError as exc:
            raise ValueError(f"Unsupported parking duration: {duration}") from exc
    return start + timedelta(minutes=minutes)


def validate_times(start: datetime, end: datetime, now: datetime) -> None:
    validate_booking_times(start, end, now)


def duration_minutes(start: datetime, end: datetime) -> int:
    return int((end - start).total_seconds() // 60)
