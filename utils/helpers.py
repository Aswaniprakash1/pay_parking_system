"""Small helpers shared by the parking application."""

from datetime import datetime
from zoneinfo import ZoneInfo

from config import APP_TIMEZONE


def now_local() -> datetime:
    """Return the current time in the configured parking timezone."""
    return datetime.now(APP_TIMEZONE)


def parse_datetime(value: str) -> datetime:
    """Parse an ISO timestamp and attach the application timezone if absent."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=APP_TIMEZONE)
    return parsed.astimezone(APP_TIMEZONE)


def display_datetime(value: str | datetime) -> str:
    parsed = parse_datetime(value) if isinstance(value, str) else value
    return parsed.astimezone(APP_TIMEZONE).strftime("%Y-%m-%d %I:%M %p")


def format_remaining(seconds: float) -> str:
    if seconds <= 0:
        return "Expired"
    minutes = int(seconds // 60)
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes or not parts:
        parts.append(f"{minutes}m")
    return " ".join(parts)


def format_countdown(seconds: float) -> str:
    """Format a live booking countdown with seconds for the auto-refreshing UI."""
    total = max(0, int(seconds))
    if total <= 0:
        return "Expired"
    days, remainder = divmod(total, 24 * 60 * 60)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds_part = divmod(remainder, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    if minutes or hours or days:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds_part}s")
    return " ".join(parts)
