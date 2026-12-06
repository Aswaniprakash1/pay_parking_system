"""Parking slot availability and booking assignment service."""

from datetime import datetime

from modules.database import database


def assign_slot(
    name: str,
    phone: str,
    registration: str,
    vehicle_type: str,
    slot_id: str,
    start: datetime,
    end: datetime,
) -> str:
    return database.create_booking(
        name, phone, registration, vehicle_type, slot_id, start, end
    )


def available_slots(start: datetime, end: datetime) -> list[str]:
    busy = {
        booking["slot_id"]
        for booking in database.list_bookings()
        if booking["status"] in {"Reserved", "Occupied"}
        and datetime.fromisoformat(booking["start_time"]) < end
        and datetime.fromisoformat(booking["end_time"]) > start
    }
    return [slot["slot_id"] for slot in database.list_slots() if slot["slot_id"] not in busy]
