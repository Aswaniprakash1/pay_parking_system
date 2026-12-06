"""Database-derived dashboard data and parking-slot state."""

from datetime import timedelta
from typing import Any

from config import EXPIRING_SOON_MINUTES
from modules.database import ParkingDatabase, database
from utils.helpers import format_remaining, now_local, parse_datetime


STATUS_STYLE = {
    "Scheduled": ("#EF4444", "🕒"),
    "Available": ("#22C55E", "✅"),
    "Reserved": ("#EF4444", "🔴"),
    "Occupied": ("#991B1B", "🔴"),
    "Expired": ("#FB923C", "🟠"),
    "Unverified": ("#94A3B8", "⚪"),
}


def slot_overview(db: ParkingDatabase = database) -> list[dict[str, Any]]:
    now = now_local()
    bookings = db.list_bookings()
    # The latest validated camera state remains authoritative until a newer
    # video replaces it. Dropping an OCCUPIED observation after two minutes
    # would incorrectly make that bay appear available.
    live_observations = db.slot_observations(max_age_minutes=None)

    active_by_slot: dict[str, dict[str, Any]] = {}
    expired_by_slot: dict[str, dict[str, Any]] = {}

    for booking in bookings:
        slot_id = booking["slot_id"]

        if booking["status"] in {"Reserved", "Occupied"}:
            current = active_by_slot.get(slot_id)
            if (
                current is None
                or parse_datetime(booking["start_time"])
                < parse_datetime(current["start_time"])
            ):
                active_by_slot[slot_id] = booking

        elif booking["status"] == "Expired":
            current = expired_by_slot.get(slot_id)
            if (
                current is None
                or parse_datetime(booking["end_time"])
                > parse_datetime(current["end_time"])
            ):
                expired_by_slot[slot_id] = booking

    slots = []

    for slot in db.list_slots():
        booking = active_by_slot.get(slot["slot_id"])
        expired_booking = expired_by_slot.get(slot["slot_id"])
        observed = live_observations.get(slot["slot_id"])
        observed_occupied = bool(observed and observed["status"] == "OCCUPIED")
        observed_vacant = bool(
            observed and observed["status"] == "VACANT"
            and float(observed.get("confidence", 0.0)) >= 0.8
        )
        if expired_booking and observed_vacant:
            required_after = (
                expired_booking["updated_at"] if expired_booking.get("occupied")
                else expired_booking["end_time"]
            )
            if parse_datetime(observed["observed_at"]) < parse_datetime(required_after):
                # A pre-expiry vacancy cannot release an expired reservation.
                # Occupied bookings need a post-expiry departure observation.
                observed_vacant = False
        physical_status = (
            "Occupied" if observed_occupied or (
                expired_booking and expired_booking.get("occupied") and not observed_vacant
            )
            else "Available" if observed_vacant
            else "Unverified"
        )

        if observed_occupied:
            status = "Occupied"
            remaining = "Latest validated analysis detected a vehicle"
        elif booking:
            starts_at = parse_datetime(booking["start_time"])
            status = (
                "Occupied" if booking["status"] == "Occupied"
                else "Scheduled" if starts_at > now
                else "Reserved"
            )
            target = starts_at if status == "Scheduled" else parse_datetime(booking["end_time"])
            remaining = format_remaining((target - now).total_seconds())
        else:
            booking = expired_booking
            if observed_vacant:
                status = "Available"
                remaining = "Latest validated analysis reports empty"
                booking = None
            elif observed and observed["status"] == "VACANT":
                if booking and booking.get("occupied"):
                    status = "Occupied"
                    remaining = "Expired booking; waiting for validated vacancy"
                else:
                    status = "Unverified"
                    remaining = "Latest camera result did not confirm vacancy"
                    booking = None
            elif booking and booking.get("occupied"):
                status = "Occupied"
                remaining = "Expired booking; vehicle departure not confirmed"
            elif booking:
                status = "Unverified"
                remaining = "Expired booking; waiting for a post-expiry vacancy check"
                booking = None
            else:
                status = "Unverified"
                remaining = "No validated parking-video status is stored"

        slots.append({
            **slot,
            "status": status,
            "booking_id": booking["booking_id"] if booking else None,
            "name": booking["name"] if booking else "",
            "phone": booking["phone"] if booking else "",
            "vehicle_number": (
                booking["registration_number"] if booking else ""
            ),
            "start_time": booking["start_time"] if booking else "",
            "end_time": booking["end_time"] if booking else "",
            "remaining": remaining,
            "camera_status": live_observations.get(slot["slot_id"], {}).get("status", "STALE"),
            "camera_observed_at": live_observations.get(slot["slot_id"], {}).get("observed_at", ""),
            "physical_status": physical_status,
            "booking_status": booking["status"] if booking else "None",
        })

    return slots


def bookings_data(
    db: ParkingDatabase = database,
) -> list[dict[str, Any]]:
    """Return booking records as dictionaries, without a Pandas dependency."""
    return db.list_bookings()


def bookings_expiring_soon(
    db: ParkingDatabase = database,
) -> list[dict[str, Any]]:
    now = now_local()
    horizon = now + timedelta(minutes=EXPIRING_SOON_MINUTES)

    return [
        booking
        for booking in db.list_bookings()
        if booking["status"] in {"Reserved", "Occupied"}
        and now <= parse_datetime(booking["end_time"]) <= horizon
    ]


def video_movement_metrics(analysis: dict[str, Any] | None) -> dict[str, int] | None:
    """Summarize unique IDs in the final frame of a completed video analysis."""
    if not analysis:
        return None
    final_frame = analysis.get("current_vehicles") or []
    tracked = analysis.get("tracked_vehicles") or []
    active_by_id = {
        int(item["track_id"]): item
        for item in final_frame
        if item.get("track_id") is not None
    }
    detected_ids = {
        int(item["track_id"])
        for item in tracked
        if item.get("track_id") is not None
    }
    return {
        "moving": sum(item.get("moving") is True for item in active_by_id.values()),
        "stationary": sum(item.get("stationary") is True for item in active_by_id.values()),
        "active_tracking_ids": len(active_by_id),
        "correctly_detected_vehicles": len(detected_ids),
    }
