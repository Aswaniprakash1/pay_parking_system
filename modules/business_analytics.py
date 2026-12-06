"""Database-derived business analytics for the administrator dashboard.

Amounts remain in minor currency units internally and are always labelled as
recorded demo payments. Booking utilization is an estimate from booked time;
current occupancy is taken from validated current slot states.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from io import BytesIO
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from config import APP_TIMEZONE
from utils.helpers import now_local, parse_datetime


BOOKING_STATUSES = ("Reserved", "Occupied", "Completed", "Expired", "Cancelled")
SUCCESSFUL_REFUND_STATUSES = {"simulated", "succeeded", "refunded", "processed", "completed"}
OCCUPANCY_EVENT_TYPES = {"VEHICLE_PARKED", "SLOT_OCCUPIED", "OCCUPANCY_CONFIRMED"}


def _table_exists(connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def load_business_analytics_data(db) -> dict[str, Any]:
    """Read only the aggregate-safe fields required by the dashboard."""
    with db.connect() as connection:
        users = [dict(row) for row in connection.execute(
            "SELECT user_id,created_at FROM Users ORDER BY user_id"
        )]
        vehicle_count = int(connection.execute("SELECT COUNT(*) FROM Vehicles").fetchone()[0])
        vehicle_category_counts = {
            str(row["vehicle_type"]): int(row["count"])
            for row in connection.execute(
                "SELECT vehicle_type,COUNT(*) AS count FROM Vehicles GROUP BY vehicle_type"
            )
        }
        bookings = [dict(row) for row in connection.execute(
            "SELECT booking_id,slot_id,start_time,end_time,status,occupied,created_at "
            "FROM Parking_Bookings ORDER BY created_at"
        )]
        payments = [dict(row) for row in connection.execute(
            "SELECT payment_id AS transaction_id,booking_id,amount_minor,status,created_at,"
            "'booking' AS transaction_type FROM Payments"
        )]
        extensions = []
        if _table_exists(connection, "Booking_Extensions"):
            extensions = [dict(row) for row in connection.execute(
                "SELECT transaction_id,booking_id,amount_minor,status,created_at,"
                "'extension' AS transaction_type FROM Booking_Extensions"
            )]
        refunds = []
        if _table_exists(connection, "Refunds"):
            refunds = [dict(row) for row in connection.execute(
                "SELECT refund_id,booking_id,amount_minor,status,created_at FROM Refunds"
            )]
        alerts = []
        if _table_exists(connection, "Parking_Alerts"):
            alerts = [dict(row) for row in connection.execute(
                "SELECT a.booking_id,b.slot_id,b.end_time,a.created_at,a.vehicle_detected "
                "FROM Parking_Alerts a JOIN Parking_Bookings b USING(booking_id) "
                "ORDER BY a.created_at DESC"
            )]
        detection_events = []
        if _table_exists(connection, "Parking_Detection_Events"):
            detection_events = [dict(row) for row in connection.execute(
                "SELECT event_id,slot_id,validation,review_status,reason_code,created_at "
                "FROM Parking_Detection_Events ORDER BY created_at DESC"
            )]
        slot_events = []
        if _table_exists(connection, "Parking_Slot_Events"):
            slot_events = [dict(row) for row in connection.execute(
                "SELECT slot_id,event_type,created_at FROM Parking_Slot_Events"
            )]
        emergencies = []
        if _table_exists(connection, "Emergency_Incidents"):
            emergencies = [dict(row) for row in connection.execute(
                "SELECT incident_id,status,created_at,updated_at FROM Emergency_Incidents "
                "ORDER BY created_at DESC"
            )]
    return {
        "users": users,
        "vehicle_count": vehicle_count,
        "vehicle_category_counts": vehicle_category_counts,
        "bookings": bookings,
        "transactions": payments + extensions,
        "refunds": refunds,
        "alerts": alerts,
        "detection_events": detection_events,
        "slot_events": slot_events,
        "emergencies": emergencies,
    }


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.astimezone(APP_TIMEZONE).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    return parse_datetime(str(value)).date()


def _timestamp(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    try:
        return parse_datetime(str(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _month_start(day: date) -> date:
    return date(day.year, day.month, 1)


def _previous_month(day: date) -> date:
    first = _month_start(day)
    return date(first.year - (first.month == 1), 12 if first.month == 1 else first.month - 1, 1)


def _next_month(day: date) -> date:
    first = _month_start(day)
    return date(first.year + (first.month == 12), 1 if first.month == 12 else first.month + 1, 1)


def _in_range(stamp: datetime | None, start: date, end: date) -> bool:
    return bool(stamp and start <= stamp.date() <= end)


def _unique_transactions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        transaction_id = row.get("transaction_id")
        if transaction_id in (None, ""):
            transaction_id = "unidentified:" + "|".join(str(row.get(field) or "") for field in (
                "booking_id", "transaction_type", "amount_minor", "status", "created_at"
            ))
        transaction_id = str(transaction_id)
        unique.setdefault(transaction_id, {**row, "transaction_id": transaction_id})
    return list(unique.values())


def _net_amount_for_period(
    transactions: list[dict[str, Any]], refunds: list[dict[str, Any]], start: date | None = None,
    end: date | None = None,
) -> int:
    def in_period(stamp: datetime | None) -> bool:
        return stamp is not None and (start is None or stamp.date() >= start) and (end is None or stamp.date() <= end)

    received = sum(
        int(row.get("amount_minor") or 0)
        for row in transactions
        if str(row.get("status", "")).lower() == "succeeded"
        and in_period(_timestamp(row.get("created_at")))
    )
    refunded = sum(
        int(row.get("amount_minor") or 0)
        for row in refunds
        if str(row.get("status", "")).lower() in SUCCESSFUL_REFUND_STATUSES
        and in_period(_timestamp(row.get("created_at")))
    )
    return received - refunded


def _booked_minutes(bookings: list[dict[str, Any]], start: datetime, end: datetime) -> int:
    """Return per-slot union of booked intervals, so overlapping rows do not double count."""
    by_slot: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    for booking in bookings:
        if str(booking.get("status", "")).lower() == "cancelled":
            continue
        begin, finish = _timestamp(booking.get("start_time")), _timestamp(booking.get("end_time"))
        if not begin or not finish or finish <= begin:
            continue
        begin, finish = max(begin, start), min(finish, end)
        if finish > begin:
            by_slot[str(booking.get("slot_id") or "")].append((begin, finish))
    total_seconds = 0
    for intervals in by_slot.values():
        intervals.sort(key=lambda pair: pair[0])
        left = right = None
        for begin, finish in intervals:
            if right is None or begin > right:
                if left is not None:
                    total_seconds += int((right - left).total_seconds())
                left, right = begin, finish
            elif finish > right:
                right = finish
        if left is not None:
            total_seconds += int((right - left).total_seconds())
    return total_seconds // 60


def _utilization_percent(bookings: list[dict[str, Any]], active_slots: int, start: date, end: date) -> float:
    if active_slots <= 0 or end <= start:
        return 0.0
    begin = datetime.combine(start, time.min, tzinfo=APP_TIMEZONE)
    finish = datetime.combine(end, time.min, tzinfo=APP_TIMEZONE)
    minutes = _booked_minutes(bookings, begin, finish)
    capacity = active_slots * int((finish - begin).total_seconds() // 60)
    return (minutes / capacity * 100.0) if capacity > 0 else 0.0


def _daily_series(
    bookings: list[dict[str, Any]], transactions: list[dict[str, Any]], refunds: list[dict[str, Any]],
    start: date, end: date, active_slots: int,
) -> list[dict[str, Any]]:
    transaction_by_day: Counter[date] = Counter()
    for row in transactions:
        stamp = _timestamp(row.get("created_at"))
        if stamp and str(row.get("status", "")).lower() == "succeeded" and start <= stamp.date() <= end:
            transaction_by_day[stamp.date()] += int(row.get("amount_minor") or 0)
    refund_by_day: Counter[date] = Counter()
    for row in refunds:
        stamp = _timestamp(row.get("created_at"))
        if stamp and str(row.get("status", "")).lower() in SUCCESSFUL_REFUND_STATUSES and start <= stamp.date() <= end:
            refund_by_day[stamp.date()] += int(row.get("amount_minor") or 0)
    bookings_by_day: Counter[date] = Counter()
    for row in bookings:
        stamp = _timestamp(row.get("created_at"))
        if _in_range(stamp, start, end):
            bookings_by_day[stamp.date()] += 1

    result = []
    day = start
    while day <= end:
        next_day = day + timedelta(days=1)
        utilization = _utilization_percent(bookings, active_slots, day, next_day)
        result.append({
            "date": day.isoformat(),
            "recorded_demo_payment_minor": transaction_by_day[day] - refund_by_day[day],
            "bookings": bookings_by_day[day],
            "booked_utilization_percent": round(utilization, 2),
        })
        day = next_day
    return result


def _monthly_series(
    bookings: list[dict[str, Any]], transactions: list[dict[str, Any]], refunds: list[dict[str, Any]],
    active_slots: int, now: datetime,
) -> list[dict[str, Any]]:
    current = _month_start(now.date())
    starts = []
    cursor = current
    for _ in range(11):
        cursor = _previous_month(cursor)
        starts.append(cursor)
    starts.reverse()
    starts.append(current)
    result = []
    for month in starts:
        following = _next_month(month)
        month_end = min(following - timedelta(days=1), now.date())
        month_limit = month_end
        month_transactions = _net_amount_for_period(transactions, refunds, month, month_limit)
        booking_count = sum(
            1 for row in bookings if _in_range(_timestamp(row.get("created_at")), month, month_limit)
        )
        utilization_end = now.date() + timedelta(days=1) if month == current else following
        result.append({
            "month": month.strftime("%Y-%m"),
            "recorded_demo_payment_minor": month_transactions,
            "bookings": booking_count,
            "booked_utilization_percent": round(
                _utilization_percent(bookings, active_slots, month, utilization_end), 2
            ),
        })
    return result


def monthly_revenue_for_year(data: dict[str, Any], year: int) -> dict[str, Any]:
    """Return January–December paid revenue and booking counts for one local calendar year."""
    if not 1900 <= int(year) <= 9999:
        raise ValueError("Choose a valid calendar year.")
    transactions = _unique_transactions(list(data.get("transactions") or []))
    refunds = list(data.get("refunds") or [])
    bookings = list(data.get("bookings") or [])
    months = []
    for month in range(1, 13):
        begin = date(int(year), month, 1)
        finish = _next_month(begin) - timedelta(days=1)
        successful = [
            row for row in transactions
            if str(row.get("status", "")).lower() == "succeeded"
            and _in_range(_timestamp(row.get("created_at")), begin, finish)
        ]
        gross = sum(int(row.get("amount_minor") or 0) for row in successful)
        refunds_total = sum(
            int(row.get("amount_minor") or 0)
            for row in refunds
            if str(row.get("status", "")).lower() in SUCCESSFUL_REFUND_STATUSES
            and _in_range(_timestamp(row.get("created_at")), begin, finish)
        )
        booking_count = sum(
            1 for row in bookings
            if _in_range(_timestamp(row.get("created_at")), begin, finish)
        )
        months.append({
            "month": begin.strftime("%B"),
            "month_number": month,
            "successful_transactions": len(successful),
            "successful_payment_minor": gross,
            "refund_minor": refunds_total,
            "revenue_minor": gross - refunds_total,
            "bookings": booking_count,
        })
    return {
        "year": int(year),
        "months": months,
        "total_successful_payment_minor": sum(row["successful_payment_minor"] for row in months),
        "total_refund_minor": sum(row["refund_minor"] for row in months),
        "total_revenue_minor": sum(row["revenue_minor"] for row in months),
        "total_bookings": sum(row["bookings"] for row in months),
    }


def daily_revenue_for_month(data: dict[str, Any], year: int, month: int) -> list[dict[str, Any]]:
    """Return each local calendar day’s successful-payment revenue and refund breakdown."""
    if not 1900 <= int(year) <= 9999 or not 1 <= int(month) <= 12:
        raise ValueError("Choose a valid calendar month.")
    first = date(int(year), int(month), 1)
    following = _next_month(first)
    transactions = _unique_transactions(list(data.get("transactions") or []))
    refunds = list(data.get("refunds") or [])
    payments_by_day: Counter[date] = Counter()
    counts_by_day: Counter[date] = Counter()
    refunds_by_day: Counter[date] = Counter()
    for row in transactions:
        stamp = _timestamp(row.get("created_at"))
        if stamp and first <= stamp.date() < following and str(row.get("status", "")).lower() == "succeeded":
            payments_by_day[stamp.date()] += int(row.get("amount_minor") or 0)
            counts_by_day[stamp.date()] += 1
    for row in refunds:
        stamp = _timestamp(row.get("created_at"))
        if stamp and first <= stamp.date() < following and str(row.get("status", "")).lower() in SUCCESSFUL_REFUND_STATUSES:
            refunds_by_day[stamp.date()] += int(row.get("amount_minor") or 0)
    result = []
    day = first
    while day < following:
        gross = payments_by_day[day]
        refund = refunds_by_day[day]
        result.append({
            "date": day.isoformat(),
            "successful_transactions": counts_by_day[day],
            "successful_payment_minor": gross,
            "refund_minor": refund,
            "revenue_minor": gross - refund,
        })
        day += timedelta(days=1)
    return result


def compute_business_analytics(
    data: dict[str, Any], active_slots: int, slot_states: list[dict[str, Any]],
    start_date: date | datetime | str, end_date: date | datetime | str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Calculate dashboard KPIs and time-series from database-derived records."""
    start, end = _as_date(start_date), _as_date(end_date)
    if end < start:
        raise ValueError("The analytics end date must be on or after the start date.")
    current = (now or now_local()).astimezone(APP_TIMEZONE)
    current_month = _month_start(current.date())
    next_current_month = _next_month(current_month)
    previous_month = _previous_month(current_month)
    bookings = list(data.get("bookings") or [])
    transactions = _unique_transactions(list(data.get("transactions") or []))
    refunds = list(data.get("refunds") or [])
    users = list(data.get("users") or [])

    state_counts = Counter(str(row.get("status", "Unverified")) for row in slot_states)
    occupied = int(state_counts["Occupied"])
    available = int(state_counts["Available"])
    reserved = int(state_counts["Reserved"] + state_counts["Scheduled"])
    booking_status_counts = Counter(str(row.get("status", "Unknown")) for row in bookings)

    transaction_status_counts = Counter(str(row.get("status", "unknown")).lower() for row in transactions)
    successful_transactions = [row for row in transactions if str(row.get("status", "")).lower() == "succeeded"]
    cancelled_transactions = [
        row for row in transactions if str(row.get("status", "")).lower() in {"cancelled", "canceled"}
    ]
    today = current.date()
    previous_month_end = current_month - timedelta(days=1)
    total_recorded = _net_amount_for_period(transactions, refunds)
    today_recorded = _net_amount_for_period(transactions, refunds, today, today)
    current_month_recorded = _net_amount_for_period(transactions, refunds, current_month, today)
    previous_month_recorded = _net_amount_for_period(transactions, refunds, previous_month, previous_month_end)

    def count_created(rows: list[dict[str, Any]], begin: date, finish: date) -> int:
        return sum(1 for row in rows if _in_range(_timestamp(row.get("created_at")), begin, finish))

    current_month_bookings = count_created(bookings, current_month, today)
    previous_month_bookings = count_created(bookings, previous_month, previous_month_end)
    current_month_customers = count_created(users, current_month, today)
    previous_month_customers = count_created(users, previous_month, previous_month_end)

    selected_bookings = [
        row for row in bookings
        if _in_range(_timestamp(row.get("created_at")), start, end)
    ]
    utilization_bookings = [row for row in bookings if str(row.get("status", "")).lower() != "cancelled"]
    booked_durations = []
    peak_hours: Counter[int] = Counter()
    slot_bookings: Counter[str] = Counter()
    for row in selected_bookings:
        if str(row.get("status", "")).lower() == "cancelled":
            continue
        begin, finish = _timestamp(row.get("start_time")), _timestamp(row.get("end_time"))
        if begin and finish and finish > begin:
            booked_durations.append((finish - begin).total_seconds() / 60)
            if start <= begin.date() <= end:
                peak_hours[begin.hour] += 1
        slot_bookings[str(row.get("slot_id") or "Unknown")] += 1

    daily = _daily_series(bookings, transactions, refunds, start, end, active_slots)
    monthly = _monthly_series(bookings, transactions, refunds, active_slots, current)
    this_utilization = _utilization_percent(utilization_bookings, active_slots, current_month, today + timedelta(days=1))
    previous_utilization = _utilization_percent(utilization_bookings, active_slots, previous_month, current_month)

    alerts = list(data.get("alerts") or [])
    detections = list(data.get("detection_events") or [])
    emergencies = list(data.get("emergencies") or [])
    failed_payments = [row for row in transactions if str(row.get("status", "")).lower() == "failed"]
    expired_rows = [row for row in bookings if row.get("status") == "Expired"]
    wrong_events = [row for row in detections if row.get("validation") == "Wrongly Parked"]
    open_exceptions = [row for row in detections if row.get("review_status") == "open"]
    overstay_alerts = [row for row in alerts if bool(row.get("vehicle_detected"))]
    occupancy_events = [
        row for row in data.get("slot_events", [])
        if str(row.get("event_type", "")).upper() in OCCUPANCY_EVENT_TYPES
    ]
    historical_occupied_frequency: Counter[str] = Counter(
        str(row.get("slot_id")) for row in occupancy_events if row.get("slot_id")
    )

    return {
        "range_start": start,
        "range_end": end,
        "generated_at": current,
        "active_slots": int(active_slots),
        "total_registered_customers": len(users),
        "registered_vehicles": int(data.get("vehicle_count") or 0),
        "vehicle_category_counts": {
            str(name): int(count)
            for name, count in (data.get("vehicle_category_counts") or {}).items()
        },
        "total_bookings": len(bookings),
        "occupied_slots": occupied,
        "available_slots": available,
        "reserved_slots": reserved,
        "unverified_slots": max(0, int(active_slots) - occupied - available - reserved),
        "slot_state_rows": [
            {"slot_id": row.get("slot_id"), "status": row.get("status"),
             "camera_status": row.get("camera_status"),
             "camera_observed_at": row.get("camera_observed_at")}
            for row in slot_states
        ],
        "occupancy_percent": occupied / active_slots * 100.0 if active_slots else 0.0,
        "total_recorded_demo_payment_minor": total_recorded,
        "successful_payment_count": len(successful_transactions),
        "cancelled_payment_count": len(cancelled_transactions),
        "cancelled_payment_amount_minor": sum(int(row.get("amount_minor") or 0) for row in cancelled_transactions),
        "today_recorded_payment_minor": today_recorded,
        "current_month_recorded_payment_minor": current_month_recorded,
        "previous_month_recorded_payment_minor": previous_month_recorded,
        "month_over_month_payment_percent": _percent_change(current_month_recorded, previous_month_recorded),
        "month_over_month_bookings_percent": _percent_change(current_month_bookings, previous_month_bookings),
        "month_over_month_customers_percent": _percent_change(current_month_customers, previous_month_customers),
        "payment_status_counts": dict(transaction_status_counts),
        "daily_series": daily,
        "monthly_series": monthly,
        "booking_status_counts": {status: int(booking_status_counts[status]) for status in BOOKING_STATUSES},
        "today_bookings": count_created(bookings, today, today),
        "current_month_bookings": current_month_bookings,
        "previous_month_bookings": previous_month_bookings,
        "active_bookings": booking_status_counts["Reserved"] + booking_status_counts["Occupied"],
        "completed_bookings": booking_status_counts["Completed"],
        "expired_bookings": booking_status_counts["Expired"],
        "cancelled_bookings": booking_status_counts["Cancelled"],
        "most_booked_slots": slot_bookings.most_common(8),
        "report_bookings": [
            {"booking_id": row.get("booking_id"), "slot_id": row.get("slot_id"),
             "start_time": row.get("start_time"), "end_time": row.get("end_time"),
             "status": row.get("status"), "created_at": row.get("created_at")}
            for row in selected_bookings
        ],
        "average_booked_duration_minutes": (
            sum(booked_durations) / len(booked_durations) if booked_durations else None
        ),
        "peak_hours": sorted(peak_hours.items(), key=lambda pair: (-pair[1], pair[0])),
        "daily_utilization": daily,
        "current_month_utilization_percent": this_utilization,
        "previous_month_utilization_percent": previous_utilization,
        "most_frequently_occupied_slots": historical_occupied_frequency.most_common(8),
        "historical_occupancy_frequency_available": bool(historical_occupied_frequency),
        "expired_booking_rows": sorted(expired_rows, key=lambda row: row.get("end_time", ""), reverse=True),
        "overstay_alert_rows": sorted(overstay_alerts, key=lambda row: row.get("created_at", ""), reverse=True),
        "wrong_parking_rows": sorted(wrong_events, key=lambda row: row.get("created_at", ""), reverse=True),
        "emergency_rows": sorted(emergencies, key=lambda row: row.get("created_at", ""), reverse=True),
        "failed_payment_rows": sorted(failed_payments, key=lambda row: row.get("created_at", ""), reverse=True),
        "parking_exception_rows": sorted(open_exceptions, key=lambda row: row.get("created_at", ""), reverse=True),
        "current_month_customers": current_month_customers,
        "previous_month_customers": previous_month_customers,
        "monthly_comparison": {
            "payment_current": current_month_recorded,
            "payment_previous": previous_month_recorded,
            "bookings_current": current_month_bookings,
            "bookings_previous": previous_month_bookings,
            "customers_current": current_month_customers,
            "customers_previous": previous_month_customers,
            "utilization_current": this_utilization,
            "utilization_previous": previous_utilization,
        },
    }


def _percent_change(current: float, previous: float) -> float | None:
    if previous == 0:
        return 0.0 if current == 0 else None
    return (current - previous) / abs(previous) * 100.0


def make_report_rows(analytics: dict[str, Any], report_type: str) -> list[dict[str, Any]]:
    """Build PII-minimized CSV rows with explicit generation time and period."""
    generated = analytics["generated_at"].isoformat()
    start, end = analytics["range_start"], analytics["range_end"]
    label = report_type.strip().lower()
    report_start, report_end = start, end
    rows: list[dict[str, Any]]
    if label in {"daily", "weekly", "monthly", "parking utilization"}:
        series = analytics["daily_series"]
        if label == "daily":
            report_start = report_end = end
            series = [row for row in series if row["date"] == end.isoformat()]
        elif label == "weekly":
            report_start = max(start, end - timedelta(days=6))
            series = [row for row in series if report_start.isoformat() <= row["date"] <= end.isoformat()]
        elif label == "monthly":
            report_start = max(start, _month_start(end))
            series = [row for row in series if report_start.isoformat() <= row["date"] <= end.isoformat()]
        rows = [
            {"date": row["date"], "bookings": row["bookings"],
             "recorded_demo_payment_minor": row["recorded_demo_payment_minor"],
             "booked_utilization_percent_estimate": row["booked_utilization_percent"]}
            for row in series
        ]
    elif label == "revenue":
        # Revenue is exported as daily aggregates, without customer or vehicle IDs.
        rows = [{"date": row["date"], "recorded_demo_payment_minor": row["recorded_demo_payment_minor"]}
                for row in analytics["daily_series"] if row["recorded_demo_payment_minor"] != 0]
    elif label == "booking":
        rows = [
            {"booking_id": row.get("booking_id"), "slot_id": row.get("slot_id"),
             "start_time": row.get("start_time"), "end_time": row.get("end_time"),
             "status": row.get("status"), "created_at": row.get("created_at")}
            for row in analytics.get("report_bookings", [])
        ]
    elif label == "vehicle categories":
        rows = [
            {"vehicle_type": name, "registered_vehicle_count": count}
            for name, count in sorted(analytics.get("vehicle_category_counts", {}).items())
        ]
    elif label == "expired bookings":
        rows = [
            {"booking_id": row.get("booking_id"), "slot_id": row.get("slot_id"),
             "end_time": row.get("end_time"), "status": row.get("status"),
             "created_at": row.get("created_at")}
            for row in analytics.get("expired_booking_rows", [])
            if _in_range(_timestamp(row.get("created_at")), start, end)
        ]
    elif label == "emergency alerts":
        rows = [
            {"incident_id": row.get("incident_id"), "status": row.get("status"),
             "created_at": row.get("created_at"), "updated_at": row.get("updated_at")}
            for row in analytics.get("emergency_rows", [])
            if _in_range(_timestamp(row.get("created_at")), start, end)
        ]
    elif label == "overstay alerts":
        rows = [
            {"booking_id": row.get("booking_id"), "slot_id": row.get("slot_id"),
             "end_time": row.get("end_time"), "created_at": row.get("created_at"),
             "vehicle_detected": row.get("vehicle_detected")}
            for row in analytics.get("overstay_alert_rows", [])
            if _in_range(_timestamp(row.get("created_at")), start, end)
        ]
    elif label == "wrong parking":
        rows = [
            {"event_id": row.get("event_id"), "track_id": row.get("track_id"),
             "vehicle_type": row.get("vehicle_type"), "slot_id": row.get("slot_id"),
             "reason_code": row.get("reason_code"), "review_status": row.get("review_status"),
             "created_at": row.get("created_at")}
            for row in analytics.get("wrong_parking_rows", [])
            if _in_range(_timestamp(row.get("created_at")), start, end)
        ]
    elif label == "parking occupancy":
        rows = list(analytics.get("slot_state_rows", []))
    else:
        raise ValueError("Choose an available ParkAI report type.")

    if not rows:
        rows = [{"message": "No records for the selected report and date range."}]
    return [
        {"report_type": report_type, "period_start": report_start.isoformat(),
         "period_end": report_end.isoformat(), "report_generated_at": generated, **row}
        for row in rows
    ]


def make_report_xlsx(rows: list[dict[str, Any]], sheet_name: str = "ParkAI Report") -> bytes:
    """Create a minimal standards-compliant .xlsx workbook without optional engines."""
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_namespace = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    content_ns = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("", namespace)
    ET.register_namespace("r", rel_namespace)
    headers = list(dict.fromkeys(key for row in rows for key in row)) or ["No records"]

    def column_name(number: int) -> str:
        result = ""
        while number:
            number, rem = divmod(number - 1, 26)
            result = chr(65 + rem) + result
        return result

    sheet = ET.Element(f"{{{namespace}}}worksheet")
    sheet_data = ET.SubElement(sheet, f"{{{namespace}}}sheetData")
    for row_number, values in enumerate([headers] + [[row.get(h, "") for h in headers] for row in rows], 1):
        row_element = ET.SubElement(sheet_data, f"{{{namespace}}}row", {"r": str(row_number)})
        for index, value in enumerate(values, 1):
            cell = ET.SubElement(row_element, f"{{{namespace}}}c", {"r": f"{column_name(index)}{row_number}"})
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                ET.SubElement(cell, f"{{{namespace}}}v").text = str(value)
            else:
                cell.set("t", "inlineStr")
                inline = ET.SubElement(cell, f"{{{namespace}}}is")
                text_element = ET.SubElement(inline, f"{{{namespace}}}t")
                text_element.text = "" if value is None else str(value)

    workbook = ET.Element(f"{{{namespace}}}workbook")
    sheets = ET.SubElement(workbook, f"{{{namespace}}}sheets")
    ET.SubElement(sheets, f"{{{namespace}}}sheet", {
        "name": sheet_name[:31], "sheetId": "1", f"{{{rel_namespace}}}id": "rId1"
    })
    root_rels = ET.Element(f"{{{package_rel}}}Relationships")
    ET.SubElement(root_rels, f"{{{package_rel}}}Relationship", {
        "Id": "rId1", "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
        "Target": "xl/workbook.xml",
    })
    workbook_rels = ET.Element(f"{{{package_rel}}}Relationships")
    ET.SubElement(workbook_rels, f"{{{package_rel}}}Relationship", {
        "Id": "rId1", "Type": f"{rel_namespace}/worksheet", "Target": "worksheets/sheet1.xml",
    })
    content_types = ET.Element(f"{{{content_ns}}}Types")
    ET.SubElement(content_types, f"{{{content_ns}}}Default", {
        "Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml",
    })
    ET.SubElement(content_types, f"{{{content_ns}}}Default", {
        "Extension": "xml", "ContentType": "application/xml",
    })
    ET.SubElement(content_types, f"{{{content_ns}}}Override", {
        "PartName": "/xl/workbook.xml",
        "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
    })
    ET.SubElement(content_types, f"{{{content_ns}}}Override", {
        "PartName": "/xl/worksheets/sheet1.xml",
        "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
    })
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", ET.tostring(content_types, encoding="utf-8", xml_declaration=True))
        archive.writestr("_rels/.rels", ET.tostring(root_rels, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/workbook.xml", ET.tostring(workbook, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/_rels/workbook.xml.rels", ET.tostring(workbook_rels, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet, encoding="utf-8", xml_declaration=True))
    return output.getvalue()
