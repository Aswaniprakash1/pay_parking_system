"""Streamlit renderer for ParkAI's database-backed admin business analytics."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from modules.business_analytics import (
    compute_business_analytics,
    load_business_analytics_data,
    daily_revenue_for_month,
    make_report_rows,
    make_report_xlsx,
    monthly_revenue_for_year,
)
from modules.dashboard import slot_overview
from modules.platform_features import platform as platform_features
from utils.helpers import now_local, parse_datetime
from utils.table_display import records_to_csv, render_records_table


def _money(amount_minor: int | float) -> str:
    return f"₹{float(amount_minor or 0) / 100:,.2f}"


def _delta_text(current: float, previous: float) -> str:
    if previous == 0:
        return "↑ New activity" if current > 0 else "— No change"
    change = (current - previous) / abs(previous) * 100
    if change > 0:
        return f"↑ {change:.1f}% vs previous month"
    if change < 0:
        return f"↓ {abs(change):.1f}% vs previous month"
    return "— No change"


def _chart(title: str, labels: list[str], values: list[float], ylabel: str, *, color: str | list[str] = "#38BDF8", kind: str = "bar") -> None:
    if not labels:
        st.info("No records are available for this chart in the selected period.")
        return
    fig, axis = plt.subplots(figsize=(7.4, 3.4))
    fig.patch.set_facecolor("#0B1220")
    axis.set_facecolor("#111827")
    axis.tick_params(colors="#CBD5E1", labelsize=8)
    for spine in axis.spines.values():
        spine.set_color("#334155")
    positions = list(range(len(labels)))
    if kind == "line":
        axis.plot(positions, values, color=color, marker="o", linewidth=2)
        axis.fill_between(positions, values, color=color, alpha=0.12)
    else:
        axis.bar(positions, values, color=color, width=0.72)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=35 if len(labels) > 8 else 18, ha="right")
    axis.set_title(title, color="#F8FAFC", fontsize=12, pad=12)
    axis.set_ylabel(ylabel, color="#CBD5E1")
    axis.grid(axis="y", color="#334155", alpha=0.45, linewidth=0.7)
    axis.set_axisbelow(True)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def _chart_payment_states(counts: dict[str, int]) -> None:
    states = [("Successful", counts.get("succeeded", 0), "#22C55E"),
              ("Failed", counts.get("failed", 0), "#F87171")]
    other = sum(value for key, value in counts.items() if key not in {"succeeded", "failed"})
    if other:
        states.append(("Other", other, "#FACC15"))
    _chart("Successful vs failed payment transactions",
           [row[0] for row in states], [row[1] for row in states], "Transactions",
           color=[row[2] for row in states])


def _safe_rows(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    return [{field: row.get(field) for field in fields} for row in rows]


def _within_date_range(value: Any, first_day, last_day) -> bool:
    """Keep undated alerts visible; apply the date filter when a timestamp exists."""
    try:
        alert_day = parse_datetime(str(value)).date()
    except (TypeError, ValueError, OverflowError):
        return True
    return first_day <= alert_day <= last_day


def _admin_alert_rows(db, slot_states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build an admin alert view from existing durable notifications and validated events."""
    current = now_local()
    rows: list[dict[str, Any]] = []
    for alert in db.list_alerts():
        end = parse_datetime(alert["end_time"])
        elapsed = max(0, int((current - end).total_seconds()))
        alert_type = "Vehicle overstay" if alert.get("vehicle_detected") else "Booking expired"
        rows.append({
            "Alert ID": f"PA-{alert['alert_id']}",
            "Booking ID": alert.get("booking_id") or "—",
            "Expiry time": alert.get("end_time") or "—",
            "Vehicle number": alert.get("registration_number") or "—",
            "Slot ID": alert.get("slot_id") or "—",
            "Customer name": alert.get("name") or "—",
            "Alert type": alert_type,
            "Alert message": alert.get("message") or (
                f"{alert_type}. Overdue {elapsed // 3600}h {(elapsed % 3600) // 60}m."
            ),
            "Timestamp": alert.get("created_at"),
            "Severity": "Critical" if alert.get("vehicle_detected") else "Warning",
            "Status": alert.get("status") or "New",
            "source": "parking_alert",
            "source_id": alert["alert_id"],
        })

    for event in db.detection_events():
        validation = str(event.get("validation") or "")
        if validation not in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"}:
            continue
        review_status = str(event.get("review_status") or "open").lower()
        reason = str(event.get("reason_code") or validation)
        unauthorized = "RESERVED" in reason.upper() or validation == "Unassigned Vehicle"
        alert_type = "Unauthorized vehicle in reserved slot" if unauthorized else "Wrong parking"
        rows.append({
            "Alert ID": event.get("event_id"),
            "Booking ID": event.get("booking_id") or "—",
            "Expiry time": "—",
            "Vehicle number": f"{event.get('vehicle_type') or 'Vehicle'} · track {event.get('track_id') or '—'}",
            "Slot ID": event.get("slot_id") or "—",
            "Customer name": "—",
            "Alert type": alert_type,
            "Alert message": f"{alert_type}: {reason.replace('_', ' ').lower()}.",
            "Timestamp": event.get("created_at"),
            "Severity": "Critical" if review_status in {"open", "acknowledged"} else "Information",
            "Status": {"open": "New", "acknowledged": "Acknowledged", "resolved": "Resolved", "verified": "Resolved"}.get(review_status, "New"),
            "source": "detection_event",
            "source_id": event.get("event_id"),
        })

    for incident in platform_features.incidents():
        state = str(incident.get("status") or "open").lower()
        rows.append({
            "Alert ID": incident.get("incident_id"),
            "Booking ID": "—",
            "Expiry time": "—",
            "Vehicle number": "—",
            "Slot ID": "—",
            "Customer name": incident.get("customer_name") or incident.get("username") or "—",
            "Alert type": "Emergency alert",
            "Alert message": (incident.get("description") or "Emergency reported")[:180],
            "Timestamp": incident.get("created_at"),
            "Severity": "Critical" if state == "open" else "Warning" if state == "acknowledged" else "Information",
            "Status": {"open": "New", "acknowledged": "Acknowledged", "resolved": "Resolved"}.get(state, "New"),
            "source": "emergency",
            "source_id": incident.get("incident_id"),
        })

    for booking in db.list_bookings():
        if booking.get("status") not in {"Reserved", "Occupied"}:
            continue
        end = parse_datetime(booking["end_time"])
        remaining = (end - current).total_seconds()
        if 0 <= remaining <= 15 * 60:
            reminder = 5 if remaining <= 5 * 60 else 15
            rows.append({
                "Alert ID": f"EXP-{booking['booking_id']}-{reminder}",
                "Booking ID": booking.get("booking_id") or "—",
                "Expiry time": booking.get("end_time") or "—",
                "Vehicle number": booking.get("registration_number") or "—",
                "Slot ID": booking.get("slot_id") or "—",
                "Customer name": booking.get("name") or "—",
                "Alert type": f"Booking expiring in {reminder} minutes",
                "Alert message": f"Booking expires in {reminder} minutes. Remaining time: {max(1, int(remaining // 60))}m.",
                "Timestamp": current.isoformat(),
                "Severity": "Critical" if reminder == 5 else "Warning",
                "Status": "New",
                "source": "upcoming_booking",
                "source_id": booking["booking_id"],
            })

    for slot in slot_states:
        if slot.get("physical_status") != "Occupied" or slot.get("booking_status") == "Occupied":
            continue
        observed_at = slot.get("camera_observed_at") or "unknown-time"
        rows.append({
            "Alert ID": f"SLOT-{slot['slot_id']}-{observed_at}",
            "Booking ID": slot.get("booking_id") or "—",
            "Expiry time": slot.get("end_time") or "—",
            "Vehicle number": slot.get("vehicle_number") or "—",
            "Slot ID": slot.get("slot_id") or "—",
            "Customer name": slot.get("name") or "—",
            "Alert type": "Unauthorized vehicle in reserved slot" if slot.get("booking_status") == "Reserved" else "Wrong parking",
            "Alert message": "Validated camera occupancy does not match the booking for this slot.",
            "Timestamp": observed_at,
            "Severity": "Critical",
            "Status": "New",
            "source": "slot_conflict",
            "source_id": slot.get("slot_id"),
        })
    return sorted(rows, key=lambda row: str(row.get("Timestamp") or ""), reverse=True)


def _filter_admin_alert_rows(
    rows: list[dict[str, Any]], alert_types: set[str], severities: set[str],
    statuses: set[str], first_day, last_day,
) -> list[dict[str, Any]]:
    """Apply the visible Admin alert filters to recorded and active alert rows."""
    return [
        row for row in rows
        if row["Alert type"] in alert_types
        and row["Severity"] in severities
        and row["Status"] in statuses
        and _within_date_range(row.get("Timestamp"), first_day, last_day)
    ]

def render_admin_emergency_alerts(
    db, slot_states: list[dict[str, Any]] | None = None, *, admin_account_id: str | None = None,
    dashboard: bool = False,
) -> None:
    """Render filterable current alerts and preserve actions on durable alert records."""
    widget_prefix = "admin_dashboard" if dashboard else "admin_alert_page"
    rows = _admin_alert_rows(db, slot_states if slot_states is not None else slot_overview(db))
    if dashboard:
        rows = rows[:12]
        st.subheader("Emergency Alerts & Parking Exceptions")
        st.caption("Live expiry, validated occupancy conflict, camera review, overstay and emergency records.")
    else:
        st.title("Emergency Alerts & Parking Exceptions")
        st.caption("Alerts are drawn from saved booking, detection and emergency records. A booking expiry alone never marks an occupied slot available.")

    if not rows:
        st.success("No current or unresolved alerts are recorded.")
        return

    filter_cols = st.columns(4)
    types = sorted({str(row["Alert type"]) for row in rows})
    severities = [value for value in ("Critical", "Warning", "Information")
                  if any(row["Severity"] == value for row in rows)]
    statuses = [value for value in ("New", "Acknowledged", "Resolved")
                if any(row["Status"] == value for row in rows)]
    selected_types = filter_cols[0].multiselect("Alert type", types, default=types, key=f"{widget_prefix}_type_filter")
    selected_severity = filter_cols[1].multiselect("Severity", severities, default=severities, key=f"{widget_prefix}_severity_filter")
    selected_status = filter_cols[2].multiselect("Alert status", statuses, default=statuses, key=f"{widget_prefix}_status_filter")
    today = now_local().date()
    date_range = filter_cols[3].date_input(
        "Created between", value=(today - timedelta(days=365), today), key=f"{widget_prefix}_date_filter"
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        first_day, last_day = date_range
    else:
        first_day = last_day = date_range
    filtered = _filter_admin_alert_rows(
        rows, set(selected_types), set(selected_severity), set(selected_status), first_day, last_day
    )
    st.caption(f"Showing {len(filtered)} of {len(rows)} recorded or active alert(s).")
    display_fields = (
        "Alert ID", "Booking ID", "Vehicle number", "Customer name", "Slot ID", "Expiry time", "Alert type",
        "Alert message", "Timestamp", "Severity", "Status",
    )
    if filtered:
        render_records_table(_safe_rows(filtered, display_fields), use_container_width=True, hide_index=True)
    else:
        st.info("No alerts match these filters.")

    if dashboard or not admin_account_id:
        return
    actionable = [row for row in filtered if row.get("source") in {"parking_alert", "emergency", "detection_event"}]
    if not actionable:
        return
    options = {f"{row['Alert ID']} · {row['Alert type']} · {row['Status']}": row for row in actionable}
    with st.form("admin_update_emergency_alert"):
        selected_label = st.selectbox("Select a recorded alert", list(options))
        selected = options[selected_label]
        allowed_states = ["Acknowledged", "Resolved"]
        next_state = st.selectbox("Update status", allowed_states)
        resolution = st.text_input("Resolution note", disabled=next_state != "Resolved")
        submit = st.form_submit_button("Save alert status")
    if submit:
        try:
            if selected["source"] == "parking_alert":
                db.update_parking_alert_status(
                    int(selected["source_id"]), admin_account_id, next_state, resolution
                )
            elif selected["source"] == "emergency":
                platform_features.update_incident(
                    str(selected["source_id"]),
                    "acknowledged" if next_state == "Acknowledged" else "resolved",
                    resolution,
                )
            elif selected["source"] == "detection_event":
                if next_state == "Acknowledged":
                    db.acknowledge_detection_event(str(selected["source_id"]), admin_account_id)
                else:
                    if not resolution.strip():
                        raise ValueError("Enter a resolution note to complete camera review.")
                    db.resolve_detection_event(str(selected["source_id"]), "confirmed", resolution)
            else:
                raise ValueError("This active alert is not attached to a saved record and cannot be updated here.")
            st.success("Alert status updated and retained in its source record.")
            st.rerun()
        except Exception as exc:
            st.error(f"Alert status was not changed: {exc}")


def _render_reports(analytics: dict[str, Any]) -> None:
    st.subheader("Report Export")
    st.caption(
        f"Reports use the selected date range and include their period and generation timestamp. "
        f"Data refreshed {analytics['generated_at'].strftime('%d %b %Y, %I:%M:%S %p')} local time."
    )
    report_type = st.selectbox(
        "Report type",
        ["Daily", "Weekly", "Monthly", "Revenue", "Booking", "Parking Utilization",
         "Vehicle Categories", "Expired Bookings", "Emergency Alerts", "Overstay Alerts",
         "Wrong Parking", "Parking Occupancy"],
        key="admin_analytics_report_type",
    )
    rows = make_report_rows(analytics, report_type)
    slug = report_type.lower().replace(" ", "_")
    period = f"{analytics['range_start'].isoformat()}_{analytics['range_end'].isoformat()}"
    col_csv, col_xlsx = st.columns(2)
    col_csv.download_button(
        "Download CSV",
        records_to_csv(rows).encode("utf-8-sig"),
        f"parkai_{slug}_{period}.csv",
        "text/csv",
        key="admin_analytics_download_csv",
    )
    col_xlsx.download_button(
        "Download Excel",
        make_report_xlsx(rows, f"{report_type} Report"),
        f"parkai_{slug}_{period}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="admin_analytics_download_xlsx",
    )


def render_business_analytics_dashboard(db) -> None:
    """Render the six requested admin dashboard sections and report exports."""
    st.title("Admin Dashboard")
    st.markdown(
        '<div class="hero"><h1>Parking operations at a glance</h1>'
        '<p>Current occupancy, recorded demo payments, bookings and operational exceptions.</p></div>',
        unsafe_allow_html=True,
    )
    today = now_local().date()
    filter_cols = st.columns(2)
    range_start = filter_cols[0].date_input(
        "Analytics start date", value=today - timedelta(days=29), key="admin_analytics_start"
    )
    range_end = filter_cols[1].date_input(
        "Analytics end date", value=today, key="admin_analytics_end"
    )
    if range_end < range_start:
        st.error("The end date must be on or after the start date.")
        return

    source_data = load_business_analytics_data(db)
    active_slots = db.list_slots()
    current_slot_states = slot_overview(db)
    analytics = compute_business_analytics(
        source_data, len(active_slots), current_slot_states, range_start, range_end
    )
    st.caption(
        "Amounts below are recorded demo payments; no real money is represented. "
        "Current occupancy uses the latest validated database slot states."
    )

    # 1. Parking Overview
    st.header("1. Parking Overview")
    overview = st.columns(4)
    overview[0].metric("Total active parking slots", analytics["active_slots"])
    overview[1].metric("Available slots", analytics["available_slots"])
    overview[2].metric("Occupied slots", analytics["occupied_slots"])
    overview[3].metric("Reserved slots", analytics["reserved_slots"])
    overview2 = st.columns(4)
    overview2[0].metric("Current parking occupancy", f"{analytics['occupancy_percent']:.1f}%")
    overview2[1].metric("Registered customers", analytics["total_registered_customers"])
    overview2[2].metric("Registered vehicles", analytics["registered_vehicles"])
    overview2[3].metric("Total bookings", analytics["total_bookings"])
    if analytics["unverified_slots"]:
        st.caption(
            f"{analytics['unverified_slots']} active slots have no current validated occupied, available, or reserved state; "
            "they are not counted as available."
        )

    # 2. Revenue Analytics
    st.header("2. Revenue Analytics")
    revenue_cols = st.columns(3)
    revenue_cols[0].metric("Total Revenue", _money(analytics["total_recorded_demo_payment_minor"]))
    revenue_cols[1].metric("Today's Revenue", _money(analytics["today_recorded_payment_minor"]))
    revenue_cols[2].metric(
        "This Month's Revenue", _money(analytics["current_month_recorded_payment_minor"]),
        delta=_delta_text(analytics["current_month_recorded_payment_minor"], analytics["previous_month_recorded_payment_minor"]),
    )
    revenue_cols[2].caption(
        f"Previous month: {_money(analytics['previous_month_recorded_payment_minor'])}"
    )
    payment_cols = st.columns(3)
    payment_cols[0].metric("Total Successful Payments", f"{analytics['successful_payment_count']:,}")
    payment_cols[1].metric("Cancelled Payments", f"{analytics['cancelled_payment_count']:,}")
    payment_cols[2].metric("Cancelled Payment Amount", _money(analytics["cancelled_payment_amount_minor"]))
    payment_cols[2].caption("Cancelled transactions are excluded from revenue.")

    years = {analytics["generated_at"].year}
    for record in source_data.get("transactions", []):
        stamp = record.get("created_at")
        if stamp:
            try:
                years.add(parse_datetime(str(stamp)).year)
            except (TypeError, ValueError):
                continue
    revenue_year = st.selectbox(
        "Revenue year", sorted(years, reverse=True), key="admin_revenue_year"
    )
    annual = monthly_revenue_for_year(source_data, int(revenue_year))
    st.metric(f"{revenue_year} total net revenue", _money(annual["total_revenue_minor"]))
    _chart(
        f"Monthly successful-payment revenue · {revenue_year}",
        [row["month"][:3] for row in annual["months"]],
        [row["revenue_minor"] / 100 for row in annual["months"]],
        "₹ net revenue", color="#38BDF8", kind="line",
    )

    preferred_month = analytics["generated_at"].month if int(revenue_year) == analytics["generated_at"].year else 1
    selected_month = st.selectbox(
        "Daily revenue month", [row["month"] for row in annual["months"]],
        index=preferred_month - 1, key="admin_revenue_month",
    )
    month_number = next(row["month_number"] for row in annual["months"] if row["month"] == selected_month)
    daily_month = daily_revenue_for_month(source_data, int(revenue_year), month_number)
    month_summary = annual["months"][month_number - 1]
    st.caption(
        f"{selected_month} {revenue_year}: {_money(month_summary['revenue_minor'])} net revenue from "
        f"{month_summary['successful_transactions']} unique successful payment transaction(s)."
    )
    _chart(
        f"Daily net revenue · {selected_month} {revenue_year}",
        [row["date"][-2:] for row in daily_month],
        [row["revenue_minor"] / 100 for row in daily_month],
        "₹ net revenue", color="#818CF8", kind="line",
    )
    daily_table = [{
        "Date": row["date"],
        "Successful transactions": row["successful_transactions"],
        "Successful payments": _money(row["successful_payment_minor"]),
        "Refunds": _money(row["refund_minor"]),
        "Net revenue": _money(row["revenue_minor"]),
    } for row in daily_month]
    render_records_table(daily_table, use_container_width=True, hide_index=True)

    st.markdown("#### Monthly revenue totals")
    monthly_table = []
    prior_revenue = 0
    for row in annual["months"]:
        if prior_revenue:
            comparison = f"{(row['revenue_minor'] - prior_revenue) / abs(prior_revenue) * 100:+.1f}%"
        else:
            comparison = "—" if row["revenue_minor"] == 0 else "New"
        monthly_table.append({
            "Month": row["month"],
            "Successful transactions": row["successful_transactions"],
            "Successful payments": _money(row["successful_payment_minor"]),
            "Refunds": _money(row["refund_minor"]),
            "Net revenue": _money(row["revenue_minor"]),
            "Bookings": row["bookings"],
            "Vs previous month": comparison,
        })
        prior_revenue = row["revenue_minor"]
    render_records_table(monthly_table, use_container_width=True, hide_index=True)

    daily = analytics["daily_series"]
    monthly = analytics["monthly_series"]

    # 3. Booking Analytics
    st.header("3. Booking Analytics")
    booking_cols = st.columns(4)
    booking_cols[0].metric("Today's bookings", analytics["today_bookings"])
    booking_cols[1].metric(
        "Current month bookings", analytics["current_month_bookings"],
        delta=_delta_text(analytics["current_month_bookings"], analytics["previous_month_bookings"]),
    )
    booking_cols[2].metric("Previous month bookings", analytics["previous_month_bookings"])
    booking_cols[3].metric("Active bookings", analytics["active_bookings"])
    status_cols = st.columns(4)
    status_cols[0].metric("Completed bookings", analytics["completed_bookings"])
    status_cols[1].metric("Expired bookings", analytics["expired_bookings"])
    status_cols[2].metric("Cancelled bookings", analytics["cancelled_bookings"])
    status_cols[3].metric("Payment transactions", sum(analytics["payment_status_counts"].values()))
    booking_chart_cols = st.columns(2)
    with booking_chart_cols[0]:
        st.markdown("**Daily bookings**")
        _chart("Bookings by creation date", [row["date"][5:] for row in daily],
               [row["bookings"] for row in daily], "Bookings", color="#22C55E", kind="line")
    with booking_chart_cols[1]:
        st.markdown("**Monthly booking comparison**")
        _chart("Bookings by month", [row["month"] for row in monthly],
               [row["bookings"] for row in monthly], "Bookings", color="#F59E0B")
    top_slots = analytics["most_booked_slots"]
    if top_slots:
        _chart("Most frequently booked slots (cancelled bookings excluded)",
               [slot for slot, _ in top_slots], [count for _, count in top_slots],
               "Bookings", color="#A78BFA")
    else:
        st.info("No non-cancelled bookings were created in the selected date range.")

    # 4. Parking Utilization
    st.header("4. Parking Utilization")
    utilization_cols = st.columns(4)
    utilization_cols[0].metric("Current parking occupancy", f"{analytics['occupancy_percent']:.1f}%")
    average_minutes = analytics["average_booked_duration_minutes"]
    utilization_cols[1].metric(
        "Average parking duration (booked)",
        f"{average_minutes / 60:.1f} hours" if average_minutes is not None else "No records",
    )
    peak = analytics["peak_hours"]
    peak_hour = peak[0][0] if peak else None
    utilization_cols[2].metric(
        "Peak booking start hour", f"{peak_hour:02d}:00" if peak_hour is not None else "No records",
        delta=f"{peak[0][1]} bookings" if peak else None,
    )
    utilization_cols[3].metric("Current active slot capacity", analytics["active_slots"])
    st.caption("Booked utilization is an estimate from reservation intervals, not camera-confirmed physical dwell time.")
    util_cols = st.columns(2)
    with util_cols[0]:
        st.markdown("**Daily parking utilization**")
        _chart("Booked slot-time utilization by day", [row["date"][5:] for row in daily],
               [row["booked_utilization_percent"] for row in daily], "Booked capacity (%)",
               color="#34D399", kind="line")
    with util_cols[1]:
        st.markdown("**Monthly parking utilization**")
        _chart("Booked slot-time utilization by month", [row["month"] for row in monthly],
               [row["booked_utilization_percent"] for row in monthly], "Booked capacity (%)",
               color="#2DD4BF")
    if analytics["historical_occupancy_frequency_available"]:
        occupied_top = analytics["most_frequently_occupied_slots"]
        _chart("Most frequently occupied slots (recorded occupancy events)",
               [slot for slot, _ in occupied_top], [count for _, count in occupied_top],
               "Recorded occupancy events", color="#FB7185")
    else:
        st.info(
            "Historical occupied-slot frequency is not available: the database stores the latest validated "
            "slot state and has no recorded slot-occupied events. Current occupancy above remains available."
        )

    # 5. Alerts and Exceptions
    st.header("5. Alerts and Exceptions")
    overstay_count = len(analytics["overstay_alert_rows"])
    alert_cols = st.columns(4)
    alert_cols[0].metric("Expired bookings", len(analytics["expired_booking_rows"]))
    alert_cols[1].metric("Overstay alerts", overstay_count)
    alert_cols[2].metric("Wrong parking incidents", len(analytics["wrong_parking_rows"]))
    alert_cols[3].metric("Emergency alerts", len(analytics["emergency_rows"]))
    alert_cols2 = st.columns(2)
    alert_cols2[0].metric("Failed payments", len(analytics["failed_payment_rows"]))
    alert_cols2[1].metric("Open parking exceptions", len(analytics["parking_exception_rows"]))
    sections = [
        ("Expired bookings", analytics["expired_booking_rows"], ("booking_id", "slot_id", "end_time")),
        ("Overstay bookings", analytics["overstay_alert_rows"], ("booking_id", "slot_id", "end_time", "created_at")),
        ("Wrong parking incidents", analytics["wrong_parking_rows"], ("event_id", "slot_id", "reason_code", "review_status", "created_at")),
        ("Emergency alerts", analytics["emergency_rows"], ("incident_id", "status", "created_at", "updated_at")),
        ("Failed payments", analytics["failed_payment_rows"], ("transaction_id", "booking_id", "transaction_type", "amount_minor", "created_at")),
        ("Open parking exceptions", analytics["parking_exception_rows"], ("event_id", "slot_id", "reason_code", "created_at")),
    ]
    for title, rows, fields in sections:
        with st.expander(title, expanded=bool(rows)):
            if rows:
                render_records_table(_safe_rows(rows[:50], fields), use_container_width=True, hide_index=True)
            else:
                st.caption(f"No {title.lower()} have been recorded.")

    # 6. Monthly Performance Comparison
    st.header("6. Monthly Performance Comparison")
    st.caption("Calendar months use local month boundaries. Payment values are net recorded demo amounts.")
    comparison = analytics["monthly_comparison"]
    compare_cols = st.columns(4)
    measures = [
        ("Recorded payment amount", comparison["payment_current"], comparison["payment_previous"], _money),
        ("Bookings", comparison["bookings_current"], comparison["bookings_previous"], lambda value: f"{int(value):,}"),
        ("Registered customers", comparison["customers_current"], comparison["customers_previous"], lambda value: f"{int(value):,}"),
        ("Booked utilization estimate", comparison["utilization_current"], comparison["utilization_previous"], lambda value: f"{value:.1f}%"),
    ]
    for column, (label, current, previous, formatter) in zip(compare_cols, measures):
        column.metric(label, formatter(current), delta=_delta_text(current, previous))
        column.caption(f"Previous month: {formatter(previous)}")

    render_admin_emergency_alerts(db, current_slot_states, dashboard=True)
    st.divider()
    _render_reports(analytics)