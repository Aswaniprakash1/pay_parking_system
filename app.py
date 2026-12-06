
from datetime import date, datetime, time, timedelta
import hashlib
import json
import logging
import time as system_time
from html import escape
from pathlib import Path

import csv
from io import StringIO

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from config import (
    ADMIN_NOTIFICATION_PHONE,
    APP_TIMEZONE,
    EXPIRING_SOON_MINUTES,
    PARKING_CURRENCY,
    REMINDER_OFFSETS_MINUTES,
    NOTIFICATION_POLL_SECONDS,
    UPLOADS_DIR,
    OUTPUTS_DIR,
    VEHICLE_CLASSES,
    PARKAI_EMERGENCY_PHONE,
    PARKAI_ADMIN_PASSWORD,
)
from modules.dashboard import (
    STATUS_STYLE,
    bookings_data,
    bookings_expiring_soon,
    slot_overview,
)
from modules.business_dashboard import (
    render_admin_emergency_alerts,
    render_business_analytics_dashboard,
)
from modules.booking_workflow import (
    available_booking_slots,
    checkout_payment_authorized,
    create_booking_captcha,
    quote_booking,
    demo_fee_for_minutes,
    require_available_slot,
    require_linked_booking_user,
    user_slot_display_status,
    user_slot_short_label,
    verify_booking_captcha,
)
from modules.booking_receipt import build_booking_receipt_pdf, receipt_filename
from modules.database import database
from modules.platform_features import dashboard_for_role, pages_for_role, platform
from modules.login_ui import render_login_tabs
from modules.notification_service import (
    start_booking_expiry_worker,
    send_emergency_sms,
    send_admin_test_sms,
    send_booking_confirmation_notifications,
)
from modules.vehicle_ids import display_vehicle_id
from modules.video_analysis_job import VideoAnalysisJob
from modules.video_analysis_runner import analyze_uploaded_video
from utils.helpers import display_datetime, format_countdown, now_local, parse_datetime
from utils.table_display import records_to_csv, render_records_table

logger = logging.getLogger("parkai.booking_payment")

st.set_page_config(
    page_title="ParkAI | Smart Parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --app-bg: #0B0F19;
        --panel-bg: #111827;
        --card-bg: #1E293B;
        --border: #334155;
        --text-main: #F8FAFC;
        --text-muted: #CBD5E1;
        --accent: #3B82F6;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--app-bg);
        color: var(--text-main);
    }
    [data-testid="stHeader"] { background: rgba(11, 15, 25, .95); }
    [data-testid="stSidebar"] {
        background: var(--panel-bg);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * { color: var(--text-main); }

    .hero {
        padding: 1.5rem 1.8rem;
        border: 1px solid #334155;
        border-radius: 18px;
        color: var(--text-main);
        background: linear-gradient(120deg, #111827, #12345A 65%, #164E63);
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 28px #00000030;
    }
    .hero h1 { margin: 0; font-size: 2rem; color: #FFFFFF; }
    .hero p { margin: .35rem 0 0; color: #BFDBFE; }

    .slot-card {
        padding: 1rem;
        border-radius: 14px;
        background: var(--card-bg);
        color: var(--text-main);
        border: 1px solid var(--border);
        border-left: 5px solid var(--slot-color);
        box-shadow: 0 4px 14px #00000030;
        min-height: 120px;
        margin-bottom: .7rem;
    }
    .slot-title { font-weight: 700; font-size: 1.08rem; line-height: 1.4; color: #F8FAFC; }
    .slot-id { display: inline-block; font-size: 1.12rem; font-weight: 800; letter-spacing: .02em;
        color: #FFFFFF; text-shadow: 0 1px 3px #000000; }
    .slot-sub { color: #CBD5E1; font-size: .86rem; margin-top: .35rem; }
    .booking-slot-id { margin: .65rem 0; padding: .8rem 1rem; border-radius: 12px;
        border: 2px solid #60A5FA; background: #111827; color: #BFDBFE;
        font-size: 1.05rem; font-weight: 700; }
    .booking-slot-id strong { display: inline-block; margin-left: .45rem;
        color: #FFFFFF; font-size: 1.3rem; font-weight: 800; letter-spacing: .04em; }
    div[data-testid="stSelectbox"] [data-baseweb="select"] { font-size: 1rem; font-weight: 650; }

    div[data-testid="stMetric"] {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] { color: #CBD5E1; }
    [data-testid="stMetricValue"] { color: #F8FAFC; }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    [data-testid="stExpander"] {
        background: var(--panel-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    [data-baseweb="input"] > div, [data-baseweb="select"] > div,
    [data-baseweb="textarea"] > div {
        background: #1E293B;
        border-color: #475569;
        color: #F8FAFC;
    }
    input, textarea { color: #F8FAFC !important; }
    label, p, .stCaption, [data-testid="stMarkdownContainer"] {
        color: var(--text-muted);
    }
    h1, h2, h3, h4 { color: #F8FAFC; }

    .stButton > button, .stDownloadButton > button {
        background: #2563EB;
        color: #FFFFFF;
        border: 1px solid #3B82F6;
        border-radius: 9px;
        font-weight: 600;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #1D4ED8;
        color: #FFFFFF;
        border-color: #60A5FA;
    }
    button[kind="primary"], [data-testid="stFormSubmitButton"] button {
        background: #2563EB;
        color: #FFFFFF;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Expiry and notification work continues server-side even when no browser is open.
st_autorefresh(interval=10_000, key="parking_refresh")
start_booking_expiry_worker(database)

# Additive login gate. Existing pages stay available to their appropriate role.
def clear_booking_session_state() -> None:
    for key in list(st.session_state):
        if key.startswith("customer_booking_"):
            st.session_state.pop(key, None)


def navigate_to_booking_history() -> None:
    st.session_state["parkai_navigation"] = "Booking History"


account_id = st.session_state.get("parkai_account_id")
current_account = platform.account(account_id) if account_id else None
if current_account and system_time.time() >= float(st.session_state.get("parkai_session_expires_at", 0)):
    current_account = None


def start_authenticated_session(account: dict) -> None:
    """Save only the authenticated database account ID and role-derived landing page."""
    st.session_state["parkai_account_id"] = account["account_id"]
    st.session_state["parkai_session_expires_at"] = system_time.time() + 12 * 60 * 60
    st.session_state["parkai_navigation"] = dashboard_for_role(account["role"])


if not current_account:
    clear_booking_session_state()
    st.session_state.pop("parkai_account_id", None)
    st.session_state.pop("parkai_session_expires_at", None)
    render_login_tabs(
        platform.authenticate_for_role,
        platform.register,
        start_authenticated_session,
        bool(PARKAI_ADMIN_PASSWORD),
    )
    st.stop()

with st.sidebar:
    st.markdown("## 🅿️ ParkAI")
    st.caption("AI Smart Parking Management")
    st.caption(f"Signed in: {current_account['username']} · {current_account['role'].title()}")
    if st.button("Sign out", key="parkai_signout"):
        st.session_state.pop("parkai_account_id", None)
        st.session_state.pop("parkai_session_expires_at", None)
        st.session_state.pop("parkai_navigation", None)
        clear_booking_session_state()
        st.rerun()
    allowed_pages = pages_for_role(current_account["role"])
    if current_account["role"] == "admin":
        old_page = st.session_state.get("parkai_navigation")
        if old_page not in allowed_pages:
            if old_page in {"Live Webcam", "Vehicle Detection"}:
                st.session_state["parkai_navigation"] = "Live Webcam Monitoring"
            elif old_page in {
                "Emergency Alert", "Expiry Notifications", "Expiry and Overstay Management",
                "Notifications Management", "SMS Management", "Parking Exceptions",
                "Wrong Parking History",
            }:
                st.session_state["parkai_navigation"] = "Emergency Alerts"
            else:
                st.session_state["parkai_navigation"] = "Admin Dashboard"
    page = st.radio(
        "Navigation",
        allowed_pages,
        label_visibility="collapsed",
        key="parkai_navigation",
    )
    st.divider()
    st.caption(f"Local time · {now_local().strftime('%d %b %Y, %I:%M %p')}")

if page not in allowed_pages:
    st.error("Your account does not have permission to open this section.")
    st.stop()

def render_slot_cards() -> None:
    slots = slot_overview()
    held_slot_ids = platform.active_hold_slots()
    columns = st.columns(4)
    for index, slot in enumerate(slots):
        display_status = "Temporarily Reserved" if slot["status"] == "Available" and slot["slot_id"] in held_slot_ids else slot["status"]
        color, icon = STATUS_STYLE.get(display_status, ("#EAB308", "🟡"))
        status_label = "PARKED / OCCUPIED" if display_status == "Occupied" else display_status.upper()
        with columns[index % 4]:
            st.markdown(
                f"""
                <div class="slot-card" style="--slot-color:{color}">
                  <div class="slot-title">{icon} <span class="slot-id">{escape(slot["slot_id"])}</span> · {escape(status_label)}</div>
                  <div class="slot-sub">For {escape(slot["compatible_vehicle_type"])}</div>
                  <div class="slot-sub">{escape(slot["name"] or "No current booking")}</div>
                  <div class="slot-sub">{escape(slot["vehicle_number"] or "")}</div>
                  <div class="slot-sub">{escape(slot["remaining"])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_customer_booking_workflow() -> None:
    """Validated customer details, current slot selection, CAPTCHA and demo checkout."""
    try:
        require_linked_booking_user(current_account.get("role", ""), current_account.get("user_id"))
    except ValueError as exc:
        st.error(str(exc))
        return
    account_id = current_account["account_id"]
    if st.session_state.get("customer_booking_owner_account_id") != account_id:
        clear_booking_session_state()
        st.session_state["customer_booking_owner_account_id"] = account_id
    if current_account.get("role") == "user" and current_account.get("user_id"):
        with database.connect() as connection:
            profile = connection.execute("SELECT name,email FROM Users WHERE user_id=?", (current_account["user_id"],)).fetchone()
        if profile:
            st.session_state.setdefault("customer_booking_name", profile["name"])
            st.session_state.setdefault("customer_booking_phone", current_account["phone"])
            st.session_state.setdefault("customer_booking_email", profile["email"] or "")
    from modules.database import ACTIVE_STATUSES

    st.title("Parking Booking")
    st.caption("Choose an available bay and pay in demo mode. No real payment is taken.")
    booking_completed = bool(st.session_state.get("customer_booking_result"))
    checkout_ready = bool(st.session_state.get("customer_booking_checkout_slot"))
    invalid_checkout_cleared = False

    if not booking_completed:
        from utils.validators import validate_email, validate_indian_booking_details
        saved_vehicle_label = st.session_state.get("customer_booking_vehicle_type", "Car")
        saved_vehicle_type = "Motorcycle" if saved_vehicle_label == "Bike" else saved_vehicle_label
        try:
            validate_indian_booking_details(
                st.session_state.get("customer_booking_name", ""),
                st.session_state.get("customer_booking_phone", ""),
                st.session_state.get("customer_booking_registration", ""),
                saved_vehicle_type,
            )
            validate_email(st.session_state.get("customer_booking_email", ""))
            st.session_state["customer_booking_details_valid"] = True
        except ValueError:
            st.session_state["customer_booking_details_valid"] = False
            if checkout_ready:
                stale_hold = st.session_state.get("customer_booking_hold_id")
                if stale_hold:
                    try:
                        platform.release_hold(stale_hold)
                    except Exception:
                        logger.exception("Could not release invalid stale checkout hold for account %s", account_id)
                st.session_state.pop("customer_booking_hold_id", None)
                st.session_state.pop("customer_booking_checkout_slot", None)
                checkout_ready = False
                invalid_checkout_cleared = True

    if not booking_completed and not checkout_ready:
        st.subheader("1. Customer and Vehicle Details")
        if invalid_checkout_cleared:
            st.warning("The saved checkout had incomplete or invalid customer/vehicle details. Confirm the details again before selecting a slot or paying.")
        with st.form("customer_booking_details_form"):
            detail_columns = st.columns(2)
            with detail_columns[0]:
                st.text_input("Full Name", value=st.session_state.get("customer_booking_name", ""), key="customer_booking_name_input", disabled=current_account["role"] == "user")
                st.text_input("Mobile Number (10 digits)", placeholder="9876543210", value=st.session_state.get("customer_booking_phone", ""), key="customer_booking_phone_input", disabled=current_account["role"] == "user")
                st.text_input("Email Address (optional)", value=st.session_state.get("customer_booking_email", ""), key="customer_booking_email_input")
            with detail_columns[1]:
                st.text_input("Vehicle Number", placeholder="KL01AB1234", value=st.session_state.get("customer_booking_registration", ""), key="customer_booking_registration_input")
                vehicle_type_options = ["Car", "Bike", "Bus", "Truck"]
                saved_vehicle_label = st.session_state.get("customer_booking_vehicle_type", "Car")
                st.selectbox("Vehicle Type", vehicle_type_options,
                             index=vehicle_type_options.index(saved_vehicle_label) if saved_vehicle_label in vehicle_type_options else 0,
                             key="customer_booking_vehicle_type_input")
            details_submitted = st.form_submit_button("Save details and continue", type="primary")
        if details_submitted:
            from utils.validators import validate_email, validate_indian_booking_details
            st.session_state["customer_booking_captcha_verified_until"] = 0.0
            st.session_state["customer_booking_name"] = st.session_state.get("customer_booking_name_input", "").strip()
            st.session_state["customer_booking_phone"] = st.session_state.get("customer_booking_phone_input", "").strip()
            st.session_state["customer_booking_email"] = st.session_state.get("customer_booking_email_input", "").strip()
            st.session_state["customer_booking_registration"] = st.session_state.get("customer_booking_registration_input", "").strip().upper()
            st.session_state["customer_booking_vehicle_type"] = st.session_state.get("customer_booking_vehicle_type_input", "Car")
            try:
                vehicle_label = st.session_state["customer_booking_vehicle_type"]
                selected_vehicle_type = "Motorcycle" if vehicle_label == "Bike" else vehicle_label
                validate_indian_booking_details(
                    st.session_state.get("customer_booking_name", ""),
                    st.session_state.get("customer_booking_phone", ""),
                    st.session_state.get("customer_booking_registration", ""),
                    selected_vehicle_type,
                )
                validate_email(st.session_state.get("customer_booking_email", ""))
                st.session_state["customer_booking_details_valid"] = True
                st.session_state.pop("customer_booking_checkout_slot", None)
            except ValueError as exc:
                st.session_state["customer_booking_details_valid"] = False
                st.error(str(exc))
        if not st.session_state.get("customer_booking_details_valid"):
            st.info("Enter valid customer and vehicle details to view available parking slots.")
            return

    customer_name = st.session_state.get("customer_booking_name", "")
    phone = st.session_state.get("customer_booking_phone", "")
    email = st.session_state.get("customer_booking_email", "")
    registration = st.session_state.get("customer_booking_registration", "")
    vehicle_label = st.session_state.get("customer_booking_vehicle_type", "Car")
    vehicle_type = "Motorcycle" if vehicle_label == "Bike" else vehicle_label

    if checkout_ready or booking_completed:
        duration = st.session_state.get("customer_booking_duration", "1 Hour")
        parking_date = st.session_state.get("customer_booking_date", now_local().date())
        parking_time = st.session_state.get(
            "customer_booking_start_time",
            (now_local() + timedelta(minutes=5)).time().replace(second=0, microsecond=0),
        )
        reminder_label = st.session_state.get("customer_booking_reminders", "No reminders")
        reminder_consent = bool(st.session_state.get("customer_booking_reminder_consent", False))
        custom_minutes = None
        selected_slot = (
            st.session_state["customer_booking_result"]["receipt"]["Parking slot ID"]
            if booking_completed else st.session_state["customer_booking_checkout_slot"]
        )
        st.caption(f"Payment checkout · selected parking slot {selected_slot}")
        if checkout_ready and not booking_completed:
            try:
                require_available_slot(selected_slot, database, current_account["account_id"])
            except ValueError as exc:
                st.error(f"The selected slot is no longer available: {exc}")
                stale_hold = st.session_state.get("customer_booking_hold_id")
                if stale_hold:
                    try:
                        platform.release_hold(stale_hold)
                    except Exception:
                        logger.exception("Could not release stale checkout hold for account %s", account_id)
                st.session_state.pop("customer_booking_hold_id", None)
                st.session_state.pop("customer_booking_checkout_slot", None)
                st.rerun()

    st.subheader("Current Parking Status")
    current_slots = slot_overview()
    held_slot_ids = platform.active_hold_slots()
    slot_display_statuses = {
        slot["slot_id"]: user_slot_display_status(slot, held_slot_ids)
        for slot in current_slots
    }
    available_count = sum(status == "Available" for status in slot_display_statuses.values())
    occupied_count = sum(status == "Occupied" for status in slot_display_statuses.values())
    reserved_count = sum(status == "Reserved" for status in slot_display_statuses.values())
    unverified_count = sum(status == "Unverified" for status in slot_display_statuses.values())
    detection_columns = st.columns(7)
    detection_columns[0].metric("Parking slots", len(current_slots))
    detection_columns[1].metric("Available", available_count)
    detection_columns[2].metric("Occupied", occupied_count)
    detection_columns[3].metric("Reserved / booked", reserved_count)
    detection_columns[4].metric("Awaiting validation", unverified_count)
    detection_columns[5].metric("Vehicles currently tracked", len(st.session_state.get("last_current_vehicles", [])))
    detection_columns[6].metric(
        "Active bookings", sum(booking["status"] in ACTIVE_STATUSES for booking in database.list_bookings())
    )
    latest_analysis = st.session_state.get("last_parking_summary") or {}
    if latest_analysis:
        st.caption(
            "Latest video analysis · "
            f"{latest_analysis.get('layout_source', 'parking layout')} · "
            f"{latest_analysis.get('total_slots', 0)} slots analyzed. "
            "Selectable availability below is refreshed from database bookings and validated occupancy."
        )
    else:
        st.caption("No video result is stored in this page session. Slot state is read from the existing database observations and bookings.")

    st.subheader("2. Parking Slot Availability and Selection")
    status_colors = {
        "Available": ("#22c55e", "🟢 AVAILABLE"),
        "Occupied": ("#ef4444", "🔴 OCCUPIED"),
        "Reserved": ("#f97316", "🟠 RESERVED / BOOKED"),
        "Unverified": ("#94a3b8", "⚪ AWAITING VALIDATION"),
    }
    slot_columns = st.columns(8)
    for index, slot in enumerate(current_slots):
        slot_id = slot["slot_id"]
        display_status = slot_display_statuses[slot_id]
        color, status_label = status_colors[display_status]
        short_label = user_slot_short_label(slot_id)
        slot_columns[index % 8].markdown(
            f"<div style='border:1px solid {color};background:{color}22;border-radius:8px;"
            f"padding:7px 4px;text-align:center;margin-bottom:7px;min-height:62px'>"
            f"<b>{escape(short_label)}</b><br><small>{escape(slot_id)}</small><br>"
            f"<span style='color:{color};font-size:0.78rem'>{status_label}</span></div>",
            unsafe_allow_html=True,
        )

    available_slots = [
        slot for slot in available_booking_slots(database, current_account["account_id"])
        if slot_display_statuses.get(slot["slot_id"]) == "Available"
    ]
    if booking_completed:
        receipt = st.session_state["customer_booking_result"]["receipt"]
        selected_slot = receipt["Parking slot ID"]
        st.caption(f"Confirmed slot: {user_slot_short_label(selected_slot)} · {selected_slot} · now reserved and unavailable to new bookings.")
    elif checkout_ready:
        selected_slot = st.session_state["customer_booking_checkout_slot"]
        st.caption(f"Selected slot: {user_slot_short_label(selected_slot)} · {selected_slot} · held for this checkout.")
        if st.button("Change slot or duration", key="change_customer_booking_selection"):
            old_hold = st.session_state.get("customer_booking_hold_id")
            if old_hold:
                platform.release_hold(old_hold)
            st.session_state.pop("customer_booking_hold_id", None)
            st.session_state.pop("customer_booking_checkout_slot", None)
            st.session_state["customer_booking_captcha_verified_until"] = 0.0
            st.session_state.pop("customer_booking_captcha", None)
            st.rerun()
    else:
        if st.button("Refresh available slots", key="refresh_customer_available_slots"):
            st.rerun()
        slot_ids = [slot["slot_id"] for slot in available_slots]
        if not slot_ids:
            st.warning("There are no validated available slots currently selectable.")
            return
        st.caption(f"{len(slot_ids)} available slots can be selected. Occupied, reserved and unverified slots are disabled.")
        if st.session_state.get("customer_booking_slot") not in slot_ids:
            st.session_state["customer_booking_slot"] = slot_ids[0]
        selected_slot = st.selectbox(
            "Select an available parking slot", slot_ids,
            format_func=lambda slot_id: f"🅿️ {user_slot_short_label(slot_id)} · {slot_id}",
            key="customer_booking_slot",
        )

    st.subheader("3. Parking Duration")
    reminder_columns = st.columns(2)
    with reminder_columns[0]:
        reminder_label = st.selectbox("Expiry reminders", ["No reminders", "SMS", "WhatsApp"], key="customer_booking_reminders", disabled=booking_completed or checkout_ready)
    with reminder_columns[1]:
        reminder_consent = st.checkbox(
            "I consent to the selected pre-expiry reminders",
            disabled=reminder_label == "No reminders" or booking_completed or checkout_ready,
            key="customer_booking_reminder_consent",
        )
    time_columns = st.columns(3)
    with time_columns[0]:
        parking_date = st.date_input(
            "Parking start date", value=st.session_state.get("customer_booking_date", now_local().date()),
            key="customer_booking_date_input", disabled=booking_completed or checkout_ready)
    with time_columns[1]:
        parking_time = st.time_input(
            "Parking start time",
            value=st.session_state.get(
                "customer_booking_start_time",
                (now_local() + timedelta(minutes=5)).time().replace(second=0, microsecond=0)),
            key="customer_booking_start_time_input",
            disabled=booking_completed or checkout_ready,
        )
    with time_columns[2]:
        duration_options = ["5 Minutes", "30 Minutes", "1 Hour", "1.5 Hours", "2 Hours", "3 Hours", "5 Hours", "1 Day", "Custom Duration"]
        duration_minutes = {
            "5 Minutes": 5, "30 Minutes": 30, "1 Hour": 60, "1.5 Hours": 90,
            "2 Hours": 120, "3 Hours": 180, "5 Hours": 300, "1 Day": 1440,
        }
        duration = st.selectbox(
            "Parking duration and price", duration_options,
            format_func=lambda option: (
                f"{option} — ₹{demo_fee_for_minutes(duration_minutes[option]) / 100:.2f}"
                if option in duration_minutes and any(
                    s["enabled"] and duration_minutes[option] >= s["min_minutes"] and
                    (s["max_minutes"] is None or duration_minutes[option] <= s["max_minutes"])
                    for s in platform.pricing_slabs())
                else f"{option} — administrator tariff required"
            ),
            key="customer_booking_duration_input", disabled=booking_completed or checkout_ready,
        )
    st.session_state["customer_booking_date"] = parking_date
    st.session_state["customer_booking_start_time"] = parking_time
    st.session_state["customer_booking_duration"] = duration
    custom_minutes = None
    if duration == "Custom Duration":
        custom_minutes = int(st.number_input(
            "Custom duration (minutes)", min_value=5, max_value=10080, step=5,
            value=st.session_state.get("customer_booking_custom_minutes_saved", 60),
            key="customer_booking_custom_minutes_input", disabled=booking_completed or checkout_ready,
        ))
        st.session_state["customer_booking_custom_minutes_saved"] = custom_minutes

    quote = None
    quote_error = None
    required_values = (customer_name.strip(), phone.strip(), registration.strip())
    if all(required_values):
        try:
            start = datetime.combine(parking_date, parking_time, tzinfo=APP_TIMEZONE)
            quote = quote_booking(
                customer_name, phone, registration, vehicle_type, start, duration,
                custom_minutes=custom_minutes, email=email,
            )
        except (ValueError, KeyError) as exc:
            quote_error = str(exc)

    st.subheader("4. Booking Summary")
    if quote:
        verified_until = st.session_state.get("customer_booking_captcha_verified_until", 0.0)
        payment_authorized = checkout_payment_authorized(
            current_account.get("role", ""), checkout_ready, verified_until, system_time.time()
        )
        summary = {
            "Customer name": customer_name.strip(),
            "Vehicle number": registration.strip().upper(),
            "Phone number": phone.strip(),
            "Email address": email.strip() or "Not provided",
            "Parking slot": selected_slot,
            "Parking start time": display_datetime(quote["start"]),
            "Expected exit time": display_datetime(quote["end"]),
            "Parking duration": f"{quote['duration_minutes']} minutes",
            "Parking fee": f"₹{quote['amount_minor'] / 100:.2f} {PARKING_CURRENCY}",
            "Payment status": (
                "DEMO PAYMENT SUCCESSFUL" if booking_completed
                else "Ready for demo payment" if payment_authorized
                else "Awaiting CAPTCHA verification" if checkout_ready and current_account.get("role") == "user"
                else "Awaiting payment"
            ),
        }
        render_records_table([summary], use_container_width=True, hide_index=True)
    elif quote_error:
        st.warning(f"Check the customer and duration details before payment: {quote_error}")
    else:
        st.caption("Enter the required customer details to calculate the booking summary and fee.")

    if not booking_completed and not checkout_ready:
        if st.button("Proceed to Payment", type="primary", disabled=quote is None, key="proceed_customer_booking_payment"):
            try:
                if quote is None:
                    raise ValueError("Complete valid customer, vehicle, duration, and tariff details before checkout.")
                require_available_slot(selected_slot, database, current_account["account_id"])
                old_hold = st.session_state.get("customer_booking_hold_id")
                if old_hold:
                    platform.release_hold(old_hold)
                st.session_state.pop("customer_booking_hold_id", None)
                hold_id = platform.hold_slot(selected_slot, current_account["account_id"])
                st.session_state["customer_booking_hold_id"] = hold_id
                st.session_state["customer_booking_checkout_slot"] = selected_slot
                st.session_state["customer_booking_captcha_verified_until"] = 0.0
                st.session_state.pop("customer_booking_attempt", None)
                if current_account.get("role") == "user":
                    st.session_state["customer_booking_captcha"] = create_booking_captcha()
                else:
                    st.session_state.pop("customer_booking_captcha", None)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        prior_attempt = st.session_state.get("customer_booking_attempt") or {}
        if prior_attempt.get("status") == "failed":
            st.error(
                "Payment Failed. No paid booking was confirmed; the temporary reservation was released. "
                f"Demo transaction: {prior_attempt.get('payment_id') or 'recorded'}"
            )
        elif prior_attempt.get("status") == "error":
            st.error(f"Booking could not be confirmed: {prior_attempt.get('message', 'Please retry.')}")
        st.info("Review the booking summary, then proceed to payment. CAPTCHA verification is requested at checkout.")
        return

    if checkout_ready and not booking_completed and current_account.get("role") == "user":
        st.subheader("5. CAPTCHA Verification")
        captcha = st.session_state.get("customer_booking_captcha")
        now_timestamp = system_time.time()
        if not captcha or now_timestamp >= float(captcha.get("expires_at", 0)):
            captcha = create_booking_captcha()
            st.session_state["customer_booking_captcha"] = captcha
            st.session_state["customer_booking_captcha_verified_until"] = 0.0
        verified_until = float(st.session_state.get("customer_booking_captcha_verified_until", 0.0))
        if verified_until and now_timestamp >= verified_until:
            st.session_state["customer_booking_captcha_verified_until"] = 0.0
            verified_until = 0.0
            st.info("CAPTCHA verification expired. Verify the refreshed challenge to continue.")
        if st.button("Refresh CAPTCHA", key="refresh_customer_booking_captcha"):
            captcha = create_booking_captcha()
            st.session_state["customer_booking_captcha"] = captcha
            st.session_state["customer_booking_captcha_verified_until"] = 0.0
            verified_until = 0.0
        st.image(captcha["image"], width=340)
        st.caption("Enter the six characters shown. The challenge expires after five minutes.")
        with st.form("customer_booking_captcha_form", clear_on_submit=False):
            captcha_entry = st.text_input("CAPTCHA characters", key=f"captcha_entry_{captcha['id']}")
            verify_clicked = st.form_submit_button("Verify CAPTCHA", type="primary")
        if verify_clicked:
            if verify_booking_captcha(captcha, captcha_entry):
                st.session_state["customer_booking_captcha_verified_until"] = system_time.time() + 600
                verified_until = st.session_state["customer_booking_captcha_verified_until"]
                st.success("CAPTCHA verified. Demo payment is now available.")
            else:
                captcha["attempts"] = int(captcha.get("attempts", 0)) + 1
                st.session_state["customer_booking_captcha"] = captcha
                st.session_state["customer_booking_captcha_verified_until"] = 0.0
                verified_until = 0.0
                if captcha["attempts"] >= 5:
                    captcha = create_booking_captcha()
                    st.session_state["customer_booking_captcha"] = captcha
                    st.error("That CAPTCHA was incorrect. A new challenge has been issued.")
                else:
                    st.error("That CAPTCHA was incorrect. Please try again or refresh the challenge.")
        payment_authorized = checkout_payment_authorized(
            "user", checkout_ready,
            st.session_state.get("customer_booking_captcha_verified_until", 0.0),
            system_time.time(),
        )
        if not payment_authorized:
            st.info("Complete CAPTCHA verification before the demo payment controls become available.")
            return
    else:
        payment_authorized = checkout_payment_authorized(
            current_account.get("role", ""), checkout_ready,
            st.session_state.get("customer_booking_captcha_verified_until", 0.0),
            system_time.time(),
        )

    st.subheader("6. Demo Payment")
    st.info("DEMO PAYMENT — configured tariff shown above. No real money is transferred.")
    payment_outcome = st.radio(
        "Simulated payment result", ["Payment successful", "Payment failed"],
        horizontal=True, key="customer_booking_payment_outcome", disabled=booking_completed,
    )
    payment_method = st.selectbox("Demo payment method", ["UPI", "Debit Card", "Credit Card", "Cash"], key="customer_booking_payment_method", disabled=booking_completed)
    payment_disabled = quote is None or booking_completed or not payment_authorized or bool(st.session_state.get("customer_payment_in_progress"))
    if st.button("Demo Pay and Confirm Booking", type="primary", disabled=payment_disabled, key="customer_demo_pay"):
        if st.session_state.get("customer_payment_in_progress"):
            st.warning("This payment attempt is already being processed.")
            return
        st.session_state["customer_payment_in_progress"] = True
        booking_id = None
        payment_recorded = False
        payment_stage = "validating checkout"
        status_box = st.status("Payment Processing — demo only; no money is being transferred.", expanded=False)
        try:
            if quote is None:
                raise ValueError("Complete valid customer, vehicle, duration, and tariff details before payment.")
            from utils.validators import validate_email, validate_indian_booking_details
            validate_indian_booking_details(customer_name, phone, registration, vehicle_type)
            validate_email(email)
            current_quote = quote_booking(
                customer_name, phone, registration, vehicle_type,
                datetime.combine(parking_date, parking_time, tzinfo=APP_TIMEZONE),
                duration, custom_minutes=custom_minutes, email=email,
            )
            if (current_quote["amount_minor"] != quote["amount_minor"]
                    or current_quote["duration_minutes"] != quote["duration_minutes"]):
                raise ValueError("The booking price or duration changed. Review the summary before trying again.")
            booking_user_id = require_linked_booking_user(
                current_account.get("role", ""), current_account.get("user_id")
            )
            if not checkout_payment_authorized(
                current_account.get("role", ""),
                bool(st.session_state.get("customer_booking_checkout_slot")),
                st.session_state.get("customer_booking_captcha_verified_until", 0.0),
                system_time.time(),
            ):
                raise ValueError("Proceed to checkout and complete CAPTCHA verification before payment.")
            # Fresh UI state and the database's BEGIN IMMEDIATE checks guard
            # against stale selection and simultaneous bookings.
            require_available_slot(selected_slot, database, current_account["account_id"])
            hold_id = st.session_state.get("customer_booking_hold_id")
            if not hold_id:
                raise ValueError("Temporary slot reservation expired. Select the slot again.")
            payment_stage = "creating booking"
            booking_id = database.create_booking(
                customer_name, phone, registration, vehicle_type, selected_slot,
                quote["start"], quote["end"], email=email, slot_hold_id=hold_id,
                account_user_id=booking_user_id,
            )
            payment_stage = "recording demo payment"
            token = database.complete_demo_payment(
                booking_id, quote["amount_minor"], payment_outcome == "Payment successful",
                currency=PARKING_CURRENCY,
                phone_confirmed=bool(reminder_consent),
                notification_channel=(reminder_label.lower() if reminder_consent else None),
                payment_method=payment_method,
            )
            payment_recorded = True
            payment = database.payment_for_booking(booking_id) or {}
            if token:
                payment_stage = "verifying saved booking and payment"
                persisted_booking = database.booking(booking_id)
                if payment.get("status") != "succeeded" or not persisted_booking:
                    raise RuntimeError("Payment or booking confirmation could not be verified from the database.")
                if (current_account["role"] == "user" and
                        persisted_booking.get("user_id") != booking_user_id):
                    raise RuntimeError("The saved booking is not linked to the signed-in user; success was withheld.")
                if current_account["role"] == "user":
                    visible_booking = next((row for row in platform.user_bookings(booking_user_id)
                                            if row.get("booking_id") == booking_id), None)
                    visible_payment = next((row for row in database.payment_history(user_id=booking_user_id)
                                            if row.get("booking_id") == booking_id
                                            and row.get("transaction_type") == "booking"), None)
                    if not visible_booking or not visible_payment or visible_payment.get("status") != "succeeded":
                        raise RuntimeError("The saved booking or successful demo payment is missing from this user's history.")
                receipt = {
                    "Booking ID": booking_id,
                    "Customer name": customer_name.strip(),
                    "Phone number": phone.strip(),
                    "Email address": email.strip() or "Not provided",
                    "Vehicle number plate": registration.strip().upper(),
                    "Vehicle type": vehicle_type,
                    "Parking slot ID": selected_slot,
                    "Parking start time": display_datetime(quote["start"]),
                    "Expected exit time": display_datetime(quote["end"]),
                    "Parking duration": f"{quote['duration_minutes']} minutes",
                    "Total amount": f"₹{quote['amount_minor'] / 100:.2f} {PARKING_CURRENCY}",
                    "Demo payment status": "PAYMENT SUCCESSFUL — NO REAL PAYMENT",
                    "Demo transaction ID": payment.get("transaction_id", payment.get("payment_id", "")),
                    "Booking date": display_datetime(now_local()),
                }
                result_state = {"receipt": receipt, "notifications": []}
                st.session_state["customer_booking_result"] = result_state
                # The booking and successful payment are already committed.
                # Sidecar bookkeeping must never hide that confirmed outcome.
                payment_stage = "sending booking notifications"
                try:
                    platform.link_booking_to_hold(hold_id, booking_id, current_account["account_id"])
                    platform.save_price_snapshot(booking_id, quote["duration_minutes"], quote["amount_minor"], quote["tariff_slab"])
                except Exception as exc:
                    try:
                        platform.release_hold(hold_id)
                    except Exception:
                        pass
                    result_state["post_payment_warning"] = (
                        f"The payment and booking are saved, but a secondary checkout record needs review: {exc}"
                    )
                details = " · ".join((
                    f"{customer_name.strip()} ({registration.strip().upper()})",
                    selected_slot,
                    f"{quote['duration_minutes']} minutes",
                    f"₹{quote['amount_minor'] / 100:.2f} {PARKING_CURRENCY}",
                    f"Exit {display_datetime(quote['end'])}",
                ))
                try:
                    notification_results = send_booking_confirmation_notifications(
                        booking_id,
                        phone,
                        f"ParkAI booking {booking_id}: {details}. Demo payment succeeded; no real funds were transferred.",
                        f"ParkAI booking confirmed: {details}. Booking ID {booking_id}. Demo payment only; no real funds were transferred.",
                        database,
                    )
                except Exception as exc:
                    notification_results = [
                        {"recipient_type": recipient, "status": "failed", "detail": f"Notification handling failed: {exc}"}
                        for recipient in ("admin", "customer")
                    ]
                result_state["notifications"] = notification_results
                st.session_state["customer_booking_result"] = result_state
                status_box.update(label="Payment Successful — demo transaction recorded.", state="complete")
            else:
                platform.release_hold(hold_id)
                st.session_state.pop("customer_booking_hold_id", None)
                st.session_state.pop("customer_booking_checkout_slot", None)
                st.session_state.pop("customer_booking_captcha", None)
                st.session_state["customer_booking_captcha_verified_until"] = 0.0
                st.session_state["customer_booking_attempt"] = {
                    "status": "failed",
                    "booking_id": booking_id,
                    "payment_id": payment.get("payment_id", ""),
                }
                status_box.update(label="Payment Failed — the reservation was released.", state="error")
            st.session_state.pop("customer_payment_in_progress", None)
        except Exception as exc:
            logger.exception("Booking/demo payment failed at stage=%s booking_id=%s", payment_stage, booking_id)
            st.session_state.pop("customer_payment_in_progress", None)
            hold_id = st.session_state.get("customer_booking_hold_id")
            if hold_id and not payment_recorded:
                try:
                    platform.release_hold(hold_id)
                except Exception:
                    pass
                st.session_state.pop("customer_booking_hold_id", None)
            if booking_id and not payment_recorded:
                try:
                    database.cancel_booking(booking_id)
                except Exception:
                    pass
            if not payment_recorded:
                st.session_state.pop("customer_booking_checkout_slot", None)
                st.session_state.pop("customer_booking_captcha", None)
                st.session_state["customer_booking_captcha_verified_until"] = 0.0
            st.session_state["customer_booking_attempt"] = {"status": "error", "message": str(exc)}
            if payment_recorded:
                persisted = database.booking(booking_id) if booking_id else None
                payment = database.payment_for_booking(booking_id) if booking_id else None
                if (persisted and payment and payment.get("status") == "succeeded"
                        and (current_account["role"] != "user"
                             or persisted.get("user_id") == current_account.get("user_id"))):
                    st.session_state["customer_booking_attempt"] = {
                        "status": "saved", "booking_id": booking_id,
                        "payment_id": payment.get("transaction_id", payment.get("payment_id", "")),
                        "message": "The booking and demo payment are saved. A secondary confirmation step needs review.",
                    }
                    status_box.update(label="Payment Successful — saved records verified; follow-up needs review.", state="complete")
                else:
                    st.session_state["customer_booking_attempt"] = {
                        "status": "saved_unlinked", "booking_id": booking_id,
                        "payment_id": (payment or {}).get("transaction_id", (payment or {}).get("payment_id", "")),
                    }
                    status_box.update(label="Payment recorded; account linkage needs administrator review.", state="error")
            else:
                status_box.update(label="Booking could not be confirmed.", state="error")
        st.rerun()

    attempt = st.session_state.get("customer_booking_attempt") or {}
    if attempt.get("status") == "failed":
        st.error(
            "Payment Failed. No paid booking was confirmed; the temporary reservation was released. "
            f"Demo transaction: {attempt.get('payment_id') or 'recorded'}"
        )
    elif attempt.get("status") == "error":
        st.error(f"Booking could not be confirmed: {attempt.get('message', 'Please retry.')}")
    elif attempt.get("status") == "saved":
        st.success(f"Payment Successful! Booking {attempt.get('booking_id')} is saved. Demo transaction: {attempt.get('payment_id') or 'recorded'}. {attempt.get('message', '')}")
    elif attempt.get("status") == "saved_unlinked":
        st.error(f"The payment was recorded (booking {attempt.get('booking_id')}, transaction {attempt.get('payment_id') or 'recorded'}), but it is not visible under this login. Do not pay again. Ask an administrator to verify and link the account.")

    booking_result = st.session_state.get("customer_booking_result")
    if booking_result:
        st.subheader("7. Booking Confirmation")
        booking_row = database.booking(booking_result["receipt"]["Booking ID"])
        payment_row = database.payment_for_booking(booking_result["receipt"]["Booking ID"])
        if (booking_row and payment_row and payment_row.get("status") == "succeeded" and
                (current_account["role"] != "user" or booking_row.get("user_id") == current_account.get("user_id"))):
            st.success("Payment Successful! Your demo payment and booking are confirmed.")
            if booking_result.get("post_payment_warning"):
                st.warning(booking_result["post_payment_warning"])
            confirmation_metrics = st.columns(4)
            confirmation_metrics[0].metric("Booking ID", booking_row["booking_id"])
            confirmation_metrics[1].metric("Payment amount", f"₹{payment_row['amount_minor'] / 100:.2f}")
            confirmation_metrics[2].metric("Payment status", "DEMO PAYMENT SUCCESSFUL")
            confirmation_metrics[3].metric(
                "Booking status",
                "CONFIRMED" if booking_row["status"] == "Reserved" else booking_row["status"].upper(),
            )
            expiry_at = parse_datetime(booking_row["end_time"])
            st.info(
                f"Booking expires: **{display_datetime(expiry_at)}** · "
                f"Remaining: **{format_countdown((expiry_at - now_local()).total_seconds())}**"
            )
            st.markdown(
                "<div class='booking-slot-id'>CONFIRMED PARKING SLOT"
                f"<strong>{escape(booking_row['slot_id'])}</strong></div>",
                unsafe_allow_html=True,
            )
            confirmation_details = {
                "Booking ID": booking_row["booking_id"],
                "Customer": booking_row["name"],
                "Phone": booking_row["phone"],
                "Vehicle": f"{booking_row['registration_number']} · {booking_row['vehicle_type']}",
                "Parking slot": booking_row["slot_id"],
                "Booking date": display_datetime(parse_datetime(booking_row["created_at"])),
                "Start time": display_datetime(parse_datetime(booking_row["start_time"])),
                "End time": display_datetime(parse_datetime(booking_row["end_time"])),
                "Payment amount": f"₹{payment_row['amount_minor'] / 100:.2f} {payment_row['currency']}",
                "Payment method": payment_row.get("payment_method", ""),
                "Transaction ID": payment_row.get("transaction_id", payment_row.get("payment_id", "")),
                "Payment status": "DEMO PAYMENT SUCCESSFUL",
                "Booking status": "CONFIRMED" if booking_row["status"] == "Reserved" else booking_row["status"].upper(),
            }
            render_records_table([confirmation_details], use_container_width=True, hide_index=True)
            st.button(
                "View Booking History", key=f"view_history_{booking_row['booking_id']}",
                on_click=navigate_to_booking_history,
            )
        else:
            st.error("Payment success could not be verified from the saved payment and booking records.")
        if booking_row:
            receipt_pdf = build_booking_receipt_pdf(booking_row)
            st.download_button(
                "Download Receipt as PDF", receipt_pdf,
                file_name=receipt_filename(booking_row["booking_id"]),
                mime="application/pdf", key=f"download_receipt_{booking_row['booking_id']}",
            )
        st.subheader("8. Administrator and Customer Alerts")
        st.caption(f"Administrator notification recipient configured as {ADMIN_NOTIFICATION_PHONE}.")
        for notification in booking_result.get("notifications", []):
            audience = "Administrator" if notification["recipient_type"] == "admin" else "Customer"
            if notification["status"] == "sent":
                st.success(f"{audience} SMS accepted by the configured provider; delivery is not confirmed by acceptance alone.")
            elif notification["status"] == "simulated":
                st.info(f"{audience}: {notification['detail']}")
            elif notification["status"] == "failed":
                st.warning(f"{audience} SMS was not delivered: {notification['detail']}")
        with st.expander("Recent validated vehicle-departure alerts"):
            events = database.slot_events(limit=10)
            if events:
                render_records_table(events, use_container_width=True, hide_index=True)
            else:
                st.caption("No validated slot-release event has been recorded yet.")
        if st.button("Start another booking", key="start_another_customer_booking"):
            st.session_state.pop("customer_booking_result", None)
            st.session_state.pop("customer_booking_attempt", None)
            st.session_state.pop("customer_booking_checkout_slot", None)
            st.session_state.pop("customer_booking_hold_id", None)
            st.session_state.pop("customer_payment_in_progress", None)
            st.session_state["customer_booking_details_valid"] = False
            st.session_state["customer_booking_captcha_verified_until"] = 0.0
            st.session_state.pop("customer_booking_captcha", None)
            st.rerun()


def save_detection_summary(
    frames: list[dict], parking_summary: dict | None = None, source_key: str | None = None
) -> None:
    st.session_state["last_detection"] = frames
    st.session_state["last_parking_summary"] = parking_summary
    if source_key:
        database.save_detection_events(source_key, frames)


def render_uploaded_video_detection() -> None:
    st.subheader("Upload Video Mode")
    st.caption("Upload a parking video for frame-by-frame vehicle and parking-slot analysis.")
    uploaded_video = st.file_uploader(
        "Upload Parking Video",
        type=["mp4", "avi", "mov", "mkv"],
        accept_multiple_files=False,
        key="vehicle_detection_video",
    )
    if uploaded_video is None:
        previous_upload = st.session_state.get("parkai_uploaded_video") or {}
        previous_path = Path(previous_upload.get("path", ""))
        if previous_path.is_file():
            class StoredUpload:
                name = previous_upload.get("name", previous_path.name)

                @staticmethod
                def getvalue() -> bytes:
                    return previous_path.read_bytes()

            uploaded_video = StoredUpload()
    if uploaded_video is None:
        st.info("Upload a parking-lot video to enable frame-by-frame analysis.")
    else:
        video_bytes = uploaded_video.getvalue()
        video_name = Path(uploaded_video.name).name
        digest = hashlib.sha256(video_bytes).hexdigest()[:16]
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        original_path = UPLOADS_DIR / f"{digest}_{video_name}"
        if not original_path.is_file() or original_path.stat().st_size != len(video_bytes):
            original_path.write_bytes(video_bytes)
        prior_upload = st.session_state.get("parkai_uploaded_video") or {}
        upload_state = {
            "path": str(original_path.resolve()),
            "name": video_name,
            "digest": digest,
        }
        if prior_upload.get("digest") == digest:
            upload_state["annotated_path"] = prior_upload.get("annotated_path")
            upload_state["annotated_complete"] = prior_upload.get("annotated_complete", False)
        st.session_state["parkai_uploaded_video"] = upload_state
        st.video(str(original_path))

        try:
            metadata_key = f"video_metadata_{digest}"
            metadata = st.session_state.get(metadata_key)
            if metadata is None:
                metadata_capture = cv2.VideoCapture(str(original_path))
                if not metadata_capture.isOpened():
                    metadata_capture.release()
                    raise RuntimeError("OpenCV could not open the uploaded video.")
                metadata = {
                    "width": int(metadata_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(metadata_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps": float(metadata_capture.get(cv2.CAP_PROP_FPS)),
                    "frames": int(metadata_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                }
                metadata_capture.release()
                st.session_state[metadata_key] = metadata
            width, height = metadata["width"], metadata["height"]
            if width <= 0 or height <= 0:
                raise RuntimeError(f"Invalid uploaded-video dimensions: {width}×{height}.")
            fps = metadata["fps"] if np.isfinite(metadata["fps"]) and metadata["fps"] > 0 else 30.0
            reported_frames = metadata["frames"]
            st.caption(
                f"{video_name} · {width}×{height} · {fps:.2f} FPS · "
                f"{reported_frames or 'unknown'} frames"
            )

            inference_width = min(width, 1280)
            analysis_key = f"{digest}_yolo11n1280_every_frame"
            job_key = f"video_analysis_job_{analysis_key}"
            commit_key = f"video_analysis_committed_{analysis_key}"
            output_path = OUTPUTS_DIR / f"{Path(video_name).stem}_{digest}_annotated.mp4"
            current_job = st.session_state.get(job_key)
            active_job = st.session_state.get("parkai_active_video_analysis")
            active_status = active_job.snapshot()["status"] if active_job is not None else "idle"
            if (
                active_job is not None
                and active_status in {"running", "stopping"}
                and active_job.digest != analysis_key
            ):
                active_job.request_stop()
                st.warning("The previous video is stopping before another analysis can start.")
                st_autorefresh(interval=250, key="video_analysis_wait_for_previous_job")

            buttons = st.columns(2)
            can_start = active_status not in {"running", "stopping"} and not (
                current_job is not None
                and current_job.snapshot()["status"] in {"running", "stopping"}
            )
            start_clicked = buttons[0].button(
                "Start Processing",
                type="primary",
                disabled=not can_start,
                key=f"start_video_analysis_{analysis_key}",
            )
            stop_clicked = buttons[1].button(
                "Stop Processing",
                disabled=current_job is None
                or current_job.snapshot()["status"] not in {"running", "stopping"},
                key=f"stop_video_analysis_{analysis_key}",
            )
            if stop_clicked and current_job is not None:
                current_job.request_stop()
            if start_clicked:
                output_path.unlink(missing_ok=True)
                upload_state = dict(st.session_state.get("parkai_uploaded_video") or {})
                upload_state.pop("annotated_path", None)
                upload_state["annotated_complete"] = False
                st.session_state["parkai_uploaded_video"] = upload_state
                st.session_state.pop(commit_key, None)
                current_job = VideoAnalysisJob(analysis_key, reported_frames, fps)
                st.session_state[job_key] = current_job
                st.session_state["parkai_active_video_analysis"] = current_job

                def run_uploaded_video_job(job: VideoAnalysisJob):
                    return analyze_uploaded_video(
                        original_path,
                        output_path,
                        digest,
                        frame_skip=1,
                        inference_width=inference_width,
                        preview_every_n_frames=1,
                        job=job,
                        use_configured_layout=False,
                    )

                current_job.start(run_uploaded_video_job)

            if current_job is not None:
                snapshot = current_job.snapshot()
                st.subheader("LIVE VEHICLE DETECTION")
                st.caption(
                    f"Detection / tracking: {snapshot['phase']} · Status: {snapshot['status']}"
                )
                if snapshot["preview_frame"] is not None:
                    st.image(
                        snapshot["preview_frame"],
                        channels="BGR",
                        caption=(
                            f"Processed frame {snapshot['frame_number']} / {snapshot['total_frames'] or 'unknown'}"
                            if snapshot["frame_number"] > 0
                            else f"Source preview · {snapshot['phase']}"
                        ),
                        use_container_width=True,
                    )
                st.progress(
                    min(snapshot["progress"], 0.999)
                    if snapshot["status"] in {"running", "stopping"}
                    else snapshot["progress"],
                    text=f"Frame {snapshot['frame_number']} / {snapshot['total_frames'] or 'unknown'} · "
                    f"{snapshot['progress'] * 100:.1f}% · {snapshot['processed_fps']:.1f} processing FPS",
                )
                if (
                    snapshot["status"] in {"running", "stopping"}
                    and snapshot["frame_number"] > 0
                    and snapshot["current_vehicles"] == 0
                ):
                    st.info("No YOLO11n vehicle tracks are present in the latest processed frame.")

                current_rows = snapshot["current_vehicle_rows"]
                active_ids = {
                    int(row["track_id"])
                    for row in current_rows
                    if row.get("track_id") is not None
                }
                total_slots = snapshot["total_slots"]
                occupied_slots = snapshot["occupied_slots"]
                vacant_slots = sum(status == "AVAILABLE" for status in snapshot.get("slot_statuses", {}).values())
                occupancy_is_ready = total_slots > 0 and occupied_slots + vacant_slots == total_slots
                occupancy_pct = (
                    f"{100.0 * occupied_slots / total_slots:.1f}%"
                    if occupancy_is_ready else "Analyzing" if total_slots else "—"
                )
                st.subheader("LIVE PARKING ANALYTICS")
                stats = st.columns(7)
                stats[0].metric("Total vehicle slots", total_slots)
                stats[1].metric("Occupied slots", occupied_slots)
                stats[2].metric("Vacant slots", vacant_slots)
                stats[3].metric("Occupancy", occupancy_pct)
                stats[4].metric("Distinct vehicles detected", snapshot["unique_vehicles"])
                stats[5].metric("Active tracking IDs", len(active_ids))
                stats[6].metric("Moving vehicles", snapshot["moving_vehicles"])
                st.caption("Current-frame vehicle classes")
                class_counts = {name: 0 for name in ("Car", "Bus", "Motorcycle", "Truck")}
                for row in current_rows:
                    vehicle_type = str(row.get("vehicle_type") or "").casefold()
                    for class_name in class_counts:
                        if vehicle_type == class_name.casefold() or (
                            class_name == "Motorcycle" and vehicle_type == "bike"
                        ):
                            class_counts[class_name] += 1
                            break
                class_columns = st.columns(4)
                for column, (class_name, count) in zip(class_columns, class_counts.items()):
                    column.metric(class_name, count)
                active_id_text = ", ".join(str(track_id) for track_id in sorted(active_ids))
                with st.expander(f"View active tracking IDs ({len(active_ids)})"):
                    st.caption(active_id_text or "None")
                st.subheader("PARKING SLOT STATUS")
                slot_statuses = snapshot.get("slot_statuses", {})
                if slot_statuses:
                    slot_status_html = "".join(
                        "<tr><td>{}</td><td style='color:{};font-weight:700'>{}</td></tr>".format(
                            escape(slot_id),
                            "#f87171" if status == "OCCUPIED" else "#4ade80" if status == "AVAILABLE" else "#cbd5e1",
                            escape("PARKED / OCCUPIED" if status == "OCCUPIED" else status),
                        )
                        for slot_id, status in sorted(slot_statuses.items())
                    )
                    st.markdown(
                        "<div style='max-height:320px;overflow:auto'><table style='width:100%'>"
                        "<thead><tr><th>Parking slot</th><th>Status</th></tr></thead>"
                        f"<tbody>{slot_status_html}</tbody></table></div>",
                        unsafe_allow_html=True,
                    )
                elif total_slots:
                    st.caption("Slot status is being initialized from consecutive video frames.")
                if not total_slots:
                    st.caption("Parking-slot geometry was not available for this video; occupancy is not reported.")
                if snapshot["wrongly_parked"]:
                    st.warning(f"{snapshot['wrongly_parked']} vehicle(s) currently match the wrong-parking rules.")

                if snapshot["status"] == "error":
                    st.error(f"Video analysis failed: {snapshot['error']}")
                elif snapshot["status"] == "completed" and snapshot["result"]:
                    result = snapshot["result"]["result"]
                    st.success(
                        f"Analysis complete · {result['frame_count']} / "
                        f"{result['reported_frame_count'] or result['frame_count']} frames processed."
                    )
                    if result.get("total_unique_vehicles", 0) == 0:
                        st.warning(
                            "YOLO11n found no vehicle tracks in this video. No alternate detector "
                            "was substituted; vehicle movement cannot be confirmed for this upload."
                        )
                    job_result = snapshot["result"]
                    if not st.session_state.get(commit_key):
                        save_detection_summary(
                            result["tracked_vehicles"],
                            job_result["parking_summary"],
                            digest,
                        )
                        st.session_state[commit_key] = True
                    st.session_state["last_detection"] = result["tracked_vehicles"]
                    st.session_state["last_current_vehicles"] = result.get("current_vehicles", [])
                    st.session_state["last_parking_summary"] = job_result["parking_summary"]
                    st.session_state["last_completed_video_analysis"] = {
                        "tracked_vehicles": result.get("tracked_vehicles", []),
                        "current_vehicles": result.get("current_vehicles", []),
                        "total_unique_vehicles": result.get("total_unique_vehicles", 0),
                        "frame_count": result.get("frame_count", 0),
                        "completed_at": now_local().isoformat(),
                    }
                    if output_path.is_file():
                        upload_state = dict(st.session_state.get("parkai_uploaded_video") or {})
                        upload_state["annotated_path"] = str(output_path.resolve())
                        upload_state["annotated_complete"] = True
                        st.session_state["parkai_uploaded_video"] = upload_state
                elif snapshot["status"] == "cancelled" and snapshot["result"]:
                    result = snapshot["result"]["result"]
                    st.warning(f"Stopped after processing {result['frame_count']} frames; the partial MP4 is available below.")
                elif snapshot["status"] == "incomplete" and snapshot["result"]:
                    result = snapshot["result"]["result"]
                    if result.get("frame_errors", 0):
                        st.error(
                            f"Annotated video was withheld because {result['frame_errors']} "
                            f"frame(s) could not be fully annotated. Processed "
                            f"{result['frame_count']} / "
                            f"{result['reported_frame_count'] or 'unknown'} frames. "
                            "Review the processing log and run the upload again."
                        )
                    else:
                        st.error(
                            f"Video ended early at frame {result['frame_count']} / "
                            f"{result['reported_frame_count'] or 'unknown'}: "
                            f"{result.get('read_error') or 'frame count mismatch'}"
                        )

                if snapshot["status"] in {"running", "stopping"}:
                    refresh_interval = int(
                        max(125, min(1000, 1000 / max(snapshot["processed_fps"], 1.0)))
                    )
                    st_autorefresh(interval=refresh_interval, key=f"video_analysis_poll_{analysis_key}")
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")


def render_uploaded_annotated_video() -> None:
    upload = st.session_state.get("parkai_uploaded_video") or {}
    st.subheader("Annotated Video")
    if not upload.get("annotated_complete") or not upload.get("annotated_path"):
        st.info("Complete an uploaded-video analysis to generate an annotated video here.")
        return
    output_path = Path(upload["annotated_path"])
    if not output_path.is_file():
        st.error("The completed annotated video file is no longer available. Process the uploaded video again.")
        return
    capture = cv2.VideoCapture(str(output_path))
    try:
        opened = capture.isOpened()
        readable, _frame = capture.read() if opened else (False, None)
    finally:
        capture.release()
    if not opened or not readable:
        st.error("The generated file did not pass video playback validation and cannot be downloaded.")
        return
    st.caption(f"Generated from successfully processed frames of {upload.get('name', 'the uploaded video')}.")
    st.video(str(output_path))
    st.download_button(
        "Download Annotated Video",
        data=output_path.read_bytes(),
        file_name=output_path.name,
        mime="video/mp4",
        key=f"download_uploaded_annotated_{upload.get('digest', 'video')}",
    )


if page != "Live Webcam Monitoring" and st.session_state.get("parkai_live_active"):
    from modules.live_webcam import stop_live_webcam
    stop_live_webcam(st.session_state.get("parkai_camera_owner"))


if page in {"Home Dashboard", "Admin Dashboard"}:
    render_business_analytics_dashboard(database)

elif page == "Live Webcam Monitoring":
    st.title("Live Webcam Monitoring")
    st.caption("Run the existing vehicle and parking analysis from a webcam or uploaded parking video.")
    monitoring_mode = st.radio(
        "Monitoring mode",
        ["Webcam Mode", "Upload Video Mode", "Annotated Video"],
        horizontal=True,
        key="parkai_live_monitoring_mode",
    )
    if monitoring_mode != "Webcam Mode" and st.session_state.get("parkai_live_active"):
        from modules.live_webcam import stop_live_webcam
        stop_live_webcam(st.session_state.get("parkai_camera_owner"))
        st.session_state["parkai_live_active"] = False
    if monitoring_mode == "Webcam Mode":
        from modules.live_webcam import render_live_webcam
        render_live_webcam(show_heading=False, source_mode="Live Webcam")
    elif monitoring_mode == "Upload Video Mode":
        render_uploaded_video_detection()
    else:
        render_uploaded_annotated_video()


elif page == "Parking Booking":
    render_customer_booking_workflow()

elif page in {"Parking Slot Management", "Slot Management"}:
    st.title("Parking Slot Management")
    if st.button("Refresh slot status"):
        st.rerun()
    render_slot_cards()
    st.subheader("Slot details")
    display_columns = ["slot_id", "compatible_vehicle_type", "status", "name",
                       "vehicle_number", "phone", "start_time", "end_time", "remaining",
                       "camera_status", "camera_observed_at"]
    slot_rows = []
    held_slot_ids = platform.active_hold_slots()
    for slot in slot_overview():
        row = {column: slot.get(column, "") for column in display_columns}
        if row["status"] == "Available" and slot["slot_id"] in held_slot_ids:
            row["status"] = "TEMPORARILY RESERVED"
        elif row["status"] == "Occupied":
            row["status"] = "PARKED / OCCUPIED"
        elif row["status"] == "Available":
            row["status"] = "AVAILABLE"
        slot_rows.append(row)
    render_records_table(slot_rows, use_container_width=True, hide_index=True)
    st.subheader("Enable or disable parking slots")
    all_slot_records = database.list_all_slots()
    disabled_slot_rows = [{"Slot ID": row["slot_id"], "Vehicle type": row["compatible_vehicle_type"],
                           "Status": "DISABLED (GRAY)"} for row in all_slot_records if not row["active"]]
    if disabled_slot_rows:
        st.subheader("Disabled slots")
        render_records_table(disabled_slot_rows, use_container_width=True, hide_index=True)
    if all_slot_records:
        selected_slot_admin = st.selectbox("Slot to manage", [row["slot_id"] for row in all_slot_records], key="manage_slot_active")
        selected_slot_record = next(row for row in all_slot_records if row["slot_id"] == selected_slot_admin)
        st.write(f"Current state: {'Enabled' if selected_slot_record['active'] else 'Disabled'} · Vehicle type: {selected_slot_record['compatible_vehicle_type']}")
        if st.button("Disable slot" if selected_slot_record["active"] else "Enable slot", key="toggle_slot_active"):
            try:
                database.set_slot_active(selected_slot_admin, not bool(selected_slot_record["active"]))
                st.success("Parking slot updated.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with st.expander("Add a configured parking slot"):
        st.caption("Provide the real camera-coordinate polygon as JSON, for example [[10,20],[80,20],[80,90],[10,90]].")
        with st.form("admin_add_parking_slot"):
            new_slot_id = st.text_input("Unique slot ID")
            new_slot_type = st.selectbox("Compatible vehicle type", ["Any", "Car", "Motorcycle", "Bus", "Truck"])
            new_slot_polygon = st.text_area("Slot boundary polygon JSON")
            add_slot = st.form_submit_button("Add parking slot")
        if add_slot:
            try:
                database.add_slot(new_slot_id, new_slot_type, json.loads(new_slot_polygon))
                st.success("Parking slot added. Add its matching camera geometry through the existing slot configuration before relying on video occupancy.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    departure_events = database.slot_events(limit=20)
    if departure_events:
        st.subheader("Validated vehicle-departure alerts")
        render_records_table(departure_events, use_container_width=True, hide_index=True)
    active = [
        item for item in database.list_bookings()
        if item["status"] in {"Reserved", "Occupied", "Expired"}
    ]
    if active:
        st.subheader("Manage a booking")
        labels = {
            f"{item['booking_id']} · {item['slot_id']} · {item['registration_number']} · {item['status']}":
            item["booking_id"] for item in active
        }
        selected_label = st.selectbox("Booking", list(labels))
        selected_id = labels[selected_label]
        action_col, renew_col = st.columns(2)
        with action_col:
            entry_reason_admin = st.text_input("Entry verification reason", key=f"admin_entry_reason_{selected_id}")
            entry_confirm_admin = st.checkbox("I confirm this vehicle is physically in the assigned bay.", key=f"admin_entry_confirm_{selected_id}")
            if st.button("Mark vehicle present", disabled=not (entry_confirm_admin and entry_reason_admin.strip())):
                try:
                    database.set_occupied(selected_id, True, current_account["account_id"], entry_reason_admin)
                    platform.audit_booking_transition(selected_id, "Reserved", "Occupied", current_account["account_id"], entry_reason_admin, "entry", "admin_manual")
                    st.success("Booking marked occupied.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            cancel_reason_admin = st.text_input("Cancellation reason", key=f"admin_cancel_reason_{selected_id}")
            cancel_confirm_admin = st.checkbox("Confirm cancellation of this reservation.", key=f"admin_cancel_confirm_{selected_id}")
            if st.button("Cancel booking", disabled=not (cancel_confirm_admin and cancel_reason_admin.strip())):
                try:
                    database.cancel_booking(selected_id, current_account["account_id"], cancel_reason_admin)
                    st.success("Booking cancelled.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            st.caption("Record vehicle departure in Entry / Departure Verification after confirming the vehicle has left.")
        with renew_col:
            current_booking = database.booking(selected_id)
            default_end = now_local() + timedelta(minutes=30)
            if current_booking:
                current_end = datetime.fromisoformat(current_booking["end_time"])
                default_end = current_end + timedelta(minutes=30)
            renew_date = st.date_input("Renew until date", value=default_end.date(), key="renew_date")
            renew_time = st.time_input("Renew until time", value=default_end.time(), key="renew_time")
            if st.button("Renew booking"):
                try:
                    new_end = datetime.combine(renew_date, renew_time, tzinfo=APP_TIMEZONE)
                    database.renew_booking(selected_id, new_end)
                    st.success("Booking renewed.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Renewal failed: {exc}")

    if active:
        st.subheader("Customer parking extension — demo payment")
        current = database.booking(selected_id)
        if current and current["status"] in {"Reserved", "Occupied"}:
            st.caption(f"Current slot {current['slot_id']} expires at {display_datetime(datetime.fromisoformat(current['end_time']))}.")
            extension_minutes = st.selectbox(
                "Additional time", [30, 60, 120, 180, 300],
                format_func=lambda value: f"{value} minutes", key=f"extend_duration_{selected_id}",
            )
            extension_method = st.selectbox(
                "Extension demo method", ["UPI", "Debit Card", "Credit Card", "Cash"],
                key=f"extend_method_{selected_id}",
            )
            extension_result = st.radio(
                "Extension demo outcome", ["Payment successful", "Payment declined"],
                horizontal=True, key=f"extend_result_{selected_id}",
            )
            vehicle_class = current.get("vehicle_type", "Car")
            extension_error = None
            try:
                extension_fee = platform.quote(extension_minutes)["amount_minor"]
            except ValueError as exc:
                extension_fee = None
                extension_error = str(exc)
            st.caption(f"Extension demo price: ₹{extension_fee / 100:.2f}." if extension_fee is not None else extension_error)
            extension_submit = st.button(
                "Pay demo extension", disabled=extension_fee is None,
                key=f"pay_extension_{selected_id}",
            )
            if extension_submit:
                key = f"extension:{selected_id}:{current['end_time']}:{extension_minutes}:{extension_method}"
                try:
                    result = database.complete_extension_payment(
                        selected_id, extension_minutes, int(extension_fee),
                        extension_result == "Payment successful", extension_method, key
                    )
                    if result["status"] == "succeeded":
                        st.success(
                            f"Extension paid in demo mode. New expiry: {display_datetime(result['new_end'])}. "
                            f"Transaction {result['transaction_id']}."
                        )
                    else:
                        st.error(f"Extension payment declined. Booking expiry was not changed. Transaction {result['transaction_id']}.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Extension failed: {exc}")

elif page in {"Booking History", "All Bookings"}:
    st.title("Booking History")
    ownership_link_success = st.session_state.pop("booking_ownership_link_success", None)
    if ownership_link_success:
        st.success(ownership_link_success)
    if st.button("Refresh Booking History", key="refresh_booking_history"):
        st.rerun()
    if current_account["role"] == "user":
        history = platform.user_bookings(current_account["user_id"]) if current_account.get("user_id") is not None else []
    else:
        history = bookings_data()
        ownership_review = platform.booking_account_link_review(current_account["account_id"])
        st.subheader("Booking account-link review")
        st.caption(
            "Review every booking against existing registered user accounts. Only explicitly confirmed, "
            "evidence-backed links change the effective owner; no booking is assigned to the signed-in admin."
        )
        if ownership_review:
            render_records_table([
                {"Review status": row["link_review_status"], "Booking ID": row["booking_id"],
                 "Customer user ID": row["user_id"], "Customer": row["name"],
                 "Customer phone": row["phone"], "Existing login": row.get("account_username") or "—",
                 "Vehicle": row["registration_number"], "Slot": row["slot_id"],
                 "Start": row["start_time"], "End": row["end_time"],
                 "Booking status": row["status"], "Payment transaction": row.get("payment_id") or "—",
                 "Payment status": row.get("payment_status") or "unpaid",
                 "Payment amount": (f"₹{row['amount_minor'] / 100:.2f}" if row.get("amount_minor") is not None else "—"),
                 "Duration (minutes)": int((parse_datetime(row["end_time"]) - parse_datetime(row["start_time"])).total_seconds() // 60),
                 "In-app notifications": row["in_app_notifications"],
                 "Delivery records": row["delivery_records"]}
                for row in ownership_review
            ], use_container_width=True, hide_index=True)
            unresolved = [row for row in ownership_review if row["link_review_status"] == "Needs administrator review"]
            user_accounts = [
                account for account in platform.accounts()
                if account.get("role") == "user" and account.get("enabled") and account.get("user_id") is not None
            ]
            if unresolved and user_accounts:
                st.markdown("#### Verify and link one booking")
                booking_options = {
                    f"{row['booking_id']} · {row['name']} · {row['phone']} · {row['registration_number']} · "
                    f"{row.get('payment_id') or 'No transaction'} ({row.get('payment_status') or 'unpaid'})": row
                    for row in unresolved
                }
                account_options = {
                    f"{account['username']} · {account.get('customer_name') or 'No customer name'} · "
                    f"{account.get('customer_phone') or account.get('phone') or 'No phone'} · customer record {account['user_id']}": account
                    for account in user_accounts
                }
                with st.form("prepare_booking_ownership_link"):
                    selected_booking_label = st.selectbox("Legacy booking", list(booking_options))
                    selected_account_label = st.selectbox("Existing registered user account", list(account_options))
                    verification_notes = st.text_area(
                        "Verified ownership evidence",
                        help="Record the evidence checked, such as matching original customer contact or verified customer documentation.",
                    )
                    prepare_link = st.form_submit_button("Prepare ownership confirmation")
                if prepare_link:
                    if not verification_notes.strip():
                        st.error("Enter the evidence used to verify ownership.")
                    else:
                        st.session_state["pending_booking_ownership_link"] = {
                            "booking_id": booking_options[selected_booking_label]["booking_id"],
                            "account_id": account_options[selected_account_label]["account_id"],
                            "notes": verification_notes.strip(),
                        }
                        st.rerun()

                pending_link = st.session_state.get("pending_booking_ownership_link")
                if pending_link:
                    pending_booking = next(
                        (row for row in ownership_review if row["booking_id"] == pending_link["booking_id"]), None
                    )
                    pending_account = next(
                        (account for account in user_accounts if account["account_id"] == pending_link["account_id"]), None
                    )
                    if not pending_booking or pending_booking["link_review_status"] != "Needs administrator review" or not pending_account:
                        st.warning("This booking or account has changed since review. Select it again from the current records.")
                        st.session_state.pop("pending_booking_ownership_link", None)
                    else:
                        st.warning("Review the records carefully. Confirming changes the effective owner and makes this booking, its payment history, and its existing notifications visible to the selected user.")
                        render_records_table([{
                            "Booking ID": pending_booking["booking_id"],
                            "Original customer": pending_booking["name"],
                            "Original phone": pending_booking["phone"],
                            "Vehicle": pending_booking["registration_number"],
                            "Slot": pending_booking["slot_id"],
                            "Payment transaction": pending_booking.get("payment_id") or "—",
                            "Payment status": pending_booking.get("payment_status") or "unpaid",
                            "Payment amount": (f"₹{pending_booking['amount_minor'] / 100:.2f}" if pending_booking.get("amount_minor") is not None else "—"),
                            "Booking status": pending_booking["status"],
                            "Scheduled start": pending_booking["start_time"],
                            "Scheduled end": pending_booking["end_time"],
                            "Selected account": pending_account["username"],
                            "Registered customer": pending_account.get("customer_name") or "—",
                            "Registered customer phone": pending_account.get("customer_phone") or pending_account.get("phone") or "—",
                            "Linked customer ID": pending_account["user_id"],
                            "Verification evidence": pending_link["notes"],
                        }], use_container_width=True, hide_index=True)
                        verified = st.checkbox(
                            "I verified that this booking belongs to this registered user account.",
                            key="confirm_booking_ownership_evidence",
                        )
                        confirm_col, cancel_col = st.columns(2)
                        if confirm_col.button("Confirm and link booking", disabled=not verified, key="commit_booking_ownership_link"):
                            try:
                                linked = platform.confirm_booking_ownership_link(
                                    pending_link["booking_id"], pending_link["account_id"],
                                    current_account["account_id"], pending_link["notes"], confirmed=True,
                                )
                                st.session_state.pop("pending_booking_ownership_link", None)
                                st.session_state.pop("confirm_booking_ownership_evidence", None)
                                st.session_state["booking_ownership_link_success"] = (
                                    f"Booking {linked['booking_id']} linked to {linked['username']}. "
                                    f"{linked['notifications_reassigned']} existing notifications follow the booking."
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Ownership link was not saved: {exc}")
                        if cancel_col.button("Cancel review", key="cancel_booking_ownership_link"):
                            st.session_state.pop("pending_booking_ownership_link", None)
                            st.session_state.pop("confirm_booking_ownership_evidence", None)
                            st.rerun()
            elif unresolved:
                st.info("No enabled registered user account is currently linked to a customer record. Link an account to its verified customer record before reviewing booking ownership.")
            st.markdown("#### Ownership correction audit trail")
            audit_rows = platform.booking_ownership_audit(current_account["account_id"])
            if audit_rows:
                render_records_table([{
                    "Booking ID": row["booking_id"], "Vehicle": row["registration_number"],
                    "Original customer": row["original_customer"], "Linked customer": row["linked_customer"],
                    "User account": row["username"], "Administrator": row["admin_username"],
                    "Evidence": row["verification_notes"], "Linked at": row["created_at"],
                } for row in audit_rows], use_container_width=True, hide_index=True)
            else:
                st.caption("No admin ownership corrections have been recorded.")
        else:
            st.info("No booking records are available for review.")
        with st.expander("Repair missing payment confirmation notifications"):
            st.caption(
                "This idempotent repair creates in-app notices only for real successful payment records "
                "that are missing them. It does not change payment or booking records, and unresolved "
                "legacy notices stay with their existing customer record until ownership is verified."
            )
            if st.button("Check and backfill missing notices", key="backfill_payment_notices"):
                try:
                    inserted = database.backfill_successful_payment_notifications(current_account["account_id"])
                    st.success(f"Created {inserted} missing in-app payment/booking notifications. Existing notices were not duplicated.")
                except Exception as exc:
                    st.error(f"Notification repair was not completed: {exc}")
    latest_result = st.session_state.get("customer_booking_result") or {}
    latest_receipt = latest_result.get("receipt") or {}
    latest_booking_id = latest_receipt.get("Booking ID")
    successful_rows = [row for row in history if row.get("payment_status") == "succeeded"]
    latest_row = next((row for row in successful_rows if row.get("booking_id") == latest_booking_id), None) if latest_booking_id else None
    if latest_row is None and successful_rows:
        latest_row = successful_rows[0]
    if latest_row:
        latest_payment = database.payment_for_booking(latest_row["booking_id"])
        if latest_payment and latest_payment.get("status") == "succeeded":
            st.success(
                f"Payment Successful! Booking {latest_row['booking_id']} is saved · {latest_row['slot_id']} · "
                f"₹{latest_payment['amount_minor'] / 100:.2f} · DEMO PAYMENT."
            )
    if not history:
        if current_account["role"] == "user":
            st.info("No bookings are currently associated with this account. If you have an older booking or successful payment from before account linking, an administrator must verify its ownership before it appears here. Do not pay again for an existing successful transaction.")
        else:
            st.info("There are no bookings yet.")
    else:
        status_filter = st.multiselect(
            "Filter status",
            ["Reserved", "Occupied", "Expired", "Cancelled", "Completed"],
            default=["Reserved", "Occupied", "Expired", "Cancelled", "Completed"],
        )
        payment_filter = st.multiselect(
            "Filter payment status", ["succeeded", "failed", "unpaid"],
            default=["succeeded", "failed", "unpaid"], key="booking_history_payment_filter",
        )
        search = st.text_input("Search booking ID, plate, phone, or customer")
        needle = search.casefold().strip()
        filtered_history = [
            row for row in history
            if row.get("status") in status_filter
            and (
                (row.get("payment_status") or "unpaid") in payment_filter
            )
            and (not needle or any(needle in str(row.get(key, "")).casefold()
                                   for key in ("booking_id", "registration_number", "phone", "name")))
        ]
        filtered_history.sort(key=lambda row: row.get("created_at") or "", reverse=True)
        history_display = []
        for row in filtered_history:
            if row.get("payment_status") == "succeeded":
                payment_status_label = "SUCCESSFUL"
            elif row.get("payment_status") == "failed":
                payment_status_label = "FAILED"
            else:
                payment_status_label = "PENDING"
            booking_status_label = (
                "CONFIRMED" if row.get("status") == "Reserved" and payment_status_label == "SUCCESSFUL"
                else str(row.get("status", "")).upper()
            )
            amount = row.get("amount_minor")
            history_display.append({
                "Booking ID": row.get("booking_id", ""),
                "Customer Name": row.get("name", ""),
                "Phone Number": row.get("phone", ""),
                "Vehicle Registration Number": row.get("registration_number", ""),
                "Parking Slot": row.get("slot_id", ""),
                "Vehicle Type": row.get("vehicle_type", ""),
                "Booking Date": display_datetime(parse_datetime(row["created_at"])),
                "Start Date and Time": display_datetime(parse_datetime(row["start_time"])),
                "End Date and Time": display_datetime(parse_datetime(row["end_time"])),
                "Selected Duration (minutes)": row.get("duration_minutes", ""),
                "Total Amount": f"₹{amount / 100:.2f} {row.get('payment_currency') or 'INR'}" if amount is not None else "—",
                "Payment Method": row.get("payment_method") or "—",
                "Transaction ID": row.get("transaction_id") or row.get("payment_id") or "—",
                "Payment Status": payment_status_label,
                "Booking Status": booking_status_label,
            })
        render_records_table(history_display, use_container_width=True, hide_index=True)
        if filtered_history:
            st.subheader("Booking receipt")
            receipt_booking_id = st.selectbox(
                "Choose a booking to view or download its receipt",
                [row["booking_id"] for row in filtered_history],
                key="history_receipt_booking_id",
            )
            receipt_booking = database.booking(receipt_booking_id)
            if receipt_booking:
                receipt_columns = st.columns(2)
                with receipt_columns[0]:
                    st.markdown(f"**Booking:** {receipt_booking['booking_id']} · **Slot:** {receipt_booking['slot_id']}")
                    st.markdown(f"**Duration:** {receipt_booking['duration_minutes']} minutes · **Amount:** {receipt_booking.get('payment_currency') or 'INR'} {(receipt_booking.get('amount_minor') or 0) / 100:.2f}")
                    st.markdown(f"**Customer:** {receipt_booking['name']} · **Vehicle:** {receipt_booking['registration_number']} ({receipt_booking['vehicle_type']})")
                    st.markdown(f"**Payment:** {str(receipt_booking.get('payment_status') or 'pending').upper()} · **Expiry:** {display_datetime(parse_datetime(receipt_booking['end_time']))}")
                    st.markdown(f"**Payment method:** {receipt_booking.get('payment_method') or '—'} · **Transaction:** {receipt_booking.get('transaction_id') or '—'}")
                with receipt_columns[1]:
                    st.download_button(
                        "Download selected receipt as PDF",
                        build_booking_receipt_pdf(receipt_booking),
                        file_name=receipt_filename(receipt_booking_id),
                        mime="application/pdf", key=f"history_receipt_pdf_{receipt_booking_id}",
                    )
    own_booking_ids = {row["booking_id"] for row in history}
    notification_history = database.notification_history()
    jobs = database.notification_jobs()
    attempts = database.notification_attempts()
    if current_account["role"] == "user":
        notification_history = [row for row in notification_history if row.get("booking_id") in own_booking_ids]
        jobs = [row for row in jobs if row.get("booking_id") in own_booking_ids]
        attempts = [row for row in attempts if row.get("booking_id") in own_booking_ids]
    with st.expander("Notification delivery history"):
        if not notification_history and not jobs and not attempts:
            if current_account["role"] == "user":
                st.info("No delivery attempts are linked to bookings on this login. Existing booking ownership must be verified by an administrator before records can appear here.")
            else:
                st.info("No notification delivery records have been recorded.")
        if notification_history:
            render_records_table(notification_history, use_container_width=True, hide_index=True)
        if jobs:
            render_records_table(jobs, use_container_width=True, hide_index=True)
        if attempts:
            st.subheader("Provider / mock send attempts")
            render_records_table(attempts, use_container_width=True, hide_index=True)

elif page in {"Expiry Notifications", "Expiry and Overstay Management"}:
    st.title("Expiry Notifications")
    st.caption("The standalone notification worker monitors expiry and sends due reminders continuously.")
    alerts = database.list_alerts()
    if not alerts:
        st.success("No parking expiry alerts recorded.")
    for alert in alerts:
        st.warning(alert["message"])
        st.caption(
            f"Booking {alert['booking_id']} · Started {display_datetime(alert['start_time'])} · "
            f"Expired {display_datetime(alert['end_time'])} · "
            f"Alert created {display_datetime(alert['created_at'])}"
        )
        if alert["vehicle_detected"]:
            st.error("A vehicle was still marked/detected in the slot after expiry.")
    admin_notices = database.in_app_notifications(recipient_type="admin", limit=200)
    st.subheader("Admin attention notifications")
    if admin_notices:
        render_records_table([
            {"Created": display_datetime(row["created_at"]), "Event": row["title"],
             "Booking": row["booking_id"], "Slot": row["slot_id"],
             "Vehicle": row["registration_number"], "Booking status": row["booking_status"],
             "Details": row["message"]}
            for row in admin_notices
        ], use_container_width=True, hide_index=True)
    else:
        st.success("No expired booking currently needs admin attention.")
    st.subheader("Expiring within one hour")
    soon = bookings_expiring_soon()
    if soon:
        soon_columns = ["booking_id", "name", "registration_number", "slot_id", "end_time", "status"]
        render_records_table([
            {column: booking.get(column, "") for column in soon_columns}
            for booking in soon
        ], use_container_width=True, hide_index=True)
    else:
        st.info("No active bookings expire in the next hour.")
    logs = database.notification_history()
    st.subheader("Notification history")
    render_records_table(logs, use_container_width=True, hide_index=True) if logs else st.caption("No notifications logged yet.")
    jobs = database.notification_jobs()
    st.subheader("Pre-expiry reminder jobs")
    if jobs:
        render_records_table(jobs, use_container_width=True, hide_index=True)
    else:
        st.caption("No pre-expiry reminder jobs are scheduled. Drivers must opt in at booking.")

elif page == "Parking Exceptions":
    st.title("Camera parking review")
    st.caption("Low-confidence, unassigned, expired, and mismatched parking detections need a human decision.")
    cases = database.detection_events(open_only=True)
    if not cases:
        st.success("No camera review cases are waiting.")
    else:
        render_records_table(cases, use_container_width=True, hide_index=True)
        options = {
            f"{case['event_id']} · {case['validation']} · {case['slot_id'] or 'No slot'} · {case['vehicle_type']} · {case['confidence']:.2f}": case
            for case in cases
        }
        selected_case = st.selectbox("Review case", list(options))
        decision = st.selectbox("Decision", ["confirmed", "dismissed", "corrected"])
        reason = st.text_input("Reason for this decision")
        if st.button("Save review decision", type="primary"):
            try:
                database.resolve_detection_event(options[selected_case]["event_id"], decision, reason)
                st.success("Review decision saved to the audit record.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    st.subheader("Recent resolved cases")
    resolved = [case for case in database.detection_events() if case["review_status"] == "resolved"]
    if resolved:
        render_records_table(resolved[:50], use_container_width=True, hide_index=True)
    else:
        st.caption("No cases have been resolved yet.")

elif page == "Wrong Parking History":
    st.title("Wrong Parking History")
    st.caption("Confirmed wrong-parking validations are saved once per vehicle and violation for each camera source.")
    wrong_events = [
        event for event in database.detection_events()
        if event.get("validation") == "Wrongly Parked"
    ]
    if wrong_events:
        for event in wrong_events[:10]:
            st.warning(
                f"Vehicle ID {event.get('track_id') or 'unknown'} · {event.get('reason_code') or 'Wrong parking'} · "
                f"slot {event.get('slot_id') or 'none'} · {event.get('created_at')}"
            )
        render_records_table(
            [
                {**event, "Location (box)": event.get("location_json") or "—"}
                for event in wrong_events
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("No confirmed wrong-parking events have been recorded.")

elif page in {"Reports & Statistics", "Reports and Analytics"}:
    st.title("Reports & Statistics")
    stats = database.statistics()
    slots = slot_overview()
    slot_counts = {}
    for slot in slots:
        status = slot["status"]
        slot_counts[status] = slot_counts.get(status, 0) + 1
    registered = database.vehicle_type_counts()
    vehicle_rows = [
        {"Vehicle type": name, "Registered count": registered.get(name, 0)}
        for name in VEHICLE_CLASSES.values()
    ]
    booking_rows = bookings_data()
    col1, col2 = st.columns(2)
    with col1:
        fig, axis = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#111827")
        axis.set_facecolor("#1E293B")
        axis.tick_params(colors="#CBD5E1")
        axis.xaxis.label.set_color("#CBD5E1")
        axis.yaxis.label.set_color("#CBD5E1")
        for spine in axis.spines.values():
            spine.set_color("#475569")
        status_order = ["Available", "Reserved", "Occupied", "Expired"]
        status_values = [slot_counts.get(name, 0) for name in status_order]
        axis.bar(status_order, status_values, color=["#22C55E", "#FACC15", "#F87171", "#FB923C"])
        axis.set_title("Parking slot status", color="#F8FAFC")
        axis.set_ylabel("Slots")
        axis.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        fig, axis = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#111827")
        axis.set_facecolor("#1E293B")
        axis.tick_params(colors="#CBD5E1")
        axis.xaxis.label.set_color("#CBD5E1")
        axis.yaxis.label.set_color("#CBD5E1")
        for spine in axis.spines.values():
            spine.set_color("#475569")
        axis.bar([row["Vehicle type"] for row in vehicle_rows],
                 [row["Registered count"] for row in vehicle_rows], color="#38BDF8")
        axis.set_title("Registered vehicles by type", color="#F8FAFC")
        axis.set_ylabel("Vehicles")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Current database statistics")
    st.json({**stats, "occupied_slots_now": int(slot_counts.get("Occupied", 0)),
             "reserved_slots_now": int(slot_counts.get("Reserved", 0)),
             "vacant_slots_now": int(slot_counts.get("Available", 0)),
             "expired_slots_now": int(slot_counts.get("Expired", 0)),
             "correctly_parked_latest_detection": sum(
                 item["validation"] == "Correctly Parked"
                 for item in st.session_state.get("last_detection", [])
             ),
             "wrongly_parked_latest_detection": sum(
                 item["validation"] in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"}
                 for item in st.session_state.get("last_detection", [])
             ),
             "line_violation_latest_detection": sum(
                 item.get("reason_code") == "LINE_CROSSING"
                 for item in st.session_state.get("last_detection", [])
             )})
    st.subheader("Booking records")
    if not booking_rows:
        st.info("No booking records available for reporting.")
    else:
        filter_cols = st.columns(4)
        record_status = filter_cols[0].multiselect(
            "Status", ["Reserved", "Occupied", "Expired", "Cancelled", "Completed"],
            default=["Reserved", "Occupied", "Expired", "Cancelled", "Completed"],
        )
        phone_filter = filter_cols[1].text_input("Phone contains")
        slot_filter = filter_cols[2].text_input("Bay contains")
        plate_filter = filter_cols[3].text_input("Plate contains")
        record_rows = [
            row for row in booking_rows
            if row.get("status") in record_status
            and phone_filter.casefold() in str(row.get("phone", "")).casefold()
            and slot_filter.casefold() in str(row.get("slot_id", "")).casefold()
            and plate_filter.casefold() in str(row.get("registration_number", "")).casefold()
        ]
        render_records_table(record_rows, use_container_width=True, hide_index=True)
        csv_buffer = StringIO()
        fieldnames = list(dict.fromkeys(
            key for booking in record_rows for key in booking.keys()
        ))
        writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames or ["booking_id"])
        writer.writeheader()
        writer.writerows(record_rows)
        st.download_button(
            "Download filtered booking report CSV",
            csv_buffer.getvalue().encode("utf-8"),
            "parking_bookings.csv",
            "text/csv",
        )
    st.subheader("SMS / WhatsApp delivery report")
    notification_attempts = database.notification_attempts(limit=1000)
    if notification_attempts:
        render_records_table(notification_attempts, use_container_width=True, hide_index=True)
        notification_csv = StringIO()
        notification_fields = list(dict.fromkeys(
            key for item in notification_attempts for key in item
        ))
        notification_writer = csv.DictWriter(notification_csv, fieldnames=notification_fields)
        notification_writer.writeheader()
        notification_writer.writerows(notification_attempts)
        st.download_button(
            "Download notification attempts CSV", notification_csv.getvalue().encode("utf-8"),
            "parking_notifications.csv", "text/csv",
        )
    else:
        st.caption("No SMS or WhatsApp delivery attempts have been recorded.")


elif page in {"Customer Details", "Vehicle Management"}:
    st.title("Customer Details")
    customers = database.customer_records()
    search = st.text_input("Search name, mobile, email, or vehicle")
    needle = search.casefold().strip()
    customers = [row for row in customers if not needle or any(
        needle in str(row.get(key, "")).casefold()
        for key in ("name", "phone", "email", "vehicles")
    )]
    render_records_table(customers, use_container_width=True, hide_index=True)

elif page in {"Demo Payments", "All Demo Payments"}:
    st.title("Demo Payment Transactions")
    st.info("DEMO PAYMENT — NO REAL MONEY TRANSFERRED")
    transactions = database.payment_history(
        user_id=(current_account.get("user_id") or -1) if current_account["role"] == "user" else None
    )
    if transactions:
        transaction_display = []
        for row in transactions:
            succeeded = row.get("status") == "succeeded"
            transaction_display.append({
                "Transaction ID": row.get("transaction_id", ""),
                "Booking ID": row.get("booking_id", ""),
                "Parking Slot": row.get("slot_id", ""),
                "Payment Date and Time": display_datetime(parse_datetime(row["created_at"])),
                "Payment Method": row.get("payment_method", ""),
                "Amount Paid": f"₹{row.get('amount_minor', 0) / 100:.2f} {row.get('currency', 'INR')}",
                "Transaction Status": "SUCCESSFUL" if succeeded else "FAILED",
                "Payment Result": "Payment Successful" if succeeded else "Payment Failed",
            })
        render_records_table(transaction_display, use_container_width=True, hide_index=True)
        st.download_button(
            "Download transaction report",
            records_to_csv(transaction_display).encode("utf-8"),
            "parking_demo_transactions.csv", "text/csv"
        )
    else:
        if current_account["role"] == "user":
            st.caption("No demo transactions are linked to this login. If you already paid, do not pay again; check the booking history and ask an administrator to verify the saved transaction.")
        else:
            st.caption("No demo transactions recorded yet.")
    with platform.connect() as connection:
        refunds = [dict(row) for row in connection.execute("""SELECT r.refund_id,r.booking_id,r.amount_minor,r.status,
            r.reason,r.created_at,b.user_id FROM Refunds r JOIN Parking_Bookings b USING(booking_id)
            ORDER BY r.created_at DESC""")]
    if current_account["role"] == "user":
        refunds = [r for r in refunds if r["user_id"] == current_account.get("user_id")]
    if refunds:
        st.subheader("Simulated refunds")
        render_records_table([{**r, "amount": f"₹{r['amount_minor']/100:.2f}"} for r in refunds], use_container_width=True, hide_index=True)

elif page in {"SMS Management", "Notifications Management"}:
    st.title("SMS Management")
    st.caption("A separate notification_worker.py process handles expiry reminders when Streamlit is closed.")
    attempts = database.notification_attempts(limit=500)
    jobs = database.notification_jobs(limit=500)
    sms_cols = st.columns(2)
    sms_cols[0].metric("Reminder jobs", len(jobs))
    sms_cols[1].metric("Delivery attempts", len(attempts))
    if jobs:
        st.subheader("Scheduled and completed jobs")
        render_records_table(jobs, use_container_width=True, hide_index=True)
    if attempts:
        st.subheader("SMS / WhatsApp delivery history")
        render_records_table(attempts, use_container_width=True, hide_index=True)
    booking_notifications = database.booking_notifications()
    if booking_notifications:
        st.subheader("Booking confirmation SMS status")
        render_records_table(booking_notifications, use_container_width=True, hide_index=True)
    with st.expander("Send an administrator test SMS"):
        test_phone = st.text_input("Test recipient mobile")
        test_consent = st.checkbox("I am authorized to send a test message to this number")
        if st.button("Send test SMS", disabled=not test_consent):
            outcome = send_admin_test_sms(test_phone)
            if outcome["status"] == "sent":
                st.success(outcome["detail"])
            elif outcome["status"] == "simulated":
                st.info(outcome["detail"])
            else:
                st.error(outcome["detail"])

elif page == "Admin Settings":
    st.title("Admin Settings")
    st.caption("Operational settings are loaded from .env at startup; the notification worker must be restarted after changing them.")
    settings = st.columns(4)
    settings[0].metric("Timezone", APP_TIMEZONE.key)
    settings[1].metric("Reminder offsets", ", ".join(f"{m} min" for m in REMINDER_OFFSETS_MINUTES))
    settings[2].metric("Expiring-soon window", f"{EXPIRING_SOON_MINUTES} min")
    settings[3].metric("Worker poll interval", f"{NOTIFICATION_POLL_SECONDS} sec")
    with st.form("admin_alert_settings"):
        offsets_value = st.text_input(
            "Pre-expiry reminder minutes (comma separated)",
            value=",".join(str(m) for m in REMINDER_OFFSETS_MINUTES),
            help="For example: 15,5. The at-expiry alert is queued separately."
        )
        soon_value = st.number_input("Expiring-soon dashboard window (minutes)", min_value=1,
                                     max_value=1440, value=EXPIRING_SOON_MINUTES)
        poll_value = st.number_input("Background worker polling interval (seconds)", min_value=5,
                                     max_value=3600, value=NOTIFICATION_POLL_SECONDS)
        save_settings = st.form_submit_button("Save alert settings")
    if save_settings:
        try:
            offsets = sorted({int(value.strip()) for value in offsets_value.split(",") if value.strip()}, reverse=True)
            if not offsets or any(value <= 0 or value > 1440 for value in offsets):
                raise ValueError("Provide positive reminder minutes up to 1440.")
            from dotenv import set_key
            env_path = Path(__file__).resolve().parent / ".env"
            for key, value in (
                ("REMINDER_OFFSETS_MINUTES", ",".join(map(str, offsets))),
                ("EXPIRING_SOON_MINUTES", str(int(soon_value))),
                ("NOTIFICATION_POLL_SECONDS", str(int(poll_value))),
            ):
                set_key(str(env_path), key, value, quote_mode="never")
            st.success("Settings saved to .env. Restart Streamlit and notification_worker.py to apply them.")
        except Exception as exc:
            st.error(f"Could not save settings: {exc}")
    st.subheader("Configured demo tariffs")
    st.caption("New bookings and extensions use enabled duration slabs. No real funds are transferred.")
    current_slabs = platform.pricing_slabs()
    if current_slabs:
        render_records_table([{"Duration": f"{slab['min_minutes']}–{slab['max_minutes'] or '∞'} minutes",
                               "Price": f"₹{slab['amount_minor']/100:.2f}",
                               "Enabled": bool(slab["enabled"])} for slab in current_slabs],
                            use_container_width=True, hide_index=True)
    sms_ready = all(__import__("os").getenv(key, "").strip() for key in (
        "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM"
    ))
    st.write("SMS provider:", "Configured" if sms_ready else "Simulated mode (credentials not configured)")
    st.caption("Credentials are read from .env and are not displayed. Set REMINDER_OFFSETS_MINUTES, EXPIRING_SOON_MINUTES, and NOTIFICATION_POLL_SECONDS there, then restart both app and worker.")

elif page == "User Dashboard":
    st.title(f"Welcome, {current_account['username']}")
    my_bookings = platform.user_bookings(current_account["user_id"])
    st.subheader("Vehicle Details")
    if current_account.get("user_id") is None:
        st.warning("This login is not linked to a customer record. Ask an administrator to verify the account before booking.")
    else:
        with database.connect() as connection:
            my_vehicles = [dict(row) for row in connection.execute(
                "SELECT registration_number,vehicle_type FROM Vehicles WHERE user_id=? ORDER BY registration_number",
                (current_account["user_id"],),
            ).fetchall()]
        if my_vehicles:
            render_records_table(my_vehicles, use_container_width=True, hide_index=True)
        else:
            st.caption("No vehicles are registered to this account yet. Add vehicle details when starting a booking.")
    active = [b for b in my_bookings if b["status"] in {"Reserved", "Occupied"}]
    all_slots = slot_overview()
    available = [s for s in all_slots if s["status"] == "Available"]
    metrics = st.columns(4)
    metrics[0].metric("Available parking slots", len(available))
    metrics[1].metric("Current / upcoming bookings", len(active))
    metrics[2].metric("Completed bookings", sum(b["status"] == "Completed" for b in my_bookings))
    metrics[3].metric("Demo payments", sum(b.get("payment_status") == "succeeded" for b in my_bookings))
    st.subheader("Parking Slot Availability")
    slot_filter = st.selectbox(
        "Filter parking slots", ["All", "Available", "Occupied", "Reserved", "Scheduled", "Expired", "Unverified"],
        key="user_slot_availability_filter",
    )
    slot_status_labels = {
        "Available": "🟢 AVAILABLE", "Occupied": "🔴 OCCUPIED", "Reserved": "🟠 RESERVED",
        "Scheduled": "🟠 BOOKED", "Expired": "🟠 EXPIRED · VERIFY VACANCY", "Unverified": "⚪ UNVERIFIED",
    }
    visible_slots = [row for row in all_slots if slot_filter == "All" or row["status"] == slot_filter]
    render_records_table([
        {"Parking Slot": row["slot_id"], "Status": slot_status_labels.get(row["status"], row["status"]),
         "Allowed Vehicle Type": row.get("compatible_vehicle_type", "")}
        for row in visible_slots
    ], use_container_width=True, hide_index=True)
    if active:
        st.subheader("Your current and upcoming bookings")
        render_records_table(active, use_container_width=True, hide_index=True)
        for booking in active:
            expiry_at = parse_datetime(booking["end_time"])
            st.caption(
                f"{booking['booking_id']} · {booking['slot_id']} expires "
                f"{display_datetime(expiry_at)} · "
                f"{format_countdown((expiry_at - now_local()).total_seconds())} remaining"
            )
    else:
        st.info("You have no current or upcoming booking.")
    dashboard_notices = database.in_app_notifications(current_account["user_id"], limit=5)
    if dashboard_notices:
        st.subheader("Recent notifications")
        for notice in dashboard_notices:
            st.info(f"**{notice['title']}** · {display_datetime(notice['created_at'])}\n\n{notice['message']}")
    if my_bookings:
        st.subheader("Recent booking history")
        render_records_table(my_bookings[:10], use_container_width=True, hide_index=True)
        cancelable = [b for b in my_bookings if b["status"] == "Reserved" and not b["occupied"]
                      and parse_datetime(b["start_time"]) > now_local()]
        if cancelable:
            st.subheader("Cancel a future booking")
            labels = {f"{b['booking_id']} · {b['slot_id']} · {b['registration_number']}": b["booking_id"] for b in cancelable}
            selected = st.selectbox("Booking to cancel", list(labels), key="user_cancel_booking")
            reason = st.text_input("Cancellation reason", key="user_cancel_reason")
            confirmed = st.checkbox("I confirm cancellation and understand any refund shown is simulated.", key="user_cancel_confirm")
            if st.button("Cancel booking", disabled=not (confirmed and reason.strip()), key="user_cancel_submit"):
                try:
                    refund = platform.cancel_user_booking(labels[selected], current_account["user_id"], reason)
                    st.success("Booking cancelled. " + (f"Simulated refund: ₹{refund['amount_minor']/100:.2f}." if refund["amount_minor"] else "No paid amount was recorded."))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    own_ids = {b["booking_id"] for b in my_bookings}
    own_jobs = [job for job in database.notification_jobs(limit=1000) if job.get("booking_id") in own_ids]
    if own_jobs:
        st.subheader("Important notifications")
        render_records_table(own_jobs[:10], use_container_width=True, hide_index=True)

elif page == "My Notifications":
    st.title("My Notifications")
    persistent_notices = database.in_app_notifications(current_account["user_id"], limit=200)
    if persistent_notices:
        unread_notices = [row for row in persistent_notices if not row.get("read_at")]
        if unread_notices:
            if st.button("Mark all as read", key="mark_all_my_notifications_read"):
                database.mark_all_in_app_notifications_read(current_account["user_id"])
                st.rerun()
            notice_labels = {
                f"{row['notification_id']} · {row['title']} · {display_datetime(row['created_at'])}": row
                for row in unread_notices
            }
            selected_notice = st.selectbox(
                "Mark one notification as read", list(notice_labels), key="my_unread_notification"
            )
            if st.button("Mark selected as read", key="mark_selected_notification_read"):
                database.mark_in_app_notification_read(
                    notice_labels[selected_notice]["notification_id"], current_account["user_id"]
                )
                st.rerun()
        st.subheader("Booking and parking notifications")
        render_records_table([
            {"Notification ID": row["notification_id"], "Time": display_datetime(row["created_at"]),
             "Type": row["event_type"], "Notification": row["title"],
             "Booking ID": row["booking_id"], "Vehicle": row["registration_number"],
             "Parking slot": row["slot_id"], "Scheduled end": display_datetime(row["scheduled_end_time"]),
             "Booking status": row["booking_status"], "Read status": "READ" if row.get("read_at") else "UNREAD",
             "Details": row["message"]}
            for row in persistent_notices
        ], use_container_width=True, hide_index=True)
    own_ids = {b["booking_id"] for b in platform.user_bookings(current_account["user_id"])}
    jobs = [row for row in database.notification_jobs(limit=1000) if row.get("booking_id") in own_ids]
    attempts = [row for row in database.notification_attempts(limit=1000) if row.get("booking_id") in own_ids]
    if jobs:
        st.subheader("Scheduled reminders")
        render_records_table(jobs, use_container_width=True, hide_index=True)
    if attempts:
        st.subheader("Delivery history")
        render_records_table(attempts, use_container_width=True, hide_index=True)
    if not persistent_notices and not jobs and not attempts:
        st.info("No notifications are linked to this account yet. Booking confirmations and expiry alerts appear here after a booking is saved to this login. If you expected alerts for older bookings, ask an administrator to review their account links.")

elif page == "My Profile":
    st.title("My Profile")
    st.caption("Changing your account phone updates future contact details. Existing bookings retain their original contact snapshot.")
    with st.form("my_profile_form"):
        username = st.text_input("Username", value=current_account["username"])
        phone = st.text_input("Mobile number", value=current_account["phone"])
        new_password = st.text_input("New password (leave blank to keep current)", type="password")
        save_profile = st.form_submit_button("Save profile")
    if save_profile:
        try:
            platform.update_profile(current_account["account_id"], username, phone, new_password or None)
            st.success("Profile updated.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

elif page == "Emergency Alert":
    st.title("Emergency Alert")
    st.caption(f"The alert is recorded and sent to the configured administrator contact ending in {PARKAI_EMERGENCY_PHONE[-4:]}.")
    with st.form("user_emergency_form"):
        description = st.text_area("Describe the emergency and your location")
        confirm = st.checkbox("I confirm this is an emergency and request an alert.")
        send = st.form_submit_button("Send emergency alert", type="primary")
    if send:
        if not confirm:
            st.error("Confirm the emergency before sending.")
        else:
            try:
                incident = platform.record_emergency(current_account["account_id"], current_account.get("user_id"), description)
                result = send_emergency_sms(PARKAI_EMERGENCY_PHONE,
                    f"ParkAI emergency {incident[:8]} from {current_account['username']}: {description.strip()[:900]}")
                platform.log_emergency_notification(incident, PARKAI_EMERGENCY_PHONE, result["status"],
                    result["detail"], result.get("provider_message_id"))
                st.success(f"Incident {incident} recorded · notification status: {result['status'].upper()}. {result['detail']}")
            except Exception as exc:
                st.error(str(exc))
    own_incidents = platform.incidents(current_account.get("user_id"))
    if own_incidents:
        st.subheader("Your emergency alert history")
        render_records_table(own_incidents, use_container_width=True, hide_index=True)

elif page == "Pricing Management":
    st.title("Pricing Management")
    st.info("New bookings use the enabled slab that fully covers their duration. Existing bookings keep their saved tariff snapshot.")
    slabs = platform.pricing_slabs()
    if slabs:
        render_records_table([{"ID": s["slab_id"], "Minimum minutes": s["min_minutes"],
                               "Maximum minutes": s["max_minutes"] or "No upper bound",
                               "Price": f"₹{s['amount_minor']/100:.2f}", "Enabled": bool(s["enabled"])}
                              for s in slabs], use_container_width=True, hide_index=True)
    with st.form("add_tariff_slab"):
        st.subheader("Add tariff slab")
        minimum = st.number_input("Minimum duration (minutes)", min_value=5, max_value=10080, value=91, step=1)
        unlimited = st.checkbox("No maximum duration")
        maximum = None if unlimited else st.number_input("Maximum duration (minutes)", min_value=int(minimum), max_value=10080, value=max(91, int(minimum)))
        amount = st.number_input("Price (₹)", min_value=0.0, max_value=100000.0, value=150.0, step=10.0)
        enabled = st.checkbox("Enable slab", value=True)
        create = st.form_submit_button("Add slab")
    if create:
        try:
            platform.save_slab(None, int(minimum), None if unlimited else int(maximum), int(round(amount*100)), enabled)
            st.success("Tariff slab added.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if slabs:
        selected_slab = st.selectbox("Edit or disable a slab", [s["slab_id"] for s in slabs],
                                     format_func=lambda slab_id: next(f"{s['min_minutes']}–{s['max_minutes'] or '∞'} min · ₹{s['amount_minor']/100:.2f}" for s in slabs if s["slab_id"]==slab_id))
        slab = next(s for s in slabs if s["slab_id"] == selected_slab)
        edit_cols = st.columns(4)
        edit_min = edit_cols[0].number_input("Edit minimum", min_value=5, max_value=10080, value=slab["min_minutes"], key="edit_slab_min")
        edit_max = edit_cols[1].number_input("Edit maximum (0 = unlimited)", min_value=0, max_value=10080, value=slab["max_minutes"] or 0, key="edit_slab_max")
        edit_price = edit_cols[2].number_input("Edit price ₹", min_value=0.0, max_value=100000.0, value=slab["amount_minor"]/100, key="edit_slab_price")
        edit_enabled = edit_cols[3].checkbox("Enabled", value=bool(slab["enabled"]), key="edit_slab_enabled")
        if st.button("Save tariff changes", key="save_slab_changes"):
            try:
                platform.save_slab(selected_slab, int(edit_min), None if int(edit_max)==0 else int(edit_max), int(round(edit_price*100)), edit_enabled)
                st.success("Tariff updated.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if st.button("Delete tariff", key="delete_slab"):
            try:
                platform.delete_slab(selected_slab)
                st.success("Tariff deleted.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

elif page == "Entry / Departure Verification":
    st.title("Vehicle Entry and Departure Verification")
    bookings_for_verification = [b for b in database.list_bookings() if b["status"] in {"Reserved", "Occupied", "Expired"}]
    if not bookings_for_verification:
        st.info("There are no bookings awaiting entry or departure verification.")
    else:
        choices = {f"{b['booking_id']} · {b['slot_id']} · {b['registration_number']} · {b['status']}": b for b in bookings_for_verification}
        selected_key = st.selectbox("Select booking", list(choices), key="verification_booking")
        selected = choices[selected_key]
        entry_reason = st.text_input("Verification notes / evidence", key="verification_reason")
        confirm_entry = st.checkbox("I confirm the vehicle is physically present in the assigned bay.", key="confirm_physical_entry")
        if st.button("Verify vehicle entry", disabled=not (confirm_entry and entry_reason.strip()), key="verify_vehicle_entry"):
            try:
                if selected.get("payment_status") != "succeeded":
                    raise ValueError("Only a successfully paid demo booking can be checked in.")
                old = selected["status"]
                database.set_occupied(selected["booking_id"], True, current_account["account_id"], entry_reason)
                platform.audit_booking_transition(selected["booking_id"], old, "Occupied", current_account["account_id"], entry_reason, "entry", "admin_manual")
                st.success("Entry recorded. Booking is now active and physically occupied.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        confirm_exit = st.checkbox("I have visually confirmed the vehicle has departed.", key="confirm_physical_departure")
        exit_reason = st.text_input("Departure evidence / notes", key="departure_reason")
        if st.button("Verify departure and release slot", disabled=not (confirm_exit and exit_reason.strip()), key="verify_vehicle_departure"):
            try:
                platform.record_verified_departure(selected["booking_id"], current_account["account_id"], exit_reason)
                st.success("Departure verified; booking completed and slot marked available.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

elif page == "Emergency Alerts":
    render_admin_emergency_alerts(
        database, slot_overview(database), admin_account_id=current_account["account_id"]
    )
    incidents = platform.incidents()
    if incidents:
        selected_incident = st.selectbox(
            "Emergency notification delivery history",
            [row["incident_id"] for row in incidents], key="admin_alert_incident_history",
        )
        history = platform.emergency_notification_history(selected_incident)
        if history:
            render_records_table(history, use_container_width=True, hide_index=True)

elif page == "User Management":
    st.title("User Management")
    st.caption("Historical customer records remain intact. Existing customers receive login access only after an admin provisions a password.")
    accounts = platform.accounts()
    if accounts:
        safe_accounts = [{k: row.get(k) for k in ("username", "role", "phone", "enabled", "created_at", "user_id")} for row in accounts]
        render_records_table(safe_accounts, use_container_width=True, hide_index=True)
    unlinked_accounts = [row for row in accounts if row.get("role") == "user" and row.get("enabled") and row.get("user_id") is None]
    if unlinked_accounts:
        st.subheader("Repair an existing customer login link")
        st.caption("Linking is allowed only when the login phone matches exactly one customer record. Verify the customer's identity before proceeding.")
        account_choices = {f"{row['username']} · {row['phone']}": row["account_id"] for row in unlinked_accounts}
        with st.form("repair_customer_account_link"):
            selected_account_label = st.selectbox("Unlinked user login", list(account_choices))
            identity_verified = st.checkbox("I verified this account belongs to the customer with the matching phone number")
            link_submit = st.form_submit_button("Link to customer record", disabled=not identity_verified)
        if link_submit:
            try:
                linked_user_id = platform.link_existing_user_account(
                    account_choices[selected_account_label], current_account["account_id"]
                )
                st.success(f"Account linked to customer record {linked_user_id}. Existing bookings and payments will now appear in that user's history.")
                st.rerun()
            except Exception as exc:
                st.error(f"Account link was not changed: {exc}")
    customers = database.customer_records()
    with st.form("provision_customer_login"):
        st.subheader("Provision a login for an existing customer")
        phone_options = sorted({row["phone"] for row in customers})
        existing_phone = st.selectbox("Customer phone", phone_options) if phone_options else ""
        provision_username = st.text_input("Login username")
        provision_password = st.text_input("Temporary password (10+ characters)", type="password")
        provision = st.form_submit_button("Create user login")
    if provision:
        try:
            platform.provision_account(provision_username, provision_password, existing_phone)
            st.success("Customer login created. Share the temporary password securely.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

elif page == "Database Backup":
    st.title("Database Backup and Integrity")
    st.caption("Creates a transaction-consistent SQLite backup without replacing the live database.")
    if st.button("Create database backup", type="primary"):
        try:
            import sqlite3
            from datetime import datetime as dt
            backup_dir = Path(__file__).resolve().parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = backup_dir / f"parking_{dt.now().strftime('%Y%m%d_%H%M%S')}.sqlite3"
            source = sqlite3.connect(database.path)
            target = sqlite3.connect(backup_path)
            try:
                source.backup(target)
                result = target.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                target.close(); source.close()
            if result != "ok":
                raise RuntimeError(f"Backup integrity check failed: {result}")
            st.success(f"Backup created and integrity checked: {backup_path.name}")
            st.download_button("Download backup", backup_path.read_bytes(), backup_path.name, "application/octet-stream")
        except Exception as exc:
            st.error(f"Could not create a valid backup: {exc}")

