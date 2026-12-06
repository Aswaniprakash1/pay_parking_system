"""Streamlit entry point for the AI Smart Parking Management System."""

from datetime import date, datetime, time, timedelta
from html import escape
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from config import APP_TIMEZONE, UPLOADS_DIR, VEHICLE_CLASSES
from modules.dashboard import (
    STATUS_STYLE,
    bookings_dataframe,
    bookings_expiring_soon,
    slot_overview,
)
from modules.database import database
from modules.notification_service import send_expiry_notification
from modules.parking_timing import DURATION_MINUTES, calculate_end_time
from modules.parking_validation import load_slot_polygons, validate_detections
from modules.qr_generator import generate_all_slot_qrs, generate_slot_qr
from modules.qr_scanner import scan_qr_image
from modules.vehicle_tracking import track_frame, video_frames
from utils.helpers import display_datetime, now_local

st.set_page_config(
    page_title="ParkAI | Smart Parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101a2d; }
    [data-testid="stSidebar"] * { color: #eef4ff; }
    .hero { padding: 1.4rem 1.7rem; border-radius: 18px; color: white;
        background: linear-gradient(120deg,#10213f,#176b87); margin-bottom: 1.2rem; }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: .35rem 0 0; color: #d7ecf6; }
    .slot-card { padding: 1rem; border-radius: 14px; background: white;
        border-left: 5px solid var(--slot-color); box-shadow: 0 2px 12px #17255412;
        min-height: 120px; margin-bottom: .7rem; }
    .slot-title { font-weight: 700; font-size: 1.02rem; }
    .slot-sub { color: #526179; font-size: .86rem; margin-top: .35rem; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #e8edf5;
        border-radius: 14px; padding: 14px 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Expiry work runs on every auto-refresh; the alert and notification tables enforce de-duplication.
st_autorefresh(interval=60_000, key="parking_refresh")
try:
    newly_expired = database.expire_bookings()
    for expired in newly_expired:
        booking = database.booking(expired["booking_id"])
        if booking:
            send_expiry_notification(booking)
except Exception as exc:
    st.error(f"Expiry monitor could not complete: {exc}")

with st.sidebar:
    st.markdown("## 🅿️ ParkAI")
    st.caption("AI Smart Parking Management")
    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Vehicle Detection",
            "Live Webcam",
            "Video Upload",
            "QR Codes & Booking",
            "Parking Slot Management",
            "Booking History",
            "Expiry Notifications",
            "Reports & Statistics",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Local time · {now_local().strftime('%d %b %Y, %I:%M %p')}")


def render_slot_cards() -> None:
    slots = slot_overview()
    columns = st.columns(4)
    for index, slot in enumerate(slots):
        color, icon = STATUS_STYLE[slot["status"]]
        with columns[index % 4]:
            st.markdown(
                f"""
                <div class="slot-card" style="--slot-color:{color}">
                  <div class="slot-title">{icon} {escape(slot["slot_id"])} · {escape(slot["status"])}</div>
                  <div class="slot-sub">For {escape(slot["compatible_vehicle_type"])}</div>
                  <div class="slot-sub">{escape(slot["name"] or "No current booking")}</div>
                  <div class="slot-sub">{escape(slot["vehicle_number"] or "")}</div>
                  <div class="slot-sub">{escape(slot["remaining"])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def show_qr_tools() -> None:
    st.subheader("Parking slot QR codes")
    try:
        paths = generate_all_slot_qrs()
    except Exception as exc:
        st.error(f"Could not generate slot QR codes: {exc}")
        return
    columns = st.columns(4)
    for index, path in enumerate(paths):
        with columns[index % 4]:
            st.image(str(path), caption=path.stem, width=150)
            st.download_button(
                f"Download {path.stem}",
                data=path.read_bytes(),
                file_name=path.name,
                mime="image/png",
                key=f"download-{path.stem}",
            )


def slot_from_qr() -> None:
    st.markdown("#### Identify a parking slot")
    uploaded_qr = st.file_uploader(
        "Upload a QR image", type=["png", "jpg", "jpeg"], key="qr_upload"
    )
    if uploaded_qr is not None:
        image_array = cv2.imdecode(
            np.frombuffer(uploaded_qr.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image_array is None:
            st.error("Could not read the uploaded QR image.")
        else:
            try:
                matches = scan_qr_image(image_array)
                if matches:
                    st.session_state["scanned_slot"] = matches[0]
                    st.success(f"QR scanned: {matches[0]}")
                else:
                    st.warning("No configured parking-slot QR code was found in that image.")
            except Exception as exc:
                st.error(f"QR scan failed: {exc}")
    st.caption("Allow camera access to capture a QR image from your device.")
    camera_image = st.camera_input("Scan QR code with device camera", key="qr_camera")
    if camera_image is not None:
        image_array = cv2.imdecode(
            np.frombuffer(camera_image.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image_array is not None:
            matches = scan_qr_image(image_array)
            if matches:
                st.session_state["scanned_slot"] = matches[0]
                st.success(f"QR scanned: {matches[0]}")
            else:
                st.info("No configured slot QR code was detected in the camera image.")
    if st.button("Scan using connected webcam", help="Uses the computer attached to the Streamlit server."):
        try:
            from modules.qr_scanner import scan_qr_camera

            with st.spinner("Looking for a parking-slot QR code for up to 20 seconds…"):
                st.session_state["scanned_slot"] = scan_qr_camera(timeout_seconds=20)
            st.success(f"QR scanned: {st.session_state['scanned_slot']}")
        except Exception as exc:
            st.error(f"Webcam QR scan failed: {exc}")


def render_booking_form() -> None:
    slots = database.list_slots()
    slot_ids = [slot["slot_id"] for slot in slots]
    scanned = st.session_state.get("scanned_slot")
    if scanned in slot_ids:
        st.info(f"Selected from QR code: **{scanned}**")
    with st.form("booking_form", clear_on_submit=False):
        name = st.text_input("User name")
        phone = st.text_input("Phone number", placeholder="+91 9876543210")
        vehicle_number = st.text_input("Vehicle registration number", placeholder="KL01AB1234")
        vehicle_type = st.selectbox("Vehicle type", ["Car", "Bus", "Truck", "Motorcycle"])
        compatible = [
            item["slot_id"] for item in slots
            if item["compatible_vehicle_type"] == vehicle_type
        ]
        default_slot = scanned if scanned in compatible else compatible[0]
        selected_slot = st.selectbox(
            "Parking slot", compatible, index=compatible.index(default_slot)
        )
        col_a, col_b = st.columns(2)
        with col_a:
            parking_date = st.date_input("Parking date", value=now_local().date())
            start_time = st.time_input(
                "Parking start time",
                value=(now_local() + timedelta(minutes=5)).time().replace(second=0, microsecond=0),
            )
        with col_b:
            duration = st.selectbox(
                "Parking duration",
                [*DURATION_MINUTES.keys(), "Custom Duration"],
            )
            custom_end_date = st.date_input(
                "Custom end date", value=now_local().date(), disabled=duration != "Custom Duration"
            )
            custom_end_time = st.time_input(
                "Custom end time",
                value=(now_local() + timedelta(minutes=30)).time().replace(second=0, microsecond=0),
                disabled=duration != "Custom Duration",
            )
        submitted = st.form_submit_button("Confirm parking booking", type="primary")
    if submitted:
        try:
            start = datetime.combine(parking_date, start_time, tzinfo=APP_TIMEZONE)
            if duration == "Custom Duration":
                end = datetime.combine(custom_end_date, custom_end_time, tzinfo=APP_TIMEZONE)
            else:
                end = calculate_end_time(start, duration)
            booking_id = database.create_booking(
                name, phone, vehicle_number, vehicle_type, selected_slot, start, end
            )
            st.session_state["booking_confirmation"] = booking_id
            st.session_state.pop("scanned_slot", None)
            st.success(
                f"Booking confirmed · **{booking_id}** · {selected_slot} · "
                f"Expires {display_datetime(end)}"
            )
        except Exception as exc:
            st.error(f"Booking was not created: {exc}")
    confirmation = st.session_state.get("booking_confirmation")
    if confirmation:
        st.success(f"Latest booking confirmation: **{confirmation}**")


def annotate_frame(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    for slot in load_slot_polygons(width, height):
        cv2.polylines(annotated, [slot["points"]], True, (255, 190, 0), 2)
        x, y = slot["points"][0]
        cv2.putText(annotated, slot["slot_id"], (int(x), max(20, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 190, 0), 2)
    validated = validate_detections(detections, annotated.shape)
    colors = {
        "Correctly Parked": (25, 170, 45),
        "Wrongly Parked": (20, 20, 220),
        "Expired Parking": (0, 110, 255),
        "Unassigned Vehicle": (210, 80, 20),
    }
    for detection in validated:
        x1, y1, _, _ = map(int, detection["box"])
        label = f"{detection['validation']} · {detection['vehicle_type']}"
        if detection["track_id"] is not None:
            label += f" #{detection['track_id']}"
        cv2.putText(
            annotated, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX,
            .52, colors[detection["validation"]], 2,
        )
    return annotated, validated


def save_detection_summary(frames: list[dict]) -> None:
    st.session_state["last_detection"] = frames


def render_detection_summary() -> None:
    detections = st.session_state.get("last_detection", [])
    if not detections:
        st.info("Run an actual YOLO11n/ByteTrack inference to populate detection counts.")
        return
    counts = {name: 0 for name in VEHICLE_CLASSES.values()}
    for item in detections:
        counts[item["vehicle_type"]] += 1
    metrics = st.columns(4)
    for column, (name, count) in zip(metrics, counts.items()):
        column.metric(name, count)
    statuses = pd.Series([item["validation"] for item in detections]).value_counts()
    st.write("Latest tracked vehicles", pd.DataFrame(
        [{"Track ID": item["track_id"], "Type": item["vehicle_type"],
          "Confidence": round(item["confidence"], 3), "Slot": item["slot_id"] or "—",
          "Validation": item["validation"]} for item in detections]
    ))
    st.caption(f"Unique ByteTrack IDs in latest processed source: {len({d['track_id'] for d in detections if d['track_id'] is not None})}")
    st.caption("Validation counts: " + ", ".join(f"{key}: {value}" for key, value in statuses.items()))


if page == "Home Dashboard":
    st.markdown(
        '<div class="hero"><h1>Smart parking, made simple.</h1>'
        '<p>Bookings, occupancy, vehicle intelligence and expiry alerts in one place.</p></div>',
        unsafe_allow_html=True,
    )
    stats = database.statistics()
    slots = slot_overview()
    counts = {status: sum(slot["status"] == status for slot in slots)
              for status in ("Occupied", "Available", "Reserved", "Expired")}
    registered_types = database.vehicle_type_counts()
    first_row = st.columns(4)
    first_row[0].metric("Registered vehicles", stats["total_vehicles"])
    first_row[1].metric("Parking slots", stats["total_slots"])
    first_row[2].metric("Occupied", counts["Occupied"])
    first_row[3].metric("Vacant", counts["Available"])
    second_row = st.columns(4)
    second_row[0].metric("Reserved", counts["Reserved"])
    second_row[1].metric("Active bookings", stats["active_bookings"])
    second_row[2].metric("Expired bookings", stats["expired_bookings"])
    second_row[3].metric("Expiring within 1 hour", stats["expiring_soon"])
    st.caption(
        "Registered vehicles · " + " · ".join(
            f"{vehicle_type}: {registered_types.get(vehicle_type, 0)}"
            for vehicle_type in ("Car", "Bus", "Truck", "Motorcycle")
        )
    )
    st.subheader("Parking layout")
    render_slot_cards()
    alerts = database.list_alerts()
    if alerts:
        st.subheader("Latest expiry alerts")
        for alert in alerts[:3]:
            st.warning(alert["message"])
            if alert["vehicle_detected"]:
                st.error("Vehicle was still detected/marked present in this slot after expiry.")
    st.subheader("Slot QR codes")
    show_qr_tools()
    with st.expander("Latest vehicle detection results"):
        render_detection_summary()

elif page == "Vehicle Detection":
    st.title("Vehicle Detection")
    st.write("Run actual Ultralytics YOLO11n inference with ByteTrack IDs on an image.")
    image = st.file_uploader("Upload a vehicle image", type=["jpg", "jpeg", "png", "bmp"])
    if image:
        data = np.frombuffer(image.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("This image could not be decoded.")
        elif st.button("Detect vehicles", type="primary"):
            try:
                annotated, detections = track_frame(frame, persist=False)
                annotated, validated = annotate_frame(annotated, detections)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="YOLO11n detections")
                save_detection_summary(validated)
                render_detection_summary()
            except Exception as exc:
                st.error(f"Vehicle inference failed: {exc}")

elif page == "Live Webcam":
    st.title("Live Webcam Detection")
    st.caption("Captures from camera 0 on the computer running Streamlit. This is a real model inference, not simulated data.")
    seconds = st.slider("Capture duration (seconds)", min_value=5, max_value=60, value=15)
    if st.button("Start live detection", type="primary"):
        image_panel = st.empty()
        status_panel = st.empty()
        latest: list[dict] = []
        seen: dict[int, dict] = {}
        try:
            for frame_index, (annotated, detections) in enumerate(
                video_frames(0, max_seconds=seconds), start=1
            ):
                annotated, validated = annotate_frame(annotated, detections)
                for item in validated:
                    if item["track_id"] is not None:
                        seen[item["track_id"]] = item
                latest = list(seen.values())
                if frame_index % 3 == 0:
                    image_panel.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Live camera · frame {frame_index}",
                    )
                    status_panel.write(f"Unique tracked vehicles in this session: {len(seen)}")
            save_detection_summary(latest)
            st.success(f"Webcam session ended. Unique tracked vehicles: {len(seen)}")
            render_detection_summary()
        except Exception as exc:
            st.error(f"Webcam detection failed: {exc}")

elif page == "Video Upload":
    st.title("Video Upload & Vehicle Tracking")
    st.caption("YOLO11n detections are tracked across frames using ByteTrack. IDs are de-duplicated for session counts.")
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    max_seconds = st.slider("Maximum processing time (seconds)", 5, 120, 30)
    if uploaded_video and st.button("Process video", type="primary"):
        video_path = UPLOADS_DIR / Path(uploaded_video.name).name
        video_path.write_bytes(uploaded_video.getvalue())
        frame_panel = st.empty()
        progress = st.progress(0)
        latest: list[dict] = []
        seen: dict[int, dict] = {}
        try:
            for index, (annotated, detections) in enumerate(
                video_frames(str(video_path), max_seconds=max_seconds), start=1
            ):
                annotated, validated = annotate_frame(annotated, detections)
                for item in validated:
                    if item["track_id"] is not None:
                        seen[item["track_id"]] = item
                latest = list(seen.values())
                if index % 5 == 0:
                    frame_panel.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=f"Processing frame {index}",
                    )
                progress.progress(min(index / max(index + 5, 1), 0.99))
            save_detection_summary(latest)
            progress.progress(1.0)
            st.success(f"Processing complete. {len(seen)} unique tracked vehicle(s) detected.")
            render_detection_summary()
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")

elif page == "QR Codes & Booking":
    st.title("QR Code Booking")
    qr_tab, registration_tab = st.tabs(["Scan / Generate QR", "Register and Book"])
    with qr_tab:
        slot_from_qr()
        show_qr_tools()
    with registration_tab:
        render_booking_form()

elif page == "Parking Slot Management":
    st.title("Parking Slot Management")
    if st.button("Refresh slot status"):
        st.rerun()
    render_slot_cards()
    st.subheader("Slot details")
    slots_frame = pd.DataFrame(slot_overview())
    display_columns = ["slot_id", "compatible_vehicle_type", "status", "name",
                       "vehicle_number", "phone", "start_time", "end_time", "remaining"]
    st.dataframe(slots_frame[display_columns], use_container_width=True, hide_index=True)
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
            if st.button("Mark vehicle present"):
                try:
                    database.set_occupied(selected_id, True)
                    st.success("Booking marked occupied.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            if st.button("Cancel booking"):
                try:
                    database.cancel_booking(selected_id)
                    st.success("Booking cancelled.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            if st.button("Release parking slot"):
                try:
                    database.release_booking(selected_id)
                    st.success("Parking slot released.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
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

elif page == "Booking History":
    st.title("Booking History")
    history = bookings_dataframe()
    if history.empty:
        st.info("There are no bookings yet.")
    else:
        status_filter = st.multiselect(
            "Filter status",
            ["Reserved", "Occupied", "Expired", "Cancelled", "Completed"],
            default=["Reserved", "Occupied", "Expired", "Cancelled", "Completed"],
        )
        st.dataframe(
            history[history["status"].isin(status_filter)].sort_values("created_at", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    notification_history = pd.DataFrame(database.notification_history())
    with st.expander("Notification delivery history"):
        if notification_history.empty:
            st.info("No notifications have been recorded.")
        else:
            st.dataframe(notification_history, use_container_width=True, hide_index=True)

elif page == "Expiry Notifications":
    st.title("Expiry Notifications")
    st.caption("The expiry monitor checks every 60 seconds while this dashboard is open.")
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
    st.subheader("Expiring within one hour")
    soon = bookings_expiring_soon()
    if soon:
        st.dataframe(pd.DataFrame(soon)[
            ["booking_id", "name", "registration_number", "slot_id", "end_time", "status"]
        ], use_container_width=True, hide_index=True)
    else:
        st.info("No active bookings expire in the next hour.")
    logs = pd.DataFrame(database.notification_history())
    st.subheader("Notification history")
    st.dataframe(logs, use_container_width=True, hide_index=True) if not logs.empty else st.caption("No notifications logged yet.")

elif page == "Reports & Statistics":
    st.title("Reports & Statistics")
    stats = database.statistics()
    slots = slot_overview()
    slot_counts = pd.Series([slot["status"] for slot in slots]).value_counts()
    registered = database.vehicle_type_counts()
    vehicle_frame = pd.DataFrame(
        {"Vehicle type": list(VEHICLE_CLASSES.values()),
         "Registered count": [registered.get(name, 0) for name in VEHICLE_CLASSES.values()]}
    )
    booking_frame = bookings_dataframe()
    col1, col2 = st.columns(2)
    with col1:
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.bar(slot_counts.index, slot_counts.values, color=["#16a34a", "#ca8a04", "#dc2626", "#ea580c"][:len(slot_counts)])
        axis.set_title("Parking slot status")
        axis.set_ylabel("Slots")
        axis.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.bar(vehicle_frame["Vehicle type"], vehicle_frame["Registered count"], color="#168aad")
        axis.set_title("Registered vehicles by type")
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
                 item["validation"] == "Wrongly Parked"
                 for item in st.session_state.get("last_detection", [])
             )})
    st.subheader("Booking records")
    if booking_frame.empty:
        st.info("No booking records available for reporting.")
    else:
        st.dataframe(booking_frame, use_container_width=True, hide_index=True)
        csv = booking_frame.to_csv(index=False).encode("utf-8")
        st.download_button("Download booking report CSV", csv, "parking_bookings.csv", "text/csv")
