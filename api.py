"""Local JSON API for ParkAI bookings and downloadable reports.

Run with ``python -m uvicorn api:app --host 127.0.0.1 --port 8765``.
Protected operations require a signed bearer token from ``/api/auth/login``.
"""

from __future__ import annotations

import base64
import csv
import io
from datetime import datetime, timedelta
from typing import Any

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from config import APP_TIMEZONE, EXPIRING_SOON_MINUTES, PARKING_CURRENCY
from modules.database import ParkingDatabase, database
from modules.platform_features import platform
from modules.booking_workflow import require_linked_booking_user
from utils.validators import validate_email, validate_indian_booking_details
from modules.notification_service import process_due_notification_jobs
from modules.qr_generator import make_access_qr_payload
from modules.qr_scanner import scan_qr_values
from utils.helpers import now_local, parse_datetime


def _qr_image_data(payload: str) -> str:
    import qrcode

    image = qrcode.make(payload)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def _parse_start(value: str | None) -> datetime:
    if not value:
        return now_local() + timedelta(minutes=5)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("start_time must include a timezone offset.")
    return parsed.astimezone(APP_TIMEZONE)


def _booking_view(booking: dict[str, Any], scans: list[dict[str, Any]]) -> dict[str, Any]:
    start = parse_datetime(booking["start_time"])
    end = parse_datetime(booking["end_time"])
    related = [event for event in scans if event.get("booking_id") == booking["booking_id"]]
    now = now_local()
    if booking["status"] == "Completed":
        lifecycle = "COMPLETED"
    elif booking["status"] == "Cancelled":
        lifecycle = "CANCELLED"
    elif booking["status"] == "Expired":
        lifecycle = "OVERSTAY" if booking.get("occupied") else "EXPIRED"
    elif start > now:
        lifecycle = "PENDING"
    elif booking["status"] == "Occupied":
        lifecycle = "EXPIRING_SOON" if end - now <= timedelta(minutes=EXPIRING_SOON_MINUTES) else "CHECKED_IN"
    else:
        lifecycle = "EXPIRING_SOON" if end - now <= timedelta(minutes=EXPIRING_SOON_MINUTES) else "ACTIVE"
    return {
        **booking,
        "plate": booking.get("registration_number"),
        "expires_at": booking["end_time"],
        "lifecycle_status": lifecycle,
        "stay_hours": round((end - start).total_seconds() / 3600, 2),
        "check_in_time": next((event["created_at"] for event in reversed(related)
                               if event["direction"] == "entry" and event["result"] == "valid"), None),
        "check_out_time": next((event["created_at"] for event in reversed(related)
                                if event["direction"] == "exit" and event["result"] == "valid"), None),
    }


def create_app(db: ParkingDatabase = database, features=platform) -> Starlette:
    def request_account(request: Request):
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            return None
        return features.validate_api_token(header[7:].strip())

    async def login(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            account = features.authenticate(str(body.get("username", "")), str(body.get("password", "")))
            if not account:
                return JSONResponse({"error": "Invalid credentials."}, status_code=401)
            return JSONResponse({"access_token": features.issue_api_token(account["account_id"]),
                                 "token_type": "bearer", "expires_in": 43200,
                                 "account": {"username": account["username"], "role": account["role"]}})
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "service": "ParkAI", "database": "ready"})

    async def bookings(request: Request) -> JSONResponse:
        account = request_account(request)
        if not account:
            return JSONResponse({"error": "Authentication required."}, status_code=401)
        if request.method == "POST":
            hold_id = None
            try:
                body = await request.json()
                booking_user_id = require_linked_booking_user(
                    account.get("role", ""), account.get("user_id")
                )
                name = str(body.get("name", "")).strip()
                phone = str(body.get("phone", "")).strip()
                phone_digits = "".join(ch for ch in phone if ch.isdigit())[-10:]
                account_digits = "".join(ch for ch in account["phone"] if ch.isdigit())[-10:]
                if account["role"] != "admin" and phone_digits != account_digits:
                    raise ValueError("The booking phone number must match the signed-in account.")
                plate = str(body.get("registration_number", body.get("plate", ""))).strip()
                vehicle_type = str(body.get("vehicle_type", ""))
                email = str(body.get("email", "")).strip() or None
                validate_indian_booking_details(name, phone, plate, vehicle_type)
                validate_email(email)
                slot_id = str(body.get("slot_id", ""))
                hours = float(body.get("duration_hours", 0))
                if hours <= 0 or hours > 168:
                    raise ValueError("duration_hours must be greater than zero and at most 168.")
                start = _parse_start(body.get("start_time"))
                end = start + timedelta(hours=hours)
                duration_minutes = int((end-start).total_seconds() // 60)
                price = features.quote(duration_minutes)
                hold_id = features.hold_slot(slot_id, account["account_id"])
                booking_id = db.create_booking(
                    name, phone, plate, vehicle_type, slot_id, start, end,
                    email=email, slot_hold_id=hold_id,
                    account_user_id=booking_user_id,
                )
                channel = body.get("notification_channel")
                consent = bool(body.get("phone_confirmed", False))
                amount = int(price["amount_minor"])
                token = db.complete_demo_payment(
                    booking_id, amount, True, currency=PARKING_CURRENCY,
                    phone_confirmed=consent,
                    notification_channel=channel if consent else None,
                )
                if token:
                    features.link_booking_to_hold(hold_id, booking_id, account["account_id"])
                    features.save_price_snapshot(booking_id, duration_minutes, amount, price["slab"])
                else:
                    features.release_hold(hold_id)
                return JSONResponse({
                    "booking": _booking_view(db.booking(booking_id), []),
                    "payment": {"provider": "demo", "status": "succeeded", "amount_minor": amount,
                                "currency": PARKING_CURRENCY},
                    "demo_only": True,
                }, status_code=201)
            except (ValueError, KeyError, TypeError) as exc:
                if hold_id:
                    features.release_hold(hold_id)
                return JSONResponse({"error": str(exc)}, status_code=400)

        query = request.query_params
        rows = db.list_bookings()
        if account["role"] != "admin":
            rows = [row for row in rows if row.get("user_id") == account.get("user_id")]
        scans = db.qr_scan_history(limit=10000)
        status = query.get("status", "").casefold()
        phone = query.get("phone", "").casefold()
        slot = query.get("slot", "").casefold()
        plate = query.get("plate", "").casefold()
        start_date, end_date = query.get("from", ""), query.get("to", "")
        filtered = []
        for row in rows:
            view = _booking_view(row, scans)
            if status and status not in {
                row["status"].casefold(), view["lifecycle_status"].casefold()
            }:
                continue
            if phone and phone not in row["phone"].casefold():
                continue
            if slot and slot not in row["slot_id"].casefold():
                continue
            if plate and plate not in row["registration_number"].casefold():
                continue
            day = row["start_time"][:10]
            if start_date and day < start_date:
                continue
            if end_date and day > end_date:
                continue
            filtered.append(view)
        return JSONResponse({"count": len(filtered), "bookings": filtered})

    async def scan_qr(request: Request) -> JSONResponse:
        body: dict[str, Any] = {}
        direction = "entry"
        slot_id = None
        booking_id = None
        try:
            account = request_account(request)
            if not account or account["role"] != "admin":
                return JSONResponse({"error": "Administrator authentication required."}, status_code=403)
            body = await request.json()
            direction = str(body.get("direction", "entry")).lower()
            slot_id = body.get("slot_id")
            if direction not in {"entry", "exit"}:
                raise ValueError("direction must be entry or exit.")
            payload = str(body.get("qr_payload", body.get("payload", ""))).strip()
            if not payload and body.get("image_base64"):
                encoded = str(body["image_base64"]).split(",")[-1]
                image_bytes = base64.b64decode(encoded, validate=True)
                image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Could not decode the QR image.")
                candidates = scan_qr_values(image)
                if not candidates:
                    raise ValueError("No QR code was detected in the submitted camera frame.")
                payload = candidates[0]
            if not payload:
                raise ValueError("Provide qr_payload or image_base64.")
            preview = db.access_pass_booking(payload)
            if preview is None:
                raise ValueError("QR pass is invalid or payment is not confirmed.")
            booking_id = preview["booking_id"]
            if slot_id and str(slot_id) != preview["slot_id"]:
                db.log_qr_scan(direction, str(slot_id), "wrong_slot",
                               f"Pass is assigned to {preview['slot_id']}.", booking_id)
                return JSONResponse({"valid": False, "result": "wrong_slot",
                                     "assigned_slot": preview["slot_id"],
                                     "message": "This pass is assigned to a different bay."}, status_code=409)
            if direction == "entry" and (
                preview["status"] in {"Expired", "Completed", "Cancelled"}
                or now_local() > parse_datetime(preview["expires_at"])
            ):
                message = "This booking QR is expired or no longer active."
                db.log_qr_scan(direction, slot_id or preview["slot_id"], "expired", message, booking_id)
                return JSONResponse({"valid": False, "result": "expired", "message": message}, status_code=410)
            booking = (db.checkin_access_token(payload) if direction == "entry"
                       else db.checkout_access_token(payload))
            message = f"{direction.title()} confirmed for {booking['slot_id']}."
            db.log_qr_scan(direction, slot_id or booking["slot_id"], "valid", message, booking_id)
            return JSONResponse({"valid": True, "result": "valid", "direction": direction,
                                 "booking_id": booking_id, "assigned_slot": booking["slot_id"],
                                 "vehicle_type": booking["vehicle_type"], "message": message})
        except (ValueError, TypeError, KeyError) as exc:
            message = str(exc)
            lowered = message.lower()
            result = "already_used" if "already used" in lowered or "already checked" in lowered else (
                "expired" if "outside its valid" in lowered else "invalid")
            db.log_qr_scan(direction, slot_id, result, message, booking_id)
            return JSONResponse({"valid": False, "result": result, "message": message}, status_code=400)

    async def report_summary(request: Request) -> JSONResponse:
        account = request_account(request)
        if not account or account["role"] != "admin":
            return JSONResponse({"error": "Administrator authentication required."}, status_code=403)
        rows = db.list_bookings()
        detections = db.detection_report_counts()
        return JSONResponse({
            **db.statistics(),
            "total_bookings": len(rows),
            "active_bookings": sum(row["status"] in {"Reserved", "Occupied"} for row in rows),
            "completed_bookings": sum(row["status"] == "Completed" for row in rows),
            "expired_overstay": sum(row["status"] == "Expired" for row in rows),
            **detections,
            "sms_alerts": db.notification_attempt_count(),
        })

    async def booking_csv(request: Request) -> Response:
        response = await bookings(request)
        data = response.body
        records = __import__("json").loads(data).get("bookings", [])
        output = io.StringIO()
        fields = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(output, fieldnames=fields or ["booking_id"])
        writer.writeheader()
        writer.writerows(records)
        return Response(output.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=parkai_bookings.csv"})

    async def notification_csv(request: Request) -> Response:
        account = request_account(request)
        if not account or account["role"] != "admin":
            return JSONResponse({"error": "Administrator authentication required."}, status_code=403)
        records = db.notification_attempts(limit=10000)
        output = io.StringIO()
        fields = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(output, fieldnames=fields or ["attempt_id"])
        writer.writeheader()
        writer.writerows(records)
        return Response(output.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=parkai_notifications.csv"})

    async def process_notifications(request: Request) -> JSONResponse:
        account = request_account(request)
        if not account or account["role"] != "admin":
            return JSONResponse({"error": "Administrator authentication required."}, status_code=403)
        db.expire_bookings()
        return JSONResponse({"processed": process_due_notification_jobs(db)})

    async def qr_history(request: Request) -> JSONResponse:
        account = request_account(request)
        if not account or account["role"] != "admin":
            return JSONResponse({"error": "Administrator authentication required."}, status_code=403)
        return JSONResponse({"events": db.qr_scan_history()})

    return Starlette(routes=[
        Route("/api/health", health, methods=["GET"]),
        Route("/api/auth/login", login, methods=["POST"]),
        Route("/api/bookings", bookings, methods=["GET", "POST"]),
        Route("/api/qr/scan", scan_qr, methods=["POST"]),
        Route("/api/qr/history", qr_history, methods=["GET"]),
        Route("/api/reports/summary", report_summary, methods=["GET"]),
        Route("/api/reports/bookings.csv", booking_csv, methods=["GET"]),
        Route("/api/reports/notifications.csv", notification_csv, methods=["GET"]),
        Route("/api/reports/sms.csv", notification_csv, methods=["GET"]),
        Route("/api/notifications/process", process_notifications, methods=["POST"]),
    ])


app = create_app()
