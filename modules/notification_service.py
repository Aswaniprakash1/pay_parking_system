"""Opt-in pre-expiry reminders with a simulated local and optional Twilio adapter."""

import os
import json
import logging
import threading
from datetime import timedelta

from dotenv import load_dotenv

from config import ADMIN_NOTIFICATION_PHONE
from modules.database import ParkingDatabase, database
from utils.helpers import display_datetime
from utils.helpers import now_local

load_dotenv()

logger = logging.getLogger("parkai.expiry_worker")
_expiry_worker_lock = threading.Lock()
_expiry_worker_started = False


def _sms_recipient(phone: str) -> str:
    """Normalize local ten-digit Indian numbers to the E.164 form Twilio expects."""
    value = (phone or "").strip()
    digits = "".join(character for character in value if character.isdigit())
    if value.startswith("+"):
        return f"+{digits}"
    if len(digits) == 10:
        return f"+91{digits}"
    if len(digits) == 12 and digits.startswith("91"):
        return f"+{digits}"
    return value


def send_booking_confirmation_notifications(
    booking_id: str,
    customer_phone: str,
    admin_message: str,
    customer_message: str,
    db: ParkingDatabase = database,
) -> list[dict[str, str]]:
    """Send booking SMS when Twilio is ready, otherwise persist truthful simulation records."""
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    sender = os.getenv("TWILIO_FROM", "").strip()
    sms_configured = bool(account_sid and auth_token and sender and not sender.startswith("whatsapp:"))
    recipients = [
        ("admin", _sms_recipient(ADMIN_NOTIFICATION_PHONE), admin_message),
        ("customer", _sms_recipient(customer_phone), customer_message),
    ]
    outcomes = []
    for recipient_type, recipient, message in recipients:
        notification_id = db.claim_booking_notification(
            booking_id, recipient_type, recipient, message
        )
        if notification_id is None:
            existing = next((
                row for row in db.booking_notifications(booking_id)
                if row["recipient_type"] == recipient_type
            ), None)
            outcomes.append({
                "recipient_type": recipient_type,
                "status": existing["status"] if existing else "processing",
                "detail": existing.get("error", "") if existing else "Notification already claimed.",
            })
            continue
        if not sms_configured:
            detail = "SIMULATED SMS — no message was sent because SMS provider credentials are not configured."
            db.finish_booking_notification(notification_id, "simulated", error=detail)
            outcomes.append({"recipient_type": recipient_type, "status": "simulated", "detail": detail})
            continue
        if os.getenv("TWILIO_CHANNEL", "sms").strip().lower() != "sms":
            detail = "SMS was not sent because TWILIO_CHANNEL is not configured for sms."
            db.finish_booking_notification(notification_id, "failed", error=detail)
            outcomes.append({"recipient_type": recipient_type, "status": "failed", "detail": detail})
            continue
        try:
            from twilio.rest import Client

            sent = Client(account_sid, auth_token).messages.create(
                body=message[:1500], from_=sender, to=recipient
            )
            message_id = str(getattr(sent, "sid", "") or "")
            db.finish_booking_notification(notification_id, "sent", provider_message_id=message_id)
            outcomes.append({"recipient_type": recipient_type, "status": "sent", "detail": "SMS accepted by the configured provider."})
        except Exception as exc:
            detail = f"SMS delivery failed: {exc}"
            db.finish_booking_notification(notification_id, "failed", error=detail)
            outcomes.append({"recipient_type": recipient_type, "status": "failed", "detail": detail})
    return outcomes


def process_due_notification_jobs(
    db: ParkingDatabase = database, now=None,
) -> list[dict[str, str]]:
    """Deliver due, opted-in reminder jobs; local mode records simulated delivery."""
    outcomes: list[dict[str, str]] = []
    for job in db.due_notification_jobs(now):
        booking_id = job["booking_id"]
        is_expired_alert = job["offset_minutes"] == 0
        if job["booking_status"] not in {"Reserved", "Occupied"} and not (
            is_expired_alert and job["booking_status"] == "Expired"
        ):
            db.finish_notification_job(job["job_id"], "cancelled")
            continue
        consented = bool(job.get("phone_confirmed")) and bool(
            job.get("sms_opt_in") if job["channel"] == "sms" else job.get("whatsapp_opt_in")
        )
        if not consented:
            db.finish_notification_job(job["job_id"], "cancelled")
            continue
        account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        from_value = os.getenv("TWILIO_FROM", "").strip()
        channel = job["channel"]
        if is_expired_alert:
            message = (
                f"Hello {job['name']}, your parking session has expired. Vehicle: "
                f"{job['registration_number']}. Slot: {job['slot_id']}. "
                "Please exit or extend your parking."
            )
        else:
            message = (
                f"Hello {job['name']}, your parking for vehicle {job['registration_number']} "
                f"in slot {job['slot_id']} expires in {job['offset_minutes']} minutes at "
                f"{display_datetime(job['end_time'])}. Please extend if required. — Smart Parking"
            )
        if not (account_sid and auth_token and from_value):
            db.finish_notification_job(job["job_id"], "simulated")
            db.log_notification_attempt(job, "simulated", message)
            outcomes.append({"job_id": job["job_id"], "status": "simulated"})
            continue

        recipient = str(job["phone"]).strip()
        if channel == "whatsapp":
            sender = from_value if from_value.startswith("whatsapp:") else f"whatsapp:{from_value}"
            recipient = recipient if recipient.startswith("whatsapp:") else f"whatsapp:{recipient}"
            content_sid = os.getenv("TWILIO_WHATSAPP_CONTENT_SID", "").strip()
            if not content_sid:
                db.finish_notification_job(
                    job["job_id"], "failed", error="Set TWILIO_WHATSAPP_CONTENT_SID to an approved WhatsApp template."
                )
                db.log_notification_attempt(
                    job, "failed", message,
                    error="Set TWILIO_WHATSAPP_CONTENT_SID to an approved WhatsApp template.",
                )
                outcomes.append({"job_id": job["job_id"], "status": "failed"})
                continue
        try:
            from twilio.rest import Client

            client = Client(account_sid, auth_token)
            if channel == "whatsapp":
                sent = client.messages.create(
                    content_sid=content_sid,
                    content_variables=json.dumps({
                        "1": str(job["name"]),
                        "2": str(job["slot_id"]),
                        "3": display_datetime(job["end_time"]),
                        "4": str(job["offset_minutes"]),
                    }),
                    from_=sender,
                    to=recipient,
                )
            else:
                sent = client.messages.create(body=message, from_=from_value, to=recipient)
        except Exception as exc:
            attempt = int(job.get("attempts", 0)) + 1
            if attempt < 3:
                delay_minutes = 1 if attempt == 1 else 5
                db.finish_notification_job(
                    job["job_id"], "queued", error=str(exc),
                    retry_at=now_local() + timedelta(minutes=delay_minutes),
                )
                status = "retrying"
            else:
                db.finish_notification_job(job["job_id"], "failed", error=str(exc))
                status = "failed"
            db.log_notification_attempt(job, status, message, error=str(exc))
            outcomes.append({"job_id": job["job_id"], "status": status})
            continue

        db.finish_notification_job(
            job["job_id"], "sent", provider_message_id=getattr(sent, "sid", None)
        )
        db.log_notification_attempt(
            job, "sent", message, provider_message_id=getattr(sent, "sid", None)
        )
        outcomes.append({"job_id": job["job_id"], "status": "sent"})
    return outcomes


def run_booking_expiry_cycle(db: ParkingDatabase = database, now=None) -> dict[str, object]:
    """Run durable booking expiry and notification work once (safe to call repeatedly)."""
    expired = db.expire_bookings(now)
    outcomes = process_due_notification_jobs(db, now)
    return {"expired": expired, "notification_outcomes": outcomes}


def start_booking_expiry_worker(
    db: ParkingDatabase = database, interval_seconds: int | None = None,
) -> bool:
    """Start one persistent server-side expiry worker for this Python process.

    The worker runs immediately, then polls independently of browser sessions. Database
    idempotency keys and transactional job claiming make repeat cycles safe. On process
    restart it catches up from the durable booking and notification tables.
    """
    global _expiry_worker_started
    with _expiry_worker_lock:
        if _expiry_worker_started:
            return False
        _expiry_worker_started = True

    if interval_seconds is None:
        from config import NOTIFICATION_POLL_SECONDS

        interval_seconds = NOTIFICATION_POLL_SECONDS

    def worker() -> None:
        while True:
            try:
                run_booking_expiry_cycle(db)
            except Exception:
                logger.exception("Booking expiry worker cycle failed")
            threading.Event().wait(max(5, int(interval_seconds)))

    thread = threading.Thread(target=worker, name="parkai-booking-expiry", daemon=True)
    thread.start()
    logger.info("Booking expiry worker started (poll interval %s seconds)", interval_seconds)
    return True


def send_admin_test_sms(phone: str) -> dict[str, str]:
    """Send an explicitly requested test SMS, or report simulated mode without credentials."""
    import re

    recipient = (phone or "").strip()
    if not re.fullmatch(r"\+?[0-9][0-9\s()-]{7,17}", recipient):
        return {"status": "failed", "detail": "Enter a valid mobile number."}
    recipient = "".join(ch for ch in recipient if ch.isdigit() or ch == "+")
    digits = "".join(ch for ch in recipient if ch.isdigit())
    if not recipient.startswith("+") and len(digits) == 10:
        recipient = "+91" + digits
    elif not recipient.startswith("+") and len(digits) == 12 and digits.startswith("91"):
        recipient = "+" + digits
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    sender = os.getenv("TWILIO_FROM", "").strip()
    channel = os.getenv("TWILIO_CHANNEL", "sms").strip().lower()
    if channel != "sms":
        return {"status": "failed", "detail": "TWILIO_CHANNEL is not set to sms."}
    message = "ParkAI SMS test. This is a test notification; no parking booking was created."
    if not (account_sid and auth_token and sender):
        return {
            "status": "simulated",
            "detail": "SIMULATED SMS — no real message was sent. Configure Twilio credentials to deliver SMS.",
        }
    try:
        from twilio.rest import Client

        result = Client(account_sid, auth_token).messages.create(
            body=message, from_=sender, to=recipient
        )
        return {"status": "sent", "detail": f"SMS accepted by Twilio (message ID {result.sid})."}
    except Exception as exc:
        return {"status": "failed", "detail": f"SMS provider error: {exc}"}


def send_emergency_sms(phone: str, message: str) -> dict[str, str]:
    """Send an emergency notice when configured; otherwise report truthful simulation."""
    import re
    recipient = (phone or "").strip()
    if not re.fullmatch(r"\+?[0-9][0-9\s()-]{7,17}", recipient):
        return {"status": "failed", "detail": "Emergency recipient is not a valid phone number."}
    recipient = "".join(ch for ch in recipient if ch.isdigit() or ch == "+")
    digits = "".join(ch for ch in recipient if ch.isdigit())
    if not recipient.startswith("+") and len(digits) == 10:
        recipient = "+91" + digits
    elif not recipient.startswith("+") and len(digits) == 12 and digits.startswith("91"):
        recipient = "+" + digits
    sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    sender = os.getenv("TWILIO_FROM", "").strip()
    if os.getenv("TWILIO_CHANNEL", "sms").strip().lower() != "sms":
        return {"status": "failed", "detail": "Emergency SMS was not sent because TWILIO_CHANNEL is not sms."}
    if not (sid and token and sender):
        return {"status": "simulated", "detail": "SIMULATED SMS — no real message was sent because Twilio is not configured."}
    try:
        from twilio.rest import Client
        result = Client(sid, token).messages.create(body=message[:1500], from_=sender, to=recipient)
        return {"status": "sent", "provider_message_id": str(result.sid), "detail": "SMS accepted by Twilio; delivery is not confirmed."}
    except Exception as exc:
        return {"status": "failed", "detail": f"SMS provider error: {exc}"}

