"""Small dependency-free PDF receipt renderer for persisted booking records."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from utils.helpers import parse_datetime


def _pdf_text(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value).replace("₹", "INR ")).encode("ascii", "ignore").decode("ascii")
    return normalized.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_booking_receipt_pdf(booking: dict[str, Any]) -> bytes:
    """Return a one-page PDF receipt from a database booking row."""
    amount_minor = int(booking.get("amount_minor") or 0)
    currency = booking.get("payment_currency") or "INR"
    payment_status = str(booking.get("payment_status") or "pending").upper()
    payment_label = "DEMO PAYMENT SUCCESSFUL" if payment_status == "SUCCEEDED" else f"DEMO PAYMENT {payment_status}"
    booking_status = str(booking.get("status", "")).upper()
    if booking_status == "RESERVED" and payment_status == "SUCCEEDED":
        booking_status = "CONFIRMED"
    duration_minutes = booking.get("duration_minutes")
    if duration_minutes is None and booking.get("start_time") and booking.get("end_time"):
        duration_minutes = int((parse_datetime(booking["end_time"]) - parse_datetime(booking["start_time"])).total_seconds() // 60)
    values = [
        ("AI Smart Parking Management", 18),
        ("DIGITAL PARKING RECEIPT", 13),
        (f"Booking ID: {booking.get('booking_id', '')}", 11),
        (f"Transaction ID: {booking.get('transaction_id') or booking.get('payment_id') or 'N/A'}", 10),
        (f"Customer: {booking.get('name', '')}", 10),
        (f"Phone: {booking.get('phone', '')}", 10),
        (f"Email: {booking.get('email') or 'Not provided'}", 10),
        (f"Vehicle: {booking.get('registration_number', '')} ({booking.get('vehicle_type', '')})", 10),
        (f"Parking slot: {booking.get('slot_id', '')}", 10),
        (f"Payment: {currency} {amount_minor / 100:.2f} - {payment_label}", 10),
        (f"Payment method: {booking.get('payment_method') or 'N/A'}", 10),
        (f"Booking date: {booking.get('created_at', '')}", 9),
        (f"Start: {booking.get('start_time', '')}", 9),
        (f"Duration: {duration_minutes if duration_minutes is not None else 'N/A'} minutes", 9),
        (f"Expiry: {booking.get('end_time', '')}", 9),
        (f"Booking status: {booking_status}", 9),
        ("Demo transaction only. No real funds were transferred.", 9),
    ]
    commands = ["BT", "50 790 Td"]
    for index, (line, size) in enumerate(values):
        if index:
            commands.append("0 -34 Td" if size >= 13 else "0 -25 Td")
        commands.extend((f"/F1 {size} Tf", f"({_pdf_text(line)}) Tj"))
    commands.append("ET")
    stream = "\n".join(commands).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n%ParkAI\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def receipt_filename(booking_id: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", booking_id)
    return f"ParkAI_receipt_{safe_id}.pdf"
