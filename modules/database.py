"""SQLite persistence and transactional booking operations."""

import json
import re
import hashlib
import sqlite3
import uuid
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager
from collections.abc import Iterator
from typing import Any

from config import (
    DATABASE_PATH, EXPIRING_SOON_MINUTES,
    REMINDER_OFFSETS_MINUTES, SLOTS_CONFIG_PATH,
)
from utils.helpers import now_local, parse_datetime
from utils.validators import normalize_phone_number, validate_booking_times, validate_registration

ACTIVE_STATUSES = ("Reserved", "Occupied")


class ParkingDatabase:
    def __init__(self, path: Path | str = DATABASE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS Users (
            user_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            phone TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Vehicles (
            vehicle_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES Users(user_id),
            registration_number TEXT NOT NULL UNIQUE COLLATE NOCASE,
            vehicle_type TEXT NOT NULL CHECK(vehicle_type IN ('Car','Bus','Truck','Motorcycle'))
        );
        CREATE TABLE IF NOT EXISTS Parking_Slots (
            slot_id TEXT PRIMARY KEY,
            compatible_vehicle_type TEXT NOT NULL,
            polygon_json TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS Parking_Bookings (
            booking_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES Users(user_id),
            vehicle_id INTEGER NOT NULL REFERENCES Vehicles(vehicle_id),
            slot_id TEXT NOT NULL REFERENCES Parking_Slots(slot_id),
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('Reserved','Occupied','Expired','Cancelled','Completed')),
            occupied INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Booking_Status_History (
            history_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            old_status TEXT,
            new_status TEXT NOT NULL,
            actor_account_id TEXT,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Booking_Contact_Snapshots (
            booking_id TEXT PRIMARY KEY REFERENCES Parking_Bookings(booking_id),
            customer_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            captured_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Slot_Holds (
            hold_id TEXT PRIMARY KEY,
            slot_id TEXT NOT NULL REFERENCES Parking_Slots(slot_id),
            account_id TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('held','confirmed','released')),
            created_at TEXT NOT NULL,
            booking_id TEXT REFERENCES Parking_Bookings(booking_id)
        );
        CREATE INDEX IF NOT EXISTS idx_slot_holds_active
            ON Slot_Holds(slot_id,status,expires_at);
        CREATE TABLE IF NOT EXISTS Refunds (
            refund_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            amount_minor INTEGER NOT NULL CHECK(amount_minor>=0),
            status TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_booking_slot_time
            ON Parking_Bookings(slot_id, start_time, end_time, status);
        CREATE TABLE IF NOT EXISTS Booking_Extensions (
            extension_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            previous_end TEXT NOT NULL,
            new_end TEXT NOT NULL,
            duration_minutes INTEGER NOT NULL CHECK(duration_minutes > 0),
            amount_minor INTEGER NOT NULL CHECK(amount_minor >= 0),
            payment_method TEXT NOT NULL CHECK(payment_method IN ('UPI','Debit Card','Credit Card','Cash')),
            transaction_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK(status IN ('succeeded','failed')),
            idempotency_key TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Parking_Slot_Observations (
            slot_id TEXT PRIMARY KEY REFERENCES Parking_Slots(slot_id),
            status TEXT NOT NULL CHECK(status IN ('OCCUPIED','VACANT')),
            confidence REAL NOT NULL DEFAULT 0,
            observed_at TEXT NOT NULL,
            source_key TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Parking_Slot_Events (
            event_id TEXT PRIMARY KEY,
            slot_id TEXT NOT NULL REFERENCES Parking_Slots(slot_id),
            booking_id TEXT REFERENCES Parking_Bookings(booking_id),
            event_type TEXT NOT NULL,
            source_key TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(booking_id, event_type, source_key)
        );
        CREATE TABLE IF NOT EXISTS Parking_Alerts (
            alert_id INTEGER PRIMARY KEY,
            booking_id TEXT NOT NULL UNIQUE REFERENCES Parking_Bookings(booking_id),
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            vehicle_detected INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS Notification_Logs (
            log_id INTEGER PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            channel TEXT NOT NULL,
            recipient TEXT NOT NULL,
            status TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(booking_id, channel)
        );
        CREATE TABLE IF NOT EXISTS Payments (
            payment_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL UNIQUE REFERENCES Parking_Bookings(booking_id),
            amount_minor INTEGER NOT NULL CHECK(amount_minor >= 0),
            currency TEXT NOT NULL,
            provider TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('succeeded','failed')),
            idempotency_key TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Booking_Access_Tokens (
            token_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            token_hash TEXT NOT NULL UNIQUE,
            valid_from TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            revoked_at TEXT,
            used_at TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Notification_Preferences (
            user_id INTEGER PRIMARY KEY REFERENCES Users(user_id),
            phone_confirmed INTEGER NOT NULL DEFAULT 0,
            sms_opt_in INTEGER NOT NULL DEFAULT 0,
            whatsapp_opt_in INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Notification_Jobs (
            job_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            channel TEXT NOT NULL CHECK(channel IN ('sms','whatsapp')),
            offset_minutes INTEGER NOT NULL,
            scheduled_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            attempts INTEGER NOT NULL DEFAULT 0,
            provider_message_id TEXT,
            last_error TEXT,
            idempotency_key TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            UNIQUE(booking_id, channel, offset_minutes)
        );
        CREATE INDEX IF NOT EXISTS idx_notification_due
            ON Notification_Jobs(status, scheduled_at);
        CREATE TABLE IF NOT EXISTS Notification_Attempts (
            attempt_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES Notification_Jobs(job_id),
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            channel TEXT NOT NULL,
            recipient TEXT NOT NULL,
            status TEXT NOT NULL,
            message TEXT NOT NULL,
            provider_message_id TEXT,
            error TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS Booking_Notifications (
            notification_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            recipient_type TEXT NOT NULL CHECK(recipient_type IN ('admin','customer')),
            recipient TEXT NOT NULL,
            channel TEXT NOT NULL CHECK(channel IN ('sms')),
            status TEXT NOT NULL,
            message TEXT NOT NULL,
            provider_message_id TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(booking_id, recipient_type, channel)
        );
        CREATE TABLE IF NOT EXISTS InApp_Notifications (
            notification_id TEXT PRIMARY KEY,
            booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
            recipient_type TEXT NOT NULL CHECK(recipient_type IN ('admin','customer')),
            user_id INTEGER REFERENCES Users(user_id),
            event_type TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            dedupe_key TEXT NOT NULL UNIQUE,
            read_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_in_app_notifications_user
            ON InApp_Notifications(user_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_in_app_notifications_admin
            ON InApp_Notifications(recipient_type, created_at DESC);
        CREATE TABLE IF NOT EXISTS QR_Scan_Events (
            event_id TEXT PRIMARY KEY,
            booking_id TEXT,
            direction TEXT NOT NULL,
            slot_id TEXT,
            result TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_qr_scan_time ON QR_Scan_Events(created_at);
        CREATE TABLE IF NOT EXISTS Parking_Detection_Events (
            event_id TEXT PRIMARY KEY,
            source_key TEXT NOT NULL,
            track_id INTEGER,
            vehicle_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            slot_id TEXT,
            location_json TEXT,
            validation TEXT NOT NULL,
            reason_code TEXT,
            review_status TEXT NOT NULL DEFAULT 'open',
            resolution TEXT,
            resolution_reason TEXT,
            resolved_at TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(source_key, track_id, validation, slot_id)
        );
        """
        with self.connect() as connection:
            connection.executescript(schema)
            detection_columns = {
                row["name"] for row in connection.execute(
                    "PRAGMA table_info(Parking_Detection_Events)"
                ).fetchall()
            }
            if "reason_code" not in detection_columns:
                connection.execute(
                    "ALTER TABLE Parking_Detection_Events ADD COLUMN reason_code TEXT"
                )
            if "location_json" not in detection_columns:
                connection.execute(
                    "ALTER TABLE Parking_Detection_Events ADD COLUMN location_json TEXT"
                )
            user_columns = {row["name"] for row in connection.execute("PRAGMA table_info(Users)")}
            if "email" not in user_columns:
                connection.execute("ALTER TABLE Users ADD COLUMN email TEXT")
            payment_columns = {row["name"] for row in connection.execute("PRAGMA table_info(Payments)")}
            if "payment_method" not in payment_columns:
                connection.execute("ALTER TABLE Payments ADD COLUMN payment_method TEXT NOT NULL DEFAULT 'UPI'")
            alert_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(Parking_Alerts)")
            }
            for column, definition in (
                ("status", "TEXT NOT NULL DEFAULT 'New'"),
                ("acknowledged_at", "TEXT"),
                ("resolved_at", "TEXT"),
                ("resolution", "TEXT"),
                ("updated_by", "TEXT"),
            ):
                if column not in alert_columns:
                    connection.execute(
                        f"ALTER TABLE Parking_Alerts ADD COLUMN {column} {definition}"
                    )
            self._load_slots(connection)

    @staticmethod
    def _load_slots(connection: sqlite3.Connection) -> None:
        with SLOTS_CONFIG_PATH.open(encoding="utf-8") as file:
            config = json.load(file)
        slot_ids = [slot["slot_id"] for slot in config["slots"]]
        if len(slot_ids) != len(set(slot_ids)):
            raise ValueError("Duplicate parking slot IDs found in parking_slots.json.")
        expected_ids = [f"PARK-{number:03d}" for number in range(1, len(slot_ids) + 1)]
        if set(slot_ids) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(slot_ids))
            unexpected = sorted(set(slot_ids) - set(expected_ids))
            raise ValueError(
                "Parking slot IDs must be a complete sequential PARK-001...PARK-N series. "
                f"Missing: {missing[:5]}; unexpected: {unexpected[:5]}."
            )
        for slot in config["slots"]:
            connection.execute(
                """INSERT INTO Parking_Slots
                   (slot_id, compatible_vehicle_type, polygon_json)
                   VALUES (?, ?, ?)
                   ON CONFLICT(slot_id) DO UPDATE SET
                       compatible_vehicle_type = excluded.compatible_vehicle_type,
                       polygon_json = excluded.polygon_json,
                       active = 1""",
                (slot["slot_id"], slot["compatible_vehicle_type"], json.dumps(slot["polygon"])),
            )
        # Keep historical slot rows for booking foreign keys. Retire only slots
        # absent from the current physical layout and without live reservations.
        placeholders = ",".join("?" for _ in slot_ids)
        connection.execute(
            f"""UPDATE Parking_Slots SET active=0
                WHERE slot_id NOT IN ({placeholders})
                AND NOT EXISTS (
                    SELECT 1 FROM Parking_Bookings b
                    WHERE b.slot_id=Parking_Slots.slot_id
                      AND b.status IN ('Reserved','Occupied')
                )""",
            slot_ids,
        )

    def list_slots(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM Parking_Slots WHERE active = 1 ORDER BY slot_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_all_slots(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM Parking_Slots ORDER BY slot_id").fetchall()
        return [dict(row) for row in rows]

    def add_slot(self, slot_id: str, compatible_vehicle_type: str, polygon: list[list[float]]) -> None:
        slot_id = (slot_id or "").strip().upper()
        allowed = {"Any", "Car", "Bus", "Truck", "Motorcycle"}
        if not slot_id or compatible_vehicle_type not in allowed:
            raise ValueError("Provide a unique slot ID and supported vehicle type.")
        if not isinstance(polygon, list) or len(polygon) < 3 or any(
            not isinstance(point, (list, tuple)) or len(point) != 2 or
            any(not isinstance(value, (int, float)) for value in point)
            for point in polygon
        ):
            raise ValueError("A parking slot requires at least three numeric coordinate pairs.")
        with self.connect() as connection:
            connection.execute("INSERT INTO Parking_Slots(slot_id,compatible_vehicle_type,polygon_json,active) VALUES(?,?,?,1)",
                               (slot_id, compatible_vehicle_type, json.dumps(polygon)))

    def set_slot_active(self, slot_id: str, active: bool) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not active:
                occupied = connection.execute("SELECT 1 FROM Parking_Slot_Observations WHERE slot_id=? AND status='OCCUPIED' LIMIT 1", (slot_id,)).fetchone()
                booking = connection.execute("SELECT 1 FROM Parking_Bookings WHERE slot_id=? AND status IN ('Reserved','Occupied') LIMIT 1", (slot_id,)).fetchone()
                if occupied or booking:
                    raise ValueError("A booked or physically occupied slot cannot be disabled.")
            cursor = connection.execute("UPDATE Parking_Slots SET active=? WHERE slot_id=?", (int(active), slot_id))
            if cursor.rowcount == 0:
                raise ValueError("Parking slot was not found.")

    def register_user_vehicle(
        self, name: str, phone: str, registration: str, vehicle_type: str
    ) -> tuple[int, int]:
        validate_registration(name, phone, registration, vehicle_type)
        phone = normalize_phone_number(phone)
        registration = registration.strip().upper()
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO Users(name, phone, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT(phone) DO UPDATE SET name = excluded.name",
                (name.strip(), phone, now_local().isoformat()),
            )
            user_id = connection.execute(
                "SELECT user_id FROM Users WHERE phone = ?", (phone,)
            ).fetchone()["user_id"]
            existing = connection.execute(
                "SELECT user_id, vehicle_type FROM Vehicles WHERE registration_number = ?",
                (registration,),
            ).fetchone()
            if existing and existing["user_id"] != user_id:
                raise ValueError("This vehicle registration is already linked to another user.")
            if existing and existing["vehicle_type"] != vehicle_type:
                connection.execute(
                    "UPDATE Vehicles SET vehicle_type = ? WHERE registration_number = ?",
                    (vehicle_type, registration),
                )
            connection.execute(
                """INSERT INTO Vehicles(user_id, registration_number, vehicle_type)
                   VALUES (?, ?, ?)
                   ON CONFLICT(registration_number) DO NOTHING""",
                (user_id, registration, vehicle_type),
            )
            vehicle_id = connection.execute(
                "SELECT vehicle_id FROM Vehicles WHERE registration_number = ?", (registration,)
            ).fetchone()["vehicle_id"]
        return int(user_id), int(vehicle_id)

    def create_booking(
        self,
        name: str,
        phone: str,
        registration: str,
        vehicle_type: str,
        slot_id: str | None,
        start: datetime,
        end: datetime,
        email: str | None = None,
        slot_hold_id: str | None = None,
        account_user_id: int | None = None,
    ) -> str:
        validate_registration(name, phone, registration, vehicle_type)
        phone = normalize_phone_number(phone)
        email = (email or "").strip() or None
        if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise ValueError("Enter a valid email address or leave it blank.")
        validate_booking_times(start, end, now_local())
        booking_id = f"PK-{uuid.uuid4().hex[:12].upper()}"
        start_text, end_text = start.isoformat(), end.isoformat()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if account_user_id is not None:
                linked_user = connection.execute("SELECT user_id,phone FROM Users WHERE user_id=?", (account_user_id,)).fetchone()
                if not linked_user:
                    raise ValueError("The signed-in user is not linked to a customer record.")
                supplied_digits = re.sub(r"\D", "", phone)[-10:]
                stored_digits = re.sub(r"\D", "", linked_user["phone"])[-10:]
                if supplied_digits != stored_digits:
                    raise ValueError("The booking phone number does not match the signed-in customer.")
                user_id = int(linked_user["user_id"])
            else:
                connection.execute(
                    "INSERT INTO Users(name, phone, email, created_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(phone) DO UPDATE SET name=excluded.name, "
                    "email=COALESCE(excluded.email, Users.email)",
                    (name.strip(), phone, email, now_local().isoformat()),
                )
                user_id = connection.execute(
                    "SELECT user_id FROM Users WHERE phone=?", (phone,)
                ).fetchone()["user_id"]
            normalized_registration = registration.strip().upper()
            vehicle = connection.execute(
                "SELECT vehicle_id, user_id FROM Vehicles WHERE registration_number=?",
                (normalized_registration,),
            ).fetchone()
            if vehicle and vehicle["user_id"] != user_id:
                raise ValueError("This vehicle registration is already linked to another user.")
            connection.execute(
                "INSERT INTO Vehicles(user_id, registration_number, vehicle_type) VALUES (?, ?, ?) "
                "ON CONFLICT(registration_number) DO UPDATE SET vehicle_type=excluded.vehicle_type",
                (user_id, normalized_registration, vehicle_type),
            )
            vehicle_id = connection.execute(
                "SELECT vehicle_id FROM Vehicles WHERE registration_number=?",
                (normalized_registration,),
            ).fetchone()["vehicle_id"]
            duplicate = connection.execute(
                "SELECT 1 FROM Parking_Bookings WHERE vehicle_id=? "
                "AND status IN ('Reserved','Occupied') LIMIT 1", (vehicle_id,)
            ).fetchone()
            if duplicate:
                raise ValueError("This vehicle already has an active parking booking.")

            compatible_slots = connection.execute(
                "SELECT slot_id FROM Parking_Slots WHERE active=1 "
                "AND compatible_vehicle_type IN (?, 'Any') ORDER BY slot_id", (vehicle_type,)
            ).fetchall()
            requested = [slot_id] if slot_id else [row["slot_id"] for row in compatible_slots]
            if slot_id and not any(row["slot_id"] == slot_id for row in compatible_slots):
                slot_record = connection.execute(
                    "SELECT compatible_vehicle_type FROM Parking_Slots WHERE slot_id=? AND active=1",
                    (slot_id,),
                ).fetchone()
                if slot_record and slot_record["compatible_vehicle_type"] not in {vehicle_type, "Any"}:
                    raise ValueError(f"{slot_id} is for {slot_record['compatible_vehicle_type']} vehicles.")
                if slot_record:
                    # A compatible slot may have been omitted by a malformed
                    # selection list; let transactional conflict checks decide.
                    compatible_slots = [*compatible_slots, slot_record]
                    requested = [slot_id]
                else:
                    raise ValueError("The selected parking slot is unavailable.")
            selected = None
            for candidate in requested:
                active_hold = connection.execute(
                    "SELECT hold_id FROM Slot_Holds WHERE slot_id=? AND status='held' AND expires_at>? LIMIT 1",
                    (candidate, now_local().isoformat()),
                ).fetchone()
                if active_hold and active_hold["hold_id"] != slot_hold_id:
                    if slot_id == candidate:
                        raise ValueError(f"{candidate} is temporarily reserved by another checkout. Choose a different slot.")
                    continue
                if slot_hold_id:
                    own_hold = connection.execute(
                        "SELECT 1 FROM Slot_Holds WHERE hold_id=? AND slot_id=? AND status='held' AND expires_at>?",
                        (slot_hold_id, candidate, now_local().isoformat()),
                    ).fetchone()
                    if not own_hold:
                        raise ValueError("Temporary parking-slot reservation expired. Select the slot again.")
                conflict = connection.execute(
                    "SELECT 1 FROM Parking_Bookings b WHERE b.slot_id=? AND "
                    "((b.status IN ('Reserved','Occupied') AND b.start_time < ? AND b.end_time > ?) "
                    "OR (b.status='Expired' AND NOT EXISTS ("
                    "SELECT 1 FROM Parking_Slot_Observations o WHERE o.slot_id=b.slot_id "
                    "AND o.status='VACANT' AND o.confidence>=0.8 AND o.observed_at>="
                    "CASE WHEN b.occupied=1 THEN b.updated_at ELSE b.end_time END))) LIMIT 1",
                    (candidate, end_text, start_text),
                ).fetchone()
                observed_occupied = connection.execute(
                    "SELECT 1 FROM Parking_Slot_Observations WHERE slot_id=? "
                    "AND status='OCCUPIED' LIMIT 1",
                    (candidate,),
                ).fetchone()
                latest_observation = connection.execute(
                    "SELECT status,confidence,observed_at FROM Parking_Slot_Observations WHERE slot_id=?",
                    (candidate,),
                ).fetchone()
                released_expiry = connection.execute(
                    "SELECT MAX(CASE WHEN occupied=1 THEN updated_at ELSE end_time END) AS verified_after "
                    "FROM Parking_Bookings WHERE slot_id=? AND status='Expired'",
                    (candidate,),
                ).fetchone()
                validated_vacant = bool(
                    latest_observation
                    and latest_observation["status"] == "VACANT"
                    and latest_observation["confidence"] >= 0.8
                )
                expired_slot_released = bool(
                    released_expiry and released_expiry["verified_after"]
                    and validated_vacant
                    and latest_observation["observed_at"] >= released_expiry["verified_after"]
                )
                if not conflict and not observed_occupied and (
                    validated_vacant or expired_slot_released
                ):
                    selected = candidate
                    break
            if selected is None:
                if slot_id:
                    raise ValueError(
                        f"{slot_id} is already booked, occupied, or has no validated vacancy. "
                        "Refresh the uploaded-video occupancy analysis and choose an available slot."
                    )
                raise ValueError(
                    "No empty compatible slot with validated vacancy is available for this time. "
                    "Refresh parking-video analysis or choose another time."
                )
            connection.execute(
                """INSERT INTO Parking_Bookings
                   (booking_id, user_id, vehicle_id, slot_id, start_time, end_time,
                    status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'Reserved', ?, ?)""",
                (booking_id, user_id, vehicle_id, selected, start_text, end_text,
                 now_local().isoformat(), now_local().isoformat()),
            )
        return booking_id

    def save_slot_observations(self, slots: dict[str, Any], source_key: str = "live-camera") -> None:
        """Persist validated states and release checked-out bookings on stable vacancy."""
        observed_at = now_local().isoformat()
        with self.connect() as connection:
            valid = {row["slot_id"] for row in connection.execute(
                "SELECT slot_id FROM Parking_Slots WHERE active=1"
            ).fetchall()}
            for slot_id, value in slots.items():
                if slot_id not in valid:
                    continue
                status = value.get("status") if isinstance(value, dict) else value
                if status not in {"OCCUPIED", "VACANT"}:
                    continue
                confidence = float(value.get("confidence", 0.0)) if isinstance(value, dict) else 0.0
                connection.execute(
                    """INSERT INTO Parking_Slot_Observations(slot_id,status,confidence,observed_at,source_key)
                       VALUES (?,?,?,?,?) ON CONFLICT(slot_id) DO UPDATE SET
                       status=excluded.status, confidence=excluded.confidence,
                       observed_at=excluded.observed_at, source_key=excluded.source_key""",
                    (slot_id, status, max(0.0, min(1.0, confidence)), observed_at, source_key),
                )
                if status == "VACANT" and confidence >= 0.8:
                    occupied_bookings = connection.execute(
                        """SELECT booking_id, user_id, status FROM Parking_Bookings
                           WHERE slot_id=? AND occupied=1 AND status IN ('Occupied','Expired')""",
                        (slot_id,),
                    ).fetchall()
                    for booking in occupied_bookings:
                        next_status = "Completed"
                        connection.execute(
                            "UPDATE Parking_Bookings SET status=?,occupied=0,updated_at=? WHERE booking_id=?",
                            (next_status, observed_at, booking["booking_id"]),
                        )
                        connection.execute(
                            "INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                            (uuid.uuid4().hex, booking["booking_id"], booking["status"], "Completed",
                             None, "Vehicle departure verified by validated parking-slot vacancy.", observed_at),
                        )
                        connection.execute(
                            "UPDATE Notification_Jobs SET status='cancelled' WHERE booking_id=? "
                            "AND status IN ('queued','sending')", (booking["booking_id"],),
                        )
                        connection.execute(
                            """INSERT OR IGNORE INTO Parking_Slot_Events
                               (event_id,slot_id,booking_id,event_type,source_key,message,created_at)
                               VALUES (?,?,?,?,?,?,?)""",
                            (f"SLE-{uuid.uuid4().hex[:12].upper()}", slot_id,
                             booking["booking_id"], "VEHICLE_DEPARTED", source_key,
                             f"{slot_id} marked available after validated vacancy.", observed_at),
                        )
                        connection.execute(
                            """INSERT OR IGNORE INTO InApp_Notifications
                               (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                               VALUES(?,?,'customer',?,'booking_completed','Vehicle departure verified',?,?,?)""",
                            (f"IN-{uuid.uuid4().hex[:14].upper()}", booking["booking_id"], booking["user_id"],
                             f"Vehicle departure was verified for booking {booking['booking_id']} at slot {slot_id}. "
                             "The booking is completed and the parking slot is available.", observed_at,
                             f"departure:customer:{booking['booking_id']}"),
                        )

    def slot_observations(self, max_age_minutes: int | None = 2) -> dict[str, dict[str, Any]]:
        with self.connect() as connection:
            if max_age_minutes is None:
                rows = connection.execute(
                    "SELECT * FROM Parking_Slot_Observations"
                ).fetchall()
            else:
                cutoff = (now_local() - timedelta(minutes=max_age_minutes)).isoformat()
                rows = connection.execute(
                    "SELECT * FROM Parking_Slot_Observations WHERE observed_at>=?", (cutoff,)
                ).fetchall()
        return {row["slot_id"]: dict(row) for row in rows}

    def create_in_app_notification(
        self, booking_id: str, recipient_type: str, event_type: str, title: str,
        message: str, dedupe_key: str, user_id: int | None = None,
    ) -> bool:
        if recipient_type not in {"admin", "customer"}:
            raise ValueError("Notification recipient type is invalid.")
        with self.connect() as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO InApp_Notifications
                   (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (f"IN-{uuid.uuid4().hex[:14].upper()}", booking_id, recipient_type,
                 user_id, event_type, title, message[:2000], now_local().isoformat(), dedupe_key),
            )
            return cursor.rowcount == 1

    def in_app_notifications(
        self, user_id: int | None = None, recipient_type: str = "customer", limit: int = 200,
    ) -> list[dict[str, Any]]:
        if recipient_type not in {"admin", "customer"}:
            raise ValueError("Notification recipient type is invalid.")
        with self.connect() as connection:
            if recipient_type == "customer":
                rows = connection.execute(
                    """SELECT n.*,b.slot_id,b.status AS booking_status,b.end_time AS scheduled_end_time,
                              v.registration_number,u.name
                       FROM InApp_Notifications n
                       JOIN Parking_Bookings b ON b.booking_id=n.booking_id
                       JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                       JOIN Users u ON u.user_id=b.user_id
                       WHERE n.recipient_type='customer' AND n.user_id=?
                       ORDER BY n.created_at DESC LIMIT ?""", (user_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT n.*,b.slot_id,b.status AS booking_status,b.end_time AS scheduled_end_time,
                              v.registration_number,u.name
                       FROM InApp_Notifications n
                       JOIN Parking_Bookings b ON b.booking_id=n.booking_id
                       JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                       JOIN Users u ON u.user_id=b.user_id
                       WHERE n.recipient_type='admin'
                       ORDER BY n.created_at DESC LIMIT ?""", (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def backfill_successful_payment_notifications(self, admin_account_id: str) -> int:
        """Create missing in-app confirmations from real successful payment rows, idempotently."""
        inserted = 0
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            actor = connection.execute(
                "SELECT role,enabled FROM Auth_Accounts WHERE account_id=?", (admin_account_id,)
            ).fetchone()
            if not actor or actor["role"] != "admin" or not actor["enabled"]:
                raise ValueError("Only an enabled administrator can backfill payment notifications.")
            has_ownership_links = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='Booking_Ownership_Links'"
            ).fetchone() is not None
            ownership_join = (
                "LEFT JOIN Booking_Ownership_Links bo ON bo.booking_id=b.booking_id"
                if has_ownership_links else ""
            )
            notification_user = "COALESCE(bo.user_id,b.user_id)" if has_ownership_links else "b.user_id"
            rows = connection.execute(
                f"""SELECT b.booking_id,{notification_user} AS notification_user_id,b.slot_id,b.start_time,b.end_time,b.created_at,
                          u.name,v.registration_number,p.payment_id,p.amount_minor,p.currency,p.created_at AS paid_at
                   FROM Payments p JOIN Parking_Bookings b USING(booking_id)
                   JOIN Users u ON u.user_id=b.user_id JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   {ownership_join}
                   WHERE p.status='succeeded' ORDER BY p.created_at,b.booking_id"""
            ).fetchall()
            for row in rows:
                start, end = parse_datetime(row["start_time"]), parse_datetime(row["end_time"])
                duration_minutes = int((end - start).total_seconds() // 60)
                details = (
                    f"Booking ID: {row['booking_id']}; Parking slot: {row['slot_id']}; "
                    f"Vehicle: {row['registration_number']}; Duration: {duration_minutes} minutes; "
                    f"Payment amount: ₹{row['amount_minor'] / 100:.2f} {row['currency']}; "
                    f"Transaction ID: {row['payment_id']}; Booking date/time: {row['created_at']}; "
                    f"Scheduled parking: {row['start_time']} to {row['end_time']}."
                )
                notification_specs = (
                    ("demo_payment_success", "Demo payment successful", f"Demo payment successful. {details}",
                     f"payment-success:customer:{row['booking_id']}"),
                    ("booking_confirmed", "Booking confirmed", f"Booking confirmed. {details}",
                     f"booking-confirmed:customer:{row['booking_id']}"),
                )
                for event_type, title, message, dedupe_key in notification_specs:
                    cursor = connection.execute(
                        """INSERT OR IGNORE INTO InApp_Notifications
                           (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                           VALUES(?,?,'customer',?,?,?,?,?,?)""",
                        (f"IN-{uuid.uuid4().hex[:14].upper()}", row["booking_id"], row["notification_user_id"],
                         event_type, title, message[:2000], row["paid_at"] or row["created_at"], dedupe_key),
                    )
                    inserted += cursor.rowcount
        return inserted

    def mark_in_app_notification_read(self, notification_id: str, user_id: int) -> bool:
        """Mark one of the signed-in customer's notifications as read."""
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE InApp_Notifications SET read_at=?
                   WHERE notification_id=? AND recipient_type='customer' AND user_id=? AND read_at IS NULL""",
                (now_local().isoformat(), notification_id, user_id),
            )
            return cursor.rowcount == 1

    def mark_all_in_app_notifications_read(self, user_id: int) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE InApp_Notifications SET read_at=?
                   WHERE recipient_type='customer' AND user_id=? AND read_at IS NULL""",
                (now_local().isoformat(), user_id),
            )
            return cursor.rowcount

    def slot_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM Parking_Slot_Events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def claim_booking_notification(
        self, booking_id: str, recipient_type: str, recipient: str, message: str,
    ) -> str | None:
        """Claim one idempotent booking SMS attempt before contacting a provider."""
        if recipient_type not in {"admin", "customer"}:
            raise ValueError("Notification recipient type is invalid.")
        now = now_local().isoformat()
        notification_id = f"BN-{uuid.uuid4().hex[:12].upper()}"
        with self.connect() as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO Booking_Notifications
                   (notification_id,booking_id,recipient_type,recipient,channel,status,message,created_at,updated_at)
                   VALUES (?,?,?,?,'sms','processing',?,?,?)""",
                (notification_id, booking_id, recipient_type, recipient, message[:1000], now, now),
            )
        return notification_id if cursor.rowcount == 1 else None

    def finish_booking_notification(
        self, notification_id: str, status: str,
        provider_message_id: str | None = None, error: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """UPDATE Booking_Notifications SET status=?,provider_message_id=?,error=?,updated_at=?
                   WHERE notification_id=? AND status='processing'""",
                (status, provider_message_id, (error or "")[:500], now_local().isoformat(), notification_id),
            )

    def booking_notifications(self, booking_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as connection:
            if booking_id:
                rows = connection.execute(
                    "SELECT * FROM Booking_Notifications WHERE booking_id=? ORDER BY created_at",
                    (booking_id,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM Booking_Notifications ORDER BY created_at DESC LIMIT 500"
                ).fetchall()
        return [dict(row) for row in rows]

    def complete_demo_payment(
        self,
        booking_id: str,
        amount_minor: int,
        succeeded: bool,
        currency: str = "INR",
        phone_confirmed: bool = False,
        notification_channel: str | None = None,
        reminder_offsets: tuple[int, ...] = REMINDER_OFFSETS_MINUTES,
        payment_method: str = "UPI",

    ) -> str | None:
        """Record an explicitly simulated payment and issue a one-time QR token on success."""
        now = now_local()
        if amount_minor < 0:
            raise ValueError("Demo payment amount cannot be negative.")
        if payment_method not in {"UPI", "Debit Card", "Credit Card", "Cash"}:
            raise ValueError("Choose UPI, Debit Card, Credit Card, or Cash for demo payment.")
        raw_token = secrets.token_urlsafe(32) if succeeded else None
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            booking = connection.execute(
                """SELECT b.*, u.user_id, v.registration_number FROM Parking_Bookings b
                   JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id WHERE b.booking_id=?""",
                (booking_id,),
            ).fetchone()
            if booking is None or booking["status"] not in ACTIVE_STATUSES:
                raise ValueError("This booking is no longer available for payment.")
            existing = connection.execute(
                "SELECT status FROM Payments WHERE booking_id=?", (booking_id,)
            ).fetchone()
            if existing:
                if existing["status"] == "succeeded":
                    raise ValueError("This booking has already been paid.")
                raise ValueError("A payment attempt is already recorded for this booking.")
            status = "succeeded" if succeeded else "failed"
            payment_id = f"PAY-{uuid.uuid4().hex[:12].upper()}"
            connection.execute(
                """INSERT INTO Payments
                   (payment_id, booking_id, amount_minor, currency, provider, status,
                    idempotency_key, created_at, payment_method)
                   VALUES (?, ?, ?, ?, 'demo', ?, ?, ?, ?)""",
                (payment_id, booking_id,
                 int(amount_minor), currency, status, f"demo:{booking_id}", now.isoformat(), payment_method),
            )
            if not succeeded:
                old_status = booking["status"]
                connection.execute(
                    "UPDATE Parking_Bookings SET status='Cancelled', updated_at=? WHERE booking_id=?",
                    (now.isoformat(), booking_id),
                )
                connection.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                    (uuid.uuid4().hex, booking_id, old_status, "Cancelled", None,
                     "Demo payment failed; reservation released.", now.isoformat()))
                connection.execute(
                    """INSERT OR IGNORE INTO InApp_Notifications
                       (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                       VALUES(?,?,'customer',?,'payment_failed','Demo payment failed',?,?,?)""",
                    (f"IN-{uuid.uuid4().hex[:14].upper()}", booking_id, booking["user_id"],
                     f"Demo payment failed for booking {booking_id}. No successful payment was recorded.",
                     now.isoformat(), f"payment-failed:customer:{booking_id}"),
                )
                return None

            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            start = parse_datetime(booking["start_time"])
            end = parse_datetime(booking["end_time"])
            duration_minutes = int((end - start).total_seconds() // 60)
            booking_details = (
                f"Booking ID: {booking_id}; Parking slot: {booking['slot_id']}; "
                f"Vehicle: {booking['registration_number']}; Duration: {duration_minutes} minutes; "
                f"Payment amount: ₹{amount_minor / 100:.2f} {currency}; Transaction ID: {payment_id}; "
                f"Booking date/time: {booking['created_at']}; Scheduled parking: {booking['start_time']} to {booking['end_time']}."
            )
            connection.execute(
                """INSERT INTO Booking_Access_Tokens
                   (token_id, booking_id, token_hash, valid_from, expires_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (f"QR-{uuid.uuid4().hex[:12].upper()}", booking_id, token_hash,
                 (start - timedelta(minutes=30)).isoformat(), end.isoformat(), now.isoformat()),
            )
            connection.execute(
                """INSERT OR IGNORE INTO InApp_Notifications
                   (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                   VALUES(?,?,'customer',?,'demo_payment_success','Demo payment successful',?,?,?)""",
                (f"IN-{uuid.uuid4().hex[:14].upper()}", booking_id, booking["user_id"],
                 f"Demo payment successful. {booking_details}",
                 now.isoformat(), f"payment-success:customer:{booking_id}"),
            )
            connection.execute(
                """INSERT OR IGNORE INTO InApp_Notifications
                   (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                   VALUES(?,?,'customer',?,'booking_confirmed','Booking confirmed',?,?,?)""",
                (f"IN-{uuid.uuid4().hex[:14].upper()}", booking_id, booking["user_id"],
                 f"Booking confirmed. {booking_details}",
                 now.isoformat(), f"booking-confirmed:customer:{booking_id}"),
            )
            connection.execute(
                    """INSERT INTO Notification_Preferences
                       (user_id, phone_confirmed, sms_opt_in, whatsapp_opt_in, updated_at)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(user_id) DO UPDATE SET
                         phone_confirmed=excluded.phone_confirmed,
                         sms_opt_in=excluded.sms_opt_in,
                         whatsapp_opt_in=excluded.whatsapp_opt_in,
                         updated_at=excluded.updated_at""",
                    (booking["user_id"], int(phone_confirmed),
                     int(notification_channel == "sms" and phone_confirmed),
                     int(notification_channel == "whatsapp" and phone_confirmed),
                     now.isoformat()),
                )
            if not phone_confirmed or notification_channel not in {"sms", "whatsapp"}:
                connection.execute(
                    """UPDATE Notification_Jobs SET status='cancelled'
                       WHERE status IN ('queued','sending') AND booking_id IN
                         (SELECT b.booking_id FROM Parking_Bookings b
                          WHERE b.user_id=? AND b.status IN ('Reserved','Occupied'))""",
                    (booking["user_id"],),
                )
            if phone_confirmed and notification_channel in {"sms", "whatsapp"}:
                for offset in reminder_offsets:
                        scheduled = end - timedelta(minutes=offset)
                        if scheduled <= now:
                            continue
                        connection.execute(
                            """INSERT OR IGNORE INTO Notification_Jobs
                               (job_id, booking_id, channel, offset_minutes, scheduled_at,
                                status, idempotency_key, created_at)
                               VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)""",
                            (f"NTF-{uuid.uuid4().hex[:12].upper()}", booking_id,
                             notification_channel, offset, scheduled.isoformat(),
                             f"{booking_id}:{notification_channel}:{offset}", now.isoformat()),
                        )
            return raw_token

    def complete_extension_payment(
        self, booking_id: str, duration_minutes: int, amount_minor: int,
        succeeded: bool, payment_method: str, idempotency_key: str,
    ) -> dict[str, Any]:
        if duration_minutes <= 0:
            raise ValueError("Extension duration must be greater than zero.")
        if amount_minor < 0:
            raise ValueError("Extension fee cannot be negative.")
        if payment_method not in {"UPI", "Debit Card", "Credit Card", "Cash"}:
            raise ValueError("Choose a supported demo payment method.")
        now = now_local()
        result = None
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM Booking_Extensions WHERE idempotency_key=?", (idempotency_key,)
            ).fetchone():
                raise ValueError("This extension payment was already submitted.")
            booking = connection.execute(
                "SELECT * FROM Parking_Bookings WHERE booking_id=? AND status IN ('Reserved','Occupied')",
                (booking_id,),
            ).fetchone()
            if not booking:
                raise ValueError("Only active bookings can be extended.")
            previous_end = parse_datetime(booking["end_time"])
            new_end = previous_end + timedelta(minutes=duration_minutes)
            conflict = connection.execute(
                "SELECT 1 FROM Parking_Bookings WHERE slot_id=? AND booking_id!=? "
                "AND status IN ('Reserved','Occupied') AND start_time<? AND end_time>? LIMIT 1",
                (booking["slot_id"], booking_id, new_end.isoformat(), previous_end.isoformat()),
            ).fetchone()
            if conflict:
                raise ValueError("The slot is reserved by another vehicle during that extension.")
            extension_id = f"EXT-{uuid.uuid4().hex[:12].upper()}"
            transaction_id = f"PAY-{uuid.uuid4().hex[:12].upper()}"
            status = "succeeded" if succeeded else "failed"
            connection.execute(
                """INSERT INTO Booking_Extensions
                   (extension_id,booking_id,previous_end,new_end,duration_minutes,amount_minor,
                    payment_method,transaction_id,status,idempotency_key,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (extension_id, booking_id, previous_end.isoformat(), new_end.isoformat(),
                 duration_minutes, amount_minor, payment_method, transaction_id, status,
                 idempotency_key, now.isoformat()),
            )
            if succeeded:
                connection.execute(
                    "UPDATE Parking_Bookings SET end_time=?,updated_at=? WHERE booking_id=?",
                    (new_end.isoformat(), now.isoformat(), booking_id),
                )
                connection.execute(
                    "UPDATE Booking_Access_Tokens SET expires_at=? WHERE booking_id=? AND revoked_at IS NULL",
                    (new_end.isoformat(), booking_id),
                )
            result = {"extension_id": extension_id, "transaction_id": transaction_id,
                      "status": status, "amount_minor": amount_minor,
                      "previous_end": previous_end, "new_end": new_end if succeeded else previous_end}
        if succeeded:
            self.reschedule_notification_jobs(booking_id, result["new_end"])
        booking = self.booking(booking_id)
        self.create_in_app_notification(
            booking_id, "customer", "booking_extended" if succeeded else "booking_extension_failed",
            "Booking extension successful" if succeeded else "Booking extension unsuccessful",
            (f"Booking {booking_id} was extended through {result['new_end'].isoformat()}. "
             f"Extension amount: ₹{amount_minor / 100:.2f}.") if succeeded else
            f"The extension payment for booking {booking_id} failed. The original end time remains unchanged.",
            f"extension:customer:{result['extension_id']}", user_id=booking["user_id"],
        )
        return result

    def extension_history(self, booking_id: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as connection:
            if booking_id:
                rows = connection.execute(
                    "SELECT * FROM Booking_Extensions WHERE booking_id=? ORDER BY created_at DESC",
                    (booking_id,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM Booking_Extensions ORDER BY created_at DESC"
                ).fetchall()
        return [dict(row) for row in rows]

    def payment_for_booking(self, booking_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT *,payment_id AS transaction_id FROM Payments WHERE booking_id=?", (booking_id,)
            ).fetchone()
        return dict(row) if row else None

    def checkin_access_token(self, raw_token: str, now: datetime | None = None) -> dict[str, Any]:
        """Validate and consume a one-time, paid booking entry pass."""
        from modules.qr_generator import unwrap_access_qr_payload

        raw_token, payload_booking_id = unwrap_access_qr_payload(raw_token)
        if not raw_token or len(raw_token) > 256:
            raise ValueError("The QR pass is invalid.")
        current = now or now_local()
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT t.*, b.status, b.start_time, b.end_time, b.slot_id,
                          u.name, u.phone, v.registration_number, v.vehicle_type,
                          p.status AS payment_status
                   FROM Booking_Access_Tokens t
                   JOIN Parking_Bookings b ON b.booking_id=t.booking_id
                   JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   LEFT JOIN Payments p ON p.booking_id=b.booking_id
                   WHERE t.token_hash=?""",
                (token_hash,),
            ).fetchone()
            if row is None or row["revoked_at"] or row["used_at"]:
                raise ValueError("This QR pass is invalid, revoked, or already used.")
            if payload_booking_id and payload_booking_id != row["booking_id"]:
                raise ValueError("QR payload booking does not match the stored pass.")
            if row["payment_status"] != "succeeded":
                raise ValueError("Payment is not confirmed for this reservation.")
            if current < parse_datetime(row["valid_from"]) or current > parse_datetime(row["expires_at"]):
                raise ValueError("This QR pass is outside its valid entry time.")
            if row["status"] != "Reserved":
                raise ValueError("This reservation is not awaiting entry.")
            connection.execute(
                "UPDATE Booking_Access_Tokens SET used_at=? WHERE token_hash=?",
                (current.isoformat(), token_hash),
            )
            connection.execute(
                """UPDATE Parking_Bookings SET status='Occupied', occupied=1, updated_at=?
                   WHERE booking_id=? AND status='Reserved'""",
                (current.isoformat(), row["booking_id"]),
            )
            return dict(row)

    def access_pass_booking(self, payload: str) -> dict[str, Any] | None:
        """Return a pass owner after signature verification, without consuming the pass."""
        import hashlib
        from modules.qr_generator import unwrap_access_qr_payload

        raw_token, payload_booking_id = unwrap_access_qr_payload(payload)
        digest = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        with self.connect() as connection:
            row = connection.execute(
                """SELECT t.booking_id, t.revoked_at, t.expires_at,
                          b.slot_id, b.status,
                          p.status AS payment_status
                   FROM Booking_Access_Tokens t
                   JOIN Parking_Bookings b ON b.booking_id=t.booking_id
                   LEFT JOIN Payments p ON p.booking_id=b.booking_id
                   WHERE t.token_hash=?""", (digest,)
            ).fetchone()
        if not row or row["revoked_at"] or row["payment_status"] != "succeeded":
            return None
        result = dict(row)
        if payload_booking_id and payload_booking_id != result["booking_id"]:
            return None
        return result

    def checkout_access_token(self, payload: str, now: datetime | None = None) -> dict[str, Any]:
        """Validate a paid QR pass and check out its currently parked vehicle."""
        import hashlib
        from modules.qr_generator import unwrap_access_qr_payload

        raw_token, payload_booking_id = unwrap_access_qr_payload(payload)
        digest = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        current = now or now_local()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT t.booking_id, t.revoked_at, b.status, b.slot_id,
                          u.name, u.phone, v.registration_number, v.vehicle_type,
                          p.status AS payment_status
                   FROM Booking_Access_Tokens t
                   JOIN Parking_Bookings b ON b.booking_id=t.booking_id
                   JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   LEFT JOIN Payments p ON p.booking_id=b.booking_id
                   WHERE t.token_hash=?""", (digest,)
            ).fetchone()
            if not row or row["revoked_at"] or row["payment_status"] != "succeeded":
                raise ValueError("The QR pass is invalid or payment is not confirmed.")
            if payload_booking_id and payload_booking_id != row["booking_id"]:
                raise ValueError("QR payload booking does not match the stored pass.")
            if row["status"] not in {"Occupied", "Expired"}:
                raise ValueError("This booking is not checked in or has already checked out.")
            connection.execute(
                "UPDATE Parking_Bookings SET status='Completed', occupied=0, updated_at=? WHERE booking_id=?",
                (current.isoformat(), row["booking_id"]),
            )
            return dict(row)

    def log_qr_scan(
        self, direction: str, slot_id: str | None, result: str,
        message: str, booking_id: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO QR_Scan_Events
                   (event_id, booking_id, direction, slot_id, result, message, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (f"SCAN-{uuid.uuid4().hex[:12].upper()}", booking_id,
                 direction, slot_id, result, message[:500], now_local().isoformat()),
            )

    def qr_scan_history(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            return [dict(row) for row in connection.execute(
                "SELECT * FROM QR_Scan_Events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()]

    def save_notification_preferences(
        self, phone: str, phone_confirmed: bool, channel: str | None
    ) -> None:
        with self.connect() as connection:
            phone = normalize_phone_number(phone)
            user = connection.execute("SELECT user_id FROM Users WHERE phone=?", (phone,)).fetchone()
            if not user:
                raise ValueError("Register the driver before changing notification preferences.")
            connection.execute(
                """INSERT INTO Notification_Preferences
                   (user_id, phone_confirmed, sms_opt_in, whatsapp_opt_in, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(user_id) DO UPDATE SET
                    phone_confirmed=excluded.phone_confirmed, sms_opt_in=excluded.sms_opt_in,
                    whatsapp_opt_in=excluded.whatsapp_opt_in, updated_at=excluded.updated_at""",
                (user["user_id"], int(phone_confirmed), int(channel == "sms" and phone_confirmed),
                 int(channel == "whatsapp" and phone_confirmed), now_local().isoformat()),
            )
            if not phone_confirmed or channel not in {"sms", "whatsapp"}:
                connection.execute(
                    """UPDATE Notification_Jobs SET status='cancelled'
                       WHERE status IN ('queued','sending') AND booking_id IN
                         (SELECT booking_id FROM Parking_Bookings
                          WHERE user_id=? AND status IN ('Reserved','Occupied'))""",
                    (user["user_id"],),
                )

    def due_notification_jobs(self, now: datetime | None = None) -> list[dict[str, Any]]:
        current = now or now_local()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """SELECT n.*, b.end_time, b.slot_id, b.status AS booking_status,
                          u.name, u.phone, v.registration_number,
                          np.phone_confirmed, np.sms_opt_in, np.whatsapp_opt_in
                   FROM Notification_Jobs n
                   JOIN Parking_Bookings b ON b.booking_id=n.booking_id
                   JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   LEFT JOIN Notification_Preferences np ON np.user_id=u.user_id
                   WHERE n.status='queued' AND n.scheduled_at<=?
                   ORDER BY n.scheduled_at""", (current.isoformat(),)
            ).fetchall()
            due = [dict(row) for row in rows]
            claimed: list[dict[str, Any]] = []
            for job in due:
                cursor = connection.execute(
                    "UPDATE Notification_Jobs SET status='sending', attempts=attempts+1 WHERE job_id=? AND status='queued'",
                    (job["job_id"],),
                )
                if cursor.rowcount == 1:
                    claimed.append(job)
        return claimed

    def finish_notification_job(
        self, job_id: str, status: str, provider_message_id: str | None = None,
        error: str | None = None, retry_at: datetime | None = None,
    ) -> None:
        with self.connect() as connection:
            if retry_at is not None:
                connection.execute(
                    """UPDATE Notification_Jobs SET status='queued', scheduled_at=?,
                       provider_message_id=?, last_error=? WHERE job_id=?""",
                    (retry_at.isoformat(), provider_message_id, (error or "")[:400], job_id),
                )
            else:
                connection.execute(
                    """UPDATE Notification_Jobs SET status=?, provider_message_id=?,
                       last_error=? WHERE job_id=?""",
                    (status, provider_message_id, (error or "")[:400], job_id),
                )

    def notification_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT n.*, b.slot_id, b.end_time, u.name, u.phone,
                          np.phone_confirmed, np.sms_opt_in, np.whatsapp_opt_in
                   FROM Notification_Jobs n JOIN Parking_Bookings b ON b.booking_id=n.booking_id
                   JOIN Users u ON u.user_id=b.user_id
                   LEFT JOIN Notification_Preferences np ON np.user_id=u.user_id
                   ORDER BY n.scheduled_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def current_vehicle_counts(self) -> dict[str, int]:
        now = now_local().isoformat()
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT v.vehicle_type, COUNT(DISTINCT b.booking_id) AS n
                   FROM Parking_Bookings b JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   WHERE b.status='Occupied' AND b.start_time<=? AND b.end_time>?
                   GROUP BY v.vehicle_type""", (now, now)
            ).fetchall()
        return {row["vehicle_type"]: int(row["n"]) for row in rows}

    def reschedule_notification_jobs(self, booking_id: str, new_end: datetime) -> None:
        now = now_local()
        with self.connect() as connection:
            connection.execute(
                "UPDATE Notification_Jobs SET status='cancelled' WHERE booking_id=? AND status IN ('queued','sending')",
                (booking_id,),
            )
            booking = connection.execute(
                """SELECT b.booking_id, b.status, u.user_id FROM Parking_Bookings b
                   JOIN Users u ON u.user_id=b.user_id WHERE b.booking_id=?""", (booking_id,)
            ).fetchone()
            if not booking or booking["status"] not in ACTIVE_STATUSES:
                return
            pref = connection.execute(
                "SELECT * FROM Notification_Preferences WHERE user_id=?", (booking["user_id"],)
            ).fetchone()
            if not pref or not pref["phone_confirmed"]:
                return
            channel = "whatsapp" if pref["whatsapp_opt_in"] else "sms" if pref["sms_opt_in"] else None
            if not channel:
                return
            for offset in REMINDER_OFFSETS_MINUTES:
                scheduled = new_end - timedelta(minutes=offset)
                if scheduled > now:
                    previous = connection.execute(
                        """SELECT job_id FROM Notification_Jobs
                           WHERE booking_id=? AND channel=? AND offset_minutes=?""",
                        (booking_id, channel, offset),
                    ).fetchone()
                    if previous:
                        connection.execute(
                            """UPDATE Notification_Jobs SET scheduled_at=?, status='queued',
                               attempts=0, provider_message_id=NULL, last_error=NULL,
                               idempotency_key=? WHERE job_id=?""",
                            (scheduled.isoformat(),
                             f"{booking_id}:{channel}:{offset}:{new_end.isoformat()}",
                             previous["job_id"]),
                        )
                    else:
                        connection.execute(
                            """INSERT INTO Notification_Jobs
                               (job_id, booking_id, channel, offset_minutes, scheduled_at, status,
                                idempotency_key, created_at) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)""",
                            (f"NTF-{uuid.uuid4().hex[:12].upper()}", booking_id, channel,
                             offset, scheduled.isoformat(), f"{booking_id}:{channel}:{offset}:{new_end.isoformat()}", now.isoformat()),
                        )

    def save_detection_events(self, source_key: str, detections: list[dict[str, Any]]) -> None:
        now = now_local().isoformat()
        with self.connect() as connection:
            for item in detections:
                validation = str(item.get("validation", "Unassigned Vehicle"))
                confidence = float(item.get("confidence", 0))
                review = validation != "Correctly Parked" or confidence < 0.55
                existing = connection.execute(
                    """SELECT 1 FROM Parking_Detection_Events
                       WHERE source_key=? AND track_id IS ? AND validation=? AND slot_id IS ?
                       LIMIT 1""",
                    (source_key, item.get("track_id"), validation, item.get("slot_id")),
                ).fetchone()
                if existing:
                    continue
                event_id = f"CAM-{uuid.uuid4().hex[:12].upper()}"
                connection.execute(
                    """INSERT OR IGNORE INTO Parking_Detection_Events
                       (event_id, source_key, track_id, vehicle_type, confidence, slot_id,
                        location_json, validation, reason_code, review_status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (event_id, source_key, item.get("track_id"), item.get("vehicle_type", "Unknown"),
                     confidence, item.get("slot_id"), json.dumps(item.get("box")) if item.get("box") else None,
                     validation,
                     item.get("reason_code"),
                     "open" if review else "verified", now),
                )

    def detection_events(self, open_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM Parking_Detection_Events"
        if open_only:
            query += " WHERE review_status IN ('open','acknowledged')"
        query += " ORDER BY created_at DESC LIMIT 200"
        with self.connect() as connection:
            return [dict(row) for row in connection.execute(query).fetchall()]

    def detection_report_counts(self) -> dict[str, int]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT validation, reason_code, COUNT(*) AS count "
                "FROM Parking_Detection_Events GROUP BY validation, reason_code"
            ).fetchall()
        return {
            "correctly_parked_count": sum(
                row["count"] for row in rows if row["validation"] == "Correctly Parked"
            ),
            "wrongly_parked_count": sum(
                row["count"] for row in rows
                if row["validation"] in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"}
            ),
            "line_violation_count": sum(
                row["count"] for row in rows if row["reason_code"] == "LINE_CROSSING"
            ),
        }

    def acknowledge_detection_event(self, event_id: str, admin_account_id: str) -> None:
        """Persist an administrator acknowledgment without closing the camera review."""
        with self.connect() as connection:
            actor = connection.execute(
                "SELECT 1 FROM Auth_Accounts WHERE account_id=? AND role='admin' AND enabled=1",
                (admin_account_id,),
            ).fetchone()
            if not actor:
                raise PermissionError("Only an enabled administrator can acknowledge camera alerts.")
            cursor = connection.execute(
                "UPDATE Parking_Detection_Events SET review_status='acknowledged' "
                "WHERE event_id=? AND review_status='open'",
                (event_id,),
            )
            if cursor.rowcount != 1:
                raise ValueError("This detection case is already acknowledged or resolved.")

    def resolve_detection_event(self, event_id: str, resolution: str, reason: str) -> None:
        if resolution not in {"confirmed", "dismissed", "corrected"} or not reason.strip():
            raise ValueError("Choose a resolution and enter a reason.")
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE Parking_Detection_Events SET review_status='resolved',
                   resolution=?, resolution_reason=?, resolved_at=?
                   WHERE event_id=? AND review_status IN ('open','acknowledged')""",
                (resolution, reason.strip()[:500], now_local().isoformat(), event_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("This detection case is already resolved or no longer available.")

    def list_bookings(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as connection:
            has_ownership_links = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='Booking_Ownership_Links'"
            ).fetchone() is not None
        ownership_join = (
            "LEFT JOIN Booking_Ownership_Links bo ON bo.booking_id=b.booking_id"
            if has_ownership_links else ""
        )
        effective_user = "COALESCE(bo.user_id,b.user_id)" if has_ownership_links else "b.user_id"
        query = """SELECT b.*, COALESCE(bo.user_id,b.user_id) AS effective_user_id,
                          b.user_id AS original_user_id, COALESCE(cs.customer_name,u.name) AS name,
                          COALESCE(cs.phone,u.phone) AS phone, u.email, v.registration_number, v.vehicle_type,
                          p.status AS payment_status, p.payment_id, p.payment_id AS transaction_id,
                          p.amount_minor, p.currency AS payment_currency, p.payment_method
                   FROM Parking_Bookings b
                   JOIN Users u ON u.user_id = b.user_id
                   JOIN Vehicles v ON v.vehicle_id = b.vehicle_id
                   LEFT JOIN Payments p ON p.booking_id=b.booking_id
                   LEFT JOIN Booking_Contact_Snapshots cs ON cs.booking_id=b.booking_id
                   {ownership_join}""".format(ownership_join=ownership_join)
        if not has_ownership_links:
            query = query.replace("COALESCE(bo.user_id,b.user_id) AS effective_user_id", "b.user_id AS effective_user_id")
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE b.status = ?"
            params = (status,)
        query += " ORDER BY b.start_time DESC"
        with self.connect() as connection:
            bookings = [dict(row) for row in connection.execute(query, params).fetchall()]
        for booking in bookings:
            booking["user_id"] = booking.pop("effective_user_id")
            booking["duration_minutes"] = int(
                (parse_datetime(booking["end_time"]) - parse_datetime(booking["start_time"]))
                .total_seconds() // 60
            )
        return bookings

    def booking(self, booking_id: str) -> dict[str, Any] | None:
        return next((row for row in self.list_bookings() if row["booking_id"] == booking_id), None)

    def cancel_booking(self, booking_id: str, actor_account_id: str | None = None,
                       reason: str = "Administrator cancelled reservation.") -> None:
        with self.connect() as connection:
            row = connection.execute("SELECT status FROM Parking_Bookings WHERE booking_id=?", (booking_id,)).fetchone()
            cursor = connection.execute(
                """UPDATE Parking_Bookings SET status = 'Cancelled', updated_at = ?
                   WHERE booking_id = ? AND status = 'Reserved' AND occupied=0""",
                (now_local().isoformat(), booking_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("Only not-yet-occupied reservations can be cancelled. Verify departure before releasing an active vehicle.")
            connection.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, booking_id, row["status"], "Cancelled", actor_account_id,
                 reason.strip()[:500] or "Administrator cancelled reservation.", now_local().isoformat()))
        self.cancel_notification_jobs(booking_id)

    def set_occupied(self, booking_id: str, occupied: bool, actor_account_id: str | None = None,
                     reason: str = "Manual booking occupancy update.") -> None:
        with self.connect() as connection:
            row = connection.execute("SELECT status FROM Parking_Bookings WHERE booking_id=?", (booking_id,)).fetchone()
            cursor = connection.execute(
                """UPDATE Parking_Bookings SET occupied = ?, status = ?, updated_at = ?
                   WHERE booking_id = ? AND status IN ('Reserved','Occupied')""",
                (
                    int(occupied), "Occupied" if occupied else "Reserved",
                    now_local().isoformat(), booking_id,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError("This booking is not active.")
            new_status = "Occupied" if occupied else "Reserved"
            connection.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, booking_id, row["status"], new_status, actor_account_id,
                 reason[:500], now_local().isoformat()))

    def release_booking(self, booking_id: str) -> None:
        with self.connect() as connection:
            row = connection.execute("SELECT status FROM Parking_Bookings WHERE booking_id=?", (booking_id,)).fetchone()
            cursor = connection.execute(
                """UPDATE Parking_Bookings SET status = 'Completed', occupied = 0, updated_at = ?
                   WHERE booking_id = ? AND status IN ('Reserved','Occupied','Expired')""",
                (now_local().isoformat(), booking_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("This booking cannot be released.")
            connection.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, booking_id, row["status"], "Completed", None,
                 "Administrator marked departure.", now_local().isoformat()))
        self.cancel_notification_jobs(booking_id)

    def cancel_notification_jobs(self, booking_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE Notification_Jobs SET status='cancelled' WHERE booking_id=? AND status IN ('queued','sending')",
                (booking_id,),
            )

    def renew_booking(self, booking_id: str, new_end: datetime) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            booking = connection.execute(
                "SELECT * FROM Parking_Bookings WHERE booking_id = ? "
                "AND status IN ('Reserved','Occupied')",
                (booking_id,),
            ).fetchone()
            if booking is None:
                raise ValueError("Only active bookings can be renewed.")
            old_end = parse_datetime(booking["end_time"])
            if new_end <= old_end:
                raise ValueError("Renewal end time must be later than the current expiry.")
            conflict = connection.execute(
                """SELECT 1 FROM Parking_Bookings
                   WHERE slot_id = ? AND booking_id != ? AND status IN ('Reserved','Occupied')
                     AND start_time < ? AND end_time > ? LIMIT 1""",
                (booking["slot_id"], booking_id, new_end.isoformat(), old_end.isoformat()),
            ).fetchone()
            if conflict:
                raise ValueError("The extension overlaps another booking for this slot.")
            connection.execute(
                "UPDATE Parking_Bookings SET end_time = ?, updated_at = ? WHERE booking_id = ?",
                (new_end.isoformat(), now_local().isoformat(), booking_id),
            )
            connection.execute(
                "UPDATE Booking_Access_Tokens SET expires_at=? WHERE booking_id=? AND revoked_at IS NULL",
                (new_end.isoformat(), booking_id),
            )
        self.reschedule_notification_jobs(booking_id, new_end)
        booking = self.booking(booking_id)
        if booking:
            self.create_in_app_notification(
                booking_id, "customer", "booking_extended", "Booking extension successful",
                f"Booking {booking_id} was extended through {new_end.isoformat()}.",
                f"renewal:customer:{booking_id}:{new_end.isoformat()}", user_id=booking["user_id"],
            )

    def expire_bookings(self, now: datetime | None = None) -> list[dict[str, Any]]:
        current = now or now_local()
        expired: list[dict[str, Any]] = []
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """SELECT b.booking_id, b.user_id, b.start_time, b.end_time, b.slot_id, b.occupied, b.status, b.updated_at,
                          u.name, v.registration_number
                   FROM Parking_Bookings b
                   JOIN Users u ON u.user_id = b.user_id
                   JOIN Vehicles v ON v.vehicle_id = b.vehicle_id
                   WHERE b.status IN ('Reserved','Occupied')"""
            ).fetchall()
            for row in rows:
                scheduled_start = parse_datetime(row["start_time"])
                scheduled_end = parse_datetime(row["end_time"])
                upcoming = (
                    ("booking_starting_soon", "Parking booking starts soon",
                     scheduled_start, current <= scheduled_start <= current + timedelta(minutes=15),
                     f"Your parking booking {row['booking_id']} for vehicle {row['registration_number']} "
                     f"at slot {row['slot_id']} starts at {row['start_time']}.", "starting-soon"),
                )
                for event_type, title, _scheduled, due, message, dedupe_label in upcoming:
                    if due:
                        connection.execute(
                            """INSERT OR IGNORE INTO InApp_Notifications
                               (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                               VALUES(?,?,'customer',?,?,?,?,?,?)""",
                            (f"IN-{uuid.uuid4().hex[:14].upper()}", row["booking_id"], row["user_id"],
                             event_type, title, message, current.isoformat(),
                             f"{dedupe_label}:customer:{row['booking_id']}"),
                        )
                # Milestone warnings are durable in-app notifications. Include the end time
                # in the key so an extension can schedule a fresh warning without duplicating
                # an already-delivered warning for the old expiry.
                for offset, event_type, title, exact_message in (
                    (15, "booking_expiring_15m", "Parking booking expires in 15 minutes",
                     "Your parking booking will expire in 15 minutes. Please extend your parking time if needed."),
                    (5, "booking_expiring_5m", "Parking booking expires in 5 minutes",
                     "Reminder: Your parking booking will expire in 5 minutes."),
                ):
                    warning_at = scheduled_end - timedelta(minutes=offset)
                    # Do not send a misleading warning after expiry if the app was offline.
                    # Short bookings also skip milestones that fell before their start.
                    if warning_at <= current < scheduled_end and warning_at >= scheduled_start:
                        metadata = (
                            f" Booking ID: {row['booking_id']} · Vehicle: {row['registration_number']} · "
                            f"Slot: {row['slot_id']} · Scheduled end: {row['end_time']}."
                        )
                        connection.execute(
                            """INSERT OR IGNORE INTO InApp_Notifications
                               (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                               VALUES(?,?,'customer',?,?,?,?,?,?)""",
                            (f"IN-{uuid.uuid4().hex[:14].upper()}", row["booking_id"], row["user_id"],
                             event_type, title, exact_message + metadata, current.isoformat(),
                             f"{event_type}:customer:{row['booking_id']}:{scheduled_end.isoformat()}"),
                        )
                if scheduled_end <= current:
                    observation = connection.execute(
                        "SELECT status,confidence,observed_at FROM Parking_Slot_Observations WHERE slot_id=?",
                        (row["slot_id"],),
                    ).fetchone()
                    vacancy_required_after = row["updated_at"] if row["occupied"] else row["end_time"]
                    vacancy_confirmed = bool(
                        observation and observation["status"] == "VACANT"
                        and float(observation["confidence"] or 0) >= 0.8
                        and parse_datetime(observation["observed_at"]) >= parse_datetime(vacancy_required_after)
                    )
                    vehicle_present = bool(not vacancy_confirmed and (row["occupied"] or (
                        observation and observation["status"] == "OCCUPIED"
                        and float(observation["confidence"] or 0) >= 0.8
                    )))
                    connection.execute(
                        "UPDATE Parking_Bookings SET status = 'Expired', updated_at = ? WHERE booking_id = ?",
                        (current.isoformat(), row["booking_id"]),
                    )
                    connection.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                        (uuid.uuid4().hex, row["booking_id"], row["status"], "Expired", None,
                         "Scheduled end time passed; physical occupancy remains separately validated.", current.isoformat()))
                    message = (
                        f"Parking Time Expired! User: {row['name']}, Vehicle: "
                        f"{row['registration_number']}, Slot: {row['slot_id']}. "
                        "Your parking time has ended. Please remove your vehicle or renew your booking."
                    )
                    connection.execute(
                        """INSERT OR IGNORE INTO Parking_Alerts
                           (booking_id, message, created_at, vehicle_detected)
                           VALUES (?, ?, ?, ?)""",
                        (row["booking_id"], message, current.isoformat(), int(vehicle_present)),
                    )
                    next_booking = connection.execute(
                        """SELECT booking_id FROM Parking_Bookings WHERE slot_id=? AND booking_id<>?
                           AND status IN ('Reserved','Occupied') LIMIT 1""",
                        (row["slot_id"], row["booking_id"]),
                    ).fetchone()
                    user_message = "Your parking time has expired. Please remove your vehicle from the parking slot."
                    connection.execute(
                        """INSERT OR IGNORE INTO InApp_Notifications
                           (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                           VALUES(?,?,'customer',?,'booking_expired','Parking booking time ended',?,?,?)""",
                        (f"IN-{uuid.uuid4().hex[:14].upper()}", row["booking_id"], row["user_id"],
                         user_message, current.isoformat(), f"expiry:customer:{row['booking_id']}"),
                    )
                    if vehicle_present:
                        connection.execute(
                            """INSERT OR IGNORE INTO InApp_Notifications
                               (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                               VALUES(?,?,'admin',NULL,'overstay_attention','Expired booking still physically occupied',?,?,?)""",
                            (f"IN-{uuid.uuid4().hex[:14].upper()}", row["booking_id"],
                             f"Overstay requires attention: booking {row['booking_id']}, vehicle "
                             f"{row['registration_number']}, slot {row['slot_id']} remains occupied after its "
                             f"scheduled end at {row['end_time']}. Booking status is Expired; keep the slot blocked.",
                             current.isoformat(), f"overstay:admin:{row['booking_id']}"),
                        )
                    pref = connection.execute(
                        """SELECT np.* FROM Notification_Preferences np
                           JOIN Users u ON u.user_id=np.user_id
                           JOIN Parking_Bookings b ON b.user_id=u.user_id
                           WHERE b.booking_id=?""", (row["booking_id"],)
                    ).fetchone()
                    if pref and pref["phone_confirmed"] and (pref["sms_opt_in"] or pref["whatsapp_opt_in"]):
                        channel = "whatsapp" if pref["whatsapp_opt_in"] else "sms"
                        connection.execute(
                            """INSERT OR IGNORE INTO Notification_Jobs
                               (job_id, booking_id, channel, offset_minutes, scheduled_at,
                                status, idempotency_key, created_at)
                               VALUES (?, ?, ?, 0, ?, 'queued', ?, ?)""",
                            (f"NTF-{uuid.uuid4().hex[:12].upper()}", row["booking_id"],
                             channel, current.isoformat(), f"{row['booking_id']}:{channel}:expired:{row['end_time']}",
                             current.isoformat()),
                        )
                    expired.append(dict(row))
        return expired

    def update_alert_vehicle_detected(self, booking_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE Parking_Alerts SET vehicle_detected = 1 WHERE booking_id = ?",
                (booking_id,),
            )

    def list_alerts(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT a.*, b.slot_id, b.start_time, b.end_time, u.name,
                          u.phone, v.registration_number
                   FROM Parking_Alerts a
                   JOIN Parking_Bookings b ON b.booking_id = a.booking_id
                   JOIN Users u ON u.user_id = b.user_id
                   JOIN Vehicles v ON v.vehicle_id = b.vehicle_id
                   ORDER BY a.created_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def update_parking_alert_status(
        self, alert_id: int, admin_account_id: str, status: str, resolution: str = ""
    ) -> None:
        """Acknowledge or resolve a persisted parking alert as an enabled admin."""
        if status not in {"Acknowledged", "Resolved"}:
            raise ValueError("Choose Acknowledged or Resolved.")
        if status == "Resolved" and not resolution.strip():
            raise ValueError("Enter a resolution note before resolving this alert.")
        current = now_local().isoformat()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            account = connection.execute(
                "SELECT 1 FROM Auth_Accounts WHERE account_id=? AND role='admin' AND enabled=1",
                (admin_account_id,),
            ).fetchone()
            if not account:
                raise PermissionError("Only an enabled administrator can update parking alerts.")
            cursor = connection.execute(
                """UPDATE Parking_Alerts
                   SET status=?, acknowledged_at=CASE WHEN ?='Acknowledged' THEN COALESCE(acknowledged_at,?) ELSE acknowledged_at END,
                       resolved_at=CASE WHEN ?='Resolved' THEN ? ELSE resolved_at END,
                       resolution=CASE WHEN ?='Resolved' THEN ? ELSE resolution END,
                       updated_by=?
                   WHERE alert_id=? AND status!='Resolved'""",
                (status, status, current, status, current, status, resolution.strip()[:1000],
                 admin_account_id, int(alert_id)),
            )
            if cursor.rowcount != 1:
                raise ValueError("Parking alert not found or already resolved.")

    def log_notification(
        self, booking_id: str, channel: str, recipient: str, status: str, message: str
    ) -> bool:
        with self.connect() as connection:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO Notification_Logs
                   (booking_id, channel, recipient, status, message, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (booking_id, channel, recipient, status, message, now_local().isoformat()),
            )
            return cursor.rowcount == 1

    def update_notification_status(
        self, booking_id: str, channel: str, status: str
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE Notification_Logs SET status = ? WHERE booking_id = ? AND channel = ?",
                (status, booking_id, channel),
            )

    def notification_history(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            tables = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
                "('Booking_Ownership_Links','Account_User_Links','Auth_Accounts')"
            )}
            has_owner_link = "Booking_Ownership_Links" in tables
            has_accounts = {"Account_User_Links", "Auth_Accounts"}.issubset(tables)
            owner_user = "COALESCE(bo.user_id,b.user_id)" if has_owner_link else "b.user_id"
            owner_joins = " LEFT JOIN Booking_Ownership_Links bo ON bo.booking_id=b.booking_id" if has_owner_link else ""
            account_joins = (
                f" LEFT JOIN Account_User_Links al ON al.user_id={owner_user}"
                " LEFT JOIN Auth_Accounts owner ON owner.account_id=al.account_id AND owner.role='user' AND owner.enabled=1"
                if has_accounts else ""
            )
            owner_name = "owner.username" if has_accounts else "NULL"
            rows = connection.execute(
                f"""SELECT n.log_id AS notification_id,'Notification_Logs' AS record_source,
                          n.booking_id,NULL AS recipient_type,n.channel,n.recipient,n.status,n.message,
                          n.created_at,NULL AS updated_at,NULL AS provider_message_id,NULL AS error,
                          u.name,v.registration_number,b.slot_id,{owner_user} AS owner_user_id,
                          {owner_name} AS owner_username
                   FROM Notification_Logs n
                   JOIN Parking_Bookings b ON b.booking_id = n.booking_id
                   JOIN Users u ON u.user_id = b.user_id
                   JOIN Vehicles v ON v.vehicle_id = b.vehicle_id
                   {owner_joins}{account_joins}
                   UNION ALL
                   SELECT n.notification_id,'Booking_Notifications' AS record_source,
                          n.booking_id,n.recipient_type,n.channel,n.recipient,n.status,n.message,
                          n.created_at,n.updated_at,n.provider_message_id,n.error,
                          u.name,v.registration_number,b.slot_id,{owner_user},
                          {owner_name}
                   FROM Booking_Notifications n
                   JOIN Parking_Bookings b ON b.booking_id=n.booking_id
                   JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   {owner_joins}{account_joins}
                   ORDER BY 9 DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def log_notification_attempt(
        self, job: dict[str, Any], status: str, message: str,
        provider_message_id: str | None = None, error: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO Notification_Attempts
                   (attempt_id, job_id, booking_id, channel, recipient, status,
                    message, provider_message_id, error, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (f"ATT-{uuid.uuid4().hex[:12].upper()}", job["job_id"],
                 job["booking_id"], job["channel"], job["phone"], status,
                 message[:1000], provider_message_id, (error or "")[:500],
                 now_local().isoformat()),
            )

    def notification_attempts(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.connect() as connection:
            return [dict(row) for row in connection.execute(
                """SELECT a.*, u.name, v.registration_number, b.slot_id
                   FROM Notification_Attempts a
                   JOIN Parking_Bookings b ON b.booking_id=a.booking_id
                   JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   ORDER BY a.created_at DESC LIMIT ?""", (limit,)
            ).fetchall()]

    def notification_attempt_count(self) -> int:
        with self.connect() as connection:
            return int(connection.execute(
                "SELECT COUNT(*) AS count FROM Notification_Attempts"
            ).fetchone()["count"])

    def statistics(self) -> dict[str, int]:
        current = now_local()
        today_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
        tomorrow_start = today_start + timedelta(days=1)
        with self.connect() as connection:
            slots = connection.execute(
                "SELECT COUNT(*) AS n FROM Parking_Slots WHERE active = 1"
            ).fetchone()["n"]
            booking_rows = connection.execute(
                "SELECT status, start_time, end_time FROM Parking_Bookings"
            ).fetchall()
            soon_count = sum(
                1 for row in booking_rows
                if row["status"] in ACTIVE_STATUSES
                and current <= parse_datetime(row["end_time"]) <= current + timedelta(minutes=EXPIRING_SOON_MINUTES)
            )
            result = {
                "total_slots": int(slots),
                "active_bookings": sum(row["status"] in ACTIVE_STATUSES for row in booking_rows),
                "expired_bookings": sum(row["status"] == "Expired" for row in booking_rows),
                "expiring_soon": soon_count,
                "total_vehicles": connection.execute(
                    "SELECT COUNT(*) AS n FROM Vehicles"
                ).fetchone()["n"],
                "total_users": connection.execute(
                    "SELECT COUNT(*) AS n FROM Users"
                ).fetchone()["n"],
                "total_alerts": connection.execute(
                    "SELECT COUNT(*) AS n FROM Parking_Alerts"
                ).fetchone()["n"],
                "demo_revenue_minor": connection.execute(
                    "SELECT COALESCE(SUM(amount_minor),0) AS n FROM Payments WHERE status='succeeded'"
                ).fetchone()["n"] + connection.execute(
                    "SELECT COALESCE(SUM(amount_minor),0) AS n FROM Booking_Extensions WHERE status='succeeded'"
                ).fetchone()["n"] - connection.execute(
                    "SELECT COALESCE(SUM(amount_minor),0) AS n FROM Refunds WHERE status='simulated'"
                ).fetchone()["n"],
                "today_bookings": connection.execute(
                    "SELECT COUNT(*) AS n FROM Parking_Bookings WHERE created_at>=? AND created_at<?",
                    (today_start.isoformat(), tomorrow_start.isoformat()),
                ).fetchone()["n"],
                "occupied_slots": connection.execute(
                    "SELECT COUNT(DISTINCT slot_id) AS n FROM Parking_Bookings "
                    "WHERE status = 'Occupied'"
                ).fetchone()["n"],
            }
        result["vacant_slots"] = max(0, result["total_slots"] - result["occupied_slots"])
        result["scheduled_bookings"] = sum(
            row["status"] in ACTIVE_STATUSES and parse_datetime(row["start_time"]) > current
            for row in booking_rows
        )
        return {key: int(value) for key, value in result.items()}

    def customer_records(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT u.user_id,u.name,u.phone,u.email,u.created_at,
                          GROUP_CONCAT(DISTINCT v.registration_number) AS vehicles,
                          COUNT(DISTINCT b.booking_id) AS bookings
                   FROM Users u LEFT JOIN Vehicles v ON v.user_id=u.user_id
                   LEFT JOIN Parking_Bookings b ON b.user_id=u.user_id
                   GROUP BY u.user_id ORDER BY u.created_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def payment_history(self, user_id: int | None = None) -> list[dict[str, Any]]:
        with self.connect() as connection:
            has_ownership_links = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='Booking_Ownership_Links'"
            ).fetchone() is not None
            ownership_join = (
                "LEFT JOIN Booking_Ownership_Links bo ON bo.booking_id=b.booking_id"
                if has_ownership_links else ""
            )
            effective_user = "COALESCE(bo.user_id,b.user_id)" if has_ownership_links else "b.user_id"
            rows = connection.execute(
                f"""SELECT * FROM (
                     SELECT p.payment_id AS transaction_id,p.booking_id,p.amount_minor,p.currency,
                            p.payment_method,p.status,p.created_at,'booking' AS transaction_type,
                            u.name,v.registration_number,b.slot_id,
                            {effective_user} AS user_id,b.user_id AS original_user_id
                     FROM Payments p JOIN Parking_Bookings b ON b.booking_id=p.booking_id
                     JOIN Users u ON u.user_id=b.user_id JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                     {ownership_join}
                     UNION ALL
                     SELECT e.transaction_id,e.booking_id,e.amount_minor,'INR',e.payment_method,
                            e.status,e.created_at,'extension',u.name,v.registration_number,b.slot_id,
                            {effective_user},b.user_id
                     FROM Booking_Extensions e JOIN Parking_Bookings b ON b.booking_id=e.booking_id
                     JOIN Users u ON u.user_id=b.user_id JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                     {ownership_join}
                   ) WHERE (? IS NULL OR user_id=?) ORDER BY created_at DESC""",
                (user_id, user_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def booking_demo_paid_minor(self, booking_id: str) -> int:
        """Return successful base and extension payments for a booking."""
        with self.connect() as connection:
            base = connection.execute(
                "SELECT COALESCE(SUM(amount_minor),0) AS n FROM Payments "
                "WHERE booking_id=? AND status='succeeded'",
                (booking_id,),
            ).fetchone()["n"]
            extensions = connection.execute(
                "SELECT COALESCE(SUM(amount_minor),0) AS n FROM Booking_Extensions "
                "WHERE booking_id=? AND status='succeeded'",
                (booking_id,),
            ).fetchone()["n"]
        return int(base) + int(extensions)

    def vehicle_type_counts(self) -> dict[str, int]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT vehicle_type, COUNT(*) AS n FROM Vehicles GROUP BY vehicle_type"
            ).fetchall()
        return {row["vehicle_type"]: int(row["n"]) for row in rows}


database = ParkingDatabase()


