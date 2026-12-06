"""Additive account, tariff, reservation and audit services for ParkAI.

The existing booking and occupancy tables remain authoritative. This module adds
side-car records so new workflows do not rewrite historical customer data.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from config import DATABASE_PATH, PARKAI_ADMIN_PASSWORD, PARKAI_ADMIN_PHONE, PARKAI_ADMIN_USERNAME, PARKAI_SESSION_SECRET
from modules.auth_passwords import hash_password, verify_password
from utils.helpers import now_local


DEFAULT_SLABS = ((5, 60, 5000), (61, 90, 10000))
ROLES = {"admin", "user"}
ADMIN_DASHBOARD_PAGES = (
    "Admin Dashboard",
    "Live Webcam Monitoring",
    "Emergency Alerts",
)
USER_DASHBOARD_PAGES = (
    "User Dashboard", "Parking Booking", "Booking History", "Demo Payments",
    "My Notifications", "Emergency Alert", "My Profile",
)


def pages_for_role(role: str) -> tuple[str, ...]:
    """Return server-validated Streamlit pages for a persisted account role."""
    if role == "admin":
        return ADMIN_DASHBOARD_PAGES
    if role == "user":
        return USER_DASHBOARD_PAGES
    raise ValueError("Invalid account role.")


def dashboard_for_role(role: str) -> str:
    """Resolve the first page shown after authentication for a valid role."""
    if role == "admin":
        return "Admin Dashboard"
    if role == "user":
        return "User Dashboard"
    raise ValueError("Invalid account role.")


def _now() -> str:
    return now_local().isoformat()


class PlatformFeatures:
    def __init__(self, path: Path | str = DATABASE_PATH, session_secret: str | None = None):
        self.path = Path(path)
        self.session_secret = PARKAI_SESSION_SECRET if session_secret is None else session_secret
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=15000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS Auth_Accounts(
              account_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
              password_hash TEXT NOT NULL, salt TEXT NOT NULL,
              role TEXT NOT NULL CHECK(role IN ('admin','user')),
              phone TEXT NOT NULL UNIQUE, enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Account_User_Links(
              account_id TEXT PRIMARY KEY REFERENCES Auth_Accounts(account_id),
              user_id INTEGER NOT NULL UNIQUE REFERENCES Users(user_id));
            CREATE TABLE IF NOT EXISTS Account_Link_History(
              link_event_id TEXT PRIMARY KEY,
              account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              user_id INTEGER NOT NULL REFERENCES Users(user_id),
              linked_by_account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Booking_Ownership_Links(
              booking_id TEXT PRIMARY KEY REFERENCES Parking_Bookings(booking_id),
              original_user_id INTEGER NOT NULL REFERENCES Users(user_id),
              user_id INTEGER NOT NULL REFERENCES Users(user_id),
              account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              verified_by_account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              verification_notes TEXT NOT NULL,
              linked_at TEXT NOT NULL,
              CHECK(length(trim(verification_notes))>0));
            CREATE TABLE IF NOT EXISTS Booking_Ownership_Audit(
              audit_id TEXT PRIMARY KEY,
              booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
              original_user_id INTEGER NOT NULL REFERENCES Users(user_id),
              linked_user_id INTEGER NOT NULL REFERENCES Users(user_id),
              account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              admin_account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              verification_notes TEXT NOT NULL,
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Booking_Contact_Snapshots(
              booking_id TEXT PRIMARY KEY REFERENCES Parking_Bookings(booking_id),
              customer_name TEXT NOT NULL, phone TEXT NOT NULL, captured_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Pricing_Slabs(
              slab_id TEXT PRIMARY KEY, min_minutes INTEGER NOT NULL, max_minutes INTEGER,
              amount_minor INTEGER NOT NULL CHECK(amount_minor>=0), enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              CHECK(min_minutes>0 AND (max_minutes IS NULL OR max_minutes>=min_minutes)));
            CREATE TABLE IF NOT EXISTS Booking_Pricing_Snapshots(
              booking_id TEXT PRIMARY KEY REFERENCES Parking_Bookings(booking_id),
              duration_minutes INTEGER NOT NULL, amount_minor INTEGER NOT NULL,
              slab_json TEXT NOT NULL, captured_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Slot_Holds(
              hold_id TEXT PRIMARY KEY, slot_id TEXT NOT NULL REFERENCES Parking_Slots(slot_id),
              account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              expires_at TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('held','confirmed','released')),
              created_at TEXT NOT NULL, booking_id TEXT REFERENCES Parking_Bookings(booking_id));
            CREATE INDEX IF NOT EXISTS idx_slot_holds_active ON Slot_Holds(slot_id,status,expires_at);
            CREATE TABLE IF NOT EXISTS Booking_Status_History(
              history_id TEXT PRIMARY KEY, booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
              old_status TEXT, new_status TEXT NOT NULL, actor_account_id TEXT REFERENCES Auth_Accounts(account_id),
              reason TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Parking_Verifications(
              verification_id TEXT PRIMARY KEY, booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
              event_type TEXT NOT NULL CHECK(event_type IN ('entry','departure')),
              method TEXT NOT NULL, verified_by TEXT NOT NULL, reason TEXT NOT NULL,
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Refunds(
              refund_id TEXT PRIMARY KEY, booking_id TEXT NOT NULL REFERENCES Parking_Bookings(booking_id),
              amount_minor INTEGER NOT NULL CHECK(amount_minor>=0), status TEXT NOT NULL,
              reason TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS Emergency_Incidents(
              incident_id TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES Auth_Accounts(account_id),
              user_id INTEGER REFERENCES Users(user_id), description TEXT NOT NULL,
              status TEXT NOT NULL CHECK(status IN ('open','acknowledged','resolved')),
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL, resolution TEXT);
            CREATE TABLE IF NOT EXISTS Emergency_Notifications(
              notification_id TEXT PRIMARY KEY, incident_id TEXT NOT NULL REFERENCES Emergency_Incidents(incident_id),
              recipient TEXT NOT NULL, status TEXT NOT NULL, provider_message_id TEXT, detail TEXT NOT NULL,
              created_at TEXT NOT NULL);
            """)
            # Seed the two explicitly specified tariff bands once. Higher durations
            # remain unpriced until an administrator defines a slab.
            if c.execute("SELECT COUNT(*) FROM Pricing_Slabs").fetchone()[0] == 0:
                for low, high, price in DEFAULT_SLABS:
                    c.execute("INSERT INTO Pricing_Slabs VALUES(?,?,?,?,1,?,?)",
                              (uuid.uuid4().hex, low, high, price, _now(), _now()))
            # A first admin exists only when an operator has configured a password.
            if PARKAI_ADMIN_PASSWORD and not c.execute(
                "SELECT 1 FROM Auth_Accounts WHERE role='admin' LIMIT 1").fetchone():
                self._create_account(c, PARKAI_ADMIN_USERNAME or "admin", PARKAI_ADMIN_PASSWORD,
                                     PARKAI_ADMIN_PHONE, "admin")

    @staticmethod
    def _create_account(c, username: str, password: str, phone: str, role: str) -> dict[str, Any]:
        username, phone = username.strip(), phone.strip()
        if len(username) < 3 or len(password) < 10:
            raise ValueError("Username must be at least 3 characters and password at least 10 characters.")
        if role not in ROLES:
            raise ValueError("Invalid account role.")
        encoded, salt_hex = hash_password(password)
        account_id = uuid.uuid4().hex
        c.execute("INSERT INTO Auth_Accounts VALUES(?,?,?,?,?,?,1,?,?)",
                  (account_id, username, encoded, salt_hex, role, phone, _now(), _now()))
        return {"account_id": account_id, "username": username, "role": role, "phone": phone}

    def register(self, username: str, password: str, phone: str, name: str) -> dict[str, Any]:
        if not name.strip():
            raise ValueError("Enter your full name.")
        digits = re.sub(r"\D", "", phone)
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        if len(digits) != 10 or not digits[0] in "6789":
            raise ValueError("Enter a valid 10-digit Indian mobile number.")
        phone = digits
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            # Never attach an unverified login to a pre-existing customer's bookings.
            if c.execute("SELECT 1 FROM Users WHERE phone=?", (phone.strip(),)).fetchone():
                raise ValueError("This phone already has parking records. Ask an administrator to link your account.")
            account = self._create_account(c, username, password, phone, "user")
            c.execute("INSERT INTO Users(name,phone,created_at) VALUES(?,?,?)", (name.strip(), phone.strip(), _now()))
            user_id = c.execute("SELECT user_id FROM Users WHERE phone=?", (phone.strip(),)).fetchone()[0]
            c.execute("INSERT INTO Account_User_Links VALUES(?,?)", (account["account_id"], user_id))
            account["user_id"] = user_id
            return account

    def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        with self.connect() as c:
            row = c.execute("SELECT * FROM Auth_Accounts WHERE username=? COLLATE NOCASE AND enabled=1",
                            (username.strip(),)).fetchone()
        if row is None:
            # Equalize the expensive hash path for unknown names.
            hashlib.pbkdf2_hmac("sha256", password.encode(), b"parkai-dummy-salt", 310_000)
            return None
        if not verify_password(password, row["salt"], row["password_hash"]):
            return None
        account = dict(row)
        account.pop("password_hash", None)
        account.pop("salt", None)
        with self.connect() as c:
            link = c.execute("SELECT user_id FROM Account_User_Links WHERE account_id=?", (row["account_id"],)).fetchone()
        account["user_id"] = link[0] if link else None
        return account

    def authenticate_for_role(
        self, username: str, password: str, expected_role: str
    ) -> dict[str, Any] | None:
        """Authenticate against saved credentials and require the requested database role."""
        if expected_role not in ROLES:
            raise ValueError("Invalid account role.")
        account = self.authenticate(username, password)
        return account if account and account.get("role") == expected_role else None

    def account(self, account_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            row = c.execute("SELECT account_id,username,role,phone,enabled FROM Auth_Accounts WHERE account_id=?", (account_id,)).fetchone()
            link = c.execute("SELECT user_id FROM Account_User_Links WHERE account_id=?", (account_id,)).fetchone()
        if not row or not row["enabled"]:
            return None
        return {**dict(row), "user_id": link[0] if link else None}

    def accounts(self) -> list[dict[str, Any]]:
        with self.connect() as c:
            return [dict(r) for r in c.execute("""SELECT a.account_id,a.username,a.role,a.phone,a.enabled,
              a.created_at,l.user_id,u.name AS customer_name,u.phone AS customer_phone
              FROM Auth_Accounts a LEFT JOIN Account_User_Links l USING(account_id)
              LEFT JOIN Users u ON u.user_id=l.user_id
              ORDER BY a.created_at DESC""")]

    def booking_account_link_review(self, admin_account_id: str) -> list[dict[str, Any]]:
        """List every booking and its effective login ownership, for admin review only."""
        with self.connect() as c:
            actor = c.execute(
                "SELECT role,enabled FROM Auth_Accounts WHERE account_id=?", (admin_account_id,)
            ).fetchone()
            if not actor or actor["role"] != "admin" or not actor["enabled"]:
                raise ValueError("Only an enabled administrator can review booking account links.")
            rows = c.execute(
                """SELECT b.booking_id,b.user_id,b.user_id AS original_user_id,u.name,u.phone,v.registration_number,v.vehicle_type,
                          b.slot_id,b.status,p.payment_id,p.status AS payment_status,p.amount_minor,
                          b.created_at,b.start_time,b.end_time,
                          COALESCE(bo.user_id,b.user_id) AS effective_user_id,
                          COALESCE(bo.account_id,a.account_id) AS linked_account_id,
                          COALESCE(target.username,a.username) AS account_username,
                          COALESCE(target.phone,a.phone) AS account_phone,
                          bo.verified_by_account_id AS verified_by_account_id,
                          bo.verification_notes AS verification_notes,
                          (SELECT COUNT(*) FROM InApp_Notifications n WHERE n.booking_id=b.booking_id) AS in_app_notifications,
                          (SELECT COUNT(*) FROM Booking_Notifications n WHERE n.booking_id=b.booking_id) AS delivery_records
                   FROM Parking_Bookings b JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   LEFT JOIN Account_User_Links l ON l.user_id=b.user_id
                   LEFT JOIN Auth_Accounts a ON a.account_id=l.account_id AND a.role='user' AND a.enabled=1
                   LEFT JOIN Booking_Ownership_Links bo ON bo.booking_id=b.booking_id
                   LEFT JOIN Auth_Accounts target ON target.account_id=bo.account_id
                   LEFT JOIN Payments p ON p.booking_id=b.booking_id
                   ORDER BY b.created_at DESC"""
            ).fetchall()
        review = []
        for source in rows:
            row = dict(source)
            customer_phone = re.sub(r"\D", "", str(row.get("phone") or ""))[-10:]
            account_phone = re.sub(r"\D", "", str(row.get("account_phone") or ""))[-10:]
            if row.get("verified_by_account_id"):
                row["link_review_status"] = "Admin verified · linked"
            elif row.get("linked_account_id") and customer_phone == account_phone:
                row["link_review_status"] = "Existing verified account link"
            else:
                row["link_review_status"] = "Needs administrator review"
            review.append(row)
        return review

    def confirm_booking_ownership_link(
        self, booking_id: str, target_account_id: str, admin_account_id: str,
        verification_notes: str, confirmed: bool,
    ) -> dict[str, Any]:
        """Link one legacy booking after an admin explicitly verifies its owner."""
        notes = (verification_notes or "").strip()
        if not confirmed:
            raise ValueError("Confirm the ownership review before saving the link.")
        if not notes:
            raise ValueError("Record how the customer's ownership was verified.")
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            actor = c.execute(
                "SELECT role,enabled FROM Auth_Accounts WHERE account_id=?", (admin_account_id,)
            ).fetchone()
            if not actor or actor["role"] != "admin" or not actor["enabled"]:
                raise ValueError("Only an enabled administrator can link a legacy booking.")
            target = c.execute(
                """SELECT a.account_id,a.username,a.phone,l.user_id,u.name AS customer_name,u.phone AS customer_phone
                   FROM Auth_Accounts a JOIN Account_User_Links l USING(account_id)
                   JOIN Users u USING(user_id)
                   WHERE a.account_id=? AND a.role='user' AND a.enabled=1""",
                (target_account_id,),
            ).fetchone()
            if not target:
                raise ValueError("Select an enabled registered user account linked to a customer record.")
            booking = c.execute(
                """SELECT b.booking_id,b.user_id,b.vehicle_id,u.name,u.phone,v.registration_number
                   FROM Parking_Bookings b JOIN Users u ON u.user_id=b.user_id
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id WHERE b.booking_id=?""",
                (booking_id,),
            ).fetchone()
            if not booking:
                raise ValueError("The selected booking no longer exists.")
            if c.execute("SELECT 1 FROM Booking_Ownership_Links WHERE booking_id=?", (booking_id,)).fetchone():
                raise ValueError("This booking already has a verified ownership link. Refresh the review list.")
            if int(booking["user_id"]) == int(target["user_id"]):
                raise ValueError("This booking already belongs to that account's customer record.")
            linked_at = _now()
            c.execute(
                """INSERT INTO Booking_Ownership_Links
                   (booking_id,original_user_id,user_id,account_id,verified_by_account_id,verification_notes,linked_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (booking_id, booking["user_id"], target["user_id"], target["account_id"],
                 admin_account_id, notes[:1500], linked_at),
            )
            c.execute(
                """INSERT INTO Booking_Ownership_Audit
                   (audit_id,booking_id,original_user_id,linked_user_id,account_id,admin_account_id,verification_notes,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, booking_id, booking["user_id"], target["user_id"],
                 target["account_id"], admin_account_id, notes[:1500], linked_at),
            )
            c.execute(
                """UPDATE InApp_Notifications SET user_id=?
                   WHERE booking_id=? AND recipient_type='customer'""",
                (target["user_id"], booking_id),
            )
            return {
                "booking_id": booking_id, "original_user_id": int(booking["user_id"]),
                "user_id": int(target["user_id"]), "account_id": target["account_id"],
                "username": target["username"], "registration_number": booking["registration_number"],
                "notifications_reassigned": int(c.execute(
                    "SELECT COUNT(*) FROM InApp_Notifications WHERE booking_id=? AND user_id=?",
                    (booking_id, target["user_id"]),
                ).fetchone()[0]),
            }

    def booking_ownership_audit(self, admin_account_id: str) -> list[dict[str, Any]]:
        """Return ownership correction audit rows to an enabled administrator."""
        with self.connect() as c:
            actor = c.execute(
                "SELECT role,enabled FROM Auth_Accounts WHERE account_id=?", (admin_account_id,)
            ).fetchone()
            if not actor or actor["role"] != "admin" or not actor["enabled"]:
                raise ValueError("Only an enabled administrator can view ownership audit records.")
            return [dict(row) for row in c.execute(
                """SELECT a.*,b.slot_id,v.registration_number,
                          original.name AS original_customer,original.phone AS original_phone,
                          target.name AS linked_customer,target.phone AS linked_phone,
                          account.username,admin.username AS admin_username
                   FROM Booking_Ownership_Audit a
                   JOIN Parking_Bookings b USING(booking_id)
                   JOIN Vehicles v ON v.vehicle_id=b.vehicle_id
                   JOIN Users original ON original.user_id=a.original_user_id
                   JOIN Users target ON target.user_id=a.linked_user_id
                   JOIN Auth_Accounts account ON account.account_id=a.account_id
                   JOIN Auth_Accounts admin ON admin.account_id=a.admin_account_id
                   ORDER BY a.created_at DESC""").fetchall()]

    def link_existing_user_account(self, account_id: str, admin_account_id: str) -> int:
        """Link an unlinked login to the one customer row with the same verified-by-admin phone."""
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            actor = c.execute(
                "SELECT role,enabled FROM Auth_Accounts WHERE account_id=?", (admin_account_id,)
            ).fetchone()
            if not actor or actor["role"] != "admin" or not actor["enabled"]:
                raise ValueError("Only an enabled administrator can repair a customer account link.")
            account = c.execute(
                "SELECT role,phone FROM Auth_Accounts WHERE account_id=? AND enabled=1", (account_id,)
            ).fetchone()
            if not account or account["role"] != "user":
                raise ValueError("Choose an enabled user login to link.")
            if c.execute("SELECT 1 FROM Account_User_Links WHERE account_id=?", (account_id,)).fetchone():
                raise ValueError("This login is already linked to a customer record.")
            account_digits = re.sub(r"\D", "", account["phone"])[-10:]
            candidates = [
                int(row["user_id"]) for row in c.execute("SELECT user_id,phone FROM Users")
                if re.sub(r"\D", "", row["phone"])[-10:] == account_digits
                and len(account_digits) == 10
            ]
            if len(candidates) != 1:
                raise ValueError("A unique customer with the login's phone was not found. Verify the phone and customer record first.")
            user_id = candidates[0]
            if c.execute("SELECT 1 FROM Account_User_Links WHERE user_id=?", (user_id,)).fetchone():
                raise ValueError("That customer record is already linked to another login.")
            c.execute("INSERT INTO Account_User_Links(account_id,user_id) VALUES(?,?)", (account_id, user_id))
            c.execute("INSERT INTO Account_Link_History VALUES(?,?,?,?,?)",
                      (uuid.uuid4().hex, account_id, user_id, admin_account_id, _now()))
            return user_id

    def issue_api_token(self, account_id: str, lifetime_seconds: int = 43200) -> str:
        if not self.session_secret:
            raise ValueError("Set PARKAI_SESSION_SECRET before enabling API sessions.")
        expiry = int(now_local().timestamp()) + max(60, min(int(lifetime_seconds), 86400))
        payload = f"{account_id}.{expiry}"
        signature = hmac.new(self.session_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
        return payload + "." + signature

    def validate_api_token(self, token: str) -> dict[str, Any] | None:
        if not self.session_secret:
            return None
        try:
            account_id, expiry_text, signature = token.rsplit(".", 2)
            payload = f"{account_id}.{expiry_text}"
            expected = hmac.new(self.session_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected) or int(expiry_text) < int(now_local().timestamp()):
                return None
            return self.account(account_id)
        except (ValueError, TypeError):
            return None

    def user_bookings(self, user_id: int) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute("""SELECT b.*,COALESCE(bo.user_id,b.user_id) AS effective_user_id,
              b.user_id AS original_user_id,u.name,u.phone,u.email,
              v.registration_number,v.vehicle_type,p.status AS payment_status,p.amount_minor,
              p.payment_id,p.payment_id AS transaction_id,
              p.currency AS payment_currency,p.payment_method
              FROM Parking_Bookings b JOIN Users u USING(user_id)
              JOIN Vehicles v USING(vehicle_id) LEFT JOIN Payments p USING(booking_id)
              LEFT JOIN Booking_Ownership_Links bo ON bo.booking_id=b.booking_id
              WHERE COALESCE(bo.user_id,b.user_id)=? ORDER BY b.start_time DESC""", (user_id,)).fetchall()
        result = []
        for source in rows:
            row = dict(source)
            row["original_user_id"] = row["user_id"]
            row["user_id"] = row.pop("effective_user_id")
            result.append(row)
        return result

    def quote(self, minutes: int) -> dict[str, Any]:
        if minutes < 5:
            raise ValueError("Minimum parking duration is 5 minutes.")
        with self.connect() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM Pricing_Slabs WHERE enabled=1 ORDER BY min_minutes")]
        matches = [r for r in rows if minutes >= r["min_minutes"] and (r["max_minutes"] is None or minutes <= r["max_minutes"])]
        if len(matches) != 1:
            raise ValueError("No single active tariff covers this duration. Contact the administrator.")
        slab = matches[0]
        return {"amount_minor": slab["amount_minor"], "currency": "INR", "slab": slab}

    def save_price_snapshot(self, booking_id: str, minutes: int, amount_minor: int, slab: dict[str, Any]) -> None:
        with self.connect() as c:
            c.execute("INSERT OR REPLACE INTO Booking_Pricing_Snapshots VALUES(?,?,?,?,?)",
                      (booking_id, minutes, amount_minor, json.dumps(slab, sort_keys=True), _now()))

    def pricing_slabs(self) -> list[dict[str, Any]]:
        with self.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM Pricing_Slabs ORDER BY min_minutes")]

    def save_slab(self, slab_id: str | None, minimum: int, maximum: int | None, amount_minor: int, enabled: bool = True) -> str:
        if minimum < 5 or (maximum is not None and maximum < minimum) or amount_minor < 0:
            raise ValueError("Tariff bounds must be valid, start at 5 minutes or later, and have a non-negative price.")
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            if enabled:
                overlap = c.execute("""SELECT slab_id FROM Pricing_Slabs WHERE enabled=1 AND slab_id!=COALESCE(?, '')
                  AND min_minutes<=COALESCE(?,2147483647) AND COALESCE(max_minutes,2147483647)>=? LIMIT 1""",
                  (slab_id, maximum, minimum)).fetchone()
                if overlap:
                    raise ValueError("Enabled tariff slabs cannot overlap.")
            if slab_id:
                cursor = c.execute("UPDATE Pricing_Slabs SET min_minutes=?,max_minutes=?,amount_minor=?,enabled=?,updated_at=? WHERE slab_id=?",
                                   (minimum, maximum, amount_minor, int(enabled), _now(), slab_id))
                if cursor.rowcount == 0:
                    raise ValueError("Tariff not found.")
                return slab_id
            new_id = uuid.uuid4().hex
            c.execute("INSERT INTO Pricing_Slabs VALUES(?,?,?,?,?,?,?)", (new_id, minimum, maximum, amount_minor, int(enabled), _now(), _now()))
            return new_id

    def delete_slab(self, slab_id: str) -> None:
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute("SELECT 1 FROM Booking_Pricing_Snapshots WHERE slab_json LIKE ? LIMIT 1", (f'%"slab_id": "{slab_id}"%',)).fetchone():
                raise ValueError("This tariff is referenced by a confirmed booking snapshot; disable it instead.")
            if c.execute("DELETE FROM Pricing_Slabs WHERE slab_id=?", (slab_id,)).rowcount == 0:
                raise ValueError("Tariff not found.")

    def provision_account(self, username: str, password: str, phone: str) -> dict[str, Any]:
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            user = c.execute("SELECT user_id FROM Users WHERE phone=?", (phone.strip(),)).fetchone()
            if not user:
                raise ValueError("No existing customer has that phone number.")
            digits = re.sub(r"\D", "", phone)
            if len(digits) == 12 and digits.startswith("91"):
                digits = digits[2:]
            if len(digits) != 10 or not digits[0] in "6789":
                raise ValueError("That customer record does not contain a valid Indian mobile number.")
            account = self._create_account(c, username, password, digits, "user")
            c.execute("INSERT INTO Account_User_Links VALUES(?,?)", (account["account_id"], user[0]))
            account["user_id"] = user[0]
            return account

    def update_profile(self, account_id: str, username: str, phone: str, new_password: str | None = None) -> None:
        digits = re.sub(r"\D", "", phone)
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        if len(username.strip()) < 3 or len(digits) != 10 or not digits[0] in "6789":
            raise ValueError("Provide a valid username and 10-digit Indian mobile number.")
        phone = digits
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            linked = c.execute("SELECT user_id FROM Account_User_Links WHERE account_id=?", (account_id,)).fetchone()
            if linked:
                user = c.execute("SELECT name,phone FROM Users WHERE user_id=?", (linked[0],)).fetchone()
                if user and user["phone"] != phone.strip():
                    if c.execute("SELECT 1 FROM Users WHERE phone=? AND user_id!=?", (phone.strip(), linked[0])).fetchone():
                        raise ValueError("That phone number belongs to another customer account.")
                    c.execute("""INSERT OR IGNORE INTO Booking_Contact_Snapshots
                      SELECT b.booking_id,u.name,u.phone,? FROM Parking_Bookings b JOIN Users u USING(user_id)
                      WHERE b.user_id=?""", (_now(), linked[0]))
                    c.execute("UPDATE Users SET phone=? WHERE user_id=?", (phone.strip(), linked[0]))
            if new_password:
                if len(new_password) < 10:
                    raise ValueError("Password must be at least 10 characters.")
                digest, salt_hex = hash_password(new_password)
                cursor = c.execute("UPDATE Auth_Accounts SET username=?,phone=?,salt=?,password_hash=?,updated_at=? WHERE account_id=?",
                                   (username.strip(), phone.strip(), salt_hex, digest, _now(), account_id))
            else:
                cursor = c.execute("UPDATE Auth_Accounts SET username=?,phone=?,updated_at=? WHERE account_id=?",
                                   (username.strip(), phone.strip(), _now(), account_id))
            if cursor.rowcount == 0:
                raise ValueError("Account not found.")

    def audit_booking_transition(self, booking_id: str, old_status: str, new_status: str,
                                 account_id: str, reason: str, event_type: str, method: str) -> None:
        now = _now()
        with self.connect() as c:
            c.execute("INSERT INTO Parking_Verifications VALUES(?,?,?,?,?,?,?)",
                      (uuid.uuid4().hex, booking_id, event_type, method, account_id, reason[:500], now))

    def record_verified_departure(self, booking_id: str, account_id: str, reason: str,
                                  method: str = "admin_manual") -> None:
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            booking = c.execute("SELECT slot_id,status,user_id FROM Parking_Bookings WHERE booking_id=?", (booking_id,)).fetchone()
            if not booking or booking["status"] not in {"Occupied", "Expired"}:
                raise ValueError("Only a vehicle currently marked present can be verified as departed.")
            c.execute("UPDATE Parking_Slot_Observations SET status='VACANT',confidence=1.0,observed_at=?,source_key=? WHERE slot_id=?",
                      (_now(), "manual-departure:" + uuid.uuid4().hex, booking["slot_id"]))
            if c.total_changes == 0:
                # If no observation row exists, this is the first validated state.
                c.execute("INSERT OR REPLACE INTO Parking_Slot_Observations VALUES(?,?,?,?,?)",
                          (booking["slot_id"], "VACANT", 1.0, _now(), "manual-departure:" + uuid.uuid4().hex))
            c.execute("UPDATE Parking_Bookings SET status='Completed',occupied=0,updated_at=? WHERE booking_id=?",
                      (_now(), booking_id))
            c.execute("UPDATE Notification_Jobs SET status='cancelled' WHERE booking_id=? AND status IN ('queued','sending')",
                      (booking_id,))
            c.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                      (uuid.uuid4().hex, booking_id, booking["status"], "Completed", account_id, reason[:500], _now()))
            c.execute("INSERT INTO Parking_Verifications VALUES(?,?,?,?,?,?,?)",
                      (uuid.uuid4().hex, booking_id, "departure", method, account_id, reason[:500], _now()))
            c.execute("""INSERT OR IGNORE INTO InApp_Notifications
                       (notification_id,booking_id,recipient_type,user_id,event_type,title,message,created_at,dedupe_key)
                       VALUES(?,?,'customer',?,'booking_completed','Vehicle departure verified',?,?,?)""",
                      (f"IN-{uuid.uuid4().hex[:14].upper()}", booking_id, booking["user_id"],
                       f"Vehicle departure was verified for booking {booking_id} at slot {booking['slot_id']}. "
                       "The booking is completed and the parking slot is available.", _now(),
                       f"departure:customer:{booking_id}"))

    def hold_slot(self, slot_id: str, account_id: str, minutes: int = 10) -> str:
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("UPDATE Slot_Holds SET status='released' WHERE status='held' AND expires_at<=?", (_now(),))
            occ = c.execute("SELECT status FROM Parking_Slot_Observations WHERE slot_id=?", (slot_id,)).fetchone()
            slot = c.execute("SELECT active FROM Parking_Slots WHERE slot_id=?", (slot_id,)).fetchone()
            conflicting_booking = c.execute("SELECT 1 FROM Parking_Bookings WHERE slot_id=? AND status IN ('Reserved','Occupied') AND end_time>? LIMIT 1", (slot_id, _now())).fetchone()
            unreleased_expiry = c.execute(
                """SELECT 1 FROM Parking_Bookings b WHERE b.slot_id=? AND b.status='Expired'
                   AND NOT EXISTS (SELECT 1 FROM Parking_Slot_Observations o WHERE o.slot_id=b.slot_id
                     AND o.status='VACANT' AND o.confidence>=0.8 AND o.observed_at>=
                     CASE WHEN b.occupied=1 THEN b.updated_at ELSE b.end_time END) LIMIT 1""",
                (slot_id,),
            ).fetchone()
            hold = c.execute("SELECT 1 FROM Slot_Holds WHERE slot_id=? AND status='held' AND expires_at>? LIMIT 1", (slot_id, _now())).fetchone()
            if not slot or not slot[0] or (occ and occ[0] == "OCCUPIED") or conflicting_booking or unreleased_expiry or hold:
                raise ValueError("This slot is no longer available.")
            hid = uuid.uuid4().hex
            c.execute("INSERT INTO Slot_Holds VALUES(?,?,?,?,'held',?,NULL)",
                      (hid, slot_id, account_id, (now_local()+timedelta(minutes=minutes)).isoformat(), _now()))
            return hid

    def release_hold(self, hold_id: str) -> None:
        with self.connect() as c:
            c.execute("UPDATE Slot_Holds SET status='released' WHERE hold_id=? AND status='held'", (hold_id,))

    def active_hold_slots(self, exclude_account_id: str | None = None) -> set[str]:
        with self.connect() as c:
            c.execute("UPDATE Slot_Holds SET status='released' WHERE status='held' AND expires_at<=?", (_now(),))
            if exclude_account_id:
                rows = c.execute("SELECT DISTINCT slot_id FROM Slot_Holds WHERE status='held' AND expires_at>? AND account_id!=?",
                                 (_now(), exclude_account_id))
            else:
                rows = c.execute("SELECT DISTINCT slot_id FROM Slot_Holds WHERE status='held' AND expires_at>?", (_now(),))
            return {r[0] for r in rows}

    def link_booking_to_hold(self, hold_id: str, booking_id: str, account_id: str) -> None:
        with self.connect() as c:
            row = c.execute("SELECT * FROM Slot_Holds WHERE hold_id=? AND account_id=? AND status='held' AND expires_at>?",
                             (hold_id, account_id, _now())).fetchone()
            if not row:
                raise ValueError("Temporary slot reservation expired. Please select the slot again.")
            c.execute("UPDATE Slot_Holds SET status='confirmed',booking_id=? WHERE hold_id=?", (booking_id, hold_id))

    def record_emergency(self, account_id: str, user_id: int | None, description: str) -> str:
        if not description.strip():
            raise ValueError("Describe the emergency before sending an alert.")
        incident = uuid.uuid4().hex
        with self.connect() as c:
            c.execute("INSERT INTO Emergency_Incidents VALUES(?,?,?,?,'open',?,?,NULL)",
                      (incident, account_id, user_id, description.strip()[:1000], _now(), _now()))
        return incident

    def log_emergency_notification(self, incident_id: str, recipient: str, status: str,
                                   detail: str, provider_message_id: str | None = None) -> None:
        with self.connect() as c:
            c.execute("INSERT INTO Emergency_Notifications VALUES(?,?,?,?,?,?,?)",
                      (uuid.uuid4().hex, incident_id, recipient, status, provider_message_id, detail, _now()))

    def emergency_notification_history(self, incident_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM Emergency_Notifications"
        params: tuple[Any, ...] = ()
        if incident_id:
            query += " WHERE incident_id=?"; params = (incident_id,)
        query += " ORDER BY created_at DESC"
        with self.connect() as c:
            return [dict(r) for r in c.execute(query, params)]

    def cancel_user_booking(self, booking_id: str, user_id: int, reason: str) -> dict[str, Any]:
        if not reason.strip():
            raise ValueError("Enter a cancellation reason.")
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            booking = c.execute("""SELECT b.*,p.amount_minor,p.status payment_status
              FROM Parking_Bookings b LEFT JOIN Payments p USING(booking_id)
              WHERE b.booking_id=? AND b.user_id=?""", (booking_id, user_id)).fetchone()
            if (not booking or booking["status"] != "Reserved" or booking["occupied"] or
                    booking["start_time"] <= _now()):
                raise ValueError("Only your future, not-yet-occupied booking can be cancelled online.")
            c.execute("UPDATE Parking_Bookings SET status='Cancelled',updated_at=? WHERE booking_id=?",
                      (_now(), booking_id))
            c.execute("UPDATE Notification_Jobs SET status='cancelled' WHERE booking_id=? AND status IN ('queued','sending')",
                      (booking_id,))
            account = c.execute("SELECT account_id FROM Account_User_Links WHERE user_id=?", (user_id,)).fetchone()
            c.execute("INSERT INTO Booking_Status_History VALUES(?,?,?,?,?,?,?)",
                      (uuid.uuid4().hex, booking_id, "Reserved", "Cancelled", account[0] if account else None,
                       reason.strip()[:500], _now()))
            amount = int(booking["amount_minor"] or 0) if booking["payment_status"] == "succeeded" else 0
            if amount:
                amount += int(c.execute("SELECT COALESCE(SUM(amount_minor),0) FROM Booking_Extensions WHERE booking_id=? AND status='succeeded'",
                                         (booking_id,)).fetchone()[0])
            refund_id = None
            if amount:
                refund_id = "RF-" + uuid.uuid4().hex[:12].upper()
                c.execute("INSERT INTO Refunds VALUES(?,?,?,'simulated',?,?)",
                          (refund_id, booking_id, amount, reason.strip()[:500], _now()))
            return {"refund_id": refund_id, "amount_minor": amount}

    def incidents(self, user_id: int | None = None) -> list[dict[str, Any]]:
        query = """SELECT i.*,a.username,u.name AS customer_name,u.phone AS customer_phone
                   FROM Emergency_Incidents i
                   JOIN Auth_Accounts a USING(account_id)
                   LEFT JOIN Users u ON u.user_id=i.user_id"""
        args: tuple[Any, ...] = ()
        if user_id is not None:
            query += " WHERE i.user_id=?"; args = (user_id,)
        query += " ORDER BY i.created_at DESC"
        with self.connect() as c:
            return [dict(r) for r in c.execute(query, args)]

    def update_incident(self, incident_id: str, status: str, resolution: str) -> None:
        if status not in {"acknowledged", "resolved"}:
            raise ValueError("Invalid incident state.")
        with self.connect() as c:
            c.execute("UPDATE Emergency_Incidents SET status=?,resolution=?,updated_at=? WHERE incident_id=?",
                      (status, resolution.strip()[:1000], _now(), incident_id))


platform = PlatformFeatures()
