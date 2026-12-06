"""Secure, local-only reset of the existing ParkAI admin password.

Run from PowerShell at the project root with:
    .\venv\Scripts\python.exe .\scripts\reset_admin_password.py

The utility resolves the same DATABASE_PATH as the Streamlit application. It
never creates an account and only updates password_hash and salt for the single
enabled Auth_Accounts row whose role is admin and username is "admin".
"""

from __future__ import annotations

import getpass
import hmac
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATABASE_PATH  # noqa: E402
from modules.auth_passwords import hash_password, verify_password  # noqa: E402


ADMIN_USERNAME = "admin"
MIN_PASSWORD_LENGTH = 14
MAX_PASSWORD_LENGTH = 128


def _validate_password(password: str, confirmation: str) -> None:
    if not hmac.compare_digest(password, confirmation):
        raise ValueError("The passwords do not match.")
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ValueError(f"Use a password between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters.")
    categories = (
        any(ch.islower() for ch in password),
        any(ch.isupper() for ch in password),
        any(ch.isdigit() for ch in password),
        any(not ch.isalnum() for ch in password),
    )
    if not all(categories):
        raise ValueError("Use at least one lowercase letter, uppercase letter, number, and symbol.")


def _table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )]
    return {name: int(conn.execute(f' SELECT COUNT(*) FROM "{name}"').fetchone()[0]) for name in tables}


def reset_admin_password(database_path: Path | str, password: str, backup_dir: Path | None = None) -> Path:
    """Back up and update only the existing enabled admin row; return backup path."""
    db_path = Path(database_path).expanduser().resolve()
    if not db_path.is_file():
        raise ValueError(f"Database not found: {db_path}")
    backup_root = backup_dir or (db_path.parent / "backups")
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = backup_root / f"{db_path.stem}_before_admin_password_reset_{stamp}.sqlite3"

    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
        if integrity != "ok":
            raise ValueError("Database integrity check failed; password was not changed.")
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='Auth_Accounts'").fetchone():
            raise ValueError("Auth_Accounts table is missing; password was not changed.")
        admin_rows = conn.execute(
            "SELECT account_id,username,role,enabled FROM Auth_Accounts WHERE username=? COLLATE NOCASE AND role='admin'",
            (ADMIN_USERNAME,),
        ).fetchall()
        if len(admin_rows) != 1 or admin_rows[0]["enabled"] != 1:
            raise ValueError("Expected exactly one enabled existing admin account named 'admin'; password was not changed.")

        # SQLite's backup API includes committed WAL content and produces a
        # consistent snapshot without copying or exposing credential values.
        backup_conn = sqlite3.connect(backup_path)
        try:
            conn.backup(backup_conn)
        finally:
            backup_conn.close()

        before_counts = _table_counts(conn)
        account_id = admin_rows[0]["account_id"]
        digest, salt_hex = hash_password(password)
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute(
            "SELECT account_id,username,role,enabled FROM Auth_Accounts WHERE account_id=?",
            (account_id,),
        ).fetchone()
        if not current or current["username"].casefold() != ADMIN_USERNAME or current["role"] != "admin" or current["enabled"] != 1:
            raise ValueError("Admin account changed during reset; password was not changed.")
        cursor = conn.execute(
            "UPDATE Auth_Accounts SET password_hash=?,salt=? WHERE account_id=? AND username=? COLLATE NOCASE AND role='admin' AND enabled=1",
            (digest, salt_hex, account_id, ADMIN_USERNAME),
        )
        if cursor.rowcount != 1:
            raise ValueError("Admin password update did not affect exactly one account.")

        stored = conn.execute(
            "SELECT password_hash,salt,account_id,username,role,enabled FROM Auth_Accounts WHERE account_id=?",
            (account_id,),
        ).fetchone()
        if not stored or not verify_password(password, stored["salt"], stored["password_hash"]):
            raise ValueError("New password verification failed; transaction rolled back.")
        if verify_password(password + "wrong", stored["salt"], stored["password_hash"]):
            raise ValueError("Incorrect-password rejection check failed; transaction rolled back.")
        if (stored["username"].casefold(), stored["role"], stored["enabled"]) != (ADMIN_USERNAME, "admin", 1):
            raise ValueError("Admin identity changed during reset; transaction rolled back.")
        if _table_counts(conn) != before_counts:
            raise ValueError("Database table counts changed unexpectedly; transaction rolled back.")
        conn.commit()

        # Re-read after commit with the same verifier used by application login.
        verified = conn.execute(
            "SELECT password_hash,salt FROM Auth_Accounts WHERE account_id=?",
            (account_id,),
        ).fetchone()
        if not verified or not verify_password(password, verified["salt"], verified["password_hash"]):
            raise RuntimeError("Post-commit password verification failed. Restore from the backup before login.")
        if verify_password(password + "wrong", verified["salt"], verified["password_hash"]):
            raise RuntimeError("Post-commit incorrect-password rejection failed.")
        return backup_path
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        # A backup can remain for audit if the reset is aborted.
        raise
    finally:
        conn.close()


def main() -> int:
    db_path = Path(DATABASE_PATH).resolve()
    print(f"ParkAI database target: {db_path}")
    if input("To continue, type RESET ADMIN PASSWORD: ").strip() != "RESET ADMIN PASSWORD":
        print("Cancelled. No changes made.")
        return 1
    password = getpass.getpass("New admin password (input hidden): ")
    confirmation = getpass.getpass("Confirm new admin password (input hidden): ")
    try:
        _validate_password(password, confirmation)
        backup_path = reset_admin_password(db_path, password)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Reset failed: {exc}")
        return 1
    finally:
        password = ""
        confirmation = ""
    print("Admin password reset and verified. The existing admin account was preserved.")
    print(f"Database backup: {backup_path}")
    print("Use username 'admin' and the new password on the Admin Login tab.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
