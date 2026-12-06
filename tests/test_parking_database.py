import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from modules.database import ParkingDatabase
from modules.notification_service import process_due_notification_jobs, run_booking_expiry_cycle
from utils.helpers import now_local, parse_datetime


class ParkingDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = ParkingDatabase(Path(self.temp_dir.name) / "test.db")
        self.database.save_slot_observations(
            {slot["slot_id"]: {"status": "VACANT", "confidence": 1.0}
             for slot in self.database.list_slots()},
            "test-validated-empty-layout",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def create_booking(self, start_offset: int = 5, end_offset: int = 65) -> str:
        now = now_local()
        return self.database.create_booking(
            "Test Driver",
            "+919876543210",
            "KL01AB1234",
            "Car",
            "PARK-001",
            now + timedelta(minutes=start_offset),
            now + timedelta(minutes=end_offset),
        )

    def test_booking_persists_and_overlapping_slot_is_rejected(self) -> None:
        booking_id = self.create_booking()
        self.assertEqual(self.database.booking(booking_id)["status"], "Reserved")
        with self.assertRaisesRegex(ValueError, "already booked"):
            self.database.create_booking(
                "Another Driver",
                "+919876543211",
                "KL02CD5678",
                "Car",
                "PARK-001",
                now_local() + timedelta(minutes=10),
                now_local() + timedelta(minutes=20),
            )

    def test_legacy_parking_alert_schema_adds_status_without_losing_records(self) -> None:
        booking_id = self.create_booking()
        with self.database.connect() as connection:
            connection.execute("DROP TABLE Parking_Alerts")
            connection.execute(
                """CREATE TABLE Parking_Alerts (
                   alert_id INTEGER PRIMARY KEY,
                   booking_id TEXT NOT NULL UNIQUE REFERENCES Parking_Bookings(booking_id),
                   message TEXT NOT NULL, created_at TEXT NOT NULL,
                   vehicle_detected INTEGER NOT NULL DEFAULT 0)"""
            )
            connection.execute(
                "INSERT INTO Parking_Alerts (booking_id,message,created_at,vehicle_detected) VALUES(?,?,?,1)",
                (booking_id, "Legacy overstay", now_local().isoformat()),
            )
        migrated = ParkingDatabase(self.database.path)
        alert = migrated.list_alerts()[0]
        self.assertEqual(alert["status"], "New")
        self.assertEqual(alert["message"], "Legacy overstay")
        self.assertEqual(migrated.booking(booking_id)["status"], "Reserved")
        self.assertEqual(migrated.payment_history(), [])

    def test_incompatible_vehicle_is_rejected(self) -> None:
        with self.database.connect() as connection:
            connection.execute(
                "UPDATE Parking_Slots SET compatible_vehicle_type='Bus' WHERE slot_id='PARK-007'"
            )
        with self.assertRaisesRegex(ValueError, "is for Bus"):
            self.database.create_booking(
                "Test Driver",
                "+919876543210",
                "KL01AB1234",
                "Car",
                "PARK-007",
                now_local() + timedelta(minutes=5),
                now_local() + timedelta(minutes=65),
            )

    def test_expiry_creates_one_alert_and_updates_status(self) -> None:
        booking_id = self.create_booking(start_offset=1, end_offset=2)
        end = now_local() + timedelta(minutes=3)
        expired = self.database.expire_bookings(end)
        self.assertEqual([item["booking_id"] for item in expired], [booking_id])
        self.assertEqual(self.database.booking(booking_id)["status"], "Expired")
        self.assertEqual(len(self.database.list_alerts()), 1)
        self.assertEqual(self.database.expire_bookings(end), [])
        self.assertEqual(len(self.database.list_alerts()), 1)
        booking = self.database.booking(booking_id)
        user_notices = self.database.in_app_notifications(booking["user_id"])
        self.assertEqual(sum(row["event_type"] == "booking_expired" for row in user_notices), 1)
        expiry_notice = next(row for row in user_notices if row["event_type"] == "booking_expired")
        self.assertEqual(expiry_notice["message"], "Your parking time has expired. Please remove your vehicle from the parking slot.")
        # A second DB handle represents an app restart; notification remains durable.
        restarted = ParkingDatabase(self.database.path)
        self.assertEqual(len(restarted.in_app_notifications(booking["user_id"])), 1)

    def test_simultaneous_expiries_each_create_one_customer_notice(self) -> None:
        first = self.create_booking(start_offset=1, end_offset=2)
        second = self.database.create_booking(
            "Second Driver", "+919876543211", "KL02CD5678", "Car", "PARK-002",
            now_local() + timedelta(minutes=1), now_local() + timedelta(minutes=2),
        )
        due = now_local() + timedelta(minutes=3)
        self.assertEqual(len(self.database.expire_bookings(due)), 2)
        self.assertEqual(len(self.database.expire_bookings(due)), 0)
        first_user = self.database.booking(first)["user_id"]
        second_user = self.database.booking(second)["user_id"]
        self.assertEqual(len(self.database.in_app_notifications(first_user)), 1)
        self.assertEqual(len(self.database.in_app_notifications(second_user)), 1)

    def test_starting_and_expiry_milestone_notifications_are_persistent_and_deduplicated(self) -> None:
        now = now_local()
        booking_id = self.database.create_booking(
            "Reminder Driver", "+919876543212", "KL03EF5678", "Car", "PARK-003",
            now + timedelta(minutes=1), now + timedelta(minutes=21),
        )
        booking = self.database.booking(booking_id)
        self.database.expire_bookings(now)
        self.database.expire_bookings(now)
        start_events = [row for row in self.database.in_app_notifications(booking["user_id"])
                        if row["event_type"] == "booking_starting_soon"]
        self.assertEqual(len(start_events), 1)
        self.database.expire_bookings(now + timedelta(minutes=6))
        self.database.expire_bookings(now + timedelta(minutes=6))
        self.database.expire_bookings(now + timedelta(minutes=16))
        self.database.expire_bookings(now + timedelta(minutes=16))
        notices = self.database.in_app_notifications(booking["user_id"])
        warning_15 = [row for row in notices if row["event_type"] == "booking_expiring_15m"]
        warning_5 = [row for row in notices if row["event_type"] == "booking_expiring_5m"]
        self.assertEqual(len(warning_15), 1)
        self.assertEqual(len(warning_5), 1)
        self.assertIn("Your parking booking will expire in 15 minutes", warning_15[0]["message"])
        self.assertIn("will expire in 5 minutes", warning_5[0]["message"])

    def test_expired_slot_release_requires_post_expiry_vacancy_observation(self) -> None:
        booking_id = self.create_booking(start_offset=1, end_offset=2)
        booking = self.database.booking(booking_id)
        expiry = parse_datetime(booking["end_time"])
        with self.database.connect() as connection:
            connection.execute(
                "UPDATE Parking_Slot_Observations SET observed_at=? WHERE slot_id=?",
                ((expiry + timedelta(seconds=1)).isoformat(), booking["slot_id"]),
            )
        self.database.expire_bookings(expiry + timedelta(seconds=2))
        notices = self.database.in_app_notifications(booking["user_id"])
        expiry_notice = next(row for row in notices if row["event_type"] == "booking_expired")
        self.assertEqual(expiry_notice["message"], "Your parking time has expired. Please remove your vehicle from the parking slot.")

    def test_expiry_cycle_runs_expiry_and_notifications_together(self) -> None:
        booking_id = self.create_booking(start_offset=1, end_offset=2)
        booking = self.database.booking(booking_id)
        expiry = parse_datetime(booking["end_time"])
        result = run_booking_expiry_cycle(self.database, expiry + timedelta(seconds=1))
        self.assertEqual([row["booking_id"] for row in result["expired"]], [booking_id])
        self.assertEqual(self.database.booking(booking_id)["status"], "Expired")
        self.assertTrue(any(row["event_type"] == "booking_expired"
                            for row in self.database.in_app_notifications(booking["user_id"])))

    def test_expired_opt_in_reminder_is_claimed_and_persisted_once(self) -> None:
        start = now_local() + timedelta(seconds=1)
        booking_id = self.database.create_booking(
            "Opt-in Driver", "+919876543219", "KL09EE1234", "Car", "PARK-001",
            start, start + timedelta(seconds=3),
        )
        self.database.complete_demo_payment(
            booking_id, 1000, True, phone_confirmed=True, notification_channel="sms",
        )
        end = start + timedelta(seconds=3)
        self.database.expire_bookings(end + timedelta(seconds=1))
        with self.database.connect() as connection:
            connection.execute(
                "UPDATE Notification_Jobs SET scheduled_at=? WHERE booking_id=? AND offset_minutes=0",
                ((now_local() - timedelta(seconds=1)).isoformat(), booking_id),
            )
        first = process_due_notification_jobs(self.database)
        self.assertEqual(first[0]["status"], "simulated")
        self.assertEqual(process_due_notification_jobs(self.database), [])
        attempts = self.database.notification_attempts()
        self.assertEqual(len(attempts), 1)
        self.assertIn("expired", attempts[0]["message"].casefold())

    def test_cancel_frees_slot_for_a_new_booking(self) -> None:
        booking_id = self.create_booking()
        self.database.cancel_booking(booking_id)
        next_booking = self.create_booking()
        self.assertNotEqual(booking_id, next_booking)

    def test_wrong_parking_event_stores_location_and_deduplicates_continuous_violation(self) -> None:
        violation = {
            "track_id": 25, "vehicle_type": "Car", "confidence": .91,
            "box": [100, 120, 180, 220], "slot_id": None,
            "validation": "Wrongly Parked", "reason_code": "OUTSIDE_SLOT",
        }
        self.database.save_detection_events("camera-source-1", [violation])
        self.database.save_detection_events("camera-source-1", [violation])
        events = self.database.detection_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["location_json"], "[100, 120, 180, 220]")
        self.assertEqual(events[0]["reason_code"], "OUTSIDE_SLOT")

    def test_demo_payment_issues_one_time_access_qr_and_checks_in_once(self) -> None:
        booking_id = self.create_booking()
        token = self.database.complete_demo_payment(
            booking_id, 2000, True, phone_confirmed=True, notification_channel="sms"
        )
        self.assertTrue(token)
        now = now_local() + timedelta(minutes=10)
        booking = self.database.checkin_access_token(token, now=now)
        self.assertEqual(booking["booking_id"], booking_id)
        self.assertEqual(self.database.booking(booking_id)["status"], "Occupied")
        with self.assertRaisesRegex(ValueError, "invalid|already used"):
            self.database.checkin_access_token(token, now=now)

    def test_failed_demo_payment_cancels_booking_without_access_token(self) -> None:
        booking_id = self.create_booking()
        token = self.database.complete_demo_payment(booking_id, 2000, False)
        self.assertIsNone(token)
        self.assertEqual(self.database.booking(booking_id)["status"], "Cancelled")
        self.assertEqual(self.database.payment_for_booking(booking_id)["status"], "failed")

    def test_reminder_jobs_are_scheduled_only_after_opt_in_and_claimed_once(self) -> None:
        booking_id = self.create_booking()
        token = self.database.complete_demo_payment(
            booking_id, 2000, True, phone_confirmed=True, notification_channel="sms"
        )
        self.assertTrue(token)
        jobs = self.database.notification_jobs()
        from config import REMINDER_OFFSETS_MINUTES
        self.assertEqual(len(jobs), len(REMINDER_OFFSETS_MINUTES))
        due = datetime.fromisoformat(self.database.booking(booking_id)["end_time"]) - timedelta(
            minutes=max(REMINDER_OFFSETS_MINUTES)
        ) + timedelta(seconds=1)
        claimed = self.database.due_notification_jobs(due)
        self.assertEqual(len(claimed), 1)
        self.assertEqual(self.database.due_notification_jobs(due), [])
        self.database.finish_notification_job(claimed[0]["job_id"], "simulated")
        self.assertEqual(
            next(job for job in self.database.notification_jobs() if job["job_id"] == claimed[0]["job_id"])["status"],
            "simulated",
        )

    def test_renewal_moves_pending_reminder_times(self) -> None:
        booking_id = self.create_booking()
        self.database.complete_demo_payment(
            booking_id, 2000, True, phone_confirmed=True, notification_channel="sms"
        )
        new_end = now_local() + timedelta(minutes=125)
        self.database.renew_booking(booking_id, new_end)
        jobs = self.database.notification_jobs()
        from config import REMINDER_OFFSETS_MINUTES
        self.assertEqual(len(jobs), len(REMINDER_OFFSETS_MINUTES))
        self.assertTrue(all(job["status"] == "queued" for job in jobs))
        self.assertTrue(all(job["scheduled_at"] != "" for job in jobs))




    def test_auto_assignment_skips_recent_camera_occupied_slot(self) -> None:
        self.database.save_slot_observations({"PARK-001": "OCCUPIED"}, "test-live-camera")
        now = now_local()
        booking_id = self.database.create_booking(
            "Auto Driver", "+919876543212", "KL03EF9876", "Car", None,
            now + timedelta(minutes=5), now + timedelta(minutes=65),
        )
        self.assertNotEqual(self.database.booking(booking_id)["slot_id"], "PARK-001")

    def test_duplicate_active_vehicle_booking_is_rejected(self) -> None:
        self.create_booking()
        with self.assertRaisesRegex(ValueError, "active parking booking"):
            self.database.create_booking(
                "Test Driver", "+919876543210", "KL01AB1234", "Car", None,
                now_local() + timedelta(minutes=10), now_local() + timedelta(minutes=70),
            )

    def test_extension_success_is_idempotent_and_updates_expiry(self) -> None:
        booking_id = self.create_booking()
        self.database.complete_demo_payment(booking_id, 1000, True)
        before = self.database.booking(booking_id)["end_time"]
        result = self.database.complete_extension_payment(
            booking_id, 60, 1000, True, "UPI", "test-extension-once"
        )
        self.assertEqual(result["status"], "succeeded")
        after = self.database.booking(booking_id)["end_time"]
        self.assertNotEqual(after, before)
        from utils.helpers import parse_datetime
        self.assertEqual(self.database.expire_bookings(parse_datetime(before) + timedelta(seconds=1)), [])
        self.assertEqual(self.database.booking(booking_id)["status"], "Reserved")
        notices = self.database.in_app_notifications(self.database.booking(booking_id)["user_id"])
        self.assertTrue(any(row["event_type"] == "booking_extended" for row in notices))
        with self.assertRaisesRegex(ValueError, "already submitted"):
            self.database.complete_extension_payment(
                booking_id, 60, 1000, True, "UPI", "test-extension-once"
            )
        self.assertEqual(len(self.database.extension_history(booking_id)), 1)

    def test_failed_extension_does_not_change_expiry(self) -> None:
        booking_id = self.create_booking()
        before = self.database.booking(booking_id)["end_time"]
        result = self.database.complete_extension_payment(
                booking_id, 60, 2000, False, "Cash", "test-extension-failed"
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.database.booking(booking_id)["end_time"], before)

    def test_demo_payment_records_method(self) -> None:
        booking_id = self.create_booking()
        self.database.complete_demo_payment(booking_id, 2000, True, payment_method="Cash")
        self.assertEqual(self.database.payment_for_booking(booking_id)["payment_method"], "Cash")



    def test_no_auto_assignment_when_every_compatible_slot_is_camera_occupied(self) -> None:
        car_slots = [row["slot_id"] for row in self.database.list_slots()
                     if row["compatible_vehicle_type"] in {"Car", "Any"}]
        self.database.save_slot_observations({slot: "OCCUPIED" for slot in car_slots}, "test-live-camera")
        now = now_local()
        with self.assertRaisesRegex(ValueError, "No empty compatible slot"):
            self.database.create_booking(
                "Full Lot", "+919876543213", "KL04GH1234", "Car", None,
                now + timedelta(minutes=5), now + timedelta(minutes=65),
            )

    def test_concurrent_auto_assignments_receive_distinct_slots(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        now = now_local()
        def reserve(suffix: int) -> str:
            booking_id = self.database.create_booking(
                f"Concurrent {suffix}", f"+9198765432{suffix:02d}", f"KL05AA{suffix:04d}",
                "Car", None, now + timedelta(minutes=5), now + timedelta(minutes=65),
            )
            return self.database.booking(booking_id)["slot_id"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            assigned = list(pool.map(reserve, (14, 15)))
        self.assertEqual(len(set(assigned)), 2)

    def test_extension_is_rejected_if_next_booking_needs_same_slot(self) -> None:
        first = self.create_booking(start_offset=5, end_offset=65)
        self.database.complete_demo_payment(first, 1000, True)
        now = now_local()
        self.database.create_booking(
            "Next Driver", "+919876543216", "KL06BB1234", "Car", "PARK-001",
            now + timedelta(minutes=75), now + timedelta(minutes=135),
        )
        before = self.database.booking(first)["end_time"]
        with self.assertRaisesRegex(ValueError, "reserved by another vehicle"):
            self.database.complete_extension_payment(
                first, 60, 1000, True, "UPI", "conflicting-extension"
            )
        self.assertEqual(self.database.booking(first)["end_time"], before)

    def test_optional_email_is_saved(self) -> None:
        now = now_local()
        booking = self.database.create_booking(
            "Email Driver", "+919876543217", "KL07CC1234", "Car", None,
            now + timedelta(minutes=5), now + timedelta(minutes=65), email="driver@example.com",
        )
        customer = next(row for row in self.database.customer_records()
                        if row["phone"] == "+919876543217")
        self.assertEqual(customer["email"], "driver@example.com")
        self.assertEqual(self.database.booking(booking)["email"], "driver@example.com")



    def test_expired_but_occupied_slot_stays_unavailable_until_cleared(self) -> None:
        booking_id = self.create_booking(start_offset=1, end_offset=2)
        self.database.set_occupied(booking_id, True)
        self.database.expire_bookings(now_local() + timedelta(minutes=3))
        now = now_local()
        with self.assertRaisesRegex(ValueError, "already booked"):
            self.database.create_booking(
                "Waiting Driver", "+919876543218", "KL08DD1234", "Car", "PARK-001",
                now + timedelta(minutes=5), now + timedelta(minutes=65),
            )


    def test_payment_history_includes_booking_and_extension_transactions(self) -> None:
        booking_id = self.create_booking()
        self.database.complete_demo_payment(booking_id, 1000, True, payment_method="Debit Card")
        self.database.complete_extension_payment(
            booking_id, 30, 1000, True, "Cash", "history-extension",
        )
        rows = self.database.payment_history()
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["transaction_type"] for row in rows}, {"booking", "extension"})
        self.assertTrue(all(row["transaction_id"].startswith(("PAY-",)) for row in rows))
    def test_statistics_reports_today_and_demo_revenue(self) -> None:
        booking_id = self.create_booking()
        self.database.complete_demo_payment(booking_id, 2000, True, payment_method="UPI")
        stats = self.database.statistics()
        self.assertGreaterEqual(stats["today_bookings"], 1)
        self.assertGreaterEqual(stats["demo_revenue_minor"], 2000)
if __name__ == "__main__":
    unittest.main()

