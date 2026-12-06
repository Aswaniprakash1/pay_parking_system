import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from modules.database import ParkingDatabase
from modules.platform_features import PlatformFeatures, dashboard_for_role, pages_for_role
from utils.helpers import now_local


class PlatformFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "platform.db"
        self.db = ParkingDatabase(self.path)
        self.features = PlatformFeatures(self.path, session_secret="test-session-secret-that-is-long-enough")
        self.db.save_slot_observations(
            {row["slot_id"]: {"status": "VACANT", "confidence": 1.0}
             for row in self.db.list_slots()}, "platform-tests-vacant")

    def tearDown(self):
        self.temp.cleanup()

    def test_tariff_boundary_prices_and_unconfigured_long_duration(self):
        self.assertEqual(self.features.quote(5)["amount_minor"], 5000)
        self.assertEqual(self.features.quote(60)["amount_minor"], 5000)
        self.assertEqual(self.features.quote(61)["amount_minor"], 10000)
        self.assertEqual(self.features.quote(90)["amount_minor"], 10000)
        with self.assertRaisesRegex(ValueError, "No single active tariff"):
            self.features.quote(91)
        self.features.save_slab(None, 91, None, 15000)
        self.assertEqual(self.features.quote(91)["amount_minor"], 15000)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.features.save_slab(None, 90, None, 20000)

    def test_password_hashing_registration_and_no_unverified_legacy_link(self):
        account = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        self.assertEqual(account["role"], "user")
        self.assertEqual(self.features.authenticate("driver1", "StrongPass123!")["account_id"], account["account_id"])
        self.assertIsNone(self.features.authenticate("driver1", "wrong password"))
        with self.assertRaisesRegex(ValueError, "already has parking records"):
            self.features.register("legacy", "StrongPass123!", "9876543210", "Someone else")

    def test_role_login_rejects_wrong_role_and_routes_to_separate_dashboards(self):
        user = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        with self.features.connect() as connection:
            admin = self.features._create_account(
                connection, "parkadmin", "AdminPass123!", "9876543211", "admin"
            )

        self.assertEqual(
            self.features.authenticate_for_role("driver1", "StrongPass123!", "user")["account_id"],
            user["account_id"],
        )
        self.assertIsNone(self.features.authenticate_for_role("parkadmin", "AdminPass123!", "user"))
        self.assertEqual(
            self.features.authenticate_for_role("parkadmin", "AdminPass123!", "admin")["account_id"],
            admin["account_id"],
        )
        self.assertIsNone(self.features.authenticate_for_role("driver1", "StrongPass123!", "admin"))
        self.assertEqual(dashboard_for_role("user"), "User Dashboard")
        self.assertEqual(dashboard_for_role("admin"), "Admin Dashboard")
        self.assertNotIn("Admin Dashboard", pages_for_role("user"))
        self.assertNotIn("Vehicle Detection", pages_for_role("user"))
        self.assertIn("Admin Dashboard", pages_for_role("admin"))
        with self.assertRaisesRegex(ValueError, "Invalid account role"):
            pages_for_role("guest")

    def test_admin_navigation_has_only_the_three_requested_sections(self):
        self.assertEqual(
            pages_for_role("admin"),
            ("Admin Dashboard", "Live Webcam Monitoring", "Emergency Alerts"),
        )
        self.assertEqual(
            pages_for_role("user"),
            ("User Dashboard", "Parking Booking", "Booking History", "Demo Payments",
             "My Notifications", "Emergency Alert", "My Profile"),
        )

    def test_parking_alert_status_is_migrated_and_admin_managed(self):
        user = self.features.register("alert-user", "StrongPass123!", "9876543210", "Driver")
        start = now_local() + timedelta(minutes=5)
        booking_id = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), account_user_id=user["user_id"],
        )
        with self.db.connect() as connection:
            connection.execute(
                "INSERT INTO Parking_Alerts (booking_id,message,created_at,vehicle_detected) "
                "VALUES(?,?,?,1)",
                (booking_id, "Overstay test", now_local().isoformat()),
            )
            alert_id = connection.execute(
                "SELECT alert_id FROM Parking_Alerts WHERE booking_id=?", (booking_id,)
            ).fetchone()[0]
            admin = self.features._create_account(
                connection, "alert-admin", "AdminPass123!", "9876543211", "admin"
            )
        self.assertEqual(self.db.list_alerts()[0]["status"], "New")
        with self.assertRaises(PermissionError):
            self.db.update_parking_alert_status(alert_id, user["account_id"], "Acknowledged")
        self.db.update_parking_alert_status(alert_id, admin["account_id"], "Acknowledged")
        self.assertEqual(self.db.list_alerts()[0]["status"], "Acknowledged")
        self.db.update_parking_alert_status(
            alert_id, admin["account_id"], "Resolved", "Vehicle departure verified by admin."
        )
        final = self.db.list_alerts()[0]
        self.assertEqual(final["status"], "Resolved")
        self.assertEqual(final["resolution"], "Vehicle departure verified by admin.")
        with self.assertRaisesRegex(ValueError, "resolution note"):
            self.db.update_parking_alert_status(alert_id, admin["account_id"], "Resolved")

    def test_camera_alert_can_be_acknowledged_and_resolved_by_admin(self):
        self.db.save_detection_events("ack-test", [{
            "track_id": 1, "vehicle_type": "Car", "confidence": 0.91,
            "slot_id": "PARK-001", "validation": "Wrongly Parked", "reason_code": "OUTSIDE_SLOT",
        }])
        with self.features.connect() as connection:
            admin = self.features._create_account(
                connection, "camera-admin", "AdminPass123!", "9876543211", "admin"
            )
            user = self.features._create_account(
                connection, "camera-user", "UserPass123!", "9876543212", "user"
            )
        event_id = self.db.detection_events()[0]["event_id"]
        with self.assertRaises(PermissionError):
            self.db.acknowledge_detection_event(event_id, user["account_id"])
        self.db.acknowledge_detection_event(event_id, admin["account_id"])
        self.assertEqual(self.db.detection_events()[0]["review_status"], "acknowledged")
        self.assertEqual(len(self.db.detection_events(open_only=True)), 1)
        self.db.resolve_detection_event(event_id, "confirmed", "Camera review confirmed.")
        self.assertEqual(self.db.detection_events()[0]["review_status"], "resolved")


    def test_admin_emergency_alert_includes_linked_customer_details(self):
        user = self.features.register("emergency-driver", "StrongPass123!", "9876543210", "Driver")
        incident_id = self.features.record_emergency(
            user["account_id"], user["user_id"], "Vehicle breakdown near entry gate"
        )
        incident = self.features.incidents()[0]
        self.assertEqual(incident["incident_id"], incident_id)
        self.assertEqual(incident["customer_name"], "Driver")
        self.assertEqual(incident["customer_phone"], "9876543210")

    def test_admin_repairs_unlinked_login_and_restores_legacy_booking_and_payment_history(self):
        account = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        start = now_local() + timedelta(minutes=5)
        booking_id = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), account_user_id=account["user_id"])
        self.db.complete_demo_payment(booking_id, 5000, True)
        with self.features.connect() as connection:
            connection.execute("DELETE FROM Account_User_Links WHERE account_id=?", (account["account_id"],))
            admin = self.features._create_account(connection, "admin1", "AdminPass123!", "9876543211", "admin")
        self.assertIsNone(self.features.account(account["account_id"])["user_id"])
        self.assertEqual(self.features.user_bookings(account["user_id"])[0]["booking_id"], booking_id)
        linked_user_id = self.features.link_existing_user_account(account["account_id"], admin["account_id"])
        self.assertEqual(linked_user_id, account["user_id"])
        self.assertEqual(self.features.account(account["account_id"])["user_id"], account["user_id"])
        self.assertEqual(self.features.user_bookings(linked_user_id)[0]["booking_id"], booking_id)
        payment = self.db.payment_history(user_id=linked_user_id)[0]
        self.assertEqual(payment["booking_id"], booking_id)
        self.assertEqual(payment["status"], "succeeded")
        with self.features.connect() as connection:
            audit = connection.execute("SELECT * FROM Account_Link_History WHERE account_id=?", (account["account_id"],)).fetchone()
        self.assertIsNotNone(audit)

    def test_non_admin_cannot_repair_account_link(self):
        first = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        second = self.features.register("driver2", "StrongPass456!", "9876543211", "Second Driver")
        with self.features.connect() as connection:
            connection.execute("DELETE FROM Account_User_Links WHERE account_id=?", (first["account_id"],))
        with self.assertRaisesRegex(ValueError, "Only an enabled administrator"):
            self.features.link_existing_user_account(first["account_id"], second["account_id"])

    def test_admin_review_finds_unlinked_bookings_and_notification_backfill_is_idempotent(self):
        user = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        start = now_local() + timedelta(minutes=5)
        linked_booking = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), account_user_id=user["user_id"])
        self.db.complete_demo_payment(linked_booking, 5000, True)
        self.db.register_user_vehicle("Legacy Driver", "9876543212", "KL02CD5678", "Car")
        unlinked_booking = self.db.create_booking(
            "Legacy Driver", "9876543212", "KL02CD5678", "Car", "PARK-002", start,
            start + timedelta(minutes=60))
        self.db.complete_demo_payment(unlinked_booking, 5000, True)
        with self.features.connect() as connection:
            admin = self.features._create_account(
                connection, "admin1", "AdminPass123!", "9876543211", "admin"
            )
        review = self.features.booking_account_link_review(admin["account_id"])
        self.assertEqual({row["booking_id"] for row in review}, {linked_booking, unlinked_booking})
        legacy_review = next(row for row in review if row["booking_id"] == unlinked_booking)
        self.assertEqual(legacy_review["payment_status"], "succeeded")
        self.assertEqual(legacy_review["link_review_status"], "Needs administrator review")
        with self.db.connect() as connection:
            connection.execute("DELETE FROM InApp_Notifications WHERE booking_id=?", (unlinked_booking,))
        self.assertEqual(self.db.backfill_successful_payment_notifications(admin["account_id"]), 2)
        self.assertEqual(self.db.backfill_successful_payment_notifications(admin["account_id"]), 0)
        notices = [row for row in self.db.in_app_notifications(2) if row["booking_id"] == unlinked_booking]
        self.assertEqual(len(notices), 2)
        required = [
            unlinked_booking, "PARK-002", "KL02CD5678", "60 minutes", "Transaction ID:",
            self.db.payment_for_booking(unlinked_booking)["payment_id"], "Booking date/time:",
        ]
        for value in required:
            self.assertTrue(all(value in row["message"] for row in notices), value)
        with self.assertRaisesRegex(ValueError, "Only an enabled administrator"):
            self.features.booking_account_link_review(user["account_id"])

    def test_admin_confirms_one_legacy_booking_and_propagates_ownership_atomically(self):
        target = self.features.register("targetuser", "StrongPass123!", "9876543210", "Target User")
        start = now_local() + timedelta(minutes=5)
        legacy_user_id, _ = self.db.register_user_vehicle(
            "Legacy Customer", "9876543212", "KL02CD5678", "Car")
        unrelated = self.features.register("otheruser", "StrongPass456!", "9876543213", "Unrelated User")
        legacy_booking = self.db.create_booking(
            "Legacy Customer", "9876543212", "KL02CD5678", "Car", "PARK-002", start,
            start + timedelta(minutes=60))
        self.db.complete_demo_payment(legacy_booking, 5000, True)
        delivery_id = self.db.claim_booking_notification(
            legacy_booking, "customer", "+919876543212", "Legacy booking payment confirmation."
        )
        self.assertTrue(delivery_id)
        self.db.finish_booking_notification(delivery_id, "simulated", error="Local demo mode")
        with self.features.connect() as connection:
            admin = self.features._create_account(connection, "admin1", "AdminPass123!", "9876543211", "admin")
        with self.db.connect() as connection:
            before_booking_count = connection.execute("SELECT COUNT(*) FROM Parking_Bookings").fetchone()[0]
        before_payments = self.db.payment_history()
        review = self.features.booking_account_link_review(admin["account_id"])
        self.assertEqual(len(review), before_booking_count)
        self.assertEqual(len(review), 1)
        item = review[0]
        self.assertEqual(item["booking_id"], legacy_booking)
        self.assertEqual(item["name"], "Legacy Customer")
        self.assertEqual(item["phone"], "9876543212")
        self.assertEqual(item["registration_number"], "KL02CD5678")
        self.assertEqual(item["payment_status"], "succeeded")
        self.assertEqual(item["payment_id"], self.db.payment_for_booking(legacy_booking)["payment_id"])
        self.assertEqual(item["amount_minor"], 5000)
        with self.assertRaisesRegex(ValueError, "Only an enabled administrator"):
            self.features.confirm_booking_ownership_link(
                legacy_booking, target["account_id"], target["account_id"], "Verified", True)
        with self.assertRaisesRegex(ValueError, "Confirm the ownership"):
            self.features.confirm_booking_ownership_link(
                legacy_booking, target["account_id"], admin["account_id"], "Verified", False)

        result = self.features.confirm_booking_ownership_link(
            legacy_booking, target["account_id"], admin["account_id"],
            "Verified with customer-provided original phone and vehicle registration.", True)
        self.assertEqual(result["user_id"], target["user_id"])
        self.assertEqual(result["notifications_reassigned"], 2)
        with self.db.connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM Parking_Bookings").fetchone()[0], before_booking_count)
        after_payments = self.db.payment_history()
        self.assertEqual([row["transaction_id"] for row in after_payments],
                         [row["transaction_id"] for row in before_payments])
        self.assertEqual(after_payments[0]["amount_minor"], before_payments[0]["amount_minor"])
        self.assertEqual(after_payments[0]["status"], before_payments[0]["status"])
        self.assertEqual(self.db.booking(legacy_booking)["original_user_id"], 2)
        self.assertEqual(self.db.booking(legacy_booking)["user_id"], target["user_id"])
        self.assertEqual(self.features.user_bookings(target["user_id"])[0]["booking_id"], legacy_booking)
        self.assertEqual(self.db.payment_history(target["user_id"])[0]["transaction_id"],
                         self.db.payment_for_booking(legacy_booking)["payment_id"])
        notices = self.db.in_app_notifications(target["user_id"])
        self.assertEqual(len([n for n in notices if n["booking_id"] == legacy_booking]), 2)
        self.assertEqual(self.db.in_app_notifications(legacy_user_id), [])
        delivery = next(row for row in self.db.notification_history()
                        if row["notification_id"] == delivery_id)
        self.assertEqual(delivery["owner_user_id"], target["user_id"])
        self.assertEqual(delivery["owner_username"], target["username"])
        self.assertEqual(self.features.user_bookings(unrelated["user_id"]), [])
        self.assertEqual(self.db.payment_history(unrelated["user_id"]), [])
        self.assertEqual(self.db.in_app_notifications(unrelated["user_id"]), [])
        with self.assertRaisesRegex(ValueError, "already has a verified ownership link"):
            self.features.confirm_booking_ownership_link(
                legacy_booking, target["account_id"], admin["account_id"], "Verified again", True)
        audit = self.features.booking_ownership_audit(admin["account_id"])
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["booking_id"], legacy_booking)

    def test_notification_backfill_after_verified_link_uses_effective_owner(self):
        target = self.features.register("targetuser", "StrongPass123!", "9876543210", "Target User")
        legacy_user_id, _ = self.db.register_user_vehicle(
            "Legacy Customer", "9876543212", "KL02CD5678", "Car")
        start = now_local() + timedelta(minutes=5)
        booking_id = self.db.create_booking(
            "Legacy Customer", "9876543212", "KL02CD5678", "Car", "PARK-002", start,
            start + timedelta(minutes=60))
        self.db.complete_demo_payment(booking_id, 5000, True)
        with self.db.connect() as connection:
            connection.execute("DELETE FROM InApp_Notifications WHERE booking_id=?", (booking_id,))
        with self.features.connect() as connection:
            admin = self.features._create_account(connection, "admin1", "AdminPass123!", "9876543211", "admin")
        self.features.confirm_booking_ownership_link(
            booking_id, target["account_id"], admin["account_id"],
            "Verified with original booking receipt and matching vehicle registration.", True,
        )
        self.assertEqual(self.db.backfill_successful_payment_notifications(admin["account_id"]), 2)
        self.assertEqual(self.db.backfill_successful_payment_notifications(admin["account_id"]), 0)
        target_notices = [row for row in self.db.in_app_notifications(target["user_id"])
                          if row["booking_id"] == booking_id]
        self.assertEqual({row["event_type"] for row in target_notices},
                         {"demo_payment_success", "booking_confirmed"})
        self.assertEqual(self.db.in_app_notifications(legacy_user_id), [])

    def test_signed_api_token_expires_and_rejects_tampering(self):
        account = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        token = self.features.issue_api_token(account["account_id"])
        self.assertEqual(self.features.validate_api_token(token)["account_id"], account["account_id"])
        self.assertIsNone(self.features.validate_api_token(token + "x"))
        self.assertIsNone(self.features.validate_api_token("not-a-token"))

    def test_slot_hold_blocks_other_users_and_payment_persists_tariff(self):
        first = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        second = self.features.register("driver2", "StrongPass456!", "9876543211", "Driver Two")
        hold = self.features.hold_slot("PARK-001", first["account_id"])
        self.assertIn("PARK-001", self.features.active_hold_slots())
        from modules.booking_workflow import available_booking_slots
        self.assertIn("PARK-001", {r["slot_id"] for r in available_booking_slots(self.db, first["account_id"])})
        self.assertNotIn("PARK-001", {r["slot_id"] for r in available_booking_slots(self.db, second["account_id"])})
        with self.assertRaisesRegex(ValueError, "no longer available"):
            self.features.hold_slot("PARK-001", second["account_id"])
        start = now_local() + timedelta(minutes=5)
        with self.assertRaisesRegex(ValueError, "temporarily reserved"):
            self.db.create_booking("Driver Two", "9876543211", "KL02CD5678", "Car", "PARK-001",
                                   start, start + timedelta(minutes=60))
        booking_id = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), slot_hold_id=hold, account_user_id=first["user_id"])
        payment_token = self.db.complete_demo_payment(booking_id, 5000, True)
        self.assertTrue(payment_token)
        self.features.link_booking_to_hold(hold, booking_id, first["account_id"])
        slab = self.features.quote(60)["slab"]
        self.features.save_price_snapshot(booking_id, 60, 5000, slab)
        with self.features.connect() as connection:
            snapshot = connection.execute("SELECT * FROM Booking_Pricing_Snapshots WHERE booking_id=?", (booking_id,)).fetchone()
            confirmed_hold = connection.execute("SELECT status FROM Slot_Holds WHERE hold_id=?", (hold,)).fetchone()
        self.assertEqual(snapshot["amount_minor"], 5000)
        self.assertEqual(confirmed_hold["status"], "confirmed")

    def test_user_cancellation_records_only_simulated_refund(self):
        account = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        hold = self.features.hold_slot("PARK-001", account["account_id"])
        start = now_local() + timedelta(minutes=30)
        booking_id = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), slot_hold_id=hold, account_user_id=account["user_id"])
        self.db.complete_demo_payment(booking_id, 5000, True)
        refund = self.features.cancel_user_booking(booking_id, account["user_id"], "Plans changed")
        self.assertEqual(refund["amount_minor"], 5000)
        self.assertEqual(self.db.booking(booking_id)["status"], "Cancelled")
        with self.features.connect() as connection:
            status = connection.execute("SELECT status FROM Refunds WHERE refund_id=?", (refund["refund_id"],)).fetchone()[0]
        self.assertEqual(status, "simulated")

    def test_profile_phone_change_keeps_booking_contact_snapshot_and_rotates_password(self):
        account = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        start = now_local() + timedelta(minutes=5)
        booking_id = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), account_user_id=account["user_id"])
        self.features.update_profile(account["account_id"], "driver1_new", "9876543212", "NewStrongPass123!")
        self.assertEqual(self.features.account(account["account_id"])["phone"], "9876543212")
        self.assertEqual(self.db.booking(booking_id)["phone"], "9876543210")
        self.assertIsNone(self.features.authenticate("driver1_new", "StrongPass123!"))
        self.assertIsNotNone(self.features.authenticate("driver1_new", "NewStrongPass123!"))

    def test_verified_departure_completes_session_and_marks_slot_vacant(self):
        account = self.features.register("driver1", "StrongPass123!", "9876543210", "Driver")
        start = now_local() + timedelta(minutes=1)
        booking_id = self.db.create_booking(
            "Driver", "9876543210", "KL01AB1234", "Car", "PARK-001", start,
            start + timedelta(minutes=60), account_user_id=account["user_id"])
        self.db.set_occupied(booking_id, True)
        self.features.record_verified_departure(booking_id, account["account_id"], "Admin visually confirmed exit")
        self.assertEqual(self.db.booking(booking_id)["status"], "Completed")
        self.assertEqual(self.db.slot_observations(max_age_minutes=None)["PARK-001"]["status"], "VACANT")
        with self.features.connect() as connection:
            history = connection.execute("SELECT new_status FROM Booking_Status_History WHERE booking_id=? ORDER BY created_at", (booking_id,)).fetchall()
            verification = connection.execute("SELECT event_type FROM Parking_Verifications WHERE booking_id=?", (booking_id,)).fetchone()
        self.assertEqual(history[-1]["new_status"], "Completed")
        self.assertEqual(verification["event_type"], "departure")

    def test_payment_to_user_history_persists_and_failed_payment_is_not_success(self):
        driver_a = self.features.register("drivera", "StrongPass123!", "9876543210", "Driver A")
        driver_b = self.features.register("driverb", "StrongPass456!", "9876543211", "Driver B")
        start = now_local() + timedelta(minutes=5)

        hold_a = self.features.hold_slot("PARK-006", driver_a["account_id"])
        booking_a = self.db.create_booking(
            "Driver A", "9876543210", "KL01AB1234", "Car", "PARK-006", start,
            start + timedelta(minutes=60), slot_hold_id=hold_a, account_user_id=driver_a["user_id"])
        token_a = self.db.complete_demo_payment(booking_a, 5000, True)
        self.assertTrue(token_a)
        with self.assertRaisesRegex(ValueError, "already been paid"):
            self.db.complete_demo_payment(booking_a, 5000, True)
        self.assertEqual(self.db.payment_for_booking(booking_a)["status"], "succeeded")
        self.features.link_booking_to_hold(hold_a, booking_a, driver_a["account_id"])
        self.assertEqual(self.db.payment_for_booking(booking_a)["status"], "succeeded")
        self.assertEqual(self.db.payment_for_booking(booking_a)["transaction_id"],
                         self.db.payment_for_booking(booking_a)["payment_id"])
        self.assertEqual([row["booking_id"] for row in self.db.payment_history(driver_a["user_id"])],
                         [booking_a])
        self.assertEqual(self.db.booking(booking_a)["user_id"], driver_a["user_id"])
        self.assertEqual(self.db.booking(booking_a)["slot_id"], "PARK-006")
        self.assertEqual([r["booking_id"] for r in self.features.user_bookings(driver_a["user_id"])], [booking_a])
        self.assertEqual(self.features.user_bookings(driver_b["user_id"]), [])
        notices_a = self.db.in_app_notifications(driver_a["user_id"])
        self.assertEqual({row["event_type"] for row in notices_a},
                         {"demo_payment_success", "booking_confirmed"})
        self.assertTrue(any("₹50.00" in row["message"] for row in notices_a))
        self.assertTrue(any("PARK-006" in row["message"] for row in notices_a))
        transaction_id = self.db.payment_for_booking(booking_a)["payment_id"]
        for notice in notices_a:
            for detail in (booking_a, "PARK-006", "KL01AB1234", "60 minutes", transaction_id, "Booking date/time:"):
                self.assertIn(detail, notice["message"])
        self.assertEqual(self.db.in_app_notifications(driver_b["user_id"]), [])
        delivery_id = self.db.claim_booking_notification(
            booking_a, "customer", "+919876543210", "Booking and demo payment confirmed."
        )
        self.assertTrue(delivery_id)
        self.db.finish_booking_notification(delivery_id, "simulated", error="Local demo mode")
        delivery_history = [row for row in self.db.notification_history()
                            if row["booking_id"] == booking_a]
        self.assertTrue(any(row["record_source"] == "Booking_Notifications" for row in delivery_history))
        notice_id = notices_a[0]["notification_id"]
        self.assertFalse(self.db.mark_in_app_notification_read(notice_id, driver_b["user_id"]))
        self.assertTrue(self.db.mark_in_app_notification_read(notice_id, driver_a["user_id"]))
        self.assertTrue(next(row for row in self.db.in_app_notifications(driver_a["user_id"])
                             if row["notification_id"] == notice_id)["read_at"])
        reopened_db = ParkingDatabase(self.path)
        reopened_platform = PlatformFeatures(
            self.path, session_secret="test-session-secret-that-is-long-enough"
        )
        self.assertEqual(reopened_db.booking(booking_a)["status"], "Reserved")
        self.assertEqual(reopened_db.payment_for_booking(booking_a)["status"], "succeeded")
        self.assertEqual([r["booking_id"] for r in reopened_platform.user_bookings(driver_a["user_id"])],
                         [booking_a])

        hold_b = self.features.hold_slot("PARK-002", driver_b["account_id"])
        booking_b = self.db.create_booking(
            "Driver B", "9876543211", "KL02CD5678", "Car", "PARK-002", start,
            start + timedelta(minutes=60), slot_hold_id=hold_b, account_user_id=driver_b["user_id"])
        token_b = self.db.complete_demo_payment(booking_b, 5000, False)
        self.assertIsNone(token_b)
        self.features.release_hold(hold_b)
        self.assertEqual(self.db.payment_for_booking(booking_b)["status"], "failed")
        failed_history = self.features.user_bookings(driver_b["user_id"])
        self.assertEqual(len(failed_history), 1)
        self.assertEqual(failed_history[0]["payment_status"], "failed")
        self.assertEqual(self.db.booking(booking_b)["status"], "Cancelled")
        from modules.booking_workflow import available_booking_slots
        self.assertIn("PARK-002", {row["slot_id"] for row in available_booking_slots(self.db)})
        failed_notices = self.db.in_app_notifications(driver_b["user_id"])
        self.assertEqual([row["event_type"] for row in failed_notices], ["payment_failed"])
        failed_transaction = next(row for row in self.db.payment_history()
                                  if row["booking_id"] == booking_b)
        self.assertEqual(failed_transaction["status"], "failed")
        self.assertEqual([row["booking_id"] for row in self.db.payment_history(driver_b["user_id"])],
                         [booking_b])


if __name__ == "__main__":
    unittest.main()
