import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from modules.booking_workflow import (
    available_booking_slots,
    checkout_payment_authorized,
    create_booking_captcha,
    quote_booking,
    require_available_slot,
    require_linked_booking_user,
    user_slot_display_status,
    user_slot_short_label,
    verify_booking_captcha,
)
from modules.booking_receipt import build_booking_receipt_pdf
from modules.database import ParkingDatabase
from modules.notification_service import send_booking_confirmation_notifications
from modules.platform_features import PlatformFeatures
from utils.helpers import now_local


class BookingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = ParkingDatabase(Path(self.temp_dir.name) / "booking.db")
        self.database.save_slot_observations(
            {slot["slot_id"]: {"status": "VACANT", "confidence": 1.0}
             for slot in self.database.list_slots()},
            "test-validated-empty-layout",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_user_checkout_requires_customer_link_but_admin_checkout_remains_allowed(self):
        self.assertEqual(require_linked_booking_user("user", 42), 42)
        self.assertIsNone(require_linked_booking_user("admin", None))
        with self.assertRaisesRegex(ValueError, "not linked to a customer record"):
            require_linked_booking_user("user", None)

    def test_captcha_success_wrong_answer_and_expiration(self):
        challenge = create_booking_captcha(now=100.0)
        self.assertEqual(len(challenge["answer"]), 6)
        image = cv2.imdecode(np.frombuffer(challenge["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        self.assertTrue(verify_booking_captcha(challenge, challenge["answer"].lower(), now=101.0))
        self.assertFalse(verify_booking_captcha(challenge, "wrong", now=101.0))
        self.assertFalse(verify_booking_captcha(challenge, challenge["answer"], now=401.0))

    def test_user_payment_requires_checkout_and_valid_captcha_but_admin_flow_is_preserved(self):
        self.assertFalse(checkout_payment_authorized("user", False, 500, now=100))
        self.assertFalse(checkout_payment_authorized("user", True, 99, now=100))
        self.assertFalse(checkout_payment_authorized("user", True, None, now=100))
        self.assertTrue(checkout_payment_authorized("user", True, 101, now=100))
        self.assertTrue(checkout_payment_authorized("admin", True, None, now=100))
        self.assertFalse(checkout_payment_authorized("admin", False, None, now=100))
        self.assertFalse(checkout_payment_authorized("guest", True, 101, now=100))

    def test_customer_slot_statuses_keep_occupancy_and_holds_out_of_available_choices(self):
        self.assertEqual(
            user_slot_display_status({"slot_id": "PARK-001", "status": "Available"}),
            "Available",
        )
        self.assertEqual(
            user_slot_display_status({"slot_id": "PARK-002", "status": "Available", "physical_status": "Occupied"}),
            "Occupied",
        )
        self.assertEqual(
            user_slot_display_status({"slot_id": "PARK-003", "status": "Occupied"}),
            "Occupied",
        )
        self.assertEqual(
            user_slot_display_status({"slot_id": "PARK-004", "status": "Scheduled"}),
            "Reserved",
        )
        self.assertEqual(
            user_slot_display_status({"slot_id": "PARK-005", "status": "Available"}, {"PARK-005"}),
            "Reserved",
        )
        self.assertEqual(
            user_slot_display_status({"slot_id": "PARK-006", "status": "Unverified"}),
            "Unverified",
        )
        self.assertEqual(user_slot_short_label("PARK-001"), "P01")
        self.assertEqual(user_slot_short_label("PARK-396"), "P396")

    def test_user_booking_summary_precedes_payment_stage_captcha_in_existing_page(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
        start = source.index("def render_customer_booking_workflow()")
        end = source.index("\ndef save_detection_summary(", start)
        workflow = source[start:end]
        details = workflow.index('st.form("customer_booking_details_form")')
        proceed = workflow.index('st.button("Proceed to Payment"')
        captcha = workflow.index('st.subheader("5. CAPTCHA Verification")')
        payment = workflow.index('st.subheader("6. Demo Payment")')
        self.assertLess(details, proceed)
        self.assertLess(proceed, captcha)
        self.assertLess(captcha, payment)
        self.assertNotIn('st.subheader("5. CAPTCHA Verification")', workflow[:proceed])

    def test_optional_email_is_validated_and_pdf_receipt_uses_persisted_records(self):
        start = now_local() + timedelta(minutes=5)
        with self.assertRaisesRegex(ValueError, "valid email"):
            quote_booking("Receipt Driver", "9876543210", "KL01AB1234", "Car", start, "1 Hour", email="bad")
        booking_id = self.database.create_booking(
            "Receipt Driver", "+919876543210", "KL01AB1234", "Car", "PARK-001",
            start, start + timedelta(hours=2), email="driver@example.com",
        )
        self.database.complete_demo_payment(booking_id, 20000, True)
        booking = self.database.booking(booking_id)
        self.assertEqual(booking["email"], "driver@example.com")
        pdf = build_booking_receipt_pdf(booking)
        self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        self.assertIn(booking_id.encode("ascii"), pdf)
        self.assertIn(booking["payment_id"].encode("ascii"), pdf)
        self.assertIn(b"driver@example.com", pdf)
        self.assertIn(b"INR 200.00", pdf)
        self.assertIn(b"Payment method: UPI", pdf)
        self.assertIn(b"Booking status: CONFIRMED", pdf)

    def test_only_database_available_slots_are_returned_and_rechecked(self):
        self.database.save_slot_observations({
            "PARK-001": {"status": "OCCUPIED", "confidence": 1.0},
            "PARK-002": {"status": "VACANT", "confidence": 1.0},
        }, "test-video")
        available = {row["slot_id"] for row in available_booking_slots(self.database)}
        self.assertNotIn("PARK-001", available)
        self.assertIn("PARK-002", available)
        with self.assertRaisesRegex(ValueError, "no longer available"):
            require_available_slot("PARK-001", self.database)
        self.assertEqual(require_available_slot("PARK-002", self.database)["slot_id"], "PARK-002")

    def test_fee_quote_uses_duration_rates_and_caps_at_one_thousand(self):
        start = now_local() + timedelta(minutes=5)
        quote = quote_booking(
            "Booking Driver", "9876543210", "KL01AB1234", "Car", start, "1 Hour"
        )
        self.assertEqual(quote["duration_minutes"], 60)
        self.assertEqual(quote["amount_minor"], 10000)
        custom = quote_booking(
            "Booking Driver", "9876543210", "KL01AB1234", "Car", start,
            "Custom Duration", custom_minutes=90,
        )
        self.assertEqual(custom["amount_minor"], 15000)
        all_day = quote_booking(
            "Booking Driver", "9876543210", "KL01AB1234", "Truck", start,
            "Custom Duration", custom_minutes=1440,
        )
        self.assertEqual(all_day["amount_minor"], 100000)

    def test_indian_mobile_and_registration_formats_are_validated(self):
        from utils.validators import validate_indian_booking_details
        validate_indian_booking_details("A Driver", "9876543210", "KL01AB1234", "Car")
        validate_indian_booking_details("A Driver", "9876543210", "22BH1234AA", "Car")
        for phone, plate, expected in [
            ("+919876543210", "KL01AB1234", "10-digit mobile"),
            ("987654321", "KL01AB1234", "10-digit mobile"),
            ("9876543210", "NOTAPLATE", "valid Indian vehicle number"),
        ]:
            with self.assertRaisesRegex(ValueError, expected):
                validate_indian_booking_details("A Driver", phone, plate, "Car")

    def test_duration_fee_examples_match_requested_rates(self):
        start = now_local() + timedelta(minutes=5)
        expected = {
            "30 Minutes": 5000, "1 Hour": 10000, "2 Hours": 20000,
            "3 Hours": 30000, "5 Hours": 50000, "1 Day": 100000,
        }
        for duration, amount_minor in expected.items():
            with self.subTest(duration=duration):
                quote = quote_booking(
                    "Rate Driver", "9876543210", "KL01AB1234", "Car", start, duration
                )
                self.assertEqual(quote["amount_minor"], amount_minor)

    def test_paid_booking_cannot_be_double_reserved_and_demo_failure_is_recorded(self):
        now = now_local()
        slot = require_available_slot("PARK-001", self.database)
        self.assertEqual(slot["slot_id"], "PARK-001")
        booking_id = self.database.create_booking(
            "Booking Driver", "+919876543210", "KL01AB1234", "Car", "PARK-001",
            now + timedelta(minutes=5), now + timedelta(minutes=65),
        )
        token = self.database.complete_demo_payment(booking_id, 2000, False)
        self.assertIsNone(token)
        self.assertEqual(self.database.payment_for_booking(booking_id)["status"], "failed")
        self.assertEqual(self.database.booking(booking_id)["status"], "Cancelled")

        paid_id = self.database.create_booking(
            "Booking Driver 2", "+919876543211", "KL02CD5678", "Car", "PARK-001",
            now + timedelta(minutes=5), now + timedelta(minutes=65),
        )
        self.assertTrue(self.database.complete_demo_payment(paid_id, 2000, True))
        with self.assertRaisesRegex(ValueError, "no longer available"):
            require_available_slot("PARK-001", self.database)
        with self.assertRaisesRegex(ValueError, "already booked"):
            self.database.create_booking(
                "Booking Driver 3", "+919876543212", "KL03EF9876", "Car", "PARK-001",
                now + timedelta(minutes=6), now + timedelta(minutes=66),
            )

    def test_authenticated_checkout_saves_one_booking_payment_and_history_record(self):
        features = PlatformFeatures(
            self.database.path,
            session_secret="isolated-checkout-test-session-secret",
        )
        account = features.register(
            "checkout_user", "StrongCheckoutPass123!", "9876543218", "Checkout Driver"
        )
        selected = require_available_slot("PARK-001", self.database, account["account_id"])
        self.assertEqual(selected["slot_id"], "PARK-001")
        hold_id = features.hold_slot(selected["slot_id"], account["account_id"])
        start = now_local() + timedelta(minutes=5)
        booking_id = self.database.create_booking(
            "Checkout Driver", "9876543218", "KL08MN1234", "Car", selected["slot_id"],
            start, start + timedelta(minutes=5), slot_hold_id=hold_id,
            account_user_id=account["user_id"],
        )
        self.assertTrue(self.database.complete_demo_payment(booking_id, 5000, True))
        with self.assertRaisesRegex(ValueError, "already been paid"):
            self.database.complete_demo_payment(booking_id, 5000, True)

        history = features.user_bookings(account["user_id"])
        payments = self.database.payment_history(user_id=account["user_id"])
        self.assertEqual([row["booking_id"] for row in history], [booking_id])
        self.assertEqual(
            [row["booking_id"] for row in payments if row.get("transaction_type") == "booking"],
            [booking_id],
        )
        self.assertEqual(history[0]["payment_status"], "succeeded")
        self.assertEqual(history[0]["status"], "Reserved")
        self.assertEqual(history[0]["user_id"], account["user_id"])
        with self.database.connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM Parking_Bookings").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM Payments").fetchone()[0], 1)
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM InApp_Notifications WHERE booking_id=?", (booking_id,)
            ).fetchone()[0], 2)

    def test_validated_departure_releases_occupied_booking_only_after_confidence_threshold(self):
        now = now_local()
        booking_id = self.database.create_booking(
            "Departure Driver", "+919876543215", "KL05GH1234", "Car", "PARK-003",
            now + timedelta(minutes=1), now + timedelta(minutes=61),
        )
        self.database.set_occupied(booking_id, True)
        self.database.save_slot_observations(
            {"PARK-003": {"status": "VACANT", "confidence": 0.79}}, "validated-test"
        )
        self.assertEqual(self.database.booking(booking_id)["status"], "Occupied")
        self.database.save_slot_observations(
            {"PARK-003": {"status": "VACANT", "confidence": 0.8}}, "validated-test"
        )
        self.assertEqual(self.database.booking(booking_id)["status"], "Completed")
        self.assertEqual(self.database.booking(booking_id)["occupied"], 0)
        events = self.database.slot_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "VEHICLE_DEPARTED")

    def test_notifications_are_recorded_as_simulated_without_provider_credentials(self):
        now = now_local()
        booking_id = self.database.create_booking(
            "Notify Driver", "+919876543216", "KL06JK1234", "Car", "PARK-004",
            now + timedelta(minutes=5), now + timedelta(minutes=65),
        )
        self.database.complete_demo_payment(booking_id, 2000, True)
        with patch.dict("os.environ", {
            "TWILIO_ACCOUNT_SID": "", "TWILIO_AUTH_TOKEN": "", "TWILIO_FROM": "",
        }, clear=False):
            result = send_booking_confirmation_notifications(
                booking_id, "+919876543216", "Admin booking", "Customer booking", self.database
            )
        self.assertEqual([item["status"] for item in result], ["simulated", "simulated"])
        records = self.database.booking_notifications(booking_id)
        self.assertEqual({row["recipient_type"] for row in records}, {"admin", "customer"})
        self.assertTrue(all(row["status"] == "simulated" for row in records))
        self.assertTrue(all("no message was sent" in row["error"].lower() for row in records))

    def test_database_rejects_booking_and_extension_payments_over_one_thousand_total(self):
        now = now_local()
        booking_id = self.database.create_booking(
            "Price Guard", "+919876543217", "KL07LM1234", "Car", "PARK-005",
            now + timedelta(minutes=5), now + timedelta(minutes=65),
        )
        with self.assertRaisesRegex(ValueError, "cannot exceed ₹1,000"):
            self.database.complete_demo_payment(booking_id, 100001, True)
        self.assertEqual(self.database.booking(booking_id)["status"], "Reserved")
        self.database.complete_demo_payment(booking_id, 1500, True)
        self.assertEqual(self.database.booking_demo_paid_minor(booking_id), 1500)
        with self.assertRaisesRegex(ValueError, "cannot exceed ₹1,000"):
            self.database.complete_extension_payment(
                booking_id, 30, 100001, True, "UPI", "over-cap-extension",
            )


if __name__ == "__main__":
    unittest.main()
