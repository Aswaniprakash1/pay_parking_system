import unittest
import tempfile
from datetime import timedelta
from pathlib import Path

from modules.booking_workflow import available_booking_slots
from modules.dashboard import slot_overview, video_movement_metrics
from modules.database import ParkingDatabase
from utils.helpers import now_local


class VideoMovementDashboardTests(unittest.TestCase):
    def test_counts_unique_final_frame_ids_and_all_unique_detected_vehicles(self):
        result = video_movement_metrics({
            "current_vehicles": [
                {"track_id": 4, "moving": True, "stationary": False},
                {"track_id": 4, "moving": True, "stationary": False},
                {"track_id": 7, "moving": False, "stationary": True},
                {"track_id": None, "moving": True, "stationary": False},
            ],
            "tracked_vehicles": [
                {"track_id": 4}, {"track_id": 7}, {"track_id": 8},
                {"track_id": None},
            ],
        })
        self.assertEqual(result, {
            "moving": 1,
            "stationary": 1,
            "active_tracking_ids": 2,
            "correctly_detected_vehicles": 3,
        })

    def test_missing_completed_video_is_pending(self):
        self.assertIsNone(video_movement_metrics(None))


class ParkingSlotLifecycleDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = ParkingDatabase(Path(self.temp_dir.name) / "slot-lifecycle.db")
        self.db.save_slot_observations({
            "PARK-001": {"status": "VACANT", "confidence": 1.0},
        }, "validated-test-video")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_booking(self, phone: str, registration: str) -> str:
        now = now_local()
        return self.db.create_booking(
            "Lifecycle Driver", phone, registration, "Car", "PARK-001",
            now + timedelta(minutes=5), now + timedelta(minutes=65),
        )

    def _expire_now(self, booking_id: str) -> str:
        expired_end = (now_local() - timedelta(hours=1)).isoformat()
        with self.db.connect() as connection:
            connection.execute(
                "UPDATE Parking_Bookings SET start_time=?, end_time=? WHERE booking_id=?",
                ((now_local() - timedelta(hours=1)).isoformat(), expired_end, booking_id),
            )
            connection.execute(
                "UPDATE Parking_Slot_Observations SET observed_at=? WHERE slot_id='PARK-001'",
                ((now_local() - timedelta(hours=2)).isoformat(),),
            )
        self.db.expire_bookings()
        return expired_end

    def test_unoccupied_expired_booking_waits_for_post_end_vacancy_before_rebooking(self):
        booking_id = self._create_booking("+919876543210", "KL01AB1234")
        self._expire_now(booking_id)
        slot = next(item for item in slot_overview(self.db) if item["slot_id"] == "PARK-001")
        self.assertEqual(slot["status"], "Unverified")
        self.assertNotIn("PARK-001", {item["slot_id"] for item in available_booking_slots(self.db)})
        with self.assertRaisesRegex(ValueError, "already booked"):
            self._create_booking("+919876543211", "KL02CD5678")
        self.db.save_slot_observations(
            {"PARK-001": {"status": "VACANT", "confidence": 1.0}},
            "post-expiry-validated-vacancy",
        )
        self.assertEqual(next(item for item in slot_overview(self.db) if item["slot_id"] == "PARK-001")["status"], "Available")
        new_booking = self._create_booking("+919876543211", "KL02CD5678")
        self.assertNotEqual(new_booking, booking_id)

    def test_expired_occupied_slot_stays_blocked_until_new_validated_vacancy(self):
        booking_id = self._create_booking("+919876543212", "KL03EF9012")
        self.db.set_occupied(booking_id, True)
        self._expire_now(booking_id)
        slot = next(item for item in slot_overview(self.db) if item["slot_id"] == "PARK-001")
        self.assertEqual(slot["status"], "Occupied")
        admin_notices = self.db.in_app_notifications(recipient_type="admin")
        self.assertEqual(len(admin_notices), 1)
        self.assertIn("requires attention", admin_notices[0]["message"])
        with self.assertRaisesRegex(ValueError, "already booked"):
            self._create_booking("+919876543213", "KL04GH3456")

        self.db.save_slot_observations(
            {"PARK-001": {"status": "VACANT", "confidence": 1.0}},
            "post-expiry-validated-vacancy",
        )
        slot = next(item for item in slot_overview(self.db) if item["slot_id"] == "PARK-001")
        self.assertEqual(slot["status"], "Available")
        self._create_booking("+919876543213", "KL04GH3456")

    def test_expired_occupied_slot_does_not_trust_low_confidence_vacancy(self):
        booking_id = self._create_booking("+919876543214", "KL05JK7890")
        self.db.set_occupied(booking_id, True)
        self._expire_now(booking_id)
        self.db.save_slot_observations(
            {"PARK-001": {"status": "VACANT", "confidence": 0.79}},
            "uncertain-post-expiry-frame",
        )
        slot = next(item for item in slot_overview(self.db) if item["slot_id"] == "PARK-001")
        self.assertEqual(slot["status"], "Occupied")

    def test_occupied_observation_does_not_turn_available_after_two_minutes(self):
        self.db.save_slot_observations(
            {"PARK-185": {"status": "OCCUPIED", "confidence": 1.0}},
            "uploaded-parking-video",
        )
        old_time = (now_local() - timedelta(hours=1)).isoformat()
        with self.db.connect() as connection:
            connection.execute(
                "UPDATE Parking_Slot_Observations SET observed_at=? WHERE slot_id='PARK-185'",
                (old_time,),
            )
        slot = next(item for item in slot_overview(self.db) if item["slot_id"] == "PARK-185")
        self.assertEqual(slot["status"], "Occupied")
        with self.assertRaisesRegex(ValueError, "occupied"):
            now = now_local()
            self.db.create_booking(
                "Waiting Driver", "+919876543219", "KL06MN1234", "Car", "PARK-185",
                now + timedelta(minutes=5), now + timedelta(minutes=65),
            )


if __name__ == "__main__":
    unittest.main()
