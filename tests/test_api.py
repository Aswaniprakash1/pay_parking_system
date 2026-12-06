import base64
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import httpx

from modules.database import ParkingDatabase
from modules.notification_service import process_due_notification_jobs
from utils.helpers import now_local
from api import create_app


class ParkAIAPITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.db = ParkingDatabase(Path(self.temp.name) / "api-test.db")
        self.db.save_slot_observations(
            {slot["slot_id"]: {"status": "VACANT", "confidence": 1.0}
             for slot in self.db.list_slots()},
            "test-validated-empty-layout",
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(self.db)),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        self.temp.cleanup()

    async def create_booking(self, **overrides):
        body = {
            "name": "API Driver",
            "phone": "9876543210",
            "registration_number": "KL01AB1234",
            "vehicle_type": "Car",
            "slot_id": "PARK-001",
            "start_time": (now_local() + timedelta(minutes=5)).isoformat(),
            "duration_hours": 2,
        }
        body.update(overrides)
        response = await self.client.post("/api/bookings", json=body)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    async def test_booking_duration_signed_qr_and_filtered_records(self) -> None:
        created = await self.create_booking()
        booking = created["booking"]
        self.assertAlmostEqual(booking["stay_hours"], 2)
        self.assertEqual(booking["lifecycle_status"], "PENDING")
        self.assertEqual(created["payment"]["amount_minor"], 20000)
        self.assertTrue(created["qr_payload"].startswith(f"p1.{booking['booking_id']}."))
        self.assertTrue(base64.b64decode(created["qr_png_base64"]).startswith(b"\x89PNG"))
        response = await self.client.get("/api/bookings", params={"phone": "9876", "slot": "01"})
        self.assertEqual(response.json()["count"], 1)
        self.assertEqual(response.json()["bookings"][0]["booking_id"], booking["booking_id"])

    async def test_entry_exit_scan_api_checks_slot_and_rejects_replay(self) -> None:
        created = await self.create_booking()
        payload = created["qr_payload"]
        wrong = await self.client.post("/api/qr/scan", json={
            "qr_payload": payload, "direction": "entry", "slot_id": "PARK-002"
        })
        self.assertEqual(wrong.status_code, 409)
        self.assertEqual(wrong.json()["result"], "wrong_slot")

        entry = await self.client.post("/api/qr/scan", json={
            "qr_payload": payload, "direction": "entry", "slot_id": "PARK-001"
        })
        self.assertTrue(entry.json()["valid"])
        replay = await self.client.post("/api/qr/scan", json={
            "qr_payload": payload, "direction": "entry"
        })
        self.assertFalse(replay.json()["valid"])
        exit_scan = await self.client.post("/api/qr/scan", json={
            "qr_payload": payload, "direction": "exit", "slot_id": "PARK-001"
        })
        self.assertTrue(exit_scan.json()["valid"])
        self.assertEqual(self.db.booking(created["booking"]["booking_id"])["status"], "Completed")
        self.assertEqual(len(self.db.qr_scan_history()), 4)

    async def test_qr_scan_can_decode_a_submitted_camera_frame(self) -> None:
        created = await self.create_booking()
        response = await self.client.post("/api/qr/scan", json={
            "image_base64": created["qr_png_base64"], "direction": "entry"
        })
        self.assertTrue(response.json()["valid"], response.text)

    async def test_health_and_report_endpoints_return_json_and_csv(self) -> None:
        await self.create_booking()
        health = await self.client.get("/api/health")
        summary = await self.client.get("/api/reports/summary")
        csv_response = await self.client.get("/api/reports/bookings.csv")
        self.assertTrue(health.json()["ok"])
        self.assertEqual(summary.json()["total_bookings"], 1)
        self.assertIn("booking_id", csv_response.text)
        self.assertEqual(csv_response.headers["content-type"].split(";")[0], "text/csv")

    async def test_expired_opt_in_booking_queues_and_logs_one_post_stay_alert(self) -> None:
        start = now_local() + timedelta(seconds=1)
        booking_id = self.db.create_booking(
            "Alert Driver", "+919876543211", "KL02CD5678", "Car", "PARK-001",
            start, start + timedelta(seconds=3),
        )
        self.db.complete_demo_payment(
            booking_id, 1000, True, phone_confirmed=True, notification_channel="sms",
        )
        end = start + timedelta(seconds=3)
        self.db.expire_bookings(now=end + timedelta(seconds=1))
        with self.db.connect() as connection:
            connection.execute(
                "UPDATE Notification_Jobs SET scheduled_at=? WHERE booking_id=? AND offset_minutes=0",
                ((now_local() - timedelta(seconds=1)).isoformat(), booking_id),
            )
        sent = process_due_notification_jobs(self.db)
        self.assertEqual(sent[0]["status"], "simulated")
        self.assertIn("expired", self.db.notification_attempts()[0]["message"].casefold())
        self.assertEqual(process_due_notification_jobs(self.db), [])
        self.assertEqual(len(self.db.notification_attempts()), 1)


if __name__ == "__main__":
    unittest.main()
