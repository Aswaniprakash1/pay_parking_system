import unittest
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from modules.business_dashboard import _admin_alert_rows, _filter_admin_alert_rows, _within_date_range


class AlertDateFilterTests(unittest.TestCase):
    def test_valid_timestamp_is_checked_against_selected_range(self):
        self.assertTrue(_within_date_range("2026-12-05T10:00:00+05:30", date(2026, 12, 1), date(2026, 12, 31)))
        self.assertFalse(_within_date_range("2026-11-30T10:00:00+05:30", date(2026, 12, 1), date(2026, 12, 31)))

    def test_missing_or_invalid_timestamp_does_not_crash_or_hide_alert(self):
        self.assertTrue(_within_date_range("unknown-time", date(2026, 12, 1), date(2026, 12, 31)))
        self.assertTrue(_within_date_range(None, date(2026, 12, 1), date(2026, 12, 31)))


    def test_filter_applies_type_severity_status_and_timestamp(self):
        rows = [
            {"Alert type": "Wrong parking", "Severity": "Critical", "Status": "New",
             "Timestamp": "2026-12-05T10:00:00+05:30"},
            {"Alert type": "Wrong parking", "Severity": "Critical", "Status": "Acknowledged",
             "Timestamp": "2026-12-05T11:00:00+05:30"},
            {"Alert type": "Booking expired", "Severity": "Warning", "Status": "New",
             "Timestamp": "2026-11-30T11:00:00+05:30"},
        ]
        filtered = _filter_admin_alert_rows(
            rows, {"Wrong parking"}, {"Critical"}, {"New"},
            date(2026, 12, 1), date(2026, 12, 31),
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["Status"], "New")

    def test_expiring_bookings_show_five_and_fifteen_minute_alerts(self):
        now = datetime(2026, 12, 5, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        bookings = [
            {"booking_id": "B5", "status": "Reserved", "end_time": (now + timedelta(minutes=4)).isoformat(),
             "registration_number": "KL01AB1234", "slot_id": "PARK-001", "name": "Driver"},
            {"booking_id": "B15", "status": "Occupied", "end_time": (now + timedelta(minutes=10)).isoformat(),
             "registration_number": "KL02CD5678", "slot_id": "PARK-002", "name": "Rider"},
        ]
        db = SimpleNamespace(list_alerts=lambda: [], detection_events=lambda: [], list_bookings=lambda: bookings)
        with patch("modules.business_dashboard.now_local", return_value=now), patch(
            "modules.business_dashboard.platform_features.incidents", return_value=[]
        ):
            alerts = _admin_alert_rows(db, [])
        by_type = {row["Alert type"]: row for row in alerts}
        five = by_type["Booking expiring in 5 minutes"]
        fifteen = by_type["Booking expiring in 15 minutes"]
        self.assertEqual(five["Vehicle number"], "KL01AB1234")
        self.assertEqual(five["Customer name"], "Driver")
        self.assertEqual(five["Slot ID"], "PARK-001")
        self.assertEqual(five["Booking ID"], "B5")
        self.assertEqual(five["Expiry time"], bookings[0]["end_time"])
        self.assertEqual(five["Status"], "New")
        self.assertEqual(fifteen["Vehicle number"], "KL02CD5678")
        self.assertIn("15 minutes", fifteen["Alert message"])


if __name__ == "__main__":
    unittest.main()
