import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from zoneinfo import ZoneInfo

from modules.business_analytics import (
    compute_business_analytics,
    load_business_analytics_data,
    make_report_rows,
    make_report_xlsx,
    monthly_revenue_for_year,
    daily_revenue_for_month,
)


LOCAL = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 15, 12, 0, tzinfo=LOCAL)


def record_data():
    return {
        "users": [
            {"user_id": 1, "created_at": "2026-12-02T08:00:00+05:30"},
            {"user_id": 2, "created_at": "2026-11-15T08:00:00+05:30"},
            {"user_id": 3, "created_at": "2026-12-20T08:00:00+05:30"},
        ],
        "vehicle_count": 6,
        "bookings": [
            {"booking_id": "B1", "slot_id": "PARK-001", "start_time": "2026-12-01T08:00:00+05:30",
             "end_time": "2026-12-01T10:00:00+05:30", "status": "Completed", "occupied": 0,
             "created_at": "2026-12-01T07:00:00+05:30"},
            {"booking_id": "B2", "slot_id": "PARK-001", "start_time": "2026-12-01T09:00:00+05:30",
             "end_time": "2026-12-01T11:00:00+05:30", "status": "Reserved", "occupied": 0,
             "created_at": "2026-12-01T07:30:00+05:30"},
            {"booking_id": "B3", "slot_id": "PARK-002", "start_time": "2026-12-02T08:00:00+05:30",
             "end_time": "2026-12-02T09:00:00+05:30", "status": "Cancelled", "occupied": 0,
             "created_at": "2026-12-02T07:00:00+05:30"},
            {"booking_id": "B4", "slot_id": "PARK-003", "start_time": "2026-11-30T18:00:00+05:30",
             "end_time": "2026-11-30T20:00:00+05:30", "status": "Expired", "occupied": 0,
             "created_at": "2026-11-28T07:00:00+05:30"},
        ],
        "transactions": [
            {"transaction_id": "PAY-NOV", "booking_id": "B4", "amount_minor": 10000,
             "status": "succeeded", "created_at": "2026-11-30T18:00:00+05:30", "transaction_type": "booking"},
            {"transaction_id": "PAY-1", "booking_id": "B1", "amount_minor": 1000,
             "status": "succeeded", "created_at": "2026-12-01T07:00:00+05:30", "transaction_type": "booking"},
            {"transaction_id": "PAY-1", "booking_id": "B1", "amount_minor": 1000,
             "status": "succeeded", "created_at": "2026-12-01T07:00:00+05:30", "transaction_type": "booking"},
            {"transaction_id": "EXT-1", "booking_id": "B2", "amount_minor": 2000,
             "status": "succeeded", "created_at": "2026-12-03T07:00:00+05:30", "transaction_type": "extension"},
            {"transaction_id": "PAY-FAIL", "booking_id": "B3", "amount_minor": 9000,
             "status": "failed", "created_at": "2026-12-02T07:00:00+05:30", "transaction_type": "booking"},
            {"transaction_id": "PAY-OLD", "booking_id": "B4", "amount_minor": 5000,
             "status": "succeeded", "created_at": "2026-10-02T07:00:00+05:30", "transaction_type": "booking"},
        ],
        "refunds": [{"refund_id": "R1", "booking_id": "B1", "amount_minor": 500,
                     "status": "simulated", "created_at": "2026-12-02T08:00:00+05:30"}],
        "alerts": [{"booking_id": "B4", "slot_id": "PARK-003", "end_time": "2026-11-30T20:00:00+05:30",
                    "created_at": "2026-11-30T20:01:00+05:30", "vehicle_detected": 1}],
        "detection_events": [
            {"event_id": "D1", "slot_id": "PARK-004", "validation": "Wrongly Parked",
             "review_status": "open", "reason_code": "OUTSIDE_SLOT", "created_at": "2026-12-02T09:00:00+05:30"},
            {"event_id": "D2", "slot_id": "PARK-005", "validation": "Moving / Entering",
             "review_status": "open", "reason_code": None, "created_at": "2026-12-02T10:00:00+05:30"},
        ],
        "slot_events": [],
        "emergencies": [{"incident_id": "E1", "status": "open", "created_at": "2026-12-05T09:00:00+05:30",
                          "updated_at": "2026-12-05T09:00:00+05:30"}],
    }


class BusinessAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.analytics = compute_business_analytics(
            record_data(), 4,
            [{"status": "Occupied"}, {"status": "Available"},
             {"status": "Available"}, {"status": "Reserved"}],
            date(2026, 12, 1), date(2026, 12, 3), now=NOW,
        )

    def test_parking_kpis_use_active_slots_and_current_validated_states(self):
        self.assertEqual(self.analytics["active_slots"], 4)
        self.assertEqual(self.analytics["occupied_slots"], 1)
        self.assertEqual(self.analytics["available_slots"], 2)
        self.assertEqual(self.analytics["reserved_slots"], 1)
        self.assertEqual(self.analytics["occupancy_percent"], 25.0)
        self.assertEqual(self.analytics["registered_vehicles"], 6)
        self.assertEqual(self.analytics["total_registered_customers"], 3)
        self.assertEqual(self.analytics["total_bookings"], 4)

    def test_successful_transactions_are_unique_failed_excluded_and_refunds_net(self):
        self.assertEqual(self.analytics["total_recorded_demo_payment_minor"], 17500)
        self.assertEqual(self.analytics["current_month_recorded_payment_minor"], 2500)
        self.assertEqual(self.analytics["previous_month_recorded_payment_minor"], 10000)
        self.assertEqual(self.analytics["today_recorded_payment_minor"], 0)
        self.assertAlmostEqual(self.analytics["month_over_month_payment_percent"], -75.0)
        self.assertEqual(self.analytics["payment_status_counts"], {"succeeded": 4, "failed": 1})

    def test_booking_counts_duration_peak_hours_and_slot_frequency(self):
        self.assertEqual(self.analytics["today_bookings"], 0)
        self.assertEqual(self.analytics["current_month_bookings"], 3)
        self.assertEqual(self.analytics["previous_month_bookings"], 1)
        self.assertEqual(self.analytics["active_bookings"], 1)
        self.assertEqual(self.analytics["completed_bookings"], 1)
        self.assertEqual(self.analytics["expired_bookings"], 1)
        self.assertEqual(self.analytics["cancelled_bookings"], 1)
        self.assertEqual(self.analytics["average_booked_duration_minutes"], 120)
        self.assertEqual(self.analytics["peak_hours"], [(8, 1), (9, 1)])
        self.assertEqual(self.analytics["most_booked_slots"], [("PARK-001", 2)])

    def test_utilization_merges_overlaps_and_excludes_cancelled_bookings(self):
        first_day = self.analytics["daily_utilization"][0]
        self.assertEqual(first_day["date"], "2026-12-01")
        self.assertAlmostEqual(first_day["booked_utilization_percent"], 3.12)
        self.assertFalse(self.analytics["historical_occupancy_frequency_available"])
        self.assertEqual(self.analytics["current_month_utilization_percent"] >= 0, True)

    def test_alerts_use_only_recorded_events(self):
        self.assertEqual(len(self.analytics["expired_booking_rows"]), 1)
        self.assertEqual(len(self.analytics["overstay_alert_rows"]), 1)
        self.assertEqual(len(self.analytics["wrong_parking_rows"]), 1)
        self.assertEqual(len(self.analytics["emergency_rows"]), 1)
        self.assertEqual(len(self.analytics["failed_payment_rows"]), 1)
        self.assertEqual(len(self.analytics["parking_exception_rows"]), 2)

    def test_year_revenue_has_all_months_dedupes_payments_and_excludes_failed(self):
        annual = monthly_revenue_for_year(record_data(), 2026)
        self.assertEqual(len(annual["months"]), 12)
        self.assertEqual(annual["months"][0]["month"], "January")
        december = annual["months"][11]
        self.assertEqual(december["successful_transactions"], 2)
        self.assertEqual(december["successful_payment_minor"], 3000)
        self.assertEqual(december["refund_minor"], 500)
        self.assertEqual(december["revenue_minor"], 2500)
        self.assertEqual(december["bookings"], 3)
        self.assertEqual(annual["total_successful_payment_minor"], 18000)
        self.assertEqual(annual["total_revenue_minor"], 17500)
        empty_year = monthly_revenue_for_year(record_data(), 2025)
        self.assertEqual(empty_year["total_revenue_minor"], 0)
        self.assertEqual(len(empty_year["months"]), 12)
        report_analytics = compute_business_analytics(
            record_data(), 4, [], date(2026, 11, 1), date(2026, 12, 31), now=NOW
        )
        expired_rows = make_report_rows(report_analytics, "Expired Bookings")
        self.assertEqual([row.get("booking_id") for row in expired_rows], ["B4"])
        emergency_rows = make_report_rows(report_analytics, "Emergency Alerts")
        self.assertEqual([row.get("incident_id") for row in emergency_rows], ["E1"])
        wrong_rows = make_report_rows(report_analytics, "Wrong Parking")
        self.assertEqual([row.get("event_id") for row in wrong_rows], ["D1"])
        overstay_rows = make_report_rows(report_analytics, "Overstay Alerts")
        self.assertEqual([row.get("booking_id") for row in overstay_rows], ["B4"])
        occupancy_rows = make_report_rows(self.analytics, "Parking Occupancy")
        self.assertEqual(len(occupancy_rows), 4)

    def test_empty_database_and_zero_slots_are_safe(self):
        empty = compute_business_analytics(
            {"users": [], "vehicle_count": 0, "bookings": [], "transactions": [], "refunds": []},
            0, [], date(2026, 12, 1), date(2026, 12, 2), now=NOW,
        )
        self.assertEqual(empty["occupancy_percent"], 0.0)
        self.assertEqual(empty["available_slots"], 0)
        self.assertEqual(empty["active_bookings"], 0)
        self.assertIsNone(empty["average_booked_duration_minutes"])
        self.assertEqual(empty["month_over_month_payment_percent"], 0.0)

    def test_date_filter_and_report_exports(self):
        rows = make_report_rows(self.analytics, "Booking")
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("report_generated_at" in row for row in rows))
        self.assertTrue(all("phone" not in row and "email" not in row for row in rows))
        daily_rows = make_report_rows(self.analytics, "Daily")
        self.assertEqual({row["date"] for row in daily_rows if "date" in row}, {"2026-12-03"})
        workbook = make_report_xlsx(rows)
        with ZipFile(BytesIO(workbook)) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("xl/worksheets/sheet1.xml", archive.namelist())
            self.assertIn(b"booking_id", archive.read("xl/worksheets/sheet1.xml"))


    def test_cancelled_and_pending_payments_stay_out_of_revenue(self):
        data = record_data()
        cancelled = {"transaction_id": "PAY-CANCEL", "booking_id": "B3", "amount_minor": 4500,
                     "status": "cancelled", "created_at": "2026-12-04T07:00:00+05:30",
                     "transaction_type": "booking"}
        missing_id = {"booking_id": "B3", "amount_minor": 1000, "status": "canceled",
                      "created_at": "2026-12-04T07:05:00+05:30", "transaction_type": "extension"}
        data["transactions"].extend([
            cancelled, dict(cancelled), missing_id, dict(missing_id),
            {"transaction_id": "PAY-PENDING", "booking_id": "B3", "amount_minor": 9000,
             "status": "pending", "created_at": "2026-12-04T07:10:00+05:30"},
        ])
        result = compute_business_analytics(
            data, 4, [], date(2026, 12, 1), date(2026, 12, 31), now=NOW,
        )
        self.assertEqual(result["total_recorded_demo_payment_minor"], 17500)
        self.assertEqual(result["successful_payment_count"], 4)
        self.assertEqual(result["cancelled_payment_count"], 2)
        self.assertEqual(result["cancelled_payment_amount_minor"], 5500)

    def test_selected_month_daily_revenue_has_every_day_and_unique_successes(self):
        daily = daily_revenue_for_month(record_data(), 2026, 12)
        self.assertEqual(len(daily), 31)
        self.assertEqual(daily[0]["successful_transactions"], 1)
        self.assertEqual(daily[0]["revenue_minor"], 1000)
        self.assertEqual(daily[1]["refund_minor"], 500)
        self.assertEqual(daily[1]["revenue_minor"], -500)
        self.assertEqual(daily[2]["successful_transactions"], 1)
        self.assertEqual(daily[2]["revenue_minor"], 2000)
        self.assertEqual(sum(row["revenue_minor"] for row in daily), 2500)


class _SqliteAnalyticsDb:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()


class BusinessAnalyticsLoadTests(unittest.TestCase):
    def test_loader_uses_database_records_without_sensitive_customer_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "analytics.sqlite"
            connection = sqlite3.connect(path)
            try:
                connection.executescript("""
                    CREATE TABLE Users(user_id INTEGER, name TEXT, phone TEXT, email TEXT, created_at TEXT);
                    CREATE TABLE Vehicles(vehicle_id INTEGER, registration_number TEXT, vehicle_type TEXT, created_at TEXT);
                    CREATE TABLE Parking_Bookings(booking_id TEXT, slot_id TEXT, start_time TEXT,
                      end_time TEXT, status TEXT, occupied INTEGER, created_at TEXT);
                    CREATE TABLE Payments(payment_id TEXT, booking_id TEXT, amount_minor INTEGER, status TEXT, created_at TEXT);
                    CREATE TABLE Booking_Extensions(transaction_id TEXT, booking_id TEXT, amount_minor INTEGER, status TEXT, created_at TEXT);
                    CREATE TABLE Refunds(refund_id TEXT, booking_id TEXT, amount_minor INTEGER, status TEXT, created_at TEXT);
                    CREATE TABLE Parking_Alerts(booking_id TEXT, created_at TEXT, vehicle_detected INTEGER);
                    CREATE TABLE Parking_Detection_Events(event_id TEXT, slot_id TEXT, validation TEXT,
                      review_status TEXT, reason_code TEXT, created_at TEXT);
                    CREATE TABLE Parking_Slot_Events(slot_id TEXT, event_type TEXT, created_at TEXT);
                    CREATE TABLE Emergency_Incidents(incident_id TEXT, status TEXT, created_at TEXT, updated_at TEXT);
                    INSERT INTO Users VALUES(1,'Private Name','9000000000','private@example.com','2026-12-01T00:00:00+05:30');
                    INSERT INTO Vehicles VALUES(1,'KL01AB1234','Car','2026-12-01T00:00:00+05:30');
                    INSERT INTO Parking_Bookings VALUES('B1','PARK-001','2026-12-01T08:00:00+05:30','2026-12-01T09:00:00+05:30','Reserved',0,'2026-12-01T00:00:00+05:30');
                    INSERT INTO Payments VALUES('P1','B1',500,'succeeded','2026-12-01T00:00:00+05:30');
                    INSERT INTO Booking_Extensions VALUES('E1','B1',100,'failed','2026-12-02T00:00:00+05:30');
                """)
                connection.commit()
            finally:
                connection.close()
            data = load_business_analytics_data(_SqliteAnalyticsDb(path))
            self.assertEqual(data["vehicle_count"], 1)
            self.assertEqual(data["vehicle_category_counts"], {"Car": 1})
            self.assertEqual(data["users"], [{"user_id": 1, "created_at": "2026-12-01T00:00:00+05:30"}])
            self.assertEqual(len(data["transactions"]), 2)
            self.assertNotIn("phone", data["users"][0])
            self.assertNotIn("registration_number", data["bookings"][0])


if __name__ == "__main__":
    unittest.main()
