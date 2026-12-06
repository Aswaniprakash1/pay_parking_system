import unittest

from utils.table_display import records_to_csv, records_to_html


class TableDisplayTests(unittest.TestCase):
    def test_html_table_escapes_untrusted_values(self):
        html = records_to_html([{"Customer": "<script>alert(1)</script>", "Slot": "SLOT-01"}])
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)

    def test_csv_export_keeps_columns_and_rows(self):
        csv_text = records_to_csv([{"booking_id": "PK-1", "status": "Reserved"}])
        self.assertIn("booking_id,status", csv_text)
        self.assertIn("PK-1,Reserved", csv_text)


if __name__ == "__main__":
    unittest.main()
