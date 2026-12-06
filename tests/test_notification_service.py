import unittest
from unittest.mock import patch

from modules.notification_service import send_admin_test_sms


class AdminTestSmsTests(unittest.TestCase):
    def test_missing_credentials_report_simulation_without_sending(self):
        with patch.dict("os.environ", {
            "TWILIO_ACCOUNT_SID": "", "TWILIO_AUTH_TOKEN": "", "TWILIO_FROM": ""
        }):
            result = send_admin_test_sms("+919876543210")
        self.assertEqual(result["status"], "simulated")
        self.assertIn("no real message was sent", result["detail"])

    def test_invalid_test_number_is_rejected(self):
        self.assertEqual(send_admin_test_sms("abc")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
