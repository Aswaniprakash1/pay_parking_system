import unittest

import cv2
import numpy as np
import qrcode

from modules.qr_scanner import scan_qr_values


class QRScannerTests(unittest.TestCase):
    def test_valid_booking_qr_upload_decodes_token_payload(self):
        payload = "p1.PK-TEST.opaque-token-signature"
        image = np.asarray(qrcode.make(payload).convert("RGB"))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        self.assertEqual(scan_qr_values(image), [payload])

    def test_non_qr_image_has_no_decoded_payload(self):
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        self.assertEqual(scan_qr_values(image), [])


if __name__ == "__main__":
    unittest.main()
