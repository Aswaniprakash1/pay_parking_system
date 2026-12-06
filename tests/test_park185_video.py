import unittest
from pathlib import Path

import cv2

from config import PARKING_OCCUPANCY_MODEL
from modules.parking_occupancy import ParkingOccupancySmoother
from modules.parking_validation import load_slot_polygons


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARKING_VIDEO = PROJECT_ROOT / "data" / "uploads" / "0ed970906a0bc886_parking_slot_video1.mp4"


@unittest.skipUnless(
    PARKING_VIDEO.is_file() and PARKING_OCCUPANCY_MODEL.is_file(),
    "Requires the supplied full-size parking video and occupancy model.",
)
class Park185UploadedVideoTests(unittest.TestCase):
    def test_actual_video_validates_park185_as_occupied(self):
        capture = cv2.VideoCapture(str(PARKING_VIDEO))
        self.assertTrue(capture.isOpened())
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.assertEqual((width, height), (1920, 1080))

        polygons = load_slot_polygons(width, height)
        self.assertEqual(len(polygons), 396)
        self.assertIn("PARK-185", {slot["slot_id"] for slot in polygons})
        smoother = ParkingOccupancySmoother(
            fps=capture.get(cv2.CAP_PROP_FPS) or 30,
        )
        self.assertIsNotNone(smoother.model)

        frame_number = 0
        status_at_frame_425 = None
        states = {}
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            states = smoother.update(frame, polygons)
            if frame_number == 425:
                status_at_frame_425 = states["PARK-185"]
        capture.release()

        self.assertEqual(frame_number, frame_count)
        self.assertEqual(status_at_frame_425, "OCCUPIED")
        self.assertEqual(states["PARK-185"], "OCCUPIED")


if __name__ == "__main__":
    unittest.main()
