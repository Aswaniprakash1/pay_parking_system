import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from modules.live_webcam import LiveVehicleFrameProcessor, OpenCVCameraManager


class FakeCapture:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened and not self.released

    def set(self, *_args):
        return True

    def read(self):
        return True, np.zeros((24, 32, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class LiveVehicleProcessorTests(unittest.TestCase):
    def test_opencv_camera_uses_directshow_and_releases_on_stop(self) -> None:
        capture = FakeCapture()
        with patch("modules.live_webcam.cv2.VideoCapture", return_value=capture) as open_camera:
            camera = OpenCVCameraManager(idle_timeout_seconds=30)
            try:
                camera.start("session-a")
                open_camera.assert_called_once_with(0, cv2.CAP_DSHOW)
                frame = camera.read("session-a")
                self.assertEqual(frame.shape, (24, 32, 3))
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    camera.start("session-b")
                camera.stop("session-a")
                self.assertTrue(capture.released)
            finally:
                camera.shutdown()

    def test_live_frames_calibrate_once_and_keep_tracking_ids(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        detection = {
            "track_id": 12,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [5, 5, 30, 30],
        }
        polygon = {
            "slot_id": "SLOT-01",
            "compatible_vehicle_type": "Any",
            "points": np.asarray([[1, 1], [40, 1], [40, 45], [1, 45]], dtype=np.int32),
        }
        with (
            patch("modules.live_webcam.reset_tracker"),
            patch("modules.live_webcam.load_slot_polygons", return_value=[]),
            patch(
                "modules.live_webcam.track_frame",
                return_value=(frame.copy(), [detection]),
            ),
            patch(
                "modules.live_webcam.detect_parking_slots_from_frames",
                return_value=[polygon],
            ) as calibrate,
            patch(
                "modules.live_webcam.annotate_frame",
                side_effect=lambda image, items, **kwargs: (
                    image,
                    [{**items[0], "slot_id": "SLOT-01", "validation": "Correctly Parked"}],
                ),
            ) as annotate,
        ):
            processor = LiveVehicleFrameProcessor()
            for _ in range(17):
                processor.process(frame)
            snapshot = processor.snapshot()
            processor.stop()

        calibrate.assert_called_once()
        self.assertEqual(len(calibrate.call_args.args[0]), 9)
        self.assertEqual(annotate.call_args.kwargs["polygons"], [polygon])
        self.assertTrue(snapshot["layout_calibrated"])
        self.assertEqual(snapshot["frame_count"], 17)
        self.assertEqual(len(snapshot["unique_vehicles"]), 1)
        self.assertEqual(snapshot["unique_vehicles"][0]["track_id"], 12)

    def test_streaming_frames_keep_unique_ids_and_release_tracker(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        detections = [
            {
                "track_id": 12,
                "vehicle_type": "Car",
                "confidence": 0.9,
                "box": [5, 5, 30, 30],
            }
        ]
        with (
            patch("modules.live_webcam.reset_tracker") as reset,
            patch(
                "modules.live_webcam.track_frame",
                return_value=(frame.copy(), detections),
            ) as track,
            patch(
                "modules.live_webcam.annotate_frame",
                side_effect=lambda image, items, **kwargs: (
                    image,
                    [{**items[0], "validation": "Unassigned Vehicle", "slot_id": None}],
                ),
            ),
        ):
            processor = LiveVehicleFrameProcessor()
            processor.process(frame)
            processor.process(frame)
            snapshot = processor.snapshot()
            processor.stop()
            stopped_frame = processor.process(frame)

        self.assertEqual(reset.call_count, 2)
        self.assertEqual(track.call_count, 2)
        self.assertEqual(snapshot["frame_count"], 2)
        self.assertEqual(snapshot["current_count"], 1)
        self.assertEqual(len(snapshot["unique_vehicles"]), 1)
        self.assertEqual(snapshot["active_tracking_ids"], 1)
        self.assertEqual(snapshot["class_counts"]["Car"], 1)
        np.testing.assert_array_equal(stopped_frame, frame)

    def test_inference_errors_are_reported_in_processor_stats(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        with (
            patch("modules.live_webcam.reset_tracker"),
            patch(
                "modules.live_webcam.track_frame",
                side_effect=RuntimeError("model unavailable"),
            ),
        ):
            processor = LiveVehicleFrameProcessor()
            result = processor.process(frame)
            snapshot = processor.snapshot()
            processor.stop()

        np.testing.assert_array_equal(result, frame)
        self.assertEqual(snapshot["error"], "model unavailable")

    def test_annotated_webcam_frames_are_recorded_and_finalized_as_mp4(self) -> None:
        frame = np.full((48, 64, 3), 80, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "webcam.mp4"
            processor = LiveVehicleFrameProcessor(recording_path=output, recording_fps=6)
            with (
                patch(
                    "modules.live_webcam.track_frame",
                    side_effect=lambda image, **_kwargs: (image.copy(), []),
                ),
                patch(
                    "modules.live_webcam.annotate_frame",
                    side_effect=lambda image, items, **_kwargs: (image.copy(), items),
                ),
            ):
                for _ in range(4):
                    processor.process(frame)
                processor.stop()

            self.assertTrue(output.is_file())
            self.assertEqual(processor.recorded_frames, 4)
            capture = cv2.VideoCapture(str(output))
            try:
                ok, recorded = capture.read()
                self.assertTrue(ok)
                self.assertEqual(recorded.shape[:2], frame.shape[:2])
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
