import tempfile
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from modules.vehicle_tracking import (
    _verify_video_file,
    prepare_video_preview,
    process_video_file,
    track_frame,
    video_frames,
)
from modules import vehicle_tracking
from modules.parking_line_detection import detect_video_scene_boundaries
from modules.parking_validation import (
    _detect_video_segment_slots_cached,
    video_validation_layouts,
)


class VehicleTrackingVideoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_missing_configured_vehicle_model_fails_without_default_fallback(self) -> None:
        with patch.object(vehicle_tracking, "_model", None), \
             patch.object(vehicle_tracking, "VEHICLE_MODEL_CONFIGURED", True), \
             patch.object(vehicle_tracking, "YOLO_MODEL", str(self.directory / "missing.pt")):
            with self.assertRaisesRegex(RuntimeError, "weights file does not exist"):
                vehicle_tracking.get_model()

    def test_missing_ultralytics_reports_active_python_and_venv_command(self) -> None:
        with patch.object(vehicle_tracking, "_model", None), \
             patch.dict(sys.modules, {"ultralytics": None}):
            with self.assertRaisesRegex(RuntimeError, "active ParkAI interpreter") as error:
                vehicle_tracking.get_model()
        self.assertIn(sys.executable, str(error.exception))
        self.assertIn(".\\venv\\Scripts\\python.exe -m streamlit run app.py", str(error.exception))
        self.assertIn("python.exe -m pip install -r requirements.txt", str(error.exception))

    def test_configured_custom_vehicle_model_loads_path_and_model_classes(self) -> None:
        weights = self.directory / "topdown.pt"
        weights.write_bytes(b"weights placeholder for mocked loader")

        class CustomModel:
            names = {0: "car", 1: "truck", 2: "pedestrian"}

        loaded = []
        fake_ultralytics = types.SimpleNamespace(
            YOLO=lambda path: (loaded.append(path) or CustomModel())
        )
        with patch.object(vehicle_tracking, "_model", None), \
             patch.object(vehicle_tracking, "_vehicle_class_names", None), \
             patch.object(vehicle_tracking, "VEHICLE_MODEL_CONFIGURED", True), \
             patch.object(vehicle_tracking, "YOLO_MODEL", str(weights)), \
             patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
            model = vehicle_tracking.get_model()
            classes = vehicle_tracking._vehicle_class_names
        self.assertIsInstance(model, CustomModel)
        self.assertEqual(loaded, [str(weights.resolve())])
        self.assertEqual(classes, {0: "Car", 1: "Truck"})

    def create_source_video(self, path: Path, frame_count: int = 6) -> None:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            12.0,
            (64, 48),
        )
        self.assertTrue(writer.isOpened())
        try:
            for index in range(frame_count):
                writer.write(np.full((48, 64, 3), (index * 20) % 256, dtype=np.uint8))
        finally:
            writer.release()

    def test_output_verification_decodes_all_frames_not_only_metadata(self) -> None:
        class TruncatedCapture:
            def __init__(self, _path):
                self.frames = iter([
                    (True, np.zeros((48, 64, 3), dtype=np.uint8)),
                    (True, np.zeros((48, 64, 3), dtype=np.uint8)),
                    (False, None),
                ])

            @staticmethod
            def isOpened():
                return True

            def read(self):
                return next(self.frames)

            @staticmethod
            def get(prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 64
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 48
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return 3
                return 0

            @staticmethod
            def release():
                return None

        path = self.directory / "truncated.mp4"
        path.write_bytes(b"nonempty test fixture")
        with patch("modules.vehicle_tracking.cv2.VideoCapture", TruncatedCapture):
            with self.assertRaisesRegex(RuntimeError, "decodes to 2 frames; expected 3"):
                _verify_video_file(path, expected_frames=3, expected_size=(64, 48))

    def test_frame_annotation_error_prevents_output_from_being_marked_complete(self) -> None:
        source = self.directory / "annotation-error-source.avi"
        output = self.directory / "annotation-error-output.mp4"
        self.create_source_video(source)
        calls = 0

        def fail_first_frame(frame, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("simulated annotation failure")
            return frame.copy(), []

        with patch("modules.vehicle_tracking.track_frame", side_effect=fail_first_frame):
            result = process_video_file(
                source, output, lambda frame, detections: (frame, detections)
            )

        self.assertEqual(result["frame_count"], 6)
        self.assertEqual(result["frame_errors"], 1)
        self.assertFalse(result["complete"])
        self.assertTrue(output.is_file())
        self.assertEqual(self.count_video_frames(output), 6)

    def count_video_frames(self, path: Path) -> int:
        capture = cv2.VideoCapture(str(path))
        self.assertTrue(capture.isOpened())
        count = 0
        try:
            while True:
                ok, _ = capture.read()
                if not ok:
                    return count
                count += 1
        finally:
            capture.release()

    def test_video_preview_preserves_source_and_is_playable(self) -> None:
        source = self.directory / "original.avi"
        preview = self.directory / "preview.mp4"
        self.create_source_video(source)

        prepare_video_preview(source, preview)

        self.assertEqual(self.count_video_frames(source), 6)
        self.assertEqual(self.count_video_frames(preview), 6)

    def test_inference_resize_maps_vehicle_boxes_back_to_source_coordinates(self) -> None:
        class FakeBox:
            cls = np.asarray([2])
            conf = np.asarray([0.9])
            xyxy = np.asarray([[20.0, 10.0, 60.0, 40.0]])

        class FakeBoxes(list):
            id = None

        class FakeResult:
            boxes = FakeBoxes([FakeBox()])

            @staticmethod
            def plot():
                return np.zeros((50, 100, 3), dtype=np.uint8)

        class FakeModel:
            shape = None

            def track(self, frame, **_kwargs):
                self.shape = frame.shape[:2]
                return [FakeResult()]

        model = FakeModel()
        with patch("modules.vehicle_tracking.get_model", return_value=model):
            annotated, detections = track_frame(
                np.zeros((100, 200, 3), dtype=np.uint8),
                draw_model_annotations=True,
                inference_width=100,
            )

        self.assertEqual(model.shape, (50, 100))
        self.assertEqual(annotated.shape, (100, 200, 3))
        self.assertEqual(detections[0]["box"], [40.0, 20.0, 120.0, 80.0])

    def test_processing_tracks_all_frames_and_writes_complete_mp4(self) -> None:
        source = self.directory / "original.avi"
        output = self.directory / "annotated.mp4"
        self.create_source_video(source)
        frame_updates = []
        analyzed_frames = []

        def fake_track_frame(frame, persist=True, draw_model_annotations=True):
            detection = {
                "track_id": 7,
                "vehicle_type": "Car",
                "confidence": 0.9,
                "box": [1, 1, 20, 20],
                "validation": "Correctly Parked",
            }
            return frame.copy(), [detection]

        with patch("modules.vehicle_tracking.track_frame", side_effect=fake_track_frame):
            result = process_video_file(
                source,
                output,
                lambda frame, detections: (frame, detections),
                lambda index, total, frame, detections: frame_updates.append(index),
                track_analyzer=lambda frame, detections: (
                    analyzed_frames.append(len(detections)) or detections
                ),
            )

        self.assertEqual(result["frame_count"], 6)
        self.assertEqual(result["reported_frame_count"], 6)
        self.assertEqual(result["total_detections"], 6)
        self.assertEqual([item["track_id"] for item in result["tracked_vehicles"]], [7])
        self.assertEqual(result["total_unique_vehicles"], 1)
        self.assertEqual(result["currently_visible_vehicles"], 1)
        self.assertEqual(result["tracked_vehicles"][0]["first_seen_frame"], 1)
        self.assertEqual(result["tracked_vehicles"][0]["last_seen_frame"], 6)
        self.assertEqual(result["current_vehicles"][0]["track_id"], 7)
        self.assertEqual(frame_updates, list(range(1, 7)))
        self.assertEqual(analyzed_frames, [1] * 6)
        self.assertEqual(self.count_video_frames(output), 6)
        capture = cv2.VideoCapture(str(output))
        try:
            output_brightness = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                output_brightness.append(float(frame.mean()))
        finally:
            capture.release()
        self.assertEqual(len(output_brightness), 6)
        self.assertEqual(output_brightness, sorted(output_brightness))

    def test_annotated_video_does_not_macroblock_resize_slot_coordinates(self) -> None:
        source = self.directory / "parking-crop.avi"
        output = self.directory / "parking-crop-annotated.mp4"
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (380, 452)
        )
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(3):
                writer.write(np.zeros((452, 380, 3), dtype=np.uint8))
        finally:
            writer.release()

        with patch(
            "modules.vehicle_tracking.track_frame",
            side_effect=lambda frame, **kwargs: (frame.copy(), []),
        ):
            result = process_video_file(
                source, output, lambda frame, detections: (frame, detections)
            )

        capture = cv2.VideoCapture(str(output))
        try:
            self.assertTrue(capture.isOpened())
            self.assertEqual(
                (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                 int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
                (380, 452),
            )
        finally:
            capture.release()
        self.assertEqual(result["frame_count"], 3)

    def test_processing_does_not_stop_at_144_and_shows_the_final_frame(self) -> None:
        source = self.directory / "long-source.avi"
        output = self.directory / "long-annotated.mp4"
        self.create_source_video(source, frame_count=151)
        updates = []

        def fake_track_frame(frame, persist=True, draw_model_annotations=True):
            return frame.copy(), []

        with patch("modules.vehicle_tracking.track_frame", side_effect=fake_track_frame):
            result = process_video_file(
                source,
                output,
                lambda frame, detections: (frame, detections),
                lambda index, total, frame, detections: updates.append(index),
                preview_every_n_frames=40,
            )

        self.assertEqual(result["frame_count"], 151)
        self.assertEqual(result["reported_frame_count"], 151)
        self.assertEqual(updates, [40, 80, 120, 151])
        self.assertEqual(self.count_video_frames(output), 151)

    def test_frame_skip_keeps_ids_persistent_and_writes_every_source_frame(self) -> None:
        source = self.directory / "stride-source.avi"
        output = self.directory / "stride-output.mp4"
        self.create_source_video(source, frame_count=12)
        persist_values = []
        progress_frames = []

        def fake_track_frame(frame, persist=True, draw_model_annotations=True):
            persist_values.append(persist)
            return frame.copy(), [{
                "track_id": 17,
                "vehicle_type": "Car",
                "confidence": 0.9,
                "box": [1, 1, 20, 20],
            }]

        with patch("modules.vehicle_tracking.track_frame", side_effect=fake_track_frame):
            result = process_video_file(
                source,
                output,
                lambda frame, detections: (frame, detections),
                frame_skip=3,
                on_progress=lambda frame, *_: progress_frames.append(frame),
            )

        self.assertEqual(len(persist_values), 5)  # sampled frames plus a final-frame visibility refresh
        self.assertEqual(persist_values, [True] * 5)
        self.assertEqual(progress_frames, list(range(1, 13)))
        self.assertEqual(result["frame_count"], 12)
        self.assertTrue(result["complete"])
        self.assertEqual(self.count_video_frames(output), 12)

    def test_stop_event_saves_a_valid_partial_video_and_reports_cancelled(self) -> None:
        source = self.directory / "cancel-source.avi"
        output = self.directory / "cancel-output.mp4"
        self.create_source_video(source, frame_count=12)
        stop_event = threading.Event()

        def stop_after_three(frame_number, *_args):
            if frame_number == 3:
                stop_event.set()

        with patch(
            "modules.vehicle_tracking.track_frame",
            side_effect=lambda frame, **kwargs: (frame.copy(), []),
        ):
            result = process_video_file(
                source,
                output,
                lambda frame, detections: (frame, detections),
                stop_event=stop_event,
                on_progress=stop_after_three,
            )

        self.assertTrue(result["cancelled"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["frame_count"], 3)
        self.assertEqual(self.count_video_frames(output), 3)

    def test_one_frame_exception_is_logged_and_processing_continues(self) -> None:
        source = self.directory / "recover-source.avi"
        output = self.directory / "recover-output.mp4"
        self.create_source_video(source, frame_count=6)
        updates = []
        calls = 0

        def sometimes_fails(frame, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("synthetic frame failure")
            return frame.copy(), []

        with patch("modules.vehicle_tracking.track_frame", side_effect=sometimes_fails):
            with self.assertLogs("modules.vehicle_tracking", level="ERROR"):
                result = process_video_file(
                    source,
                    output,
                    lambda frame, detections: (frame, detections),
                    on_progress=lambda frame, *_: updates.append(frame),
                )
        self.assertFalse(result["complete"])
        self.assertEqual(result["frame_count"], 6)
        self.assertEqual(result["frame_errors"], 1)
        self.assertEqual(updates, list(range(1, 7)))
        self.assertEqual(self.count_video_frames(output), 6)

    def test_webcam_frame_iterator_preserves_tracking_across_frames(self) -> None:
        source = self.directory / "webcam_source.avi"
        self.create_source_video(source)
        persist_values = []

        def fake_track_frame(frame, persist=True, draw_model_annotations=True):
            persist_values.append(persist)
            return frame.copy(), [{"track_id": 11, "vehicle_type": "Car"}]

        with patch("modules.vehicle_tracking.track_frame", side_effect=fake_track_frame):
            frames = list(video_frames(str(source), max_seconds=5))

        self.assertEqual(len(frames), 6)
        self.assertEqual(persist_values, [True] * 6)
        self.assertEqual(
            [detections[0]["track_id"] for _, detections in frames],
            [11] * 6,
        )

    def test_file_frame_iterator_has_no_default_time_or_frame_cap(self) -> None:
        source = self.directory / "iterator-long-source.avi"
        self.create_source_video(source, frame_count=151)
        with patch(
            "modules.vehicle_tracking.track_frame",
            side_effect=lambda frame, **kwargs: (frame.copy(), []),
        ):
            frames = list(video_frames(str(source)))
        self.assertEqual(len(frames), 151)

    def test_two_scene_video_processes_both_views_and_switches_before_cut_frame(self) -> None:
        source = self.directory / "two-scenes.avi"
        output = self.directory / "two-scenes-annotated.mp4"
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 48)
        )
        self.assertTrue(writer.isOpened())
        try:
            for value in [45] * 36 + [210] * 36:
                writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
        finally:
            writer.release()

        boundaries = detect_video_scene_boundaries(source, sample_interval_seconds=0.5)
        self.assertEqual(boundaries[0], 0)
        self.assertEqual(len(boundaries), 2)
        self.assertGreaterEqual(boundaries[1], 30)
        self.assertLessEqual(boundaries[1], 42)
        _detect_video_segment_slots_cached.cache_clear()
        with (
            patch(
                "modules.parking_validation.detect_video_scene_boundaries",
                return_value=[0, 36],
            ),
            patch(
                "modules.parking_validation.detect_parking_slots_from_video",
                side_effect=lambda path, width, height, start_frame=0, end_frame=None: [
                    {
                        "slot_id": f"SCENE-{start_frame}",
                        "compatible_vehicle_type": "Any",
                        "points": np.asarray(
                            [[2, 2], [30, 2], [30, 40], [2, 40]], dtype=np.int32
                        ),
                    }
                ],
            ) as calibrate,
        ):
            layouts = video_validation_layouts(source, 64, 48)
        self.assertEqual([layout["start_frame"] for layout in layouts], [0, 36])
        self.assertEqual(
            [layout["slots"][0]["slot_id"] for layout in layouts],
            ["SCENE-0", "SCENE-36"],
        )
        self.assertEqual(
            [call.kwargs["start_frame"] for call in calibrate.call_args_list], [0, 36]
        )
        _detect_video_segment_slots_cached.cache_clear()
        transitions = []

        with patch(
            "modules.vehicle_tracking.track_frame",
            side_effect=lambda frame, **kwargs: (frame.copy(), []),
        ):
            result = process_video_file(
                source,
                output,
                lambda frame, detections: (frame, detections),
                preview_every_n_frames=24,
                scene_boundaries=boundaries[1:],
                on_scene_change=lambda frame_number, frame: transitions.append(
                    (frame_number, int(frame[0, 0, 0]))
                ),
            )

        self.assertEqual(result["frame_count"], 72)
        self.assertEqual(self.count_video_frames(output), 72)
        self.assertEqual(len(transitions), 1)
        self.assertGreaterEqual(transitions[0][0], 31)
        self.assertGreater(transitions[0][1], 200)

    def test_processing_rejects_an_unreadable_source(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Could not open uploaded video"):
            process_video_file(
                self.directory / "missing.avi",
                self.directory / "annotated.mp4",
                lambda frame, detections: (frame, detections),
            )


if __name__ == "__main__":
    unittest.main()
