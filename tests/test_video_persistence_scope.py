import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import modules.video_analysis_runner as runner
from modules.video_analysis_job import VideoAnalysisJob


class _Capture:
    def __init__(self, *_args):
        self.reads = 0

    def isOpened(self):
        return True

    def get(self, prop):
        import cv2

        return {
            cv2.CAP_PROP_FRAME_WIDTH: 1920,
            cv2.CAP_PROP_FRAME_HEIGHT: 1080,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_COUNT: 2,
        }.get(prop, 0)

    def read(self):
        self.reads += 1
        if self.reads == 1:
            return True, np.zeros((1080, 1920, 3), dtype=np.uint8)
        return False, None

    def release(self):
        pass


class _Validator:
    def __init__(self, **_kwargs):
        self.slot_states = {}
        self.stationary_frames = 0
        self.fps = 30.0

    def update(self, *_args):
        return []

    def summary(self):
        return {}

    def reset_for_scene(self):
        pass


class _Occupancy:
    def __init__(self, fps=30.0):
        del fps
        self.model = object()
        self.error = None
        self.history = {}
        self.states = {}

    def update(self, _frame, slots, **_kwargs):
        self.states = {slot["slot_id"]: "OCCUPIED" for slot in slots}
        self.history = {slot_id: deque([1, 1, 1]) for slot_id in self.states}
        return dict(self.states)

    def summary(self, slots):
        return {
            "total_slots": len(slots),
            "slots": {slot["slot_id"]: self.states.get(slot["slot_id"], "PENDING") for slot in slots},
        }


class _Database:
    def __init__(self, *, read_error=False):
        self.read_error = read_error
        self.saved = []

    def slot_observations(self, **_kwargs):
        if self.read_error:
            raise OSError("simulated read failure")
        return {"PARK-001": {"status": "OCCUPIED"}}

    def save_slot_observations(self, slots, source_key):
        self.saved.append((dict(slots), source_key))

    def save_detection_events(self, *_args):
        pass


class VideoPersistenceScopeTests(unittest.TestCase):
    def run_analysis(self, *, slots_count=396, persist_source=True, read_error=False, pending=False):
        slots = [
            {"slot_id": f"PARK-{index:03d}", "compatible_vehicle_type": "Any",
             "points": np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.int32)}
            for index in range(1, slots_count + 1)
        ]
        database = _Database(read_error=read_error)
        occupancy = _Occupancy()
        if pending:
            occupancy.model = None
        source_label = "supplied mask · mask_1920_1080.png" if persist_source else "supplied mask · mask_crop.png"

        def fake_process(_source, _destination, annotate, *, on_progress, **_kwargs):
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            for frame_number in (1, 2):
                annotated, detections = annotate(frame, [])
                on_progress(frame_number, 2, 30.0, 0, detections)
            return {
                "complete": True, "cancelled": False, "frame_count": 2,
                "reported_frame_count": 2, "frame_errors": 0,
            }

        job = VideoAnalysisJob("scope-test", 2, 30.0)
        with tempfile.TemporaryDirectory() as temp_dir, \
             patch.object(runner.cv2, "VideoCapture", _Capture), \
             patch.object(runner, "video_validation_layouts", return_value=[{
                 "start_frame": 0, "slots": slots, "source": source_label, "inferred": False,
             }]), \
             patch.object(runner, "ParkingValidationTracker", _Validator), \
             patch.object(runner, "ParkingOccupancySmoother", return_value=occupancy), \
             patch.object(runner, "annotate_frame", side_effect=lambda frame, detections, **_kwargs: (frame.copy(), detections)), \
             patch.object(runner, "process_video_file", side_effect=fake_process), \
             patch.object(runner, "database", database):
            result = runner.analyze_uploaded_video(
                Path(temp_dir) / "source.mp4", Path(temp_dir) / "annotated.mp4",
                "scope-test", frame_skip=1, inference_width=1280,
                preview_every_n_frames=1, job=job,
            )
        return result, database

    def test_aligned_layout_reads_and_updates_outer_persistence_state(self):
        result, database = self.run_analysis()
        self.assertEqual(result["result"]["frame_count"], 2)
        self.assertEqual(result["parking_summary"]["occupied_slots"], 396)
        self.assertGreaterEqual(len(database.saved), 1)

    def test_empty_pending_frames_do_not_overwrite_saved_states(self):
        result, database = self.run_analysis(pending=True)
        self.assertEqual(result["parking_summary"]["occupied_slots"], 0)
        self.assertEqual(database.saved, [])

    def test_cropped_layout_does_not_persist_facility_states(self):
        _result, database = self.run_analysis(slots_count=14, persist_source=False)
        self.assertEqual(database.saved, [])

    def test_saved_state_read_error_falls_back_without_stopping_analysis(self):
        result, database = self.run_analysis(read_error=True)
        self.assertEqual(result["result"]["frame_count"], 2)
        self.assertGreaterEqual(len(database.saved), 1)


if __name__ == "__main__":
    unittest.main()
