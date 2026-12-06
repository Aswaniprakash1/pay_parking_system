import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from config import PARKING_OCCUPANCY_MODEL, PARKING_REFERENCE_DIR
from modules.parking_occupancy import (
    ParkingOccupancySmoother,
    _svc_predict,
    load_mask_slot_polygons,
    load_occupancy_model,
    reference_view_match,
)
from modules.vehicle_visualization import _draw_capacity_panel


class ParkingMaskTests(unittest.TestCase):
    def test_mask_components_scale_with_frame_and_keep_separate_polygons(self) -> None:
        mask = np.zeros((100, 200), dtype=np.uint8)
        cv2.rectangle(mask, (10, 15), (50, 60), 255, cv2.FILLED)
        cv2.rectangle(mask, (100, 20), (145, 70), 255, cv2.FILLED)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            cv2.imwrite(str(path), mask)
            slots = load_mask_slot_polygons(path, 400, 200)

        self.assertEqual(len(slots), 2)
        self.assertEqual([slot["slot_id"] for slot in slots], ["PARK-001", "PARK-002"])
        self.assertTrue(np.all(slots[0]["points"][:, 0] <= 102))
        self.assertGreater(int(slots[1]["points"][:, 0].min()), 190)

    def test_mask_with_incompatible_aspect_ratio_is_rejected(self) -> None:
        mask = np.zeros((100, 200), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (50, 50), 255, cv2.FILLED)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            cv2.imwrite(str(path), mask)
            self.assertEqual(load_mask_slot_polygons(path, 200, 300), [])

    def test_supplied_masks_and_classifier_are_present_and_loadable(self) -> None:
        full = load_mask_slot_polygons(
            PARKING_REFERENCE_DIR / "mask_1920_1080.png", 1920, 1080
        )
        crop = load_mask_slot_polygons(PARKING_REFERENCE_DIR / "mask_crop.png", 380, 452)
        model = load_occupancy_model(PARKING_OCCUPANCY_MODEL)

        self.assertEqual(len(full), 396)
        self.assertEqual(len(crop), 14)
        self.assertEqual(model.support_vectors_.shape[1], 675)
        predicted, decisions = _svc_predict(model, np.zeros((2, 675), dtype=np.float32))
        self.assertEqual(predicted.shape, (2,))
        self.assertTrue(np.isfinite(decisions).all())

    def test_reference_view_check_rejects_same_aspect_different_alignment(self) -> None:
        reference = cv2.imread(
            str(PARKING_REFERENCE_DIR / "reference_full.jpg"), cv2.IMREAD_COLOR
        )
        mask_path = PARKING_REFERENCE_DIR / "mask_1920_1080.png"
        matched, metrics = reference_view_match(reference, mask_path)
        self.assertTrue(matched)
        self.assertGreater(metrics["inliers"], 40)

        height, width = reference.shape[:2]
        shifted = cv2.warpAffine(
            reference,
            np.asarray([[1, 0, width * 0.15], [0, 1, 0]], dtype=np.float32),
            (width, height),
        )
        matched, _ = reference_view_match(shifted, mask_path)
        self.assertFalse(matched)

    def test_classifier_occupancy_changes_only_after_smoothed_votes(self) -> None:
        smoother = ParkingOccupancySmoother(fps=1, sample_seconds=0.1)
        smoother.model = load_occupancy_model()
        slot = {
            "slot_id": "PARK-001",
            "points": np.asarray([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=np.int32),
        }
        frame = np.zeros((24, 24, 3), dtype=np.uint8)
        predictions = iter([0, 1, 1, 0, 0, 0])

        with patch(
            "modules.parking_occupancy._svc_predict",
            side_effect=lambda _model, features: (
                np.asarray([next(predictions)]), np.asarray([0.0])
            ),
        ):
            states = smoother.update(frame, [slot], force=True)
            self.assertEqual(states["PARK-001"], "PENDING")
            states = smoother.update(frame, [slot], force=True)
            self.assertEqual(states["PARK-001"], "PENDING")
            states = smoother.update(frame, [slot], force=True)
            self.assertEqual(states["PARK-001"], "OCCUPIED")
            smoother.update(frame, [slot], force=True)
            smoother.update(frame, [slot], force=True)
            states = smoother.update(frame, [slot], force=True)
            self.assertEqual(states["PARK-001"], "VACANT")

    def test_visual_motion_inside_slot_delays_occupied_classification(self) -> None:
        smoother = ParkingOccupancySmoother(fps=1, sample_seconds=0.1)
        smoother.model = load_occupancy_model()
        slot = {
            "slot_id": "PARK-001",
            "points": np.asarray([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=np.int32),
        }
        dark = np.zeros((24, 24, 3), dtype=np.uint8)
        bright = np.full((24, 24, 3), 255, dtype=np.uint8)
        predictions = iter([1, 1, 1])

        with patch(
            "modules.parking_occupancy._svc_predict",
            side_effect=lambda _model, features: (
                np.asarray([next(predictions)]), np.asarray([0.0])
            ),
        ):
            self.assertEqual(smoother.update(dark, [slot], force=True)["PARK-001"], "PENDING")
            self.assertEqual(smoother.update(bright, [slot], force=True)["PARK-001"], "PENDING")
            self.assertEqual(smoother.update(bright, [slot], force=True)["PARK-001"], "OCCUPIED")

    def test_capacity_hud_is_skipped_when_it_would_cover_dense_slot_maps(self) -> None:
        slots = load_mask_slot_polygons(
            PARKING_REFERENCE_DIR / "mask_crop.png", 380, 452
        )
        frame = np.full((452, 380, 3), 120, dtype=np.uint8)
        before = frame.copy()
        occupancy = {slot["slot_id"]: "OCCUPIED" for slot in slots}

        _draw_capacity_panel(frame, occupancy, [], slots)

        np.testing.assert_array_equal(frame, before)


if __name__ == "__main__":
    unittest.main()
