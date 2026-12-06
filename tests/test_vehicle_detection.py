import unittest
from unittest.mock import patch
from datetime import timedelta

import cv2
import numpy as np

from config import VEHICLE_CLASSES, YOLO_CONFIDENCE, YOLO_IMAGE_SIZE, YOLO_NMS_IOU
from utils.helpers import now_local
from modules.parking_line_detection import ParkingLineDetector
from modules.parking_validation import (
    ParkingValidationTracker,
    _detect_stalls_from_frames,
    load_slot_polygons,
    _match_detections_to_slots,
    parking_slot_occupancy,
    validate_detections,
    video_slot_polygons,
    video_validation_layout,
)
from modules.vehicle_tracking import detect_frame, track_frame
from modules.vehicle_visualization import (
    _draw_capacity_panel,
    _draw_vehicle_label,
    annotate_frame,
    _rectangles_overlap,
)


class FakeBoxValue:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def tolist(self):
        return self.value


class FakeBox:
    def __init__(self, class_id, confidence, coordinates):
        self.cls = [FakeBoxValue(class_id)]
        self.conf = [FakeBoxValue(confidence)]
        self.xyxy = [FakeBoxValue(coordinates)]


class FakeBoxes(list):
    def __init__(self, boxes, track_ids):
        super().__init__(boxes)
        self.id = None if track_ids is None else [FakeBoxValue(track_id) for track_id in track_ids]


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes
        self.plot_calls = 0

    def plot(self):
        self.plot_calls += 1
        return np.full((40, 60, 3), 255, dtype=np.uint8)


class FakeModel:
    def __init__(self, result):
        self.result = result
        self.track_options = None

    def track(self, frame, **options):
        self.track_options = options
        return [self.result]


class EmptyBookings:
    def list_bookings(self):
        return []


class VehicleDetectionTests(unittest.TestCase):
    def test_unassigned_uploaded_video_tracker_skips_booking_query_per_frame(self) -> None:
        class DatabaseMustNotBeRead:
            def list_bookings(self):
                raise AssertionError("unassigned video validation should not query bookings")

        tracker = ParkingValidationTracker(require_assignment=False)
        validated = tracker.update([], [], (48, 64, 3), db=DatabaseMustNotBeRead())
        self.assertEqual(validated, [])

    def setUp(self) -> None:
        self.polygons = [
            {
                "slot_id": "SLOT-A",
                "compatible_vehicle_type": "Car",
                "points": np.asarray(
                    [[10, 10], [50, 10], [50, 50], [10, 50]],
                    dtype=np.int32,
                ),
            },
            {
                "slot_id": "SLOT-B",
                "compatible_vehicle_type": "Bus",
                "points": np.asarray(
                    [[70, 10], [110, 10], [110, 50], [70, 50]],
                    dtype=np.int32,
                ),
            },
        ]

    def test_tracking_uses_nms_thresholds_and_keeps_one_detection_per_id(self) -> None:
        boxes = FakeBoxes(
            [
                FakeBox(2, 0.62, [12, 12, 32, 32]),
                FakeBox(2, 0.91, [13, 13, 33, 33]),
                FakeBox(2, 0.78, [75, 12, 100, 40]),
            ],
            [8, 8, 9],
        )
        result = FakeResult(boxes)
        model = FakeModel(result)
        # Keep every mocked xyxy box inside the input frame, as Ultralytics
        # returns coordinates in this original frame space.
        frame = np.zeros((120, 140, 3), dtype=np.uint8)

        with patch("modules.vehicle_tracking.get_model", return_value=model):
            output, detections = track_frame(
                frame, persist=True, draw_model_annotations=False
            )

        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["track_id"], 8)
        self.assertEqual(detections[0]["confidence"], 0.91)
        self.assertEqual(model.track_options["conf"], YOLO_CONFIDENCE)
        self.assertEqual(model.track_options["iou"], YOLO_NMS_IOU)
        self.assertEqual(model.track_options["imgsz"], YOLO_IMAGE_SIZE)
        self.assertTrue(model.track_options["agnostic_nms"])
        self.assertEqual(model.track_options["tracker"], "bytetrack.yaml")
        self.assertEqual(result.plot_calls, 0)
        np.testing.assert_array_equal(output, frame)

    def test_custom_detector_class_ids_are_forwarded_to_yolo_tracker(self) -> None:
        result = FakeResult(FakeBoxes(
            [FakeBox(0, .9, [10, 10, 30, 30]), FakeBox(1, .8, [40, 10, 60, 30])],
            [101, 102],
        ))
        model = FakeModel(result)
        with patch("modules.vehicle_tracking._vehicle_class_names", {0: "Car", 1: "Truck"}), \
             patch("modules.vehicle_tracking.get_model", return_value=model):
            _, detections = track_frame(np.zeros((80, 100, 3), np.uint8), draw_model_annotations=False)
        self.assertEqual(model.track_options["classes"], [0, 1])
        self.assertEqual([item["vehicle_type"] for item in detections], ["Car", "Truck"])
        self.assertEqual([item["track_id"] for item in detections], [101, 102])

    def test_detector_only_path_does_not_start_byte_track(self) -> None:
        class DetectorOnly:
            def __init__(self):
                self.options = None

            def predict(self, frame, **options):
                self.options = options
                return [FakeResult(FakeBoxes([FakeBox(0, .92, [2, 3, 20, 22])], None))]

        model = DetectorOnly()
        frame = np.zeros((50, 80, 3), np.uint8)
        with patch("modules.vehicle_tracking._vehicle_class_names", {0: "Car"}), \
             patch("modules.vehicle_tracking.get_model", return_value=model):
            returned_frame, detections = detect_frame(frame)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["track_id"], None)
        self.assertEqual(detections[0]["vehicle_type"], "Car")
        self.assertEqual(model.options["classes"], [0])
        np.testing.assert_array_equal(returned_frame, frame)

    def test_slot_occupancy_and_outside_parking_statuses(self) -> None:
        detections = [
            {
                "track_id": 1,
                "vehicle_type": "Car",
                "confidence": 0.9,
                "box": [20, 20, 40, 40],
            },
            {
                "track_id": 2,
                "vehicle_type": "Car",
                "confidence": 0.8,
                "box": [120, 60, 145, 85],
            },
        ]
        shape = (100, 160, 3)

        occupancy = parking_slot_occupancy(detections, shape, self.polygons)
        validated = validate_detections(
            detections, shape, EmptyBookings(), polygons=self.polygons
        )

        self.assertEqual(
            occupancy,
            [
                {"slot_id": "SLOT-A", "status": "OCCUPIED"},
                {"slot_id": "SLOT-B", "status": "VACANT"},
            ],
        )
        self.assertEqual(validated[0]["validation"], "Unassigned Vehicle")
        self.assertEqual(validated[1]["validation"], "Wrongly Parked")

    def test_ground_contact_inside_wins_when_full_vehicle_box_overlap_is_small(self) -> None:
        slot = {
            "slot_id": "PERSPECTIVE-SLOT",
            "compatible_vehicle_type": "Any",
            "points": np.asarray(
                [[35, 25], [65, 25], [65, 70], [35, 70]], dtype=np.int32
            ),
        }
        detection = {
            "track_id": 31,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [0, 10, 100, 30],
        }

        match = _match_detections_to_slots([detection], [slot])[0]
        self.assertEqual(match[0], 0)
        self.assertTrue(match[3])
        self.assertFalse(match[4])
        self.assertLess(match[1], 0.20)

        tracker = ParkingValidationTracker(
            fps=1, initial_check_grace=True
        )
        validated = tracker.update(
            [detection], [slot], (100, 120, 3), EmptyBookings()
        )
        self.assertEqual(validated[0]["validation"], "Correctly Parked")
        self.assertEqual(validated[0]["slot_id"], "PERSPECTIVE-SLOT")
        self.assertEqual(tracker.summary()["occupied_slots"], 1)

    def test_small_boundary_offset_is_allowed_but_far_outside_is_wrong(self) -> None:
        slot = {
            "slot_id": "TOLERANT-SLOT",
            "compatible_vehicle_type": "Any",
            "points": np.asarray(
                [[10, 10], [50, 10], [50, 50], [10, 50]], dtype=np.int32
            ),
        }
        slightly_outside = {
            "track_id": 32,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [20, 35, 40, 53],
        }
        self.assertIn(0, _match_detections_to_slots([slightly_outside], [slot]))
        trusted_tracker = ParkingValidationTracker(
            fps=1, initial_check_grace=True
        )
        tolerated = trusted_tracker.update(
            [slightly_outside], [slot], (100, 100, 3), EmptyBookings()
        )
        self.assertEqual(tolerated[0]["validation"], "Correctly Parked")

        far_outside = {**slightly_outside, "box": [20, 65, 40, 85]}
        outside_tracker = ParkingValidationTracker(
            fps=1, stationary_seconds=1
        )
        outside_tracker.update(
            [far_outside], [slot], (100, 100, 3), EmptyBookings()
        )
        outside = outside_tracker.update(
            [far_outside], [slot], (100, 100, 3), EmptyBookings()
        )
        self.assertEqual(outside[0]["validation"], "Wrongly Parked")

    def test_ground_contact_spilling_into_adjacent_slot_is_wrong_and_occupied(self) -> None:
        slots = [
            {
                "slot_id": "LEFT",
                "compatible_vehicle_type": "Any",
                "points": np.asarray(
                    [[0, 0], [50, 0], [50, 80], [0, 80]], dtype=np.int32
                ),
            },
            {
                "slot_id": "RIGHT",
                "compatible_vehicle_type": "Any",
                "points": np.asarray(
                    [[50, 0], [100, 0], [100, 80], [50, 80]], dtype=np.int32
                ),
            },
        ]
        detection = {
            "track_id": 33,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [10, 10, 90, 60],
        }
        matches = _match_detections_to_slots([detection], slots)
        self.assertTrue(matches[0][4])
        tracker = ParkingValidationTracker(
            fps=1, initial_check_grace=True
        )
        validated = tracker.update(
            [detection], slots, (100, 100, 3), EmptyBookings()
        )
        self.assertEqual(validated[0]["validation"], "Wrongly Parked")
        self.assertEqual(validated[0]["reason_code"], "LINE_CROSSING")
        self.assertEqual(tracker.summary()["occupied_slots"], 1)

    def test_dominant_ground_contact_in_neighboring_bay_is_correct_when_unassigned(self) -> None:
        slots = [
            {
                "slot_id": "LEFT",
                "compatible_vehicle_type": "Car",
                "points": np.asarray([[0, 0], [50, 0], [50, 80], [0, 80]], dtype=np.int32),
            },
            {
                "slot_id": "RIGHT",
                "compatible_vehicle_type": "Truck",
                "points": np.asarray([[50, 0], [100, 0], [100, 80], [50, 80]], dtype=np.int32),
            },
        ]
        detection = {
            "track_id": 34,
            "vehicle_type": "Motorcycle",
            "confidence": 0.9,
            "box": [48, 10, 90, 60],
        }
        tracker = ParkingValidationTracker(fps=1, initial_check_grace=True)
        validated = tracker.update(
            [detection], slots, (100, 100, 3), EmptyBookings()
        )
        self.assertEqual(validated[0]["slot_id"], "RIGHT")
        self.assertEqual(validated[0]["validation"], "Correctly Parked")

    def test_adjacent_parked_vehicles_keep_distinct_slots_in_camera_map(self) -> None:
        slots, _, _ = video_validation_layout(
            "parking-demo.mp4", 1280, 720, use_configured_layout=True
        )
        detections = [
            {
                "track_id": 41,
                "vehicle_type": "Motorcycle",
                "confidence": 0.9,
                "box": [1055, 70, 1177, 215],
            },
            {
                "track_id": 42,
                "vehicle_type": "Car",
                "confidence": 0.9,
                "box": [1173, 27, 1279, 214],
            },
        ]
        tracker = ParkingValidationTracker(fps=1, initial_check_grace=True)
        validated = tracker.update(detections, slots, (720, 1280, 3), EmptyBookings())
        self.assertEqual([item["slot_id"] for item in validated], ["PARK-078", "PARK-080"])
        self.assertEqual(
            [item["validation"] for item in validated],
            ["Correctly Parked", "Correctly Parked"],
        )

    def test_yolo11n_vehicle_weights_and_inference_resolution_are_configured(self) -> None:
        self.assertEqual(VEHICLE_CLASSES, {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"})
        self.assertEqual(YOLO_IMAGE_SIZE, 1280)
        self.assertTrue(str(__import__("config").YOLO_MODEL).endswith("yolo11n.pt"))

    def test_facility_bay_map_matches_the_vehicle_to_its_named_slot_at_video_size(self) -> None:
        slots, source, inferred = video_validation_layout(
            "parking-demo.mp4", 1920, 1080, use_configured_layout=True
        )
        detection = {
            "track_id": 34,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [545, 455, 600, 475],
        }

        matches = _match_detections_to_slots([detection], slots)
        self.assertEqual(source, "configured facility")
        self.assertFalse(inferred)
        self.assertEqual(len(slots), 396)
        self.assertEqual(slots[matches[0][0]]["slot_id"], "PARK-145")
        self.assertTrue(matches[0][3])
        self.assertFalse(matches[0][4])

        now = now_local()
        booking = {
            "booking_id": "PK-PARK-145",
            "slot_id": "PARK-145",
            "status": "Reserved",
            "start_time": (now - timedelta(minutes=1)).isoformat(),
            "end_time": (now + timedelta(minutes=30)).isoformat(),
            "vehicle_type": "Car",
        }

        class SlotThreeBooking:
            def list_bookings(self):
                return [booking]

        tracker = ParkingValidationTracker(
            fps=1,
            initial_check_grace=True,
            require_assignment=True,
        )
        validated = tracker.update(
            [detection], slots, (1080, 1920, 3), SlotThreeBooking()
        )
        self.assertEqual(validated[0]["validation"], "Correctly Parked")
        self.assertEqual(validated[0]["slot_id"], "PARK-145")

    def test_vehicle_overlapping_neighbor_slots_gets_one_best_assignment(self) -> None:
        polygons = [
            {
                "slot_id": "LEFT",
                "compatible_vehicle_type": "Car",
                "points": np.asarray([[0, 0], [50, 0], [50, 60], [0, 60]]),
            },
            {
                "slot_id": "RIGHT",
                "compatible_vehicle_type": "Car",
                "points": np.asarray([[50, 0], [100, 0], [100, 60], [50, 60]]),
            },
        ]
        detections = [
            {
                "track_id": 1,
                "vehicle_type": "Car",
                "confidence": 0.9,
                "box": [25, 10, 60, 50],
            }
        ]

        matches = _match_detections_to_slots(detections, polygons)
        occupancy = parking_slot_occupancy(detections, (70, 120, 3), polygons)

        self.assertEqual(len(matches), 1)
        self.assertEqual(polygons[matches[0][0]]["slot_id"], "LEFT")
        self.assertEqual(
            [slot["status"] for slot in occupancy], ["OCCUPIED", "VACANT"]
        )

    def test_stationary_threshold_prevents_instant_wrong_park_classification(self) -> None:
        tracker = ParkingValidationTracker(fps=1, stationary_seconds=2)
        detection = {
            "track_id": 6,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [120, 60, 145, 85],
        }
        first = tracker.update(
            [detection], self.polygons, (100, 160, 3), EmptyBookings()
        )
        second = tracker.update(
            [detection], self.polygons, (100, 160, 3), EmptyBookings()
        )
        third = tracker.update(
            [detection], self.polygons, (100, 160, 3), EmptyBookings()
        )

        self.assertEqual(first[0]["validation"], "Moving / Entering")
        self.assertEqual(second[0]["validation"], "Moving / Entering")
        self.assertEqual(third[0]["validation"], "Wrongly Parked")

    def test_stationary_vehicle_inside_slot_is_correctly_parked(self) -> None:
        tracker = ParkingValidationTracker(fps=1, stationary_seconds=2)
        detection = {
            "track_id": 7,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [20, 20, 40, 40],
        }
        first = tracker.update(
            [detection], self.polygons, (100, 160, 3), EmptyBookings()
        )
        tracker.update([detection], self.polygons, (100, 160, 3), EmptyBookings())
        third = tracker.update(
            [detection], self.polygons, (100, 160, 3), EmptyBookings()
        )

        self.assertEqual(first[0]["validation"], "Moving / Entering")
        self.assertEqual(third[0]["validation"], "Correctly Parked")
        self.assertEqual(tracker.summary()["occupied_slots"], 1)

    def test_movement_speed_is_smoothed_and_reported_in_pixels_per_second(self) -> None:
        tracker = ParkingValidationTracker(
            fps=10, stationary_seconds=0.5, movement_threshold_px_s=6
        )
        detection = {
            "track_id": 77, "vehicle_type": "Car", "confidence": .9,
            "box": [10, 20, 30, 40],
        }
        tracker.update([detection], [], (100, 160, 3), EmptyBookings())
        tracker.update(
            [{**detection, "box": [20, 20, 40, 40]}], [], (100, 160, 3), EmptyBookings()
        )
        moving = tracker.update(
            [{**detection, "box": [30, 20, 50, 40]}], [], (100, 160, 3), EmptyBookings()
        )[0]
        self.assertGreater(moving["speed_px_s"], 6)
        self.assertTrue(moving["moving"])
        self.assertFalse(moving["stationary"])

    def test_configured_camera_check_requires_the_booked_bay_and_class(self) -> None:
        now = now_local()
        booking = {
            "booking_id": "PK-TEST",
            "slot_id": "SLOT-A",
            "status": "Reserved",
            "start_time": (now - timedelta(minutes=1)).isoformat(),
            "end_time": (now + timedelta(minutes=30)).isoformat(),
            "vehicle_type": "Car",
        }

        class CurrentBookings:
            def list_bookings(self):
                return [booking]

        detection = {
            "track_id": 19,
            "vehicle_type": "Car",
            "confidence": 0.9,
            "box": [20, 20, 40, 40],
        }
        tracker = ParkingValidationTracker(
            fps=1, stationary_seconds=1, initial_check_grace=True, require_assignment=True
        )
        match = tracker.update([detection], self.polygons, (70, 120, 3), CurrentBookings())[0]
        self.assertEqual(match["validation"], "Correctly Parked")
        self.assertTrue(match["booking_assignment_verified"])
        self.assertFalse(match["plate_identity_verified"])

        booking["slot_id"] = "SLOT-B"
        tracker = ParkingValidationTracker(
            fps=1, stationary_seconds=1, initial_check_grace=True, require_assignment=True
        )
        mismatch = tracker.update([detection], self.polygons, (70, 120, 3), CurrentBookings())[0]
        self.assertEqual(mismatch["validation"], "Unassigned Vehicle")

    def test_missing_video_does_not_invent_a_fixed_slot_layout(self) -> None:
        slots, source = video_slot_polygons(
            "missing-parking-video.mp4", 1280, 720
        )

        self.assertEqual(source, "not detected")
        self.assertEqual(slots, [])

    def test_video_layout_detector_returns_observed_not_configured_slot_count(self) -> None:
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        for x in (20, 80, 140, 200):
            cv2.line(frame, (x, 25), (x + 8, 170), (255, 255, 255), 3)

        slots = _detect_stalls_from_frames([frame, frame.copy(), frame.copy()])

        self.assertEqual(len(slots), 3)
        self.assertEqual(
            [slot["slot_id"] for slot in slots],
            ["VIDEO-01", "VIDEO-02", "VIDEO-03"],
        )

    def test_line_detector_generates_dynamic_counts_without_a_slot_cap(self) -> None:
        detector = ParkingLineDetector()
        for divider_count, expected_spaces in ((5, 4), (7, 6), (11, 10)):
            frame = np.full((400, 600, 3), 80, dtype=np.uint8)
            for x in np.linspace(50, 550, divider_count).astype(int):
                cv2.line(frame, (x, 100), (x + 20, 300), (240, 240, 240), 5)

            slots = detector.detect_slots_from_frames([frame, frame.copy()])

            self.assertEqual(len(slots), expected_spaces)
            self.assertEqual(
                [slot["slot_id"] for slot in slots],
                [f"SLOT-{index:02d}" for index in range(1, expected_spaces + 1)],
            )

    def test_automatic_bay_polygons_follow_the_painted_dividers(self) -> None:
        frame = np.full((600, 900, 3), 75, dtype=np.uint8)
        divider_x = (200, 345, 490, 635, 780)
        for x in divider_x:
            cv2.line(frame, (x, 150), (x + 36, 520), (245, 245, 245), 7)
        cv2.line(frame, (180, 150), (820, 150), (245, 245, 245), 5)
        cv2.line(frame, (220, 520), (860, 520), (245, 245, 245), 5)

        slots = ParkingLineDetector().detect_slots_from_frames([frame, frame.copy()])

        self.assertEqual(len(slots), len(divider_x) - 1)
        first = slots[0]["points"]
        self.assertGreater(int(first[:, 1].max() - first[:, 1].min()), 300)
        self.assertTrue(np.all((first[:, 1] >= 145) & (first[:, 1] <= 525)))
        self.assertLess(abs(int(first[0, 0]) - divider_x[0]), 12)
        self.assertLess(abs(int(first[1, 0]) - divider_x[1]), 12)

        parked = {
            "track_id": 91, "vehicle_type": "Car", "confidence": .94,
            "box": [230, 230, 315, 500],
        }
        tracker = ParkingValidationTracker(fps=1, initial_check_grace=True)
        good = tracker.update([parked], slots, frame.shape, EmptyBookings())[0]
        self.assertEqual(good["validation"], "Correctly Parked")

        crossing = {**parked, "track_id": 92, "box": [290, 230, 460, 500]}
        tracker = ParkingValidationTracker(fps=1, initial_check_grace=True)
        bad = tracker.update([crossing], slots, frame.shape, EmptyBookings())[0]
        self.assertEqual(bad["validation"], "Wrongly Parked")
        self.assertEqual(bad["reason_code"], "LINE_CROSSING")

    def test_horizontal_stall_columns_create_cells_between_spines_and_rungs(self) -> None:
        frame = np.full((600, 900, 3), 70, dtype=np.uint8)
        for x in (100, 300, 500, 700):
            cv2.line(frame, (x, 70), (x, 550), (245, 245, 245), 7)
        for y in (120, 220, 320, 420, 520):
            cv2.line(frame, (100, y), (700, y), (245, 245, 245), 5)

        slots = ParkingLineDetector().detect_slots_from_frames([frame, frame.copy()])

        self.assertEqual(len(slots), 12)
        first = slots[0]["points"]
        self.assertLess(int(first[:, 1].max() - first[:, 1].min()), 120)
        self.assertGreater(int(first[:, 0].max() - first[:, 0].min()), 180)

        parked = {
            "track_id": 95, "vehicle_type": "Car", "confidence": .95,
            "box": [120, 135, 270, 205],
        }
        tracker = ParkingValidationTracker(fps=1, initial_check_grace=True)
        good = tracker.update([parked], slots, frame.shape, EmptyBookings())[0]
        self.assertEqual(good["validation"], "Correctly Parked")

        crossing = {**parked, "track_id": 96, "box": [265, 135, 335, 205]}
        tracker = ParkingValidationTracker(fps=1, initial_check_grace=True)
        bad = tracker.update([crossing], slots, frame.shape, EmptyBookings())[0]
        self.assertEqual(bad["validation"], "Wrongly Parked")
        self.assertEqual(bad["reason_code"], "LINE_CROSSING")

    def test_visual_overlay_separates_slot_and_vehicle_colors(self) -> None:
        detection = {
            "track_id": 3,
            "vehicle_type": "Car",
            "confidence": 0.88,
            "box": [20, 20, 40, 40],
            "validation": "Wrongly Parked",
        }
        frame = np.zeros((70, 130, 3), dtype=np.uint8)
        with (
            patch(
                "modules.vehicle_visualization.load_slot_polygons",
                return_value=self.polygons,
            ),
            patch(
                "modules.vehicle_visualization.validate_detections",
                return_value=[detection],
            ),
        ):
            annotated, validated = annotate_frame(frame, [detection])

        self.assertEqual(validated[0]["validation"], "Wrongly Parked")
        self.assertTupleEqual(tuple(annotated[20, 20]), (40, 45, 225))
        slot_boundary = annotated[10, 30]
        self.assertGreater(int(slot_boundary[2]), int(slot_boundary[1]))
        self.assertGreater(int(slot_boundary[2]), int(slot_boundary[0]))

    def test_correctly_parked_vehicle_uses_green_box(self) -> None:
        detection = {
            "track_id": 4,
            "vehicle_type": "Car",
            "confidence": 0.91,
            "box": [20, 20, 40, 40],
            "validation": "Correctly Parked",
            "slot_id": "SLOT-A",
        }
        frame = np.zeros((70, 130, 3), dtype=np.uint8)
        with (
            patch(
                "modules.vehicle_visualization.load_slot_polygons",
                return_value=self.polygons,
            ),
            patch(
                "modules.vehicle_visualization.validate_detections",
                return_value=[detection],
            ),
        ):
            annotated, validated = annotate_frame(frame, [detection])

        self.assertEqual(validated[0]["validation"], "Correctly Parked")
        self.assertTupleEqual(tuple(annotated[30, 20]), (45, 170, 55))

    def test_compact_overlay_draws_parked_boxes_without_redundant_labels(self) -> None:
        detections = [
            {
                "track_id": index,
                "vehicle_type": "Vehicle",
                "confidence": 0.9,
                "box": [index, 10, index + 20, 30],
                "slot_id": f"SLOT-{index}",
                "validation": "Correctly Parked",
                "stationary": True,
            }
            for index in range(1, 50)
        ]
        frame = np.zeros((64, 128, 3), dtype=np.uint8)
        with (
            patch("modules.vehicle_visualization.validate_detections", return_value=detections),
            patch("modules.vehicle_visualization.parking_slot_occupancy", return_value=[]),
            patch("modules.vehicle_visualization._draw_vehicle_label") as draw_label,
        ):
            annotated, _ = annotate_frame(frame, detections, polygons=[], compact=True)
        self.assertGreater(np.count_nonzero(annotated), 0)
        draw_label.assert_not_called()

    def test_capacity_panel_shows_slot_and_vehicle_totals(self) -> None:
        frame = np.zeros((320, 640, 3), dtype=np.uint8)
        detections = [
            {"validation": "Correctly Parked"},
            {"validation": "Wrongly Parked"},
        ]
        _draw_capacity_panel(
            frame,
            {"SLOT-01": "OCCUPIED", "SLOT-02": "VACANT"},
            detections,
        )

        self.assertGreater(int(np.count_nonzero(frame[:180, :240])), 0)

    def test_vehicle_label_placement_avoids_existing_label_rectangles(self) -> None:
        image = np.zeros((240, 400, 3), dtype=np.uint8)
        reserved = []
        first = _draw_vehicle_label(
            image,
            ("Car 0.91 · ID 8", "WRONGLY PARKED"),
            (100, 100, 180, 160),
            (40, 45, 225),
            reserved,
        )
        second = _draw_vehicle_label(
            image,
            ("Bus 0.87 · ID 9", "UNASSIGNED VEHICLE"),
            (105, 110, 190, 170),
            (190, 75, 190),
            reserved,
        )

        self.assertFalse(_rectangles_overlap(first, second))
        self.assertGreaterEqual(second[0], 0)
        self.assertGreaterEqual(second[1], 0)
        self.assertLessEqual(second[2], image.shape[1])
        self.assertLessEqual(second[3], image.shape[0])


if __name__ == "__main__":
    unittest.main()
