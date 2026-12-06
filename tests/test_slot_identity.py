import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from config import SLOTS_CONFIG_PATH
from modules.database import ParkingDatabase
from modules.vehicle_visualization import _draw_slot_label, annotate_frame


class ParkingSlotIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(SLOTS_CONFIG_PATH.read_text(encoding="utf-8"))
        cls.slots = cls.config["slots"]

    def test_configured_ids_are_unique_complete_and_sequential(self):
        ids = [slot["slot_id"] for slot in self.slots]
        self.assertEqual(len(ids), 396)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [f"PARK-{number:03d}" for number in range(1, 397)])

    def test_database_keeps_each_id_bound_to_its_configured_polygon(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db = ParkingDatabase(Path(temp_dir) / "slot-ids.db")
            before = db.list_slots()
            self.assertEqual([row["slot_id"] for row in before], [slot["slot_id"] for slot in self.slots])
            by_id = {slot["slot_id"]: slot for slot in self.slots}
            for row in before:
                self.assertEqual(
                    json.loads(row["polygon_json"]),
                    by_id[row["slot_id"]]["polygon"],
                )
            db.save_slot_observations(
                {"PARK-001": {"status": "OCCUPIED", "confidence": 1.0}},
                "slot-identity-test",
            )
            after = db.list_slots()
            self.assertEqual(
                [(row["slot_id"], row["polygon_json"]) for row in after],
                [(row["slot_id"], row["polygon_json"]) for row in before],
            )

    def test_full_ids_fit_inside_all_full_size_polygons_without_overlap(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        labels = []
        for slot in self.slots:
            points = np.asarray([
                [round(x * 1920), round(y * 1080)]
                for x, y in slot["polygon"]
            ], dtype=np.int32)
            bounds = _draw_slot_label(frame, slot["slot_id"], points, (45, 190, 55))
            self.assertGreater(bounds[2], bounds[0], slot["slot_id"])
            self.assertGreater(bounds[3], bounds[1], slot["slot_id"])
            labels.append((slot["slot_id"], bounds))

        for index, (slot_id, first) in enumerate(labels):
            for other_id, second in labels[index + 1:]:
                overlaps = (
                    first[0] < second[2] and second[0] < first[2]
                    and first[1] < second[3] and second[1] < first[3]
                )
                self.assertFalse(overlaps, f"{slot_id} label overlaps {other_id}")

    def test_compact_video_annotations_keep_the_same_ids_when_occupancy_changes(self):
        polygons = [{
            "slot_id": slot["slot_id"],
            "compatible_vehicle_type": slot["compatible_vehicle_type"],
            "points": np.asarray([
                [round(x * 1920), round(y * 1080)]
                for x, y in slot["polygon"]
            ], dtype=np.int32),
        } for slot in self.slots]
        all_vacant = {slot["slot_id"]: "VACANT" for slot in self.slots}
        changed = dict(all_vacant)
        changed["PARK-001"] = "OCCUPIED"
        changed["PARK-002"] = "PENDING"
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with patch("modules.vehicle_visualization._draw_slot_label", wraps=_draw_slot_label) as draw:
            annotate_frame(frame, [], polygons=polygons, slot_occupancy=all_vacant, compact=True)
            vacant_ids = [call.args[1] for call in draw.call_args_list]
            vacant_colors = {call.args[1]: call.args[3] for call in draw.call_args_list}
            draw.reset_mock()
            annotate_frame(frame, [], polygons=polygons, slot_occupancy=changed, compact=True)
            changed_ids = [call.args[1] for call in draw.call_args_list]
            changed_colors = {call.args[1]: call.args[3] for call in draw.call_args_list}

        expected = [slot["slot_id"] for slot in self.slots]
        self.assertEqual(vacant_ids, expected)
        self.assertEqual(changed_ids, expected)
        self.assertEqual(vacant_colors["PARK-001"], (45, 190, 55))
        self.assertEqual(changed_colors["PARK-001"], (40, 45, 225))
        self.assertEqual(changed_colors["PARK-002"], (0, 190, 255))


if __name__ == "__main__":
    unittest.main()
