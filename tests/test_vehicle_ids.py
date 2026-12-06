import unittest

from modules.vehicle_ids import display_vehicle_id


class VehicleDisplayIdTests(unittest.TestCase):
    def test_vehicle_id_format_is_separate_and_never_reuses_slot_label(self):
        self.assertEqual(display_vehicle_id(1), "V001")
        self.assertEqual(display_vehicle_id(18), "V018")
        self.assertEqual(display_vehicle_id(None), "V—")


if __name__ == "__main__":
    unittest.main()
