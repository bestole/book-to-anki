import unittest

from src.detectors.regions import Band, plan_bands


class RegionTests(unittest.TestCase):
    def test_whole_page(self):
        self.assertEqual(plan_bands(260, "page"), [Band(0, 260, 0, 260)])

    def test_default_reads_context_and_keeps_only_central_rows(self):
        self.assertEqual(plan_bands(260), [
            Band(0, 152, 0, 128),
            Band(104, 260, 128, 256),
            Band(232, 260, 256, 260),
        ])

    def test_aligned_reads_and_exactly_one_owner_per_row(self):
        for height in range(4, 525, 4):
            kept = []
            for band in plan_bands(height):
                self.assertEqual(band.read_start % 4, 0)
                self.assertEqual(band.read_stop % 4, 0)
                self.assertEqual(band.read_start, max(0, band.keep_start - 24))
                self.assertEqual(band.read_stop, min(height, band.keep_stop + 24))
                self.assertLessEqual(band.keep_stop - band.keep_start, 128)
                kept.extend(range(band.keep_start, band.keep_stop))
            self.assertEqual(kept, list(range(height)))

    def test_invalid_plan_or_unpadded_height(self):
        for height, plan in [(0, "page"), (-4, "fixed128"), (129, "fixed128"), (4, "other")]:
            with self.assertRaises(ValueError):
                plan_bands(height, plan)
