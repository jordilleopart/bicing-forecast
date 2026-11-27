import unittest

import pandas as pd

from bicing.data import regular_grid, to_slots

T0 = 1791273600  # 2026-10-06 08:00:00 UTC, a 15-minute mark


def snapshot(offset, bikes, status="IN_SERVICE", report_age=60, station=1):
    return {
        "station_id": station, "num_bikes_available": bikes,
        "num_bikes_available_types.mechanical": bikes, "num_bikes_available_types.ebike": 0,
        "num_docks_available": 10, "last_reported": T0 + offset - report_age,
        "last_updated": T0 + offset, "status": status, "is_renting": 1, "is_returning": 1,
    }


def clean(*rows):
    return regular_grid(to_slots(pd.DataFrame(rows)))


class GridTest(unittest.TestCase):
    def test_uses_latest_snapshot_at_or_before_mark(self):
        # 08:15 must take the 08:15:01 reading, never the later 08:20 one.
        grid = clean(snapshot(601, 3), snapshot(901, 5), snapshot(1201, 9))
        self.assertEqual(grid.num_bikes_available.iloc[0], 5)
        self.assertEqual(grid.time.iloc[0], pd.Timestamp(T0 + 900, unit="s", tz="UTC"))

    def test_gap_stays_empty(self):
        grid = clean(snapshot(1, 4), snapshot(2701, 6))
        self.assertEqual(len(grid), 4)
        self.assertEqual(grid.num_bikes_available.isna().tolist(), [False, True, True, False])
        self.assertEqual(grid.missing_reason.iloc[1], "no_snapshot")

    def test_snapshot_older_than_ten_minutes_is_ignored(self):
        grid = clean(snapshot(1, 4), snapshot(901 - 660, 7), snapshot(1801, 6))
        self.assertTrue(pd.isna(grid.num_bikes_available.iloc[1]))

    def test_invalid_latest_snapshot_does_not_fall_back(self):
        grid = clean(snapshot(601, 3), snapshot(901, 0, status="MAINTENANCE"))
        self.assertTrue(pd.isna(grid.num_bikes_available.iloc[0]))
        self.assertEqual(grid.missing_reason.iloc[0], "out_of_service")

    def test_stale_report_is_missing(self):
        grid = clean(snapshot(1, 4, report_age=3600))
        self.assertEqual(grid.missing_reason.iloc[0], "stale")

    def test_duplicates_removed_and_every_station_gets_full_grid(self):
        grid = clean(snapshot(1, 4), snapshot(1, 4), snapshot(901, 2, station=2))
        self.assertEqual(len(grid), 4)
        self.assertFalse(grid.duplicated(["station_id", "time"]).any())


if __name__ == "__main__":
    unittest.main()
