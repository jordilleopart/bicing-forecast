import unittest

import pandas as pd

from bicing.features import FEATURES, build_features
from bicing.model import HistoricalAverage, split_by_time


def table(start, periods=8, stations=(1, 2)):
    times = pd.date_range(start, periods=periods, freq="15min", tz="UTC")
    return pd.concat([
        pd.DataFrame({"station_id": s, "time": times, "capacity": 30.0,
                      "num_bikes_available": [100.0 * (s - 1) + i for i in range(periods)],
                      "num_docks_available": [30.0 - i for i in range(periods)]})
        for s in stations
    ], ignore_index=True)


def weather(start, hours=48):
    times = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({"time": times, "temperature_c": range(hours), "precipitation_mm": range(hours)})


class FeatureTest(unittest.TestCase):
    def setUp(self):
        self.data = build_features(table("2026-10-06 08:00"), weather("2026-10-06 00:00"))

    def row(self, station, i):
        return self.data[self.data.station_id == station].iloc[i]

    def test_lags_and_target(self):
        row = self.row(1, 4)
        self.assertEqual(
            [row.bikes_now, row.bikes_lag_15, row.bikes_lag_30, row.bikes_lag_60, row.target],
            [4, 3, 2, 0, 6])
        self.assertEqual((row.docks_now, row.target_docks), (26, 24))
        self.assertEqual(row.target_time - row.time, pd.Timedelta(minutes=30))
        self.assertTrue(set(FEATURES) <= set(self.data.columns))

    def test_sixty_minute_horizon(self):
        data = build_features(table("2026-10-06 08:00"), weather("2026-10-06 00:00"), horizon=60)
        row = data.iloc[1]
        self.assertEqual((row.bikes_now, row.target), (1, 5))
        self.assertEqual(row.target_time - row.time, pd.Timedelta(minutes=60))

    def test_shifts_never_cross_stations(self):
        self.assertTrue(pd.isna(self.row(2, 0).bikes_lag_15))
        self.assertTrue(pd.isna(self.row(1, 7).target))

    def test_weather_uses_only_past_hours(self):
        row = self.row(1, 3)  # 08:45 UTC must see the 08:00 value, not 09:00
        self.assertEqual((row.temperature_c, row.rain_mm), (8, 8))

    def test_calendar_describes_target_in_local_time(self):
        data = build_features(table("2026-10-11 21:30"), weather("2026-10-11 00:00"))
        first = data.iloc[0]  # target 22:00 UTC = 00:00 on Monday 12 October, a holiday
        self.assertEqual((first.hour, first.weekday, first.is_holiday), (0, 0, 1))

    def test_irregular_grid_is_rejected(self):
        broken = table("2026-10-06 08:00").drop(index=3)
        with self.assertRaises(ValueError):
            build_features(broken, weather("2026-10-06 00:00"))


class ModelTest(unittest.TestCase):
    def rows(self, dates, targets, holiday=0, weekday=1):
        return pd.DataFrame({
            "station_id": 1, "target_time": pd.to_datetime(dates, utc=True), "target": targets,
            "hour": 8.0, "weekday": weekday, "is_holiday": holiday,
        })

    def test_split_follows_time_without_overlap(self):
        parts = split_by_time(self.rows(["2026-09-30 10:00", "2026-10-06 10:00", "2026-10-19 10:00"], [1, 2, 3]))
        self.assertEqual([part.target.tolist() for part in parts.values()], [[1], [2], [3]])

    def test_history_comes_from_training_and_holidays_count_as_sunday(self):
        train = pd.concat([self.rows(["2026-09-01", "2026-09-08"], [2.0, 4.0]),
                           self.rows(["2026-09-06"], [9.0], weekday=6)], ignore_index=True)
        model = HistoricalAverage().fit(train)
        self.assertEqual(model.predict(self.rows(["2026-10-06"], [100.0])).tolist(), [3.0])
        self.assertEqual(model.predict(self.rows(["2026-10-12"], [0.0], holiday=1, weekday=0)).tolist(), [9.0])


if __name__ == "__main__":
    unittest.main()
