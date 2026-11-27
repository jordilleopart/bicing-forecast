import unittest

import numpy as np
import pandas as pd

from bicing.tools import Forecaster, forecast_station, parse_moment, riskiest_stations


class Constant:
    def __init__(self, by_station):
        self.by_station = by_station

    def predict(self, features):
        return np.array([self.by_station.get(s, 0.0) for s in features.station_id])


def forecaster():
    times = pd.date_range("2026-10-20 04:00", periods=12, freq="15min", tz="UTC")
    names = {1: "PL. DEL MAR", 2: "C/ MARINA, 25", 3: "C/ MARINA, 90"}
    bikes = {1: 5.0, 2: 0.0, 3: 8.0}
    table = pd.concat([
        pd.DataFrame({"station_id": s, "time": times, "num_bikes_available": bikes[s],
                      "num_docks_available": 20 - bikes[s], "capacity": 20.0, "name": names[s],
                      "lat": 41.4, "lon": 2.17})
        for s in names
    ], ignore_index=True)
    weather = pd.DataFrame({"time": pd.date_range("2026-10-20", periods=24, freq="h", tz="UTC"),
                            "temperature_c": 20.0, "precipitation_mm": 0.0})
    models = {"bikes": Constant({1: -2.0}), "empty": Constant({1: 0.2, 2: 0.9, 3: 0.4}),
              "full": Constant({})}
    return Forecaster(table, weather, {30: models})


AT = "2026-10-20 07:00"  # local; 05:00 UTC


class ToolTest(unittest.TestCase):
    def test_forecast_reports_prediction_and_outcome(self):
        result = forecast_station(forecaster(), "pl del mar", AT)
        self.assertEqual((result["forecast_made_at"], result["forecast_for"]),
                         ("2026-10-20 07:00", "2026-10-20 07:30"))
        self.assertEqual((result["bikes_now"], result["predicted_bikes"], result["actual_bikes"]), (5, 3.0, 5))

    def test_station_day_is_ordered_and_limited_to_one_station(self):
        day = forecaster().station_day(1, "2026-10-20")
        self.assertEqual(set(day.station_id), {1})
        self.assertTrue(day.time.is_monotonic_increasing)
        self.assertEqual(len(day), 12)
        with self.assertRaises(ValueError):
            forecaster().station_day(1, "2026-10-21")

    def test_station_lookup(self):
        tool = forecaster()
        self.assertEqual(tool.find_station("2"), 2)
        self.assertEqual(tool.find_station("mar"), 1)  # whole word, not "marina"
        for query in ("marina", "nowhere", ""):
            with self.assertRaises(ValueError):
                tool.find_station(query)

    def test_riskiest_skips_stations_already_empty(self):
        result = riskiest_stations(forecaster(), AT, top=5)
        self.assertEqual([s["station_id"] for s in result["stations"]], [3, 1])

    def test_only_unseen_dates_and_known_horizons(self):
        with self.assertRaises(ValueError):
            parse_moment("2026-09-15 08:00")
        with self.assertRaises(ValueError):
            forecast_station(forecaster(), "1", AT, minutes_ahead=45)
        self.assertEqual(parse_moment("2026-10-20 07:14"), pd.Timestamp("2026-10-20 05:00", tz="UTC"))


if __name__ == "__main__":
    unittest.main()
