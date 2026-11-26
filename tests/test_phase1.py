import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from download_data import monthly_resources  # noqa: E402
from inspect_data import quality_report, read_status  # noqa: E402

SAMPLE = ROOT / "tests" / "fixtures" / "status_sample.tsv"


class DownloadTest(unittest.TestCase):
    def test_months_parsed_from_resource_names(self):
        resources = [
            {"name": "2024_09_Setembre_BicingNou_ESTACIONS.7z", "url": "https://example.org/a"},
            {"name": "readme.pdf", "url": "https://example.org/readme.pdf"},
        ]
        self.assertEqual(list(monthly_resources(resources)), ["2024-09"])


class InspectTest(unittest.TestCase):
    def test_report_on_real_sample(self):
        report = quality_report(read_status(SAMPLE))
        self.assertEqual(report["rows"], 104)
        self.assertEqual(report["stations"], 104)
        self.assertEqual(report["stale rows (report over 30 min old)"], 1)
        self.assertEqual(report["bikes != mechanical + ebike"], 0)

    def test_duplicates_and_gaps_detected(self):
        df = read_status(SAMPLE).head(1)
        later = df.assign(last_updated=df.last_updated + 3600)
        report = quality_report(pd.concat([df, df, later]))
        self.assertEqual(report["exact duplicate rows"], 1)
        self.assertEqual(report["gaps over 15 min"], 1)


if __name__ == "__main__":
    unittest.main()
