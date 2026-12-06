"""Independent checks for the source audit and employment selection."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from audit_data import COUNTRY, GDP, SECTORS, YEAR, audit_frame, select_employment

ROOT = Path(__file__).resolve().parent


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "analysis_config.json").read_text(encoding="utf-8"))
        cls.frame = pd.read_csv(ROOT / cls.config["source_csv"])

    def changed_selection(self, values):
        data = self.frame.copy()
        mask = data[COUNTRY].eq("China") & data[YEAR].eq(2020)
        data.loc[mask, SECTORS] = values
        return data

    def test_source_counts(self):
        audit = audit_frame(self.frame, 1991, 0.01)
        self.assertEqual(audit["row_count"], 5751)
        self.assertEqual(audit["country_or_territory_count"], 183)
        self.assertEqual(audit["duplicate_country_year_rows"], 0)
        self.assertEqual(audit["absent_country_year_pairs_relative_to_full_observed_grid"], 105)
        self.assertEqual(audit["gdp"]["observed_country_or_territory_count"], 172)

    def test_selection_matches_source_without_rescaling(self):
        result = select_employment(self.frame, self.config)
        self.assertEqual(result["country_order"], [country["name"] for country in self.config["countries"]])
        self.assertEqual(len(result["wide_records"]), 5)
        self.assertEqual(len(result["long_records"]), 15)
        for record in result["long_records"]:
            row = self.frame.iloc[record["source_data_record_number"] - 1]
            self.assertEqual(record["country"], row[COUNTRY])
            self.assertEqual(record["year"], row[YEAR])
            self.assertEqual(record["employment_pct"], row[record["source_column"]])

    def test_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            audit_frame(self.frame.drop(columns=[GDP]), 1991, 0.01)

    def test_missing_country_year_is_rejected(self):
        mask = self.frame[COUNTRY].eq("China") & self.frame[YEAR].eq(2020)
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            select_employment(self.frame.loc[~mask], self.config)

    def test_duplicate_country_year_is_rejected(self):
        extra = self.frame.loc[self.frame[COUNTRY].eq("China") & self.frame[YEAR].eq(2020)]
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            select_employment(pd.concat([self.frame, extra], ignore_index=True), self.config)

    def test_missing_share_is_not_imputed(self):
        with self.assertRaisesRegex(ValueError, "missing data"):
            select_employment(self.changed_selection([np.nan, 30.0, 70.0]), self.config)

    def test_real_zero_share_is_preserved(self):
        result = select_employment(self.changed_selection([0.0, 30.0, 70.0]), self.config)
        self.assertEqual(result["wide_records"][0]["Agriculture"], 0.0)

    def test_share_range_is_checked(self):
        with self.assertRaisesRegex(ValueError, "outside 0-100"):
            select_employment(self.changed_selection([-1.0, 31.0, 70.0]), self.config)

    def test_share_sum_is_checked(self):
        with self.assertRaisesRegex(ValueError, "configured tolerance"):
            select_employment(self.changed_selection([20.0, 30.0, 40.0]), self.config)

    def test_small_sum_error_is_preserved(self):
        result = select_employment(self.changed_selection([20.0, 30.0, 50.001]), self.config)
        self.assertEqual(result["wide_records"][0]["Services"], 50.001)
        self.assertAlmostEqual(result["wide_records"][0]["total_pct"], 100.001)

    def test_nonfinite_value_is_rejected(self):
        data = self.frame.copy()
        data.loc[0, GDP] = np.inf
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            audit_frame(data, 1991, 0.01)

    def test_invalid_numeric_type_is_rejected(self):
        data = self.frame.copy()
        data[GDP] = data[GDP].astype(str)
        with self.assertRaisesRegex(ValueError, "not numeric"):
            audit_frame(data, 1991, 0.01)

    def test_absent_year_is_not_fabricated(self):
        audit = audit_frame(self.frame, 1900, 0.01)
        self.assertEqual(audit["gdp"]["observed_country_or_territory_count"], 0)
        self.assertIsNone(audit["gdp"]["positive_gdp_min_usd"])


if __name__ == "__main__":
    unittest.main()
