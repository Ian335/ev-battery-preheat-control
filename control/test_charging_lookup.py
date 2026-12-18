"""Portable regression tests: python -m unittest -v test_charging_lookup.py."""

from dataset_mode import requires_lab_data  # added for public repo
import csv
import hashlib
import math
from pathlib import Path
import shutil
import tempfile
import unittest
import warnings

from charging_lookup import ChargingLookup, ChargingTable, DatasetError, LookupWarning

ROOT = Path(__file__).resolve().parent
EXPECTED_HASHES = {
    80: "5e61cddc5dd9a71351198ce94470a541e18e7217af68fb4bf753869b1384c1bd",
    100: "3481050467bee3fb6919ed5056eb345407f8fa1d07b5c738a195c56be99c0d4a",
}


class LookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lookup = ChargingLookup(ROOT)

    @requires_lab_data
    def test_original_dataset_hashes(self):
        for target, digest in EXPECTED_HASHES.items():
            self.assertEqual(self.lookup.tables[target].sha256, digest)

    def test_all_280_grid_nodes_match_csv(self):
        for target in (80, 100):
            with (ROOT / f"charging_time_to_{target}.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.reader(f))
            for row in rows[1:]:
                for soc, cell in zip(rows[0][1:], row[1:]):
                    with self.subTest(target=target, t=row[0], s=soc):
                        expected = float(cell) if cell else 0.0
                        got = self.lookup.evaluate(temperature_c=float(row[0]), soc_pct=float(soc), target_soc_pct=target)
                        self.assertAlmostEqual(got.charging_time_min, expected, places=12)

    @requires_lab_data
    def test_guide_worked_examples(self):
        self.assertAlmostEqual(self.lookup.charging_time_min(temperature_c=0, soc_pct=20), 41.1)
        self.assertAlmostEqual(self.lookup.charging_time_min(temperature_c=15, soc_pct=17), 27.2)
        self.assertAlmostEqual(41.1 - 27.2, 13.9)

    @requires_lab_data
    def test_both_axes_interpolated(self):
        self.assertAlmostEqual(self.lookup.charging_time_min(temperature_c=2.5, soc_pct=17.5), 38.925)

    @requires_lab_data
    def test_kelvin_seconds_fmu_interface(self):
        self.assertAlmostEqual(self.lookup.charging_time_s(temperature_k=273.15, soc_pct=20), 2466.0)
        self.assertAlmostEqual(self.lookup.charging_time_s(temperature_k=271.15, soc_pct=50), 1993.2)

    @requires_lab_data
    def test_boundary_75_to_80_percent(self):
        self.assertAlmostEqual(self.lookup.charging_time_min(temperature_c=0, soc_pct=77.5), 4.8)
        self.assertAlmostEqual(self.lookup.charging_time_min(temperature_c=0, soc_pct=79.999), .00192)

    def test_zero_when_80_target_already_met(self):
        for temp in (-5, 2.5, 25):
            for soc in (80, 82.5, 95, 97, 100):
                self.assertEqual(self.lookup.evaluate(temperature_c=temp, soc_pct=soc).charging_time_min, 0)

    def test_clipping_reports_requested_and_used_values(self):
        for t, expected in ((-20, -5), (40, 25)):
            q = self.lookup.evaluate(temperature_c=t, soc_pct=20)
            self.assertTrue(q.temperature_clipped)
            self.assertEqual(q.input_temperature_c, t)
            self.assertEqual(q.used_temperature_c, expected)
            self.assertEqual(q.charging_time_min, self.lookup.evaluate(temperature_c=expected, soc_pct=20).charging_time_min)

    @requires_lab_data
    def test_100_soc_above_95_follows_guide_not_invented_zero(self):
        for soc in (95.1, 97, 100):
            q = self.lookup.evaluate(temperature_c=25, soc_pct=soc, target_soc_pct=100)
            self.assertEqual(q.charging_time_min, 23.0)
            self.assertTrue(q.soc_clipped)
            self.assertTrue(q.reference_only)
            self.assertEqual(q.used_soc_pct, 95)
            self.assertTrue(any("terminal condition" in note for note in q.notes))

    def test_strict_bounds(self):
        for t, s in ((-5.01, 20), (25.01, 20), (0, 95.01)):
            with self.assertRaises(ValueError):
                self.lookup.evaluate(temperature_c=t, soc_pct=s, bounds="error")
        self.lookup.evaluate(temperature_c=-5, soc_pct=0, bounds="error")
        self.lookup.evaluate(temperature_c=25, soc_pct=95, bounds="error")

    def test_invalid_inputs(self):
        for value in (math.nan, math.inf, -math.inf, None, True, "20"):
            for field in ("temperature_c", "soc_pct", "target_soc_pct"):
                args = dict(temperature_c=0, soc_pct=20, target_soc_pct=80)
                args[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.lookup.evaluate(**args)
        for s in (-1, 100.01):
            with self.assertRaises(ValueError):
                self.lookup.evaluate(temperature_c=0, soc_pct=s)
        for k in (0, -2, math.inf):
            with self.assertRaises(ValueError):
                self.lookup.evaluate_kelvin(temperature_k=k, soc_pct=20)

    def test_unsupported_target_or_policy(self):
        for target in (50, 90, 80.1):
            with self.assertRaises(ValueError):
                self.lookup.evaluate(temperature_c=0, soc_pct=20, target_soc_pct=target)
        with self.assertRaises(ValueError):
            self.lookup.evaluate(temperature_c=0, soc_pct=20, bounds="extrapolate")

    @requires_lab_data
    def test_percent_not_fraction(self):
        # 0.5 is valid 0.5%, so it cannot be automatically interpreted as 50%.
        self.assertAlmostEqual(self.lookup.charging_time_min(temperature_c=0, soc_pct=.5), 45.69)
        self.assertEqual(self.lookup.charging_time_min(temperature_c=0, soc_pct=50), 30.9)

    def test_scalar_interface_warns_on_clipping_and_reference_map(self):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            self.lookup.charging_time_min(temperature_c=-10, soc_pct=20, target_soc_pct=100)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(issubclass(w.category, LookupWarning) for w in seen))

    def test_only_documented_blanks_filled(self):
        self.assertEqual(self.lookup.tables[80].documented_blanks_filled, 28)
        self.assertEqual(self.lookup.tables[100].documented_blanks_filled, 0)

    def test_80_map_monotonicity(self):
        z = self.lookup.tables[80].values_min
        self.assertTrue(all(a >= b for row in z for a, b in zip(row, row[1:])))
        self.assertTrue(all(z[i][j] >= z[i + 1][j] for i in range(6) for j in range(20)))

    @requires_lab_data
    def test_100_map_retains_documented_nonmonotonicity(self):
        f = self.lookup
        self.assertEqual(f.evaluate(temperature_c=-5, soc_pct=0, target_soc_pct=100).charging_time_min, 96.4)
        self.assertEqual(f.evaluate(temperature_c=-5, soc_pct=30, target_soc_pct=100).charging_time_min, 98.8)
        # Preserve the additional cold high-SOC rise as well; no smoothing.
        self.assertEqual(f.evaluate(temperature_c=-5, soc_pct=95, target_soc_pct=100).charging_time_min, 68.1)

    def test_full_charge_no_shorter_than_80_at_grid_nodes(self):
        for row80, row100 in zip(self.lookup.tables[80].values_min, self.lookup.tables[100].values_min):
            self.assertTrue(all(a <= b for a, b in zip(row80, row100)))

    def test_every_cell_midpoint_is_corner_average(self):
        for target in (80, 100):
            z = self.lookup.tables[target].values_min
            for i in range(6):
                for j in range(19):
                    expected = math.fsum((z[i][j], z[i+1][j], z[i][j+1], z[i+1][j+1])) / 4
                    got = self.lookup.evaluate(temperature_c=-2.5+5*i, soc_pct=2.5+5*j, target_soc_pct=target)
                    self.assertAlmostEqual(got.charging_time_min, expected, places=12)

    def test_analytic_bilinear_surface_off_grid(self):
        # Independent analytic oracle with cross term; catches swapped axes.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copy2(ROOT / "charging_time_to_80.csv", root)
            with (root / "charging_time_to_100.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["T_bat_C\\SOC_pct"] + list(range(0, 96, 5)))
                for t in range(-5, 26, 5):
                    w.writerow([t] + [200 + 2*t + 3*s + .1*t*s for s in range(0, 96, 5)])
            lookup = ChargingLookup(root)
            for i in range(6):
                for j in range(19):
                    t, s = -5 + 5*i + 1.7, 5*j + 3.1
                    self.assertAlmostEqual(lookup.evaluate(temperature_c=t, soc_pct=s, target_soc_pct=100).charging_time_min,
                                           200 + 2*t + 3*s + .1*t*s, places=10)

    def test_malformed_data_rejected(self):
        with (ROOT / "charging_time_to_80.csv").open(encoding="utf-8-sig", newline="") as f:
            source = list(csv.reader(f))
        mutations = [(1, 1, ""), (1, 1, "nan"), (1, 1, "inf"), (1, 1, "-1"),
                     (0, 2, "0"), (2, 0, "-5"), (0, 0, "temperature_K"), (1, 17, "1")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            for row, col, value in mutations:
                data = [r[:] for r in source]
                data[row][col] = value
                with path.open("w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(data)
                with self.subTest(mutation=(row, col, value)), self.assertRaises(DatasetError):
                    ChargingTable.from_csv(path, 80)
            path.write_text("T_bat_C\\SOC_pct,0\n-5,1\n", encoding="utf-8")
            with self.assertRaises(DatasetError):
                ChargingTable.from_csv(path, 80)

    def test_missing_full_charge_cell_rejected(self):
        with (ROOT / "charging_time_to_100.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        rows[1][-1] = ""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad100.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaises(DatasetError):
                ChargingTable.from_csv(path, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
