"""Checks for sumo_profile_replay.py that need no GT-SUITE licence.

Input validation runs everywhere. The end-to-end FMI 2.0 check builds a toy FMU
(toy_vehicle.py, not a GT-SUITE model) with pythonfmu and is skipped if
pythonfmu or fmpy is not installed.
"""
import csv, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sumo_profile_replay as replay


def write_profile(folder, speeds_kph, dt=0.1, t0=0.1, meta_extra=None, kph_scale=1.0):
    path = folder / "speed_profile.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["time_s", "speed_mps", "speed_kph"])
        for k, v in enumerate(speeds_kph):
            w.writerow([round(t0 + k * dt, 10), v / 3.6, v * kph_scale])
    meta = {"success": True, "samples": len(speeds_kph), "step_s": 0.1,
            "first_sample_time_s": t0, "last_sample_time_s": round(t0 + (len(speeds_kph) - 1) * dt, 10),
            "arrival_observed_at_s": round(t0 + len(speeds_kph) * dt, 10)}
    meta.update(meta_extra or {})
    (folder / "metadata.json").write_text(json.dumps(meta))
    return path


class InputValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_accepts_consistent_profile(self):
        pts, _, _ = replay.load_profile(write_profile(self.tmp, [0, 5, 10, 8, 0]))
        self.assertEqual(len(pts), 5)

    def test_accepts_planned_stop_format(self):
        # The later exporter records the last sample's own time as the endpoint.
        speeds = [0, 5, 10, 0, 0]
        path = write_profile(self.tmp, speeds)
        meta_path = self.tmp / "metadata.json"
        meta = json.loads(meta_path.read_text())
        del meta["arrival_observed_at_s"]
        meta["endpoint_kind"] = "planned_stop_dwell"
        meta["endpoint_observed_at_s"] = meta["last_sample_time_s"]
        meta_path.write_text(json.dumps(meta))
        pts, _, _ = replay.load_profile(path)
        self.assertEqual(len(pts), 5)

    def test_rejects_planned_stop_endpoint_off_by_one_step(self):
        # arrival-style timing (last sample + 0.1 s) is wrong for endpoint_observed_at_s
        path = write_profile(self.tmp, [0, 5, 10, 0, 0])
        meta_path = self.tmp / "metadata.json"
        meta = json.loads(meta_path.read_text())
        meta["endpoint_observed_at_s"] = meta.pop("arrival_observed_at_s")
        meta_path.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            replay.load_profile(path)

    def test_rejects_metadata_without_any_endpoint_field(self):
        path = write_profile(self.tmp, [0, 5, 10])
        meta_path = self.tmp / "metadata.json"
        meta = json.loads(meta_path.read_text())
        del meta["arrival_observed_at_s"]
        meta_path.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            replay.load_profile(path)

    def test_rejects_unit_mismatch(self):
        with self.assertRaises(ValueError):
            replay.load_profile(write_profile(self.tmp, [0, 5, 10], kph_scale=1.01))

    def test_rejects_moving_start(self):
        with self.assertRaises(ValueError):
            replay.load_profile(write_profile(self.tmp, [3, 5, 10]))

    def test_rejects_metadata_sample_mismatch(self):
        with self.assertRaises(ValueError):
            replay.load_profile(write_profile(self.tmp, [0, 5, 10], meta_extra={"samples": 4}))

    def test_rejects_time_gap(self):
        p = write_profile(self.tmp, [0, 5, 10])
        rows = p.read_text().splitlines(); rows[3] = rows[3].replace("0.3", "0.4", 1)
        p.write_text("\n".join(rows) + "\n")
        with self.assertRaises(ValueError):
            replay.load_profile(p)

    def test_requested_steps_must_be_whole_intervals(self):
        self.assertEqual(replay.requested_steps(5.0, 100), 50)
        for bad in (0, -1, 0.05, float("nan"), 20.0):
            with self.assertRaises(ValueError):
                replay.requested_steps(bad, 100)


class ToyFmuEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import fmpy, pythonfmu  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("pythonfmu and fmpy are needed for the toy-FMU run")
        cls.tmp = Path(tempfile.mkdtemp())
        subprocess.run([sys.executable, "-m", "pythonfmu", "build", "-f", str(HERE / "toy_vehicle.py"),
                        "-d", str(cls.tmp)], check=True, capture_output=True)
        cls.fmu = cls.tmp / "toy_vehicle.fmu"

    def test_replay_completes_and_tracks(self):
        speeds = list(np.concatenate([np.linspace(0, 40, 60), np.full(100, 40.0), np.linspace(40, 0, 60)]))
        profile = write_profile(self.tmp, speeds)
        out = subprocess.run([sys.executable, str(HERE / "sumo_profile_replay.py"), str(self.fmu),
                              "--profile", str(profile), "--seconds", "22.0",
                              "--work-root", str(self.tmp / "runs")], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
        report = json.loads(out.stdout)
        self.assertTrue(report["success"]); self.assertEqual(report["samples"], 221)
        trace = np.genfromtxt(Path(report["work_directory"]) / "replay_trace.csv", delimiter=",", names=True)
        self.assertTrue(np.allclose(np.diff(trace["step_start_s"]), 0.1))
        self.assertLess(np.mean(np.abs(trace["VehicleSpeed"] - trace["TargetSpd_kph"])), 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
