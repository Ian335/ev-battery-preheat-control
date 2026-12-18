"""Software tests with synthetic TraCI observations; not SUMO integration tests."""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import urban_phase1 as m


def plan():
    return {"route_edges": ["a", "b"], "stop_lane": "b_0", "stop_end_position_m": 90.0,
            "maximum_absolute_sumo_time_s": 5.0, "departure_requested_s": 0.0}


class FakeTraCI:
    def __init__(self, event=None):
        self.event = event
        self.i = -1
        self.closed = False
        self.simulation = self
        self.vehicle = self

    def start(self, command):
        pass

    def close(self):
        self.closed = True

    def getVersion(self):
        return (22, "MOCK -- NOT SUMO")

    def getDeltaT(self):
        return 0.2 if self.event == "wrong_dt" else 0.1

    def simulationStep(self):
        self.i += 1

    def getTime(self):
        return (self.i + 1) * 0.1 + (0.1 if self.event == "gap" and self.i >= 2 else 0)

    def getStartingTeleportIDList(self):
        if self.i == 2 and self.event in ["ego_teleport", "bg_teleport"]:
            return ["car_0" if self.event == "ego_teleport" else "bg_7"]
        return []

    def getDepartedIDList(self):
        return ["car_0", "bg_1"] if self.i == 0 else []

    def getArrivedIDList(self):
        return ["car_0"] if self.event == "exit" and self.i == 4 else []

    def getIDList(self):
        return [] if self.event == "disappear" and self.i >= 2 else ["car_0"]

    def getRoute(self, name):
        return ["a", "c"] if self.event == "route" else ["a", "b"]

    def getSpeed(self, name):
        if self.event == "nan" and self.i == 2:
            return math.nan
        if self.event == "nonzero_start" and self.i == 0:
            return 1.0
        return [0, 2, 3, 1][self.i] if self.i < 4 else 0.0

    def getDistance(self, name):
        return -1.0 if self.event == "distance" and self.i == 2 else float(min(self.i, 4))

    def getLanePosition(self, name):
        return 50.0 if self.event == "wrong_position" else 90.0

    def getLaneID(self, name):
        return "b_0" if self.i >= 4 and self.event != "wrong_lane" else "a_0"

    def getStopState(self, name):
        return 1 if self.i >= 4 and self.event != "traffic_light" else 0

    def getMinExpectedNumber(self):
        return 12


class Tests(unittest.TestCase):
    def collect(self, event=None):
        fake = FakeTraCI(event)
        meta = {}
        result = m.collect(fake, [], plan(), meta, 10)
        self.assertTrue(fake.closed)
        return result, meta

    def test_stop_confirmation_does_not_add_free_dwell_to_profile(self):
        (profile, obs), meta = self.collect()
        self.assertEqual(len(profile), 5)
        self.assertEqual(len(obs), 9)
        self.assertAlmostEqual(meta["confirmation_observation_span_s"], 0.4)
        self.assertAlmostEqual(meta["endpoint_sumo_time_s"], 0.5)
        self.assertEqual(profile[0][0], 0.1)
        self.assertEqual(profile[0][3], 0.0)
        self.assertEqual(profile[-1][1], 0.0)

    def test_unit_conversion_and_observed_duration(self):
        (profile, _), _ = self.collect()
        self.assertAlmostEqual(profile[1][2], 7.2)
        stats = m.summarize(profile)
        self.assertAlmostEqual(stats["observed_trip_duration_s"], 0.4)
        self.assertEqual(stats["stop_entries_including_destination"], 1)

    def test_background_teleports_are_retained_for_qualification(self):
        (_, _), meta = self.collect("bg_teleport")
        self.assertEqual(meta["background_teleports"], 1)
        self.assertEqual(meta["background_teleport_examples"], ["bg_7"])

    def reject(self, event):
        fake = FakeTraCI(event)
        with self.assertRaises(RuntimeError):
            m.collect(fake, [], plan(), {}, 10)
        self.assertTrue(fake.closed)

    def test_wrong_step_rejected(self): self.reject("wrong_dt")
    def test_sample_gap_rejected(self): self.reject("gap")
    def test_ego_teleport_rejected(self): self.reject("ego_teleport")
    def test_route_exit_rejected(self): self.reject("exit")
    def test_disappearing_vehicle_rejected(self): self.reject("disappear")
    def test_changed_route_rejected(self): self.reject("route")
    def test_nonfinite_speed_rejected(self): self.reject("nan")
    def test_nonzero_first_speed_rejected(self): self.reject("nonzero_start")
    def test_invalid_distance_rejected(self): self.reject("distance")
    def test_zero_speed_at_traffic_light_is_not_destination(self): self.reject("traffic_light")
    def test_wrong_stop_lane_rejected(self): self.reject("wrong_lane")
    def test_wrong_stop_position_rejected(self): self.reject("wrong_position")

    def test_input_numbers(self):
        for x in ["nan", "inf", "0", "-1"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                m.positive(x)
        self.assertEqual(m.positive("0.7"), 0.7)

    def test_route_and_type_written_without_mutating_source(self):
        typ = ET.fromstring('<vType id="ego" accel="2.6" sigma="0.3"/>')
        before = ET.tostring(typ)
        root = m.ego_xml(plan(), typ)
        self.assertEqual(ET.tostring(typ), before)
        self.assertEqual(root.find("route").attrib["edges"], "a b")
        self.assertEqual(root.find("vehicle/stop").attrib["endPos"], "90.0")
        self.assertEqual(root.find("vehicle").attrib["departSpeed"], "0")

    def test_stopped_time_counts_intervals_not_sample_count(self):
        rows = [(0.1, 0, 0, 0, 0, "a", 0, 0),
                (0.2, 0, 0, 0.1, 0, "a", 0, 0),
                (0.3, 0, 0, 0.2, 0, "a", 0, 0)]
        self.assertAlmostEqual(m.summarize(rows)["stopped_interval_time_s"], 0.2)

    def test_json_nan_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                m.save_json(Path(tmp) / "bad.json", {"x": math.nan})

    def case(self, warning=False, generation_failure=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "urban.net.xml").write_text("<net/>")
            (root / "ego.rou.xml").write_text("<routes/>")
            p = dict(plan(), base_trip_period_s=0.7)
            fake = FakeTraCI()
            def start(command):
                log_path = Path(command[command.index("--log") + 1])
                log_path.write_text("Warning: test warning\n" if warning else "Simulation started\n")
            fake.start = start
            def generation(command, **kwargs):
                if generation_failure:
                    raise RuntimeError("Synthetic router failure")
                Path(command[command.index("-r") + 1]).write_text('<routes><vehicle id="bg_0"/></routes>')
                Path(command[command.index("-o") + 1]).write_text('<routes><trip id="bg_0"/></routes>')
                self.assertEqual(command[command.index("--seed") + 1], "11")
                self.assertEqual(command[command.index("-p") + 1], "0.7")
            with patch.object(m.subprocess, "run", side_effect=generation), contextlib.redirect_stdout(io.StringIO()):
                meta = m.run_case(root, p, 1, "train", fake, Path("randomTrips.py"),
                                  {"sumo": "sumo", "duarouter": "duarouter"}, 10)
            saved = json.loads((root / "demand_1x" / "metadata.json").read_text())
            self.assertEqual(saved, meta)
            if meta["success"]:
                with (root / "demand_1x" / "speed_profile.csv").open() as f:
                    self.assertEqual(len(f.read().splitlines()), 6)
            return meta

    def test_case_writes_auditable_outputs(self):
        meta = self.case()
        self.assertTrue(meta["success"])
        self.assertTrue(meta["benchmark_eligible"])
        self.assertEqual(len(meta["profile_sha256"]), 64)

    def test_warning_does_not_silently_qualify_episode(self):
        meta = self.case(warning=True)
        self.assertTrue(meta["success"])
        self.assertFalse(meta["benchmark_eligible"])

    def test_generation_failure_is_saved(self):
        meta = self.case(generation_failure=True)
        self.assertFalse(meta["success"])
        self.assertIn("Synthetic router failure", meta["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
