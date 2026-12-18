"""Export one SUMO vehicle's observed speed trace for later FMU replay.

Run on the personal laptop, alongside simple.sumocfg:
    py -3 export_sumo_speed.py

CSV time_s is the unshifted TraCI simulation clock after each simulationStep.
No initial zero-speed row or terminal stop is invented. Recording ends after
five observed seconds stationary at the planned C0D0_0 stop near position 190 m.
The route must contain a stop lasting at least 10 seconds at that location.
This script neither runs the GT-SUITE FMU nor estimates online ETA.
"""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

STOP_LANE = "C0D0_0"
STOP_POSITION_M = 190.0
STOP_POSITION_TOLERANCE_M = 0.25
STATIONARY_SPEED_TOLERANCE_MPS = 1e-6
STATIONARY_HOLD_S = 5.0

if os.environ.get("SUMO_HOME"):
    sys.path.append(str(Path(os.environ["SUMO_HOME"]) / "tools"))


def input_fingerprints(config):
    """Identify the config, network and route files used in this example."""
    paths = [config]
    tree = ET.parse(config)
    for tag in ("net-file", "route-files"):
        element = tree.find(f"./input/{tag}")
        if element is not None:
            for name in element.attrib["value"].split(","):
                paths.append((config.parent / name.strip()).resolve())
    return [
        {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in paths
    ]


def collect_profile(traci, command, vehicle, step, limit, metadata):
    rows = []
    connected = False
    stop_started = None
    try:
        traci.start(command)
        connected = True
        metadata["sumo_version"] = list(traci.getVersion())
        actual_step = traci.simulation.getDeltaT()
        if not math.isclose(actual_step, step, rel_tol=0, abs_tol=1e-8):
            raise RuntimeError(f"Unexpected SUMO step length: {actual_step}")

        while traci.simulation.getTime() < limit - 1e-8:
            traci.simulationStep()
            now = float(traci.simulation.getTime())

            if vehicle in traci.simulation.getStartingTeleportIDList():
                raise RuntimeError(f"{vehicle} teleported; this trace is unsuitable for replay.")

            if vehicle in traci.simulation.getDepartedIDList():
                metadata["departure_observed_at_s"] = now

            if vehicle in traci.simulation.getArrivedIDList():
                metadata["arrival_observed_at_s"] = now
                raise RuntimeError("Vehicle exited its route before the required planned-stop dwell was recorded.")

            if vehicle in traci.vehicle.getIDList():
                speed = float(traci.vehicle.getSpeed(vehicle))
                if not math.isfinite(speed) or speed < 0:
                    raise RuntimeError(f"Invalid speed at {now}: {speed}")
                if rows and not math.isclose(now - rows[-1][0], step, rel_tol=0, abs_tol=1e-7):
                    raise RuntimeError("Missing or irregular samples in the vehicle trace.")
                lane = traci.vehicle.getLaneID(vehicle)
                position = float(traci.vehicle.getLanePosition(vehicle))
                if not math.isfinite(position):
                    raise RuntimeError(f"Invalid lane position at {now}: {position}")
                stop_state = int(traci.vehicle.getStopState(vehicle))
                at_stop = (
                    lane == STOP_LANE
                    and abs(position - STOP_POSITION_M) <= STOP_POSITION_TOLERANCE_M
                    and bool(stop_state & 1)
                    and speed <= STATIONARY_SPEED_TOLERANCE_MPS
                )
                rows.append((now, speed, speed * 3.6, lane, position, stop_state, int(at_stop)))
                if at_stop:
                    if stop_started is None:
                        stop_started = now
                        metadata["planned_stop_observed_at_s"] = now
                        metadata["planned_stop_observed_position_m"] = position
                    elapsed = now - stop_started
                    if elapsed >= STATIONARY_HOLD_S - 1e-8:
                        metadata["stationary_observation_span_s"] = round(elapsed, 10)
                        metadata["endpoint_kind"] = "planned_stop_dwell"
                        metadata["endpoint_observed_at_s"] = now
                        metadata["stationary_samples"] = sum(row[6] for row in rows)
                        break
                elif stop_started is not None:
                    raise RuntimeError("Vehicle left the planned stationary stop before five seconds were recorded.")
            elif rows:
                raise RuntimeError(f"{vehicle} disappeared without an arrival event.")

            if traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        if connected:
            traci.close()

    if not rows or metadata.get("endpoint_kind") != "planned_stop_dwell":
        raise RuntimeError(f"No completed five-second planned-stop observation for {vehicle} within {limit} seconds.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().with_name("simple.sumocfg"))
    parser.add_argument("--vehicle", default="car_0")
    args = parser.parse_args()
    config = args.config.resolve()
    if not config.is_file():
        parser.error(f"Configuration not found: {config}. Put the script beside simple.sumocfg or use --config.")

    step = 0.1
    limit = 200.0
    seed = 42
    out = config.parent / "exports" / ("speed_profile_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "success": False,
        "vehicle_id": args.vehicle,
        "configuration": str(config),
        "step_s": step,
        "seed": seed,
        "maximum_simulation_time_s": limit,
        "output_directory": str(out),
        "export_format_version": 2,
        "planned_stop_lane": STOP_LANE,
        "planned_stop_position_m": STOP_POSITION_M,
        "stop_position_tolerance_m": STOP_POSITION_TOLERANCE_M,
        "stationary_speed_tolerance_mps": STATIONARY_SPEED_TOLERANCE_MPS,
        "required_stationary_observation_s": STATIONARY_HOLD_S,
        "time_convention": "time_s is unshifted traci.simulation.getTime() after simulationStep; no synthetic t=0 row.",
        "speed_convention": "speed_mps is traci.vehicle.getSpeed(); speed_kph = speed_mps * 3.6.",
        "event_time_convention": "Stop time is the first sampled clock satisfying lane, position, planned-stop state and near-zero speed checks; the endpoint is five observed seconds later.",
        "endpoint_note": "Recording ends during the planned stop, before route exit. No synthetic samples or forced speed values are added; near-zero measurements are preserved unchanged.",
        "scope": "Speed profile and planned-stop export only. No FMU simulation, road-grade export, charging model, or online ETA estimation.",
    }
    try:
        import traci
        import sumolib

        metadata["input_files"] = input_fingerprints(config)
        command = [
            sumolib.checkBinary("sumo"), "-c", str(config),
            "--begin", "0", "--end", str(limit), "--step-length", str(step),
            "--seed", str(seed), "--no-step-log", "true", "--log", str(out / "sumo.log"),
        ]
        metadata["command"] = command
        rows = collect_profile(traci, command, args.vehicle, step, limit, metadata)
        csv_path = out / "speed_profile.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", "speed_mps", "speed_kph", "lane_id",
                             "lane_position_m", "stop_state", "at_planned_stop"])
            writer.writerows(rows)
        metadata.update({
            "success": True,
            "csv_file": str(csv_path),
            "samples": len(rows),
            "first_sample_time_s": rows[0][0],
            "last_sample_time_s": rows[-1][0],
            "max_speed_kph": max(row[2] for row in rows),
            "final_speed_kph": rows[-1][2],
        })
    except Exception:
        metadata["error"] = traceback.format_exc()
    finally:
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not metadata["success"]:
        print(metadata["error"], file=sys.stderr)
        print(f"Failure details saved to: {out / 'metadata.json'}", file=sys.stderr)
        return 1

    print("\nEXPORT SUCCESS")
    for key in ("vehicle_id", "samples", "first_sample_time_s", "last_sample_time_s",
                "endpoint_kind", "planned_stop_observed_at_s",
                "stationary_observation_span_s", "stationary_samples",
                "final_speed_kph", "max_speed_kph", "csv_file"):
        print(f"{key}: {metadata[key]}")
    print(f"Metadata and SUMO log: {out}")
    print("Recorded five stationary seconds at the planned stop; simulation closed before route exit.")
    print("This is a stopping test, not a charging simulation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
