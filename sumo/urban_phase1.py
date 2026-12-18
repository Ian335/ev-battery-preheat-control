"""Reproducible urban SUMO pilot; Python 3.9+ and SUMO tools required.

Run --check-only before --run. This script does not run an FMU or a controller.
Existing scenario files are read and copied, never edited. Each run is new.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

VERSION = "1.0.0"
DT = 0.1
SEEDS = {"train": 11, "test": 29}
FIELDS = ["time_s", "speed_mps", "speed_kph", "elapsed_time_s",
          "distance_m", "lane_id", "lane_position_m", "stop_state"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def positive(value):
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("Must be positive and finite.")
    return x


def write_xml(path, root):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def dependencies():
    home = os.environ.get("SUMO_HOME")
    if home:
        sys.path.insert(0, str(Path(home) / "tools"))
    import sumolib
    import traci
    roots = ([Path(home) / "tools"] if home else []) + [Path(sumolib.__file__).resolve().parent.parent]
    random_trips = next((p / "randomTrips.py" for p in roots if (p / "randomTrips.py").is_file()), None)
    if random_trips is None:
        raise RuntimeError("randomTrips.py not found. Check SUMO_HOME; no packages are installed by this script.")
    binaries = {}
    for name in ("sumo", "duarouter"):
        value = sumolib.checkBinary(name)
        resolved = shutil.which(value) or (str(Path(value).resolve()) if Path(value).is_file() else None)
        if resolved is None:
            raise RuntimeError(f"Executable not found: {name}")
        binaries[name] = resolved
    return sumolib, traci, random_trips, binaries


def make_plan(urban, sumolib, limit, base_period):
    config = urban / "urban.sumocfg"
    ego_file = urban / "urban_ego.rou.xml"
    tree = ET.parse(config)
    entry = tree.find("./input/net-file")
    if entry is None or "," in entry.get("value", ""):
        raise ValueError("Expected one net-file in urban.sumocfg.")
    net_file = (urban / entry.attrib["value"]).resolve()
    # Refuse extra original configuration semantics rather than silently omit them.
    allowed_input = {"net-file", "route-files"}
    if any(e.tag not in allowed_input for e in tree.findall("./input/*")):
        raise ValueError("Additional configuration inputs need review before using this pilot runner.")
    if any(e.tag not in {"input", "time"} for e in tree.getroot()):
        raise ValueError("Extra configuration sections need review before this controlled pilot.")
    root = ET.parse(ego_file).getroot()
    ego = root.find("./trip[@id='car_0']")
    if ego is None or ego.find("stop") is not None or ego.get("via"):
        raise ValueError("Expected car_0 as a trip with from/to and no via/stop; review changed source first.")
    allowed_ego = {"id", "type", "depart", "from", "to", "departSpeed", "arrivalSpeed", "color"}
    if set(ego.attrib) - allowed_ego:
        raise ValueError("Additional ego attributes need review before conversion to a fixed route.")
    typ = root.find(f"./vType[@id='{ego.get('type')}']")
    if typ is None:
        raise ValueError("Ego vehicle type missing.")
    if typ.find("param") is not None or typ.get("vClass", "passenger") != "passenger":
        raise ValueError("This pilot expects a passenger ego without custom type parameters.")
    depart = float(ego.attrib["depart"])
    if not math.isfinite(depart) or depart < 0 or limit <= depart + 1:
        raise ValueError("Simulation limit must exceed the finite ego departure time.")
    net = sumolib.net.readNet(str(net_file), withInternal=True)
    start, end = net.getEdge(ego.attrib["from"]), net.getEdge(ego.attrib["to"])
    route, cost = net.getShortestPath(start, end, vClass="passenger")
    if not route:
        raise ValueError("No passenger route between the specified edges.")
    lanes = [lane for lane in end.getLanes() if lane.allows("passenger")]
    if not lanes or lanes[0].getLength() <= 25:
        raise ValueError("No suitable destination lane for a stop 10 m before its end.")
    lane = lanes[0]
    edges = [edge.getID() for edge in route]
    source_hashes = {str(p): sha(p) for p in [config, ego_file, net_file]}
    plan = {
        "runner_version": VERSION, "network_source": str(net_file),
        "source_hashes": source_hashes, "ego_type": dict(typ.attrib),
        "vehicle_id": "car_0", "departure_requested_s": depart,
        "route_edges": edges,
        "route_sha256": hashlib.sha256(" ".join(edges).encode()).hexdigest(),
        "routing_method": "Fixed passenger shortest-distance route; not dynamically rerouted.",
        "routing_cost_m": cost, "stop_lane": lane.getID(),
        "stop_end_position_m": lane.getLength() - 10,
        "step_s": DT, "maximum_absolute_sumo_time_s": limit,
        "base_trip_period_s": base_period,
        "split_seeds": SEEDS,
        "endpoint": "First stationary sample at the specified planned stop, subsequently confirmed for 5 samples.",
        "scope": "Synthetic urban demand pilot; no FMU, charging, real-time ETA, or controller optimization.",
    }
    return plan, typ


def ego_xml(plan, typ):
    root = ET.Element("routes")
    root.append(copy.deepcopy(typ))
    ET.SubElement(root, "route", id="fixed_ego_route", edges=" ".join(plan["route_edges"]))
    ego = ET.SubElement(root, "vehicle", id="car_0", type=typ.attrib["id"],
                        route="fixed_ego_route", depart=str(plan["departure_requested_s"]),
                        departSpeed="0", arrivalSpeed="0", color="1,0,0")
    ET.SubElement(ego, "stop", lane=plan["stop_lane"],
                  endPos=str(plan["stop_end_position_m"]), duration="10")
    return root


def at_destination(row, plan):
    return (row[1] <= 1e-6 and row[5] == plan["stop_lane"]
            and abs(row[6] - plan["stop_end_position_m"]) <= 0.25
            and bool(row[7] & 1))


def collect(traci, command, plan, metadata, wall_limit):
    rows = []
    connected = False
    streak = 0
    endpoint_index = None
    first_time = None
    clock = time.perf_counter()
    last_progress = clock
    metadata.update({"inserted_vehicles_observed": 0, "background_teleports": 0,
                     "background_teleport_examples": [], "ego_route_checked": False})
    try:
        traci.start(command)
        connected = True
        metadata["sumo_traci_version"] = list(traci.getVersion())
        if not math.isclose(traci.simulation.getDeltaT(), DT, abs_tol=1e-9, rel_tol=0):
            raise RuntimeError("SUMO timestep differs from 0.1 s.")
        while traci.simulation.getTime() < plan["maximum_absolute_sumo_time_s"] - 1e-8:
            # This check cannot interrupt a native simulationStep that itself hangs.
            if time.perf_counter() - clock > wall_limit:
                raise TimeoutError("Wall-time limit exceeded between TraCI calls.")
            traci.simulationStep()
            now = float(traci.simulation.getTime())
            teleports = list(traci.simulation.getStartingTeleportIDList())
            if "car_0" in teleports:
                raise RuntimeError("Ego vehicle teleported; reject episode.")
            metadata["background_teleports"] += len(teleports)
            metadata["background_teleport_examples"] = (metadata["background_teleport_examples"] + teleports)[:20]
            departed = traci.simulation.getDepartedIDList()
            metadata["inserted_vehicles_observed"] += len(departed)
            if "car_0" in departed:
                metadata["departure_observed_at_s"] = now
            if "car_0" in traci.simulation.getArrivedIDList():
                raise RuntimeError("Ego exited the route before destination-stop confirmation.")
            if "car_0" in traci.vehicle.getIDList():
                if not metadata["ego_route_checked"]:
                    if list(traci.vehicle.getRoute("car_0")) != plan["route_edges"]:
                        raise RuntimeError("Actual ego route differs from frozen route.")
                    metadata["ego_route_checked"] = True
                speed = float(traci.vehicle.getSpeed("car_0"))
                distance = float(traci.vehicle.getDistance("car_0"))
                pos = float(traci.vehicle.getLanePosition("car_0"))
                if not all(math.isfinite(v) for v in [now, speed, distance, pos]) or min(speed, distance) < 0:
                    raise RuntimeError("Invalid/nonfinite vehicle observation.")
                if rows and not math.isclose(now - rows[-1][0], DT, abs_tol=1e-7, rel_tol=0):
                    raise RuntimeError("Missing or irregular speed sample.")
                if rows and distance < rows[-1][4] - 1e-7:
                    raise RuntimeError("Vehicle distance decreased.")
                if first_time is None:
                    first_time = now
                    if speed > 1e-6:
                        raise RuntimeError("First observed speed is nonzero despite departSpeed=0; review time alignment.")
                row = (now, speed, speed * 3.6, now - first_time, distance,
                       traci.vehicle.getLaneID("car_0"), pos, int(traci.vehicle.getStopState("car_0")))
                rows.append(row)
                if at_destination(row, plan):
                    if streak == 0:
                        endpoint_index = len(rows) - 1
                    streak += 1
                    if streak == 5:
                        metadata["destination_confirmation_time_s"] = now
                        metadata["network_vehicles_at_confirmation"] = len(traci.vehicle.getIDList())
                        metadata["vehicles_pending_or_running_at_confirmation"] = traci.simulation.getMinExpectedNumber()
                        break
                else:
                    streak = 0
                    endpoint_index = None
            elif rows:
                raise RuntimeError("Ego disappeared without reaching the destination stop.")
            if time.perf_counter() - last_progress >= 15:
                print(f"  SUMO {now:.1f} s; ego samples {len(rows)}", flush=True)
                last_progress = time.perf_counter()
        if streak != 5 or endpoint_index is None:
            raise RuntimeError("Destination stop not confirmed before simulation limit; reject incomplete episode.")
        profile = rows[:endpoint_index + 1]
        metadata["endpoint_sumo_time_s"] = profile[-1][0]
        metadata["confirmation_observation_span_s"] = rows[-1][0] - profile[-1][0]
        return profile, rows
    finally:
        if connected:
            traci.close()
        metadata["collection_wall_seconds"] = time.perf_counter() - clock


def summarize(rows):
    if len(rows) < 2:
        raise ValueError("At least two observed samples required.")
    duration = rows[-1][0] - rows[0][0]
    distance = rows[-1][4] - rows[0][4]
    threshold = 0.1  # m/s; distinct from the strict destination standstill criterion.
    stopped = sum((b[0] - a[0]) for a, b in zip(rows, rows[1:])
                  if a[1] < threshold and b[1] < threshold)
    stop_entries = sum(a[1] >= threshold and b[1] < threshold for a, b in zip(rows, rows[1:]))
    return {"samples": len(rows), "observed_trip_duration_s": duration,
            "observed_distance_m": distance, "distance_based_mean_speed_kph": distance / duration * 3.6,
            "maximum_speed_kph": max(r[2] for r in rows),
            "stopped_interval_time_s": stopped,
            "stop_entries_including_destination": stop_entries,
            "stop_statistics_threshold_mps": threshold,
            "first_speed_kph": rows[0][2], "final_speed_kph": rows[-1][2]}


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def run_case(root, plan, multiplier, split, traci, random_trips, binaries, wall_limit):
    name = "demand_" + format(multiplier, "g").replace(".", "p") + "x"
    out = root / name
    out.mkdir()
    period = plan["base_trip_period_s"] / multiplier
    seed = SEEDS[split]
    meta = dict(plan, case=name, split=split, seed=seed, demand_multiplier=multiplier,
                requested_trip_period_s=period, requested_background_trips_per_hour=3600 / period,
                success=False, benchmark_eligible=False,
                time_convention="time_s is absolute SUMO time; elapsed_time_s is time since first observed ego sample; no invented samples.",
                endpoint_kind="planned_stop_first_stationary_observation",
                confirmation_note="Four subsequent 0.1 s intervals verify the stop; these are excluded from speed_profile.csv and stored in observations.csv.",
                fmu_compatibility="New endpoint/time contract. Do not feed this to the old replay runner without adapting and testing time alignment.")
    try:
        bg_route = out / "background.rou.xml"
        command = [sys.executable, str(random_trips), "-n", str(root / "urban.net.xml"),
                   "-b", "0", "-e", str(plan["maximum_absolute_sumo_time_s"]),
                   "-p", str(period), "--fringe-factor", "3", "--seed", str(seed),
                   "--prefix", "bg_", "-r", str(bg_route), "-o", str(out / "background.trips.xml")]
        meta["generation_command"] = command
        print(f"Generating {name}: period={period:g} s, seed={seed}", flush=True)
        with (out / "generation.log").open("w", encoding="utf-8") as f:
            env = dict(os.environ)
            env["PATH"] = str(Path(binaries["duarouter"]).parent) + os.pathsep + env.get("PATH", "")
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=600, env=env)
        requested = len(ET.parse(out / "background.trips.xml").getroot().findall("trip"))
        routed = len(ET.parse(bg_route).getroot().findall("vehicle"))
        if requested == 0 or routed == 0:
            raise RuntimeError("Background trip generation/routing produced no vehicles.")
        meta.update({"requested_background_trips": requested, "routed_background_vehicles": routed,
                     "unrouted_background_trip_count": requested - routed})
        config = ET.Element("configuration")
        inp = ET.SubElement(config, "input")
        ET.SubElement(inp, "net-file", value="../urban.net.xml")
        ET.SubElement(inp, "route-files", value="background.rou.xml,../ego.rou.xml")
        tm = ET.SubElement(config, "time")
        for tag, value in [("begin", 0), ("end", plan["maximum_absolute_sumo_time_s"]), ("step-length", DT)]:
            ET.SubElement(tm, tag, value=str(value))
        write_xml(out / "scenario.sumocfg", config)
        meta["input_sha256"] = {p.name: sha(p) for p in [root / "urban.net.xml", root / "ego.rou.xml", bg_route, out / "scenario.sumocfg"]}
        command = [binaries["sumo"], "-c", str(out / "scenario.sumocfg"),
                   "--seed", str(seed), "--no-step-log", "true", "--log", str(out / "sumo.log"),
                   "--collision.action", "warn"]
        meta["simulation_command"] = command
        print(f"Running {name}; absolute SUMO limit {plan['maximum_absolute_sumo_time_s']:g} s.", flush=True)
        rows, observations = collect(traci, command, plan, meta, wall_limit)
        save_csv(out / "speed_profile.csv", rows)
        save_csv(out / "observations.csv", observations)
        meta.update(summarize(rows))
        meta["profile_sha256"] = sha(out / "speed_profile.csv")
        log = (out / "sumo.log").read_text(encoding="utf-8", errors="replace")
        meta["warning_lines"] = [line for line in log.splitlines() if "Warning:" in line or "Error:" in line]
        # Qualification is deliberately stricter than numerical completion.
        meta["success"] = True
        meta["benchmark_eligible"] = (meta["background_teleports"] == 0
                                      and requested == routed and not meta["warning_lines"])
    except Exception:
        meta["error"] = traceback.format_exc()
    finally:
        save_json(out / "metadata.json", meta)
    print(json.dumps({k: meta[k] for k in ["case", "success", "benchmark_eligible"]}
                     | {k: meta[k] for k in ["samples", "observed_trip_duration_s", "stop_entries_including_destination"] if k in meta}, indent=2), flush=True)
    if not meta["success"]:
        print(meta["error"], flush=True)
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urban", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--split", choices=SEEDS, default="train")
    p.add_argument("--multipliers", type=positive, nargs="+", default=[1.0])
    p.add_argument("--base-period", type=positive, default=0.7)
    p.add_argument("--limit", type=positive, default=1800.0)
    p.add_argument("--wall-limit", type=positive, default=900.0)
    a = p.parse_args(argv)
    if len(set(a.multipliers)) != len(a.multipliers):
        p.error("Duplicate demand multipliers are not allowed.")
    # Refuse numerical inputs that would collide after folder-name formatting.
    names = [format(x, "g") for x in a.multipliers]
    if len(set(names)) != len(names):
        p.error("Demand multipliers yield duplicate folder names.")
    urban = a.urban.resolve()
    sumolib, traci, random_trips, binaries = dependencies()
    plan, typ = make_plan(urban, sumolib, a.limit, a.base_period)
    plan["python_version"] = sys.version
    plan["sumo_binary_version"] = subprocess.check_output([binaries["sumo"], "--version"], text=True, timeout=15).splitlines()[0]
    plan["tool_paths"] = {"traci": traci.__file__, "sumolib": sumolib.__file__, "randomTrips": str(random_trips), **binaries}
    plan["runner_sha256"] = sha(__file__)
    print(json.dumps(plan, indent=2), flush=True)
    if a.check_only:
        print("PREFLIGHT PASSED. No traffic simulation has been run; source files are unchanged.")
        return 0
    root = urban / "thesis_episodes" / (a.split + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir(parents=True, exist_ok=False)
    print(f"Evidence folder: {root}", flush=True)
    shutil.copy2(plan["network_source"], root / "urban.net.xml")
    shutil.copy2(__file__, root / "runner_snapshot.py")
    for n in ["urban.sumocfg", "urban_ego.rou.xml"]:
        shutil.copy2(urban / n, root / ("source_" + n))
    write_xml(root / "ego.rou.xml", ego_xml(plan, typ))
    save_json(root / "plan.json", dict(plan, created_utc=datetime.now(timezone.utc).isoformat(),
                                       split=a.split, requested_multipliers=a.multipliers))
    results = []
    for multiplier in a.multipliers:
        results.append(run_case(root, plan, multiplier, a.split, traci, random_trips, binaries, a.wall_limit))
        save_json(root / "batch_summary.json", results)
        if not results[-1]["success"]:
            print("Stopped after failed case. Preserve this folder for diagnosis.")
            return 1
    print(f"PILOT COMPLETED. Review batch_summary.json and all warnings in: {root}")
    return 0 if all(x["benchmark_eligible"] for x in results) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
