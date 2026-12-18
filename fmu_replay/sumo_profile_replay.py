"""Replay recorded SUMO speed commands on the laboratory FMI 2.0 FMU.

Run on the REMOTE WINDOWS VM with its laboratory Python. This is CSV replay,
not live TraCI coupling. Heater power and grade are fixed at zero.

Timing: CSV row k is applied at FMU time k * 0.1 and held for one step.
The first observed SUMO timestamp is shifted to FMU time zero. All original
SUMO timestamps are retained in replay_trace.csv. Outputs in that CSV are
sampled at step_end_s, after the command has been applied for one interval.
The original result.npy convention (initial output plus each step output)
is preserved. No unrecorded zero-speed endpoint is appended.

Status: temporary-folder deletion failures are reported as file_cleanup_warnings
without failing an otherwise completed run. FMI terminate/freeInstance failures
remain cleanup_errors and still cause success=False.

FMI lifecycle reference:
https://github.com/CATIA-Systems/FMPy/blob/main/src/fmpy/examples/custom_input.py
"""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

DT = 0.1


def load_profile(path):
    """Reject inconsistent units, gaps, failed exports and nonstationary starts."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"time_s", "speed_mps", "speed_kph"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV needs columns: {sorted(required)}")
        points = [tuple(float(row[name]) for name in ("time_s", "speed_mps", "speed_kph"))
                  for row in reader]
    if len(points) < 2:
        raise ValueError("The profile must contain at least two samples.")
    for k, (stamp, mps, kph) in enumerate(points):
        if not all(math.isfinite(x) for x in (stamp, mps, kph)) or min(stamp, mps, kph) < 0:
            raise ValueError(f"Invalid value in CSV data row {k + 1}.")
        if not math.isclose(kph, 3.6 * mps, rel_tol=1e-9, abs_tol=1e-7):
            raise ValueError(f"Speed-unit mismatch in CSV data row {k + 1}.")
        if not math.isclose(stamp - points[0][0], k * DT, rel_tol=0, abs_tol=1e-7):
            raise ValueError("CSV timestamps must be increasing at 0.1-second intervals.")
    if not math.isclose(points[0][2], 0.0, rel_tol=0, abs_tol=1e-7):
        raise ValueError("This stationary-start FMU check requires a profile starting at zero speed.")

    meta_path = path.with_name("metadata.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    if meta.get("success") is not True or meta.get("samples") != len(points):
        raise ValueError("Export metadata is unsuccessful or its sample count disagrees with the CSV.")
    checks = [("step_s", DT), ("first_sample_time_s", points[0][0]),
              ("last_sample_time_s", points[-1][0])]
    # Two export formats exist. The first ended the trip at route exit and
    # recorded the arrival event one step after the last sample. The later
    # planned-stop format records the time of its last sample as the endpoint.
    if "endpoint_observed_at_s" in meta:
        checks.append(("endpoint_observed_at_s", points[-1][0]))
    elif "arrival_observed_at_s" in meta:
        checks.append(("arrival_observed_at_s", points[-1][0] + DT))
    else:
        raise ValueError("Metadata has neither endpoint_observed_at_s nor arrival_observed_at_s.")
    for key, expected in checks:
        if key not in meta or not math.isclose(float(meta[key]), expected, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Metadata mismatch: {key}")
    return points, meta, meta_path


def requested_steps(seconds, available):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("--seconds must be positive and finite.")
    count = round(seconds / DT)
    if count < 1 or not math.isclose(count * DT, seconds, rel_tol=0, abs_tol=1e-8):
        raise ValueError("--seconds must be a positive multiple of 0.1.")
    if count > available:
        raise ValueError(f"Profile supports at most {available * DT:.1f} replay seconds.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fmu", type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--work-root", type=Path,
                        default=Path.home() / "Documents" / "GT-Experiments",
                        help="Folder for the timestamped run directory (default: lab VM convention).")
    args = parser.parse_args()
    fmu_path = args.fmu.resolve()
    profile_path = args.profile.resolve()

    # Validate inputs before acquiring a GT-SUITE license.
    points, profile_meta, meta_path = load_profile(profile_path)
    n_steps = requested_steps(args.seconds, len(points))
    if not fmu_path.is_file():
        raise FileNotFoundError(fmu_path)

    import numpy as np
    import fmpy
    from fmpy import read_model_description, extract
    from fmpy.fmi2 import FMU2Slave

    if os.name == "nt":
        drive, tail = os.path.splitdrive(str(Path.home()))
        os.environ["HOMEDRIVE"] = drive
        os.environ["HOMEPATH"] = tail

    work = args.work_root / (
        "SUMOReplay_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    work.mkdir(parents=True, exist_ok=False)
    # Keep exact replay inputs and the executing script with the evidence.
    shutil.copy2(profile_path, work / "source_speed_profile.csv")
    shutil.copy2(meta_path, work / "source_metadata.json")
    shutil.copy2(Path(__file__).resolve(), work / "runner_snapshot.py")

    previous_cwd = Path.cwd()
    os.chdir(work)
    started = time.perf_counter()
    report = {
        "success": False,
        "fmu": str(fmu_path),
        "profile": str(profile_path),
        "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "work_directory": str(work),
        "seconds": args.seconds,
        "step_s": DT,
        "expected_samples": n_steps + 1,
        "fmpy_version": getattr(fmpy, "__version__", "unknown"),
        "source_vehicle": profile_meta.get("vehicle_id"),
        "sumo_time_offset_s": points[0][0],
        "time_mapping": "FMU time = source SUMO sample time minus sumo_time_offset_s; each command is held for 0.1 s.",
        "trace_output_timing": "replay_trace.csv FMU outputs are measured at step_end_s; commands are applied at step_start_s.",
        "fixed_inputs": {"PTC_FMU_W": 0.0, "grade_FMU_pct": 0.0},
        "scope": "Recorded speed-profile replay. Script completion does not certify GT model convergence, charger arrival, or speed-tracking accuracy.",
        "timeout_note": "600-second elapsed-time check between native FMI calls; cannot interrupt a blocked call.",
        "cleanup_errors": [],
        "file_cleanup_warnings": [],
    }
    outputs = []
    rows = []
    slave = None
    unzipdir = None
    instantiated = initialized = completed = False
    trace_file = None
    try:
        md = read_model_description(str(fmu_path))
        if md.fmiVersion != "2.0" or md.coSimulation is None:
            raise ValueError("Requires FMI 2.0 Co-Simulation.")
        variables = {v.name: v for v in md.modelVariables}
        outputs = [v.name for v in md.modelVariables if v.causality == "output"]
        inputs = ["TargetSpd", "PTC_FMU", "grade_FMU"]
        if "VehicleSpeed" not in outputs:
            raise ValueError("FMU must expose VehicleSpeed for the tracking check.")
        for name in inputs + outputs:
            if name not in variables or variables[name].type != "Real":
                raise ValueError(f"Expected a Real variable: {name}")
        for name in inputs:
            if variables[name].causality != "input":
                raise ValueError(f"Expected an input: {name}")
        input_refs = [variables[name].valueReference for name in inputs]
        output_refs = [variables[name].valueReference for name in outputs]
        report.update(model=md.modelName, outputs=outputs)

        unzipdir = extract(str(fmu_path))
        slave = FMU2Slave(guid=md.guid, unzipDirectory=unzipdir,
                          modelIdentifier=md.coSimulation.modelIdentifier,
                          instanceName="sumo_csv_replay")
        slave.instantiate()
        instantiated = True
        slave.setupExperiment(startTime=0.0, stopTime=args.seconds)
        slave.enterInitializationMode()
        slave.setReal(input_refs, [points[0][2], 0.0, 0.0])
        slave.exitInitializationMode()
        initialized = True
        initial = slave.getReal(output_refs)
        if not all(math.isfinite(v) for v in initial):
            raise RuntimeError("Nonfinite initial FMU output.")
        rows.append((0.0, *initial))

        trace_file = (work / "replay_trace.csv").open("w", newline="", encoding="utf-8")
        trace = csv.writer(trace_file)
        trace.writerow(["step_start_s", "step_end_s", "source_sumo_time_s",
                        "TargetSpd_kph", "PTC_FMU_W", "grade_FMU_pct"] + outputs)
        for k in range(n_steps):
            if time.perf_counter() - started > 600:
                raise TimeoutError("Elapsed time exceeded 600 seconds between steps.")
            step_start = k * DT
            step_end = (k + 1) * DT
            commands = [points[k][2], 0.0, 0.0]
            slave.setReal(input_refs, commands)
            slave.doStep(currentCommunicationPoint=step_start, communicationStepSize=DT)
            values = slave.getReal(output_refs)
            rows.append((step_end, *values))
            trace.writerow([step_start, step_end, points[k][0], *commands, *values])
            trace_file.flush()
            if not all(math.isfinite(v) for v in values):
                raise RuntimeError(f"Nonfinite FMU output at {step_end} seconds.")
        completed = True
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        if trace_file is not None:
            trace_file.close()
        if slave is not None:
            if initialized:
                try:
                    slave.terminate()
                except Exception as exc:
                    report["cleanup_errors"].append(f"terminate: {exc}")
            if instantiated:
                try:
                    slave.freeInstance()
                except Exception as exc:
                    report["cleanup_errors"].append(f"freeInstance: {exc}")
        if unzipdir is not None:
            try:
                shutil.rmtree(unzipdir)
            except Exception as exc:
                report["file_cleanup_warnings"].append(
                    f"Temporary-folder cleanup incomplete; files may remain at {unzipdir}: {exc}")
        try:
            if rows:
                result = np.array(rows, dtype=[("time", np.float64)]
                                  + [(name, np.float64) for name in outputs])
                np.save(work / "result.npy", result)
                report["samples"] = len(result)
                report["last_time"] = float(result["time"][-1])
                report["last_output"] = {name: float(result[name][-1]) for name in outputs}
            report["success"] = completed and not report["cleanup_errors"]
            report["simulation_completed"] = completed
            report["fmi_cleanup_completed"] = not report["cleanup_errors"]
            report["file_cleanup_completed"] = not report["file_cleanup_warnings"]
            report["wall_seconds"] = time.perf_counter() - started
            (work / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            os.chdir(previous_cwd)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
