"""Write SYNTHETIC demonstration inputs for control/ in the lab-data file layout.

The thesis used three native GT-SUITE FMU traces and two 350 kW-class
charging-time tables supplied by the SNU Advanced Energy Systems Laboratory.
Those files are not redistributable, so this script creates stand-ins with the
same column names, shapes, time grid and units. The numbers come from a simple
two-node thermal model chosen for this script; they are NOT GT-SUITE outputs,
NOT fitted to lab data and NOT measured charger data.

Usage (from the repository root):
    python scripts/make_synthetic_data.py
"""
from pathlib import Path
import csv, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "control"
DATA = ROOT / "data"
N, DT = 13255, 0.1          # 1325.5 s episode at the FMU communication step
T_AMB_C = -10.0
SOC_AXIS = list(range(0, 100, 5))
TEMPS_C = [-5, 0, 5, 10, 15, 20, 25]
# Illustrative plant parameters (per second), chosen for this script only.
RATES = dict(bat_from_cool=8e-4, bat_to_amb=2e-5, cool_from_bat=6e-3,
             cool_to_amb=1e-3, cool_per_W=3.2e-5)
SOC_PCT_PER_WH = 1.4e-3     # ~71 kWh effective pack, illustrative
RNG = np.random.default_rng(20261218)


def speed_profile():
    """Stop-and-go urban profile in km/h: 0.1 s samples, starts and ends at rest."""
    v = np.zeros(N); t = 0; k = 0
    while k < N - 400:
        cruise = RNG.uniform(25, 50); a = RNG.uniform(1.0, 2.0) * 3.6  # km/h per s
        hold = int(RNG.uniform(8, 60) / DT); stop = int(RNG.uniform(5, 35) / DT)
        up = int(cruise / a / DT); down = int(cruise / (a * 1.3) / DT)
        seg = np.concatenate([np.linspace(0, cruise, up), np.full(hold, cruise)
                              + RNG.normal(0, .4, hold), np.linspace(cruise, 0, down), np.zeros(stop)])
        seg = seg[: N - 1 - k]; v[k:k + len(seg)] = np.clip(seg, 0, None); k += len(seg)
    v[-1] = 0.0
    return v


def simulate(policy, v):
    tb, tc, soc, cum_drive_wh = 0.0, 0.0, 60.0, 0.0
    rows = []
    for k in range(N):
        if k == 0 or policy == "off":
            p = 0.0
        elif policy == "fixed":
            p = 6000.0
        else:                                   # proportional, 1500 W/K toward 15 C
            p = float(np.clip(1500.0 * (15.0 - tb), 0, 6000))
        r = RATES
        # Deliberate structural mismatch with the linear surrogate in study.py:
        # coupling rises with battery temperature and heater effectiveness falls
        # as coolant warms, so the fitted model cannot reproduce the plant exactly.
        coupling = r["bat_from_cool"] * (1 + 0.02 * tb)
        eff = max(0.5, 1 - 0.012 * tc)
        dtb = coupling * (tc - tb) - r["bat_to_amb"] * (tb - T_AMB_C)
        dtc = r["cool_from_bat"] * (tb - tc) - r["cool_to_amb"] * tc + r["cool_per_W"] * eff * p
        tb += DT * dtb; tc += DT * dtc
        drive_w = 60.0 * v[k] + 0.02 * v[k] ** 3          # crude traction demand, W
        soc -= (drive_w + p) * DT / 3600.0 * SOC_PCT_PER_WH
        noise = RNG.normal(0, 0.01) if k else 0.0         # sensor-like noise, K
        rows.append((k * DT, (k + 1) * DT, 300.1 + k * DT, 300.2 + k * DT,
                     v[k - 1] if k else 0.0, v[k], p, 0.0, soc, tb + 273.15 + noise, tc))
    return np.array(rows)


def write_trace(policy, a):
    path = DATA / f"{policy}_replay_trace.csv"
    hdr = ("step_start_s,step_end_s,source_time_start_s,source_time_end_s,TargetSpd_applied_kph,"
           "SUMO_speed_at_step_end_kph,PTC_command_W,grade_pct,BatSoC,BatTemp,CoolantTemp")
    np.savetxt(path, a, delimiter=",", header=hdr, comments="", fmt="%.10g")
    # Re-read so the time columns hold exactly k*0.1 after float formatting.
    return path


def write_validation(policy, a):
    energy = float(np.sum(a[:, 6] * DT) / 3600)
    meta = {"synthetic": True,
            "scope": "SYNTHETIC demonstration trace from scripts/make_synthetic_data.py; not a GT-SUITE run",
            "policy": policy, "fmu_sha256": "none-synthetic", "profile_sha256": "none-synthetic",
            "runner_sha256": "none-synthetic", "parameter_commands_raw": "none-synthetic",
            "commanded_heater_energy_Wh": energy, "native_printed_warn_headers": 0,
            "physical_validation": False}
    path = DATA / f"{policy}_validation.json"
    path.write_text(json.dumps(meta, indent=2))
    return path


def charging_tables():
    """Monotone illustrative tables on the lab grid: minutes to 80% and to 100%."""
    def rate(t):                                  # relative charge acceptance
        return 0.35 + 0.65 * (t + 5) / 30
    for target in (80, 100):
        rows = [["T_bat_C\\SOC_pct", *map(str, SOC_AXIS)]]
        for t in TEMPS_C:
            row = [str(t)]
            for s in SOC_AXIS:
                if target == 80 and s >= 80:
                    row.append("")
                    continue
                to80 = max(0, 80 - s) * 0.42 / rate(t) * (1 + 0.003 * s)
                tail = (100 - max(s, 80)) * 1.15 / rate(t) if target == 100 else 0
                row.append(f"{to80 + tail:.1f}")
            rows.append(row)
        with open(ROOT / f"charging_time_to_{target}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    v = speed_profile(); manifest = {"synthetic": True}
    for policy in ("off", "fixed", "proportional"):
        a = simulate(policy, v)
        a[:, 0] = np.round(np.arange(N) * DT, 10); a[:, 1] = np.round(a[:, 0] + DT, 10)
        tp = write_trace(policy, a); vp = write_validation(policy, a)
        manifest[policy] = {name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                            for name, p in (("replay_trace.csv", tp), ("validation.json", vp))}
    (DATA / "provenance.json").write_text(json.dumps(manifest, indent=2))
    charging_tables()
    print(f"Wrote synthetic traces, manifest and charging tables under {ROOT}")


if __name__ == "__main__":
    main()
