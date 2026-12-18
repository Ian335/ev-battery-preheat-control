"""Regenerate the README figures.

figures/urban_episode_speed.*   SUMO output (reproducible, see sumo/README.md); pass its speed_profile.csv
figures/synthetic_trajectories.* SYNTHETIC demonstration data from scripts/make_synthetic_data.py
figures/synthetic_surrogate_holdout.* surrogate fit on synthetic 'fixed', tested on synthetic 'proportional'

Usage (repository root):
    python scripts/make_figures.py [path/to/demand_1x/speed_profile.csv]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "control"))
OUT = ROOT / "figures"
C = {"soc": "#2563EB", "temp": "#DC2626", "heat": "#16A34A",
     "off": "#737373", "fixed": "#2563EB", "proportional": "#16A34A"}
LS = {"off": ":", "fixed": "-", "proportional": "--"}
LABEL = {"off": "Heater off", "fixed": "Constant 6 kW", "proportional": "Proportional"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
                     "legend.frameon": False, "savefig.dpi": 200})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def urban(profile):
    a = np.genfromtxt(profile, delimiter=",", names=True, dtype=None, encoding="utf-8")
    t = a["elapsed_time_s"]; v = a["speed_kph"]
    fig, ax = plt.subplots(figsize=(6.4, 2.0))
    ax.plot(t, v, color=C["soc"], lw=0.8)
    ax.set(xlabel="Elapsed time (s)", ylabel="Ego speed (km/h)", xlim=(0, t[-1]), ylim=(0, None))
    ax.grid(axis="y")
    stopped = np.sum(v < 0.1) * 0.1
    ax.set_title(f"SUMO urban episode, demand 1x, seed 11: {len(a):,} samples at 0.1 s, "
                 f"{a['distance_m'][-1] / 1000:.2f} km, {stopped:.0f} s below 0.1 km/h",
                 loc="left", fontsize=8)
    save(fig, "urban_episode_speed")


def trajectories():
    from study import load
    traces, _ = load()
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.6), sharex=True)
    for p, a in traces.items():
        t = a["step_end_s"]
        kw = dict(color=C[p], ls=LS[p], label=LABEL[p])
        axes[0].plot(t, a["BatSoC"], **kw)
        axes[1].plot(t, a["BatTemp"] - 273.15, **kw)
        axes[2].plot(t, a["PTC_command_W"] / 1000, **kw)
    axes[0].set_ylabel("SOC (%)"); axes[1].set_ylabel("Battery temp. (°C)"); axes[2].set_ylabel("Heater cmd (kW)")
    axes[2].set_xlabel("Time (s)"); axes[2].set_xlim(0, 1325.5)
    for ax in axes: ax.grid(axis="y")
    axes[0].legend(ncol=3, loc="lower left")
    axes[0].set_title("SYNTHETIC demonstration data (not GT-SUITE output): three open-loop heater policies",
                      loc="left", fontsize=8)
    save(fig, "synthetic_trajectories")


def holdout():
    from study import load, fit, predict, states
    traces, _ = load()
    model = fit(traces, ["fixed"]); pred = predict(traces, "proportional", model)
    truth = states(traces["proportional"])[:, 0]; t = traces["proportional"]["step_end_s"]
    rmse = float(np.sqrt(np.mean((pred[:, 0] - truth) ** 2)))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 3.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.plot(t, truth, color=C["temp"], label="Synthetic plant")
    a1.plot(t, pred[:, 0], color="#1f1f1f", ls="--", lw=1.0, label="Surrogate (fit on 'fixed' only)")
    a1.set_ylabel("Battery temp. (°C)"); a1.legend(loc="lower right"); a1.grid(axis="y")
    a2.plot(t, pred[:, 0] - truth, color="#1f1f1f", lw=0.8); a2.axhline(0, color="#a3a3a3", lw=0.5)
    a2.set(xlabel="Time (s)", ylabel="Error (K)", xlim=(0, 1325.5)); a2.grid(axis="y")
    a1.set_title(f"SYNTHETIC data: cross-policy holdout on 'proportional', battery RMSE {rmse:.2f} K",
                 loc="left", fontsize=8)
    save(fig, "synthetic_surrogate_holdout")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        urban(sys.argv[1])
    trajectories(); holdout()
    print("Figures written to", OUT)
