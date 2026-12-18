# EV battery preheating before DC fast charging

Simulation workflow for comparing battery preheating controllers on an electric vehicle that drives through urban traffic to a 350 kW-class charger. The objective is total stop-relevant time,

    J = t_drive + t_charge(T_bat,arrival, SOC_arrival)

where `t_charge` is the time to charge from arrival SOC to 80% at the arrival battery temperature. The heater is a PTC unit commanded between 0 and 6 kW. Heating shortens charging but costs SOC, so the best policy depends on how full the battery is on arrival.

This repository holds the code from my undergraduate thesis at Seoul National University (Advanced Energy Systems Laboratory, Prof. Han Ho Song), *Simulation-Based Comparison of PPO and SOC-Aware Control for Electric Vehicle Battery Preheating* (2026). The vehicle and battery model and the charging-time tables belong to the laboratory and are not included; see [Data](#data).

![SUMO urban episode](figures/urban_episode_speed.png)

## How the parts fit together

```mermaid
flowchart LR
    A[SUMO 16x16 signalised grid<br/>sumo/urban_phase1.py] -->|speed profile, 0.1 s| B[Offline FMI 2.0 replay<br/>fmu_replay/]
    B -->|native traces: off, 6 kW, proportional| C[Reduced-order thermal and SOC surrogate<br/>control/study.py]
    C --> D[Episode environment, 10 s decisions<br/>control/environment.py]
    E[Charging-time lookup, bilinear<br/>control/charging_lookup.py] --> D
    D --> F[PPO, SB3]
    D --> G[SOC-aware stop rule]
    D --> H[Fixed-target PI]
    B -.->|native consistency checks| G
```

1. **Traffic.** SUMO generates a 22 min urban trip for one ego vehicle with background demand from `randomTrips`. The exported speed trace is the drive cycle.
2. **Vehicle and battery.** The speed trace is replayed into the laboratory's GT-SUITE vehicle and battery FMU through FMI 2.0 co-simulation in 0.1 s steps, with a heater command and zero grade. This is offline replay of a recorded profile; SUMO and the FMU are not coupled live.
3. **Surrogate.** Each FMU run of the full route takes minutes, too slow for reinforcement learning. A two-node linear thermal model and a linear SOC-per-heater-energy coefficient are fitted to native traces by non-negative least squares, with cross-policy holdouts (fit on one heater policy, test on another).
4. **Controllers.** PPO is trained on the surrogate only, never on the native FMU. It is compared with heater off, constant 6 kW, a validation-tuned SOC-aware stop rule and a fixed-target PI controller, all scored with the same lookup.

## Repository structure

| Path | Contents |
|---|---|
| `sumo/` | `urban_phase1.py` urban episode generator (fixed ego route, planned destination stop, seeded demand); `export_sumo_speed.py` and `simple.*` short demo; `urban/` scenario inputs |
| `fmu_replay/` | `sumo_profile_replay.py` FMI 2.0 replay runner; `toy_vehicle.py` toy FMU for testing without GT-SUITE |
| `control/` | Surrogate (`study.py`), environment (`environment.py`, `learning.py`), charging lookup, PPO runners (`soc_training_v17.py` uniform SOC, `soc_training_v2.py` stratified SOC), PI benchmark, tests |
| `scripts/` | `make_synthetic_data.py`, `make_figures.py` |
| `docs/` | Source hashes of the original files and a list of changes made for this repository |

## Running the examples

Python 3.10 or later. SUMO 1.28 or 1.29 for the traffic step (`pip install eclipse-sumo` works on Linux and Windows).

```bash
pip install -r requirements.txt

# Synthetic stand-in data, surrogate fit, tests
python scripts/make_synthetic_data.py
cd control
python study.py                       # fits the surrogate, writes results/model.json and report.json
python -m unittest discover           # 83 tests; 14 pinned to the lab dataset are skipped on synthetic data
python soc_training_v2.py --smoke     # one-seed PPO smoke run, about 20 s on a laptop CPU
cd ..

# Traffic episode (about 1 min)
cd sumo/urban
netgenerate --grid --grid.number 16 --grid.length 300 --default.speed 13.89 -j traffic_light -o urban.net.xml
cd ..
python urban_phase1.py --urban urban --check-only
python urban_phase1.py --urban urban --run --split train --multipliers 1

# FMU replay runner against the toy FMU
cd ../fmu_replay && python -m unittest test_replay_runner
```

Full PPO training (`python soc_training_v2.py --train --smoke-report <path>`) runs three seeds of about 40,000 steps each and refuses to start without a matching smoke report.

## Results (thesis, laboratory data)

These numbers come from the thesis runs on the native-trace surrogate. They cannot be reproduced from this repository without the laboratory data.

S2 study, eight held-out initial SOC values (57.25 to 78.875%), mean J:

| Controller | Mean J (s) | Mean commanded heater energy (Wh) |
|---|---:|---:|
| Heater off | 2051.96 | 0 |
| Constant 6 kW | 1846.11 | 2209.0 |
| Selected PPO (seed 23) | 1846.11 | 2209.0 |
| SOC-aware stop rule | 1837.91 | 1577.2 |

- PPO did not outperform the rule. The selected policy chose 6 kW at all 133 decisions for every test SOC, so it matched constant heating exactly. The rule was 8.21 s better on average, with 81% of that gap from the two highest-SOC cases, where the rule does not heat at all.
- The rule (full heat below 72% SOC, heat until 1225 s between 72% and 78.25%, no heat at 78.25% and above) came within 0.43 s of the best single-cutoff schedule on the same grid. That difference is below the 0.1 min resolution of the charging table and is not a physical advantage.
- An earlier study with uniform SOC sampling (S1) gave the same conclusion on its own test grid (PPO 1.13 s worse than the rule).

## Verification

| Check | Result |
|---|---|
| Unit and regression tests, `control/` (synthetic data, Python 3.13, SB3 2.9.2, Gymnasium 1.4) | 69 passed, 14 skipped (lab-pinned) |
| Same `control/` tests on the laboratory dataset (run read-only during the audit, same Linux environment) | 61 of 61 passed; lookup regression tests 22 of 22 |
| Charging lookup against SciPy `RegularGridInterpolator`, 10,000 random queries per table | max difference 6e-14 min |
| `urban_phase1.py` mocked-TraCI tests | 22 passed |
| Native SUMO rerun of the thesis training episode (Linux, SUMO 1.29) | `speed_profile.csv` SHA-256 identical to the November 2026 Windows run (7ffa538c...) |
| FMI 2.0 replay runner on a toy FMU | 7 tests passed, including the full instantiate, step, terminate and free cycle |
| Surrogate holdout, laboratory data | battery temperature RMSE about 0.16 K (fit on 6 kW, test on proportional) and 0.25 K (reverse) |

![Synthetic trajectories](figures/synthetic_trajectories.png)

![Synthetic surrogate holdout](figures/synthetic_surrogate_holdout.png)

Both figures above use synthetic data and show what the pipeline produces, not thesis results.

## Assumptions and limitations

- One urban route and one native reference drive. Other initial SOC values are produced by shifting SOC by a constant offset; the FMU is not re-initialised. Temperatures and ambient (about -10 C) are the same in every episode.
- The surrogate is linear and was fitted to three open-loop heater policies. A native pulse test with the heater switched off mid-drive showed large post-shutoff thermal errors, so late-cutoff dynamics are not validated.
- The three full-route GT-SUITE runs printed 132 to 141 numerical warning headers each (non-convergence in auxiliary subsystems). The FMU does not declare units; the coolant output's physical location is not documented.
- The charging tables cover 350 kW-class charging to 80% and 100% only, tabulated at 0.1 min. Results at other charger powers are not claimed.
- 6 kW is the experimental action limit, not a verified heater rating. Road grade is zero.
- No physical vehicle or cell test was performed.

### Known limitation

`fmu_replay/sumo_profile_replay.py` accepts both export formats: the first (trip ends at route exit, `arrival_observed_at_s`, one step after the last sample) and the planned-stop format (`endpoint_observed_at_s`, the time of the last sample). The full-route thesis runs used a separate adapter that is not in this repository.

## Data

`control/data/` and the two `charging_time_to_*.csv` files are generated by `scripts/make_synthetic_data.py`. They have the same columns, 0.1 s time grid, units and table axes as the laboratory files, but the values come from a simple two-node model with deliberate structural mismatch to the surrogate. They are not GT-SUITE output and not charger measurements. `control/data/provenance.json` carries `"synthetic": true`, and the test suite reads it to skip the 14 tests that pin laboratory values.

Not included: the GT-SUITE FMU and model, native traces, charging-time tables and their guide, trained PPO checkpoints.

## Dependencies

NumPy, SciPy, pandas, Matplotlib; Stable-Baselines3 2.x, Gymnasium 1.x and PyTorch for PPO; SUMO with TraCI and sumolib for traffic; FMPy for FMU replay (pythonfmu only for the toy FMU test). GT-SUITE and its licence are needed to run the replay on the real model.

## References

- J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
- P. A. Lopez et al., "Microscopic Traffic Simulation using SUMO," IEEE ITSC, 2018.
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," JMLR 22(268), 2021.
- Modelica Association, *Functional Mock-up Interface for Model Exchange and Co-Simulation*, version 2.0.

## Licence

Copyright (c) 2026 Ian Musembi. All rights reserved pending agreement with the laboratory on terms. You may read and run the code to evaluate it.
