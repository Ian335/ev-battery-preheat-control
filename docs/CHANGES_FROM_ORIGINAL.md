# Changes from the thesis working copies

Original files and their SHA-256 values are listed in `ORIGINAL_SOURCE_SHA256.txt`. Numerical methods, algorithms and engineering logic are unchanged. Changes:

| File | Change | Reason |
|---|---|---|
| `fmu_replay/sumo_profile_replay.py` | Added `--work-root` (default is the original `~/Documents/GT-Experiments`); metadata check accepts the planned-stop format (`endpoint_observed_at_s`) as well as the original `arrival_observed_at_s` | Removes a machine-specific output path; lets the runner read exports from the later exporter |
| `control/test_charging_lookup.py`, `test_pi_benchmark.py`, `test_soc_randomization.py`, `test_soc_training_v17.py`, `test_soc_training_v2.py` | 14 tests marked `@requires_lab_data`; one import line added | These tests pin numbers, hashes or archived runs from the laboratory dataset |
| `control/crosscheck_scipy.py` | CLI value checks run only on lab tables | Expected minutes are laboratory values |
| `control/dataset_mode.py` | New | Reads `data/provenance.json` to tell tests which dataset is present |
| `fmu_replay/toy_vehicle.py`, `fmu_replay/test_replay_runner.py` | New | Exercise the FMI 2.0 runner without GT-SUITE |
| `scripts/make_synthetic_data.py`, `scripts/make_figures.py` | New | Synthetic stand-in data and README figures |

Output comparison after the changes:
- On the laboratory data, the unchanged `control/` suite passed 61 of 61 before any edits.
- The native SUMO episode generated from this repository's `urban_phase1.py` (unchanged) has the same SHA-256 as the thesis training episode.
