"""V2 frozen stratified SOC pilot: train on critical SOC bands; blind new held-out comparison.

This is NOT native FMU validation, and the SOC-offset model is an unvalidated
counterfactual assumption. Existing run_v17.py and environment modules unchanged.

Usage:
    python soc_training_v2.py --offline-smoke
    python soc_training_v2.py --smoke     # requires Gymnasium + Stable-Baselines3
    python soc_training_v2.py --train     # only after the real SB3 smoke succeeds
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
from functools import lru_cache
import json
import math
import shutil
import sys
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from learning import FeedbackEnv, SCALE
from soc_stratified_sampling import validate_strata, stratified_gym_env
from study import ROOT

# FROZEN before any new PPO training or held-out evaluation. Changing this
# constant produces a new experiment version, not an update to old results.
FROZEN = {
    'version': 'soc_v17_pilot_v2_stratified',
    'scope': 'single historical trip; hypothetical additive initial-SOC offset',
    'train_range': [55.0, 79.0],
    # Only experimental intervention: categorical SOC band followed by uniform
    # within the selected band. v1 uniform [55,79) put only 6.25% at SOC>=77.5.
    'train_soc_sampling': '3_band_reset_stratified',
    'train_soc_strata': [
        {'name': 'low', 'low': 55.0, 'high': 75.0, 'probability': 0.25},
        {'name': 'shoulder', 'low': 75.0, 'high': 77.5, 'probability': 0.25},
        {'name': 'switch', 'low': 77.5, 'high': 79.0, 'probability': 0.50},
    ],
    'critical_soc_min': 77.5,
    'study_design_caveat': 'v2 hypothesis/splits chosen after seeing v1 test; not independent pre-v1 confirmation',
    'validation_soc': [56.25, 63.25, 71.25, 75.25, 76.25, 77.625, 78.125, 78.625],
    'test_soc': [57.25, 66.25, 73.25, 75.625, 76.625, 77.875, 78.375, 78.875],
    'boundary_soc': [80.0, 82.0],  # explicitly excluded from primary analysis
    'train_seeds': [11, 17, 23],
    'reward_mode': 'terminal',
    'decision_seconds': 10.0,
    'episode_seconds': 1325.5,
    'requested_training_steps_per_seed': 40000,
    'smoke_training_steps': 1064,
    'rollout_steps': 1064,
    'batch_size': 133,
    'learning_rate': 0.0003,
    'gamma': 1.0,
    'gae_lambda': 1.0,
    'ent_coef': 0.0,
    'evaluation_rollout_period': 4,
    'policy_selection_metric': 'mean_valid_J_s',  # equal-weight 8-point grid, unchanged metric
    'invalid_evaluation_J_s': 1.0e9,
    'baseline_rule_family': '3-region: full-6kW / single-stop-6kW / heater-off',
    'rule_stop_threshold_grid': [68.0, 70.0, 72.0, 74.0, 75.0, 76.0, 77.0, 77.5, 78.0],
    'rule_off_threshold_grid': [77.5, 78.0, 78.25, 78.5, 78.75, 79.0],
    'rule_stop_time_grid_s': [1100.0, 1150.0, 1200.0, 1225.0, 1250.0, 1275.0, 1300.0, 1320.0],
    'test_use': 'After selection of rule and best checkpoint from validation only',
}
SOURCE_FILES = [
    'environment.py', 'learning.py', 'study.py', 'charging_lookup.py',
    'run_v17.py', 'results/model.json', 'charging_time_to_80.csv',
    'data/off_replay_trace.csv', 'data/provenance.json',
    'soc_stratified_sampling.py',
]


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def _assert_protocol():
    a, b = FROZEN['train_range']
    validate_strata(FROZEN['train_soc_strata'], (a, b))
    val, test = FROZEN['validation_soc'], FROZEN['test_soc']
    if not (0 <= a < b < 80.0):
        raise ValueError('Primary SOC interval must remain below charging target')
    if (not val or not test or len(set(val)) != len(val) or
            len(set(test)) != len(test) or not set(val).isdisjoint(test)):
        raise ValueError('Validation and test grid must be nonempty, unique and disjoint')
    if any(x in set([55.5, 60.5, 65.5, 70.5, 74.5, 76.0, 77.0, 78.5,
                         56.5, 62.5, 67.5, 72.5, 75.0, 76.75, 77.75, 78.75]) for x in val+test):
        raise ValueError('v2 validation/test must not reuse v1 evaluation SOC points')
    if not all(a <= x < b for x in val + test):
        raise ValueError('Validation/test SOC must stay inside training distribution')
    if len(set(FROZEN['train_seeds'])) != 3:
        raise ValueError('Expected three distinct training seeds')
    if FROZEN['rollout_steps'] % FROZEN['batch_size']:
        raise ValueError('Batch must exactly divide the rollout')


def create_protocol_record():
    _assert_protocol()
    return {
        'protocol': FROZEN,
        'source_sha256': {name: _sha(ROOT/name) for name in SOURCE_FILES},
        'runner_sha256': _sha(Path(__file__)),
        'qualifications': {
            'physical_validation': False,
            'fmu_initial_soc_validated': False,
            'heldout_traffic_validation': False,
            'model_counterfactual_soc_shift': True,
            'train_test_split_type': 'interpolation across SOC values on one surrogate trajectory',
            'measured_battery_terminal_energy': False,
            'v2_design_informed_by_v1_results': True,
            'new_v2_test_SOC_not_evaluated_before_lock': True,
        },
    }


def choose_action(action) -> int:
    if isinstance(action, (bool, np.bool_)):
        raise ValueError('Boolean policy action is invalid')
    try:
        raw = np.asarray(action)
        if raw.ndim != 0 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError('Action must be a scalar integer')
        a = int(raw.item())
    except (TypeError, OverflowError) as exc:
        raise ValueError('Action must be a scalar integer') from exc
    if a not in range(7):
        raise ValueError('Action outside 0..6')
    return a


@dataclass(frozen=True)
class FixedSocRule:
    stop_threshold_soc: float
    off_threshold_soc: float
    stop_time_s: float

    def __post_init__(self):
        if not all(math.isfinite(x) for x in asdict(self).values()):
            raise ValueError('Rule parameters must be finite')
        if not (55.0 <= self.stop_threshold_soc <= self.off_threshold_soc <= 79.0):
            raise ValueError('Rule SOC thresholds must be monotone and within range')
        if not (0.0 <= self.stop_time_s <= 1325.5):
            raise ValueError('Rule stop time out of horizon')

    def action(self, obs: np.ndarray, initial_soc_pct: float) -> int:
        if initial_soc_pct >= self.off_threshold_soc:
            return 0
        if initial_soc_pct < self.stop_threshold_soc:
            return 6
        return 6 if float(obs[0]) < self.stop_time_s else 0


@lru_cache(maxsize=1)
def _evaluation_env():
    # Serial deterministic evaluations; amortize loading three 13,255-row CSV files.
    # Every call to evaluate_policy() performs a full reset, including SOC offset,
    # thermal deviations, commanded energy, and reward bookkeeping.
    return FeedbackEnv(mode='terminal')


def evaluate_policy(action_fn, initial_soc_pct: float, *, record_actions=False) -> dict:
    """Shared surrogate-domain score; use raw observations, never rounded SOC."""
    sim = _evaluation_env()
    obs, _ = sim.reset(initial_soc_pct=float(initial_soc_pct))
    actions = []
    last = None
    while True:
        action = choose_action(action_fn(obs.copy(), float(initial_soc_pct)))
        obs, reward, terminated, truncated, last = sim.step(action)
        actions.append(action * 1000)
        if terminated or truncated:
            break
    if truncated:
        raise RuntimeError('Unexpected truncation in fixed historical horizon')
    invalid = bool(last['invalid_state'])
    j = float(last['total_objective_s']) if not invalid else None
    row = {
        'initial_soc_pct': float(initial_soc_pct),
        'J_s': j,
        'charging_time_s': float(last['charge_time_s']) if not invalid else None,
        'arrival_soc_pct': float(obs[4]),
        'arrival_battery_C': float(obs[2]),
        'commanded_energy_Wh': float(last['commanded_energy_Wh']),
        'improvement_over_off_s': float(last['improvement_over_off_s']) if not invalid else None,
        'action_count': len(actions),
        'switches': sum(a != b for a, b in zip(actions, actions[1:])),
        'invalid': invalid,
        'termination_reason': last.get('termination_reason'),
    }
    if record_actions:
        row['actions_W'] = actions
    return row


def _score(row) -> float:
    return FROZEN['invalid_evaluation_J_s'] if row['invalid'] else row['J_s']


def _grid_eval(action_fn, soc_grid, *, actions=False):
    return [evaluate_policy(action_fn, soc, record_actions=actions) for soc in soc_grid]


def _average_score(rows) -> float:
    return float(sum(_score(row) for row in rows) / len(rows))


def tune_rule() -> dict:
    """Tune ONLY from fixed validation SOC. Test SOC must never be queried here."""
    _assert_protocol()
    socs = FROZEN['validation_soc']
    full = {soc: evaluate_policy(lambda o, s: 6, soc) for soc in socs}
    off = {soc: evaluate_policy(lambda o, s: 0, soc) for soc in socs}
    cache = {}
    for cutoff in FROZEN['rule_stop_time_grid_s']:
        for soc in socs:
            # Use the full 133-action horizon, then switch to off at cutoff.
            cache[(soc, cutoff)] = evaluate_policy(
                lambda o, s, t=cutoff: 6 if o[0] < t else 0, soc)
    best = None
    for low in FROZEN['rule_stop_threshold_grid']:
        for high in FROZEN['rule_off_threshold_grid']:
            if high < low:
                continue
            for cutoff in FROZEN['rule_stop_time_grid_s']:
                rows = [off[soc] if soc >= high else
                        full[soc] if soc < low else cache[(soc, cutoff)]
                        for soc in socs]
                metric = _average_score(rows)
                # Lexicographic loop order provides a frozen tie-break.
                if best is None or metric < best['mean_validation_J_s'] - 1e-10:
                    best = {'rule': asdict(FixedSocRule(low, high, cutoff)),
                            'mean_validation_J_s': metric,
                            'validation_rows': rows,
                            'tuning_grid_candidates_checked': 0}
    if best is None:
        raise RuntimeError('No valid rule candidates')
    best['tuning_grid_candidates_checked'] = sum(
        1 for lo in FROZEN['rule_stop_threshold_grid']
        for hi in FROZEN['rule_off_threshold_grid'] if hi >= lo
        for _ in FROZEN['rule_stop_time_grid_s'])
    return best


def choose_seed(records) -> int:
    """The final PPO seed is selected ONLY by frozen validation averages."""
    if not records:
        raise ValueError('Missing validation records')
    choices = [(float(r['mean_valid_J_s']), int(r['seed'])) for r in records]
    if any(not math.isfinite(j) for j, _ in choices):
        raise ValueError('Nonfinite validation score')
    return min(choices)[1]


def _new_output(path: Path):
    if path.exists() or Path(str(path) + '.zip').exists():
        raise FileExistsError('Output exists; refusing to overwrite: ' + str(path))
    path.mkdir(parents=True, exist_ok=False)
    _write_json(path/'protocol.json', create_protocol_record())
    # Freeze code snapshots for reproducibility; do not copy native traces.
    source_dir = path/'source_snapshots'
    source_dir.mkdir()
    for n in ('soc_training_v2.py', 'soc_stratified_sampling.py',
              'soc_training_v17.py', 'environment.py', 'learning.py', 'study.py', 'run_v17.py'):
        shutil.copy2(ROOT/n, source_dir/n)


def run_offline_smoke(out: Path) -> dict:
    """No SB3 dependency. Tests full-score pipeline but NOT PPO learning."""
    _new_output(out)
    reference = {
        'off_60': evaluate_policy(lambda o, s: 0, 60.0),
        'fixed_60': evaluate_policy(lambda o, s: 6, 60.0),
        'off_78_5': evaluate_policy(lambda o, s: 0, 78.5),
        'fixed_78_5': evaluate_policy(lambda o, s: 6, 78.5),
    }
    if not abs(reference['off_60']['J_s'] - 2877.825568282883) < 1e-7:
        raise RuntimeError('60% off regression')
    if not abs(reference['fixed_60']['J_s'] - 2268.6065886014167) < 1e-7:
        raise RuntimeError('60% fixed regression')
    if not reference['off_78_5']['J_s'] < reference['fixed_78_5']['J_s']:
        raise RuntimeError('Expected high-SOC preference reversal absent')
    rule = tune_rule()
    summary = {'passed': True, 'scope': 'offline scoring, no PPO training',
               'legacy_reference_objectives_s': {k: v['J_s'] for k,v in reference.items()},
               'tuned_rule': {'rule': rule['rule'],
                              'mean_validation_J_s': rule['mean_validation_J_s']},
               'test_set_never_accessed': True, 'physical_validation': False}
    _write_json(out/'offline_smoke.json', summary)
    return summary


def _sb3_action(model):
    def action_fn(raw_obs, initial_soc):
        obs = (raw_obs / SCALE).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        return choose_action(action)
    return action_fn


def _runtime():
    packages = {}
    for name in ['numpy', 'scipy', 'torch', 'gymnasium', 'stable-baselines3']:
        packages[name] = importlib.metadata.version(name)
    return {'python': sys.version, 'packages': packages}


def _zip_output(folder: Path):
    out_zip = Path(str(folder) + '.zip')
    with zipfile.ZipFile(out_zip, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p, p.relative_to(folder.parent))
    with zipfile.ZipFile(out_zip) as saved:
        if saved.testzip() is not None:
            raise RuntimeError('Output ZIP integrity failure')
    return out_zip


def _csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({key: row.get(key) for key in fields})


def verify_smoke_gate(report_path: Path | None):
    """Require a previously completed REAL SB3 smoke for this exact source/protocol."""
    if report_path is None:
        raise ValueError('Full training requires --smoke-report path to passed real SB3 smoke_result.json')
    if report_path.name != 'smoke_result.json' or not report_path.is_file():
        raise ValueError('Expected a real SB3 smoke_result.json artifact')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    protocol_path = report_path.parent / 'protocol.json'
    if not protocol_path.is_file():
        raise ValueError('Missing smoke protocol.json')
    prior = json.loads(protocol_path.read_text(encoding='utf-8'))
    current = create_protocol_record()
    if prior != current:
        raise ValueError('Smoke protocol/source hashes differ; rerun real SB3 smoke first')
    if (report.get('mode') != 'real_sb3_smoke' or
            report.get('actual_seed_count') != 1 or
            report.get('training_requested_steps') != FROZEN['smoke_training_steps'] or
            report.get('test_set_never_accessed') is not True or
            len(report.get('seeds', [])) != 1 or
            report['seeds'][0].get('actual_train_steps', 0) < FROZEN['smoke_training_steps'] or
            report['seeds'][0].get('best_validation_step') is None):
        raise ValueError('Real SB3 smoke result incomplete or inconsistent')
    expected_actor = report_path.parent / f"terminal_seed{FROZEN['train_seeds'][0]}" / 'best_actor.zip'
    if not expected_actor.is_file():
        raise ValueError('Real SB3 smoke best_actor.zip is missing')
    return {'smoke_report_path': str(report_path.resolve()),
            'smoke_best_actor_sha256': _sha(expected_actor)}


def run_training(out: Path, *, smoke=False, smoke_report=None) -> dict:
    """Real SB3 train. Smoke: one 1064-step seed, validation only, no test."""
    gate = None if smoke else verify_smoke_gate(smoke_report)
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.callbacks import BaseCallback
    # v2 creates its own sampling wrapper; learning.gym_env remains unchanged.
    import torch

    if FROZEN['reward_mode'] != 'terminal':
        raise RuntimeError('Only the frozen terminal reward protocol is approved')
    _new_output(out)
    _write_json(out/'runtime.json', _runtime())
    if gate is not None:
        _write_json(out/'required_smoke_provenance.json', gate)
    torch.set_num_threads(1)
    check = stratified_gym_env(mode='terminal', strata=FROZEN['train_soc_strata'])
    check_env(check, warn=True)
    check.close()

    rule = tune_rule()  # validation only; fixed before any PPO evaluation
    _write_json(out/'tuned_soc_rule.json', rule)
    nsteps = FROZEN['smoke_training_steps'] if smoke else FROZEN['requested_training_steps_per_seed']
    seeds = FROZEN['train_seeds'][:1] if smoke else FROZEN['train_seeds']
    summary = {'mode': 'real_sb3_smoke' if smoke else 'full_frozen_soc_study',
               'training_requested_steps': nsteps,
               'actual_seed_count': len(seeds),
               'validation_soc': FROZEN['validation_soc'],
               'test_set_never_accessed': True,
               'physical_validation': False, 'seeds': []}

    for seed in seeds:
        dest = out/f'terminal_seed{seed}'
        dest.mkdir()
        env = Monitor(stratified_gym_env(mode='terminal', strata=FROZEN['train_soc_strata']),
                      filename=str(dest/'train'),
                      info_keywords=('initial_soc_pct', 'soc_sampling_stratum',
                                     'total_objective_s', 'invalid_state'))

        class FrozenValidationCallback(BaseCallback):
            def __init__(self):
                super().__init__()
                self.rollouts = 0
                self.history = []
                self.best_J = float('inf')
                self.best_step = None

            def _on_step(self):
                return True

            def assess(self):
                t = int(self.num_timesteps)
                if self.history and self.history[-1]['train_steps'] == t:
                    return
                rows = _grid_eval(_sb3_action(self.model), FROZEN['validation_soc'])
                metric = _average_score(rows)
                entry = {'train_steps': t, 'mean_valid_J_s': metric,
                         'invalid_count': sum(row['invalid'] for row in rows)}
                self.history.append(entry)
                _write_json(dest/'validation_history.json', self.history)
                if entry['invalid_count'] == 0 and metric < self.best_J - 1e-10:
                    self.best_J = metric
                    self.best_step = t
                    self.model.save(str(dest/'best_actor'))
                    _write_json(dest/'best_validation_evaluation.json', rows)
                print(f'VALIDATION seed={seed} steps={t} mean_J={metric:.6f}', flush=True)

            def _on_rollout_end(self):
                self.rollouts += 1
                if self.rollouts % FROZEN['evaluation_rollout_period'] == 0:
                    self.assess()

            def _on_training_end(self):
                self.assess()

        callback = FrozenValidationCallback()
        model = PPO('MlpPolicy', env, seed=seed, device='cpu', gamma=FROZEN['gamma'],
                    gae_lambda=FROZEN['gae_lambda'], n_steps=FROZEN['rollout_steps'],
                    batch_size=FROZEN['batch_size'], learning_rate=FROZEN['learning_rate'],
                    ent_coef=FROZEN['ent_coef'], verbose=0)
        model.learn(total_timesteps=nsteps, callback=callback, progress_bar=False)
        model.save(str(dest/'final_actor'))
        if callback.best_step is None:
            raise RuntimeError('No valid validation checkpoint was selected')
        summary['seeds'].append({'seed': seed, 'actual_train_steps': int(model.num_timesteps),
                                 'best_validation_step': callback.best_step,
                                 'mean_valid_J_s': callback.best_J,
                                 'best_checkpoint_path': str(dest/'best_actor.zip')})
        _write_json(out/'training_summary.json', summary)
        env.close()

    if smoke:
        # Important: smoke does not evaluate frozen test cases.
        _write_json(out/'smoke_result.json', summary)
        _zip_output(out)
        return summary

    # Lock validation-selected PPO seed and baseline before looking at test SOC.
    selected = choose_seed(summary['seeds'])
    locked = {'selected_seed': selected,
              'checkpoint_selected_by': FROZEN['policy_selection_metric'],
              'selected_rule': rule['rule'],
              'test_data_used_for_selection': False,
              'seed_validation_scores': summary['seeds']}
    _write_json(out/'locked_selection_before_test.json', locked)
    # Only here are held-out SOC values evaluated.
    test = FROZEN['test_soc']
    fitted_rule = FixedSocRule(**rule['rule'])
    policies = {'heater_off': lambda o, s: 0,
                'fixed_6kw': lambda o, s: 6,
                'tuned_soc_stop_rule': fitted_rule.action}
    from stable_baselines3 import PPO as SavedPPO
    for seed in seeds:
        model = SavedPPO.load(str(out/f'terminal_seed{seed}'/'best_actor.zip'), device='cpu')
        policies[f'ppo_seed{seed}_valid_selected'] = _sb3_action(model)
    rows = []
    action_records = []
    for label, fn in policies.items():
        for scored in _grid_eval(fn, test, actions=True):
            acts = scored.pop('actions_W')
            rows.append({'policy': label, **scored})
            action_records.extend({'policy': label, 'initial_soc_pct': scored['initial_soc_pct'],
                                   'decision_index': j, 'action_W': a}
                                  for j, a in enumerate(acts))
    _csv(out/'heldout_test_results.csv', rows,
         ['policy','initial_soc_pct','J_s','charging_time_s','arrival_soc_pct',
          'arrival_battery_C','commanded_energy_Wh','improvement_over_off_s',
          'action_count','switches','invalid','termination_reason'])
    _csv(out/'heldout_test_action_schedules.csv', action_records,
         ['policy','initial_soc_pct','decision_index','action_W'])
    selected_label = f'ppo_seed{selected}_valid_selected'
    def mean_for(label):
        return _average_score([r for r in rows if r['policy'] == label])
    # Secondary, predeclared near-switch subset. No alternative checkpoint
    # selection is permitted on this subset or on held-out test records.
    critical = [soc for soc in test if soc >= FROZEN['critical_soc_min']]
    comparison = {'selected_ppo_seed': selected,
                  'critical_test_soc': critical,
                  'mean_critical_test_J_s': {
                      label: _average_score([r for r in rows if r['policy'] == label
                                            and r['initial_soc_pct'] in critical])
                      for label in policies},
                  'mean_test_J_s': {label: mean_for(label) for label in policies},
                  'paired_selected_minus_rule_J_s': [
                      next(r['J_s'] for r in rows if r['policy']==selected_label and r['initial_soc_pct']==soc) -
                      next(r['J_s'] for r in rows if r['policy']=='tuned_soc_stop_rule' and r['initial_soc_pct']==soc)
                      for soc in test],
                  'physical_validation': False}
    _write_json(out/'heldout_summary.json', comparison)
    summary['test_set_never_accessed'] = False
    summary['heldout_test_scored_only_after_selection_locked'] = True
    _write_json(out/'training_summary.json', summary)
    _zip_output(out)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--offline-smoke', action='store_true')
    action.add_argument('--smoke', action='store_true')
    action.add_argument('--train', action='store_true')
    parser.add_argument('--output', type=Path, help='New, nonexistent directory for artifacts')
    parser.add_argument('--smoke-report', type=Path, help='Required for --train: prior passed real SB3 smoke_result.json')
    args = parser.parse_args(argv)
    _assert_protocol()
    kind = 'offline' if args.offline_smoke else 'sb3_smoke' if args.smoke else 'training'
    out = args.output if args.output else ROOT/'soc_runs'/(kind+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    if args.offline_smoke:
        result = run_offline_smoke(out)
        _zip_output(out)
    else:
        result = run_training(out, smoke=args.smoke, smoke_report=args.smoke_report)
    print(json.dumps({'output': str(out), 'result': result}, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
