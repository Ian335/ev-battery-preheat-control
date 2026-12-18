"""Independent, retrospective PI battery-temperature tracking benchmark.

Only a new comparator; historical surrogate, reward, PPO and evaluation code unchanged.
All scores remain counterfactual single-route surrogate predictions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

from soc_training_v17 import FixedSocRule, evaluate_policy

ROOT = Path(__file__).resolve().parent
HERE = Path(__file__).resolve()
FIXED_PROTOCOL = {
    'version': 'pi_feedback_v1_20261130',
    'study_type': 'exploratory retrospective fixed-temperature PI benchmark; not independently validated',
    'controller': 'battery-temperature PI, integer-kW actuator, saturating conditional antiwindup',
    'reward': 'unchanged terminal negative charging time; PI does not use reinforcement learning',
    'surrogate': 'unchanged historical 1325.5s baseline; fixed SOC-offset assumption',
    'kp_grid': [0.25, 0.5, 1.0],  # kW/deg C
    'ki_grid': [0.0001, 0.0005, 0.001],  # kW/(deg C*s)
    'target_grid_C': [5.0, 10.0, 15.0],
    'validation_soc': [56.25, 63.25, 71.25, 75.25, 76.25, 77.625, 78.125, 78.625],
    # New evaluation grid not used in v1/v2 checkpoint selection. Exploratory, because chosen after v2 results.
    'evaluation_soc': [58.25, 64.75, 71.75, 74.75, 76.375, 77.375, 78.05, 78.95],
    'previous_evaluation_soc': [55.5, 60.5, 65.5, 70.5, 74.5, 76., 77., 78.5,
                                56.5, 62.5, 67.5, 72.5, 75., 76.75, 77.75, 78.75,
                                57.25, 66.25, 73.25, 75.625, 76.625, 77.875, 78.375, 78.875],
    'existing_v2_rule': {'stop_threshold_soc':72.,'off_threshold_soc':78.25,'stop_time_s':1225.},
    'selection': 'minimum equal-SOC mean J on validation; lexicographic candidate tie break',
    'invalid_score_s': 1e9,
}

@dataclass
class PIController:
    kp: float
    ki: float
    target_C: float

    def __post_init__(self):
        if not all(math.isfinite(float(x)) for x in (self.kp,self.ki,self.target_C)):
            raise ValueError('Finite parameters required')
        if self.kp<=0 or self.ki<=0 or not -5<=self.target_C<=25:
            raise ValueError('Positive PI gains and in-domain battery target required')
        self.reset()

    def reset(self):
        self.integral=0.0  # degrees-C-seconds
        self.previous_t=None

    def act(self, obs):
        # Observation is the unnormalized 5-vector from HistoricalEnv.
        t=float(obs[0]);tb=float(obs[2]);e=self.target_C-tb
        if not (math.isfinite(t) and math.isfinite(tb)):
            raise ValueError('Nonfinite PI input')
        if self.previous_t is not None and t<=self.previous_t:
            raise ValueError('Nonincreasing observation time; reset the controller')
        dt=0.0 if self.previous_t is None else t-self.previous_t
        candidate=self.integral+e*dt
        raw_candidate=self.kp*e+self.ki*candidate
        # Conditional integration: prevent positive accumulation above saturation
        # and negative accumulation below saturation. This does not penalize switching.
        if not ((raw_candidate>6.0 and e>0) or (raw_candidate<0.0 and e<0)):
            self.integral=candidate
        raw=self.kp*e+self.ki*self.integral
        u=min(6.0,max(0.0,raw))
        self.previous_t=t
        return int(math.floor(u+0.5))  # nearest integer kW, ties upward


def evaluate_pi(kp,ki,target,soc,*,record_actions=False):
    pi=PIController(kp,ki,target)
    pi.reset()
    return evaluate_policy(lambda obs, _:pi.act(obs),float(soc),record_actions=record_actions)


def _score(row):
    return FIXED_PROTOCOL['invalid_score_s'] if row['invalid'] else float(row['J_s'])


def choose_best_pi():
    best=None;summary=[]
    for target in FIXED_PROTOCOL['target_grid_C']:
        for kp in FIXED_PROTOCOL['kp_grid']:
            for ki in FIXED_PROTOCOL['ki_grid']:
                rows=[evaluate_pi(kp,ki,target,soc) for soc in FIXED_PROTOCOL['validation_soc']]
                score=float(sum(_score(r) for r in rows)/len(rows))
                candidate={'target_C':target,'kp':kp,'ki':ki,'mean_validation_J_s':score}
                summary.append(candidate)
                if best is None or score<best['mean_validation_J_s']-1e-10:
                    best=candidate
    return {'best':best,'candidate_count':len(summary),
            'validation_soc':FIXED_PROTOCOL['validation_soc'], 'all_candidates':summary}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_benchmark(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Refuse to overwrite results: '+str(output))
    output.mkdir(parents=True)
    try:
        selection=choose_best_pi()  # no evaluation-grid access before this completes
        best=selection['best']
        rule=FixedSocRule(**FIXED_PROTOCOL['existing_v2_rule'])
        results=[]
        for soc in FIXED_PROTOCOL['evaluation_soc']:
            candidates={
                'heater_off':lambda o,s:0,
                'fixed_6kW':lambda o,s:6,
                'locked_v2_soc_rule':rule.action,
            }
            for name,fn in candidates.items():
                r=evaluate_policy(fn,soc,record_actions=True)
                results.append({'controller':name,**r})
            r=evaluate_pi(best['kp'],best['ki'],best['target_C'],soc,record_actions=True)
            results.append({'controller':'selected_fixed_target_PI',**r})
        aggregates={name: {'mean_J_s':float(sum(_score(r) for r in results if r['controller']==name)/len(FIXED_PROTOCOL['evaluation_soc'])),
                           'mean_commanded_energy_Wh':float(sum(r['commanded_energy_Wh'] for r in results if r['controller']==name)/len(FIXED_PROTOCOL['evaluation_soc'])),
                           'mean_switches':float(sum(r['switches'] for r in results if r['controller']==name)/len(FIXED_PROTOCOL['evaluation_soc']))}
                    for name in ('heater_off','fixed_6kW','locked_v2_soc_rule','selected_fixed_target_PI')}
        record={'protocol':FIXED_PROTOCOL,'original_source_sha256':{name:_sha(ROOT/name) for name in ('environment.py','learning.py','study.py','charging_lookup.py','results/model.json','charging_time_to_80.csv')},
                'benchmark_source_sha256':_sha(HERE),'locked_selection':selection,'aggregates':aggregates,
                'evaluation_rows':results,
                'limits':['This is model-only, not native FMU testing.',
                          'PI tuning and policy comparisons are retrospective exploratory experiments.',
                          'The original native pulse failed the predeclared model-consistency criteria.',
                          'Do not claim these SOC values were FMU-initialized or physically validated.']}
        path=output/'benchmark_results.json';path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (output/'selected_pi.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf-8')
        return record
    except Exception:
        # Preserve any result directory for debugging; do not erase evidence.
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,help='New nonexistent directory; will not overwrite')
    args=parser.parse_args()
    report=run_benchmark(args.output)
    print(json.dumps({'selected_PI':report['locked_selection']['best'], 'aggregates':report['aggregates'], 'output':args.output},indent=2))
