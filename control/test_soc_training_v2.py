"""Characterization tests for the isolated v2 SOC sampling intervention.

The v1 training runner, PPO algorithm, plant, and lookup stay frozen.
"""
from dataset_mode import requires_lab_data  # added for public repo
import hashlib
import math
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json
import sys
import tempfile

import numpy as np

from soc_stratified_sampling import validate_strata, sample_stratified_soc, stratified_gym_env
from soc_training_v2 import FROZEN, _assert_protocol, create_protocol_record, tune_rule, verify_smoke_gate, evaluate_policy


class V2StratifiedProtocolTests(unittest.TestCase):
    def test_v2_protocol_and_untouched_ppo_configuration(self):
        self.assertEqual(FROZEN['version'], 'soc_v17_pilot_v2_stratified')
        self.assertEqual(FROZEN['train_range'], [55., 79.])
        self.assertEqual(FROZEN['train_seeds'], [11, 17, 23])
        self.assertEqual(FROZEN['reward_mode'], 'terminal')
        self.assertEqual(FROZEN['requested_training_steps_per_seed'], 40000)
        self.assertEqual(FROZEN['rollout_steps'], 1064)
        self.assertEqual(FROZEN['batch_size'], 133)
        self.assertEqual(FROZEN['learning_rate'], .0003)
        self.assertEqual(FROZEN['gamma'], 1.)
        self.assertEqual(FROZEN['gae_lambda'], 1.)
        self.assertEqual(FROZEN['ent_coef'], 0.)
        self.assertEqual(FROZEN['policy_selection_metric'], 'mean_valid_J_s')
        _assert_protocol()

    def test_strata_probabilities_cover_exact_primary_domain(self):
        strata = FROZEN['train_soc_strata']
        validate_strata(strata, (55., 79.))
        self.assertEqual([b['low'] for b in strata], [55., 75., 77.5])
        self.assertEqual([b['high'] for b in strata], [75., 77.5, 79.])
        self.assertEqual([b['probability'] for b in strata], [.25, .25, .5])

    def test_reproducible_sampling_and_expected_band_frequency(self):
        def trial(seed):
            rng = np.random.default_rng(seed)
            return [sample_stratified_soc(rng, FROZEN['train_soc_strata']) for _ in range(4000)]
        a = trial(101)
        self.assertEqual(a, trial(101))
        self.assertNotEqual(a, trial(102))
        names = [entry[1] for entry in a]
        for name, expected in [('low', .25), ('shoulder', .25), ('switch', .50)]:
            self.assertLess(abs(names.count(name)/len(names)-expected), .035)
        for soc, name in a:
            b = next(x for x in FROZEN['train_soc_strata'] if x['name'] == name)
            self.assertTrue(b['low'] <= soc < b['high'])

    def test_bad_strata_are_rejected(self):
        baseline = FROZEN['train_soc_strata']
        def modified(index, key, val):
            strata = [dict(x) for x in baseline]
            strata[index][key] = val
            return strata
        for invalid in (modified(0, 'probability', .30),
                        modified(1, 'low', 74.9),
                        modified(2, 'high', 80.0),
                        modified(2, 'probability', -0.1),
                        modified(0, 'name', 'switch')):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):validate_strata(invalid, (55.,79.))

    def test_fresh_validation_and_test_soc_not_reused_from_v1(self):
        original_val = {55.5,60.5,65.5,70.5,74.5,76.,77.,78.5}
        original_test = {56.5,62.5,67.5,72.5,75.,76.75,77.75,78.75}
        new_val = set(FROZEN['validation_soc'])
        new_test = set(FROZEN['test_soc'])
        self.assertEqual(len(new_val), 8)
        self.assertEqual(len(new_test), 8)
        self.assertFalse(new_val & new_test)
        self.assertFalse((new_val | new_test) & (original_val | original_test))
        self.assertEqual(sum(s>=77.5 for s in new_val), 3)
        self.assertEqual(sum(s>=77.5 for s in new_test), 3)
        self.assertEqual(FROZEN['test_use'], 'After selection of rule and best checkpoint from validation only')

    def test_rule_tuning_uses_only_new_validation_grid(self):
        from soc_training_v2 import evaluate_policy
        with patch('soc_training_v2.evaluate_policy', wraps=evaluate_policy) as spy:
            selected = tune_rule()
        queries = {c.args[1] for c in spy.call_args_list}
        self.assertEqual(queries, set(FROZEN['validation_soc']))
        self.assertTrue(queries.isdisjoint(FROZEN['test_soc']))
        self.assertTrue(math.isfinite(selected['mean_validation_J_s']))

    def test_protocol_hashes_include_sampling_module(self):
        record = create_protocol_record()
        self.assertIn('soc_stratified_sampling.py', record['source_sha256'])
        self.assertEqual(record['protocol']['version'], FROZEN['version'])
        self.assertFalse(record['qualifications']['physical_validation'])
        self.assertTrue(record['qualifications']['v2_design_informed_by_v1_results'])

    def test_wrapper_reset_wiring_and_seed_without_optional_gym(self):
        # Pure interface characterization using a minimal Gymnasium stand-in.
        # The laptop runs the real Gymnasium/SB3 check separately.
        class StubEnv:
            def reset(self, *, seed=None, options=None):
                self.soc = float(options['initial_soc_pct'])
                return np.ones(5), {'initial_soc_pct': self.soc}
            def step(self, action):
                return np.ones(5), -.1, True, False, {'initial_soc_pct': self.soc}
            def close(self): pass
        class StubWrapper:
            def __init__(self, env): self.env=env
            def close(self): self.env.close()
        fake_gym=SimpleNamespace(Wrapper=StubWrapper)
        with patch.dict(sys.modules, {'gymnasium': fake_gym}), patch('learning.gym_env', side_effect=lambda **kwargs: StubEnv()):
            e1 = stratified_gym_env(mode='terminal', strata=FROZEN['train_soc_strata'])
            e2 = stratified_gym_env(mode='terminal', strata=FROZEN['train_soc_strata'])
            a, b = [], []
            for i in range(20):
                for env, record in ((e1,a),(e2,b)):
                    _, info = env.reset(seed=405 if i == 0 else None)
                    _, _, done, truncated, terminal = env.step(6)
                    self.assertTrue(done)
                    self.assertFalse(truncated)
                    self.assertEqual(info['soc_sampling_stratum'], terminal['soc_sampling_stratum'])
                    self.assertEqual(info['initial_soc_pct'], terminal['initial_soc_pct'])
                    record.append((info['initial_soc_pct'], info['soc_sampling_stratum']))
            self.assertEqual(a,b)
            self.assertEqual(a[0], (e1.reset(seed=405)[1]['initial_soc_pct'],
                                    e1._last_stratum))
            self.assertGreater(len(set(a)),1)
            with self.assertRaises(ValueError): e1.reset(options={'initial_soc_pct': 60.})
            e1.close()
            e2.close()

    def test_old_v1_smoke_report_rejected_by_v2_gate(self):
        from soc_training_v17 import create_protocol_record as v1_protocol
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p/'protocol.json').write_text(json.dumps(v1_protocol()))
            (p/'smoke_result.json').write_text(json.dumps({
                'mode': 'real_sb3_smoke', 'actual_seed_count': 1,
                'training_requested_steps': 1064, 'test_set_never_accessed': True,
                'seeds': [{'actual_train_steps': 1064, 'best_validation_step': 1064}]
            }))
            with self.assertRaisesRegex(ValueError,'hashes differ'):
                verify_smoke_gate(p/'smoke_result.json')

    @requires_lab_data
    def test_existing_scoring_has_unchanged_60pct_physics(self):
        self.assertAlmostEqual(evaluate_policy(lambda o,s: 0, 60.)['J_s'],
                               2877.825568282883, places=7)
        self.assertAlmostEqual(evaluate_policy(lambda o,s: 6, 60.)['J_s'],
                               2268.6065886014167, places=7)

    def test_real_gym_wrapper_determinism_if_available(self):
        try:
            from stable_baselines3.common.env_checker import check_env
        except ImportError:
            self.skipTest('Gymnasium/SB3 not installed: run on Windows laptop')
        e1 = stratified_gym_env(mode='terminal', strata=FROZEN['train_soc_strata'])
        e2 = stratified_gym_env(mode='terminal', strata=FROZEN['train_soc_strata'])
        try:
            check_env(e1, warn=True)
            a = [e1.reset(seed=444 if i==0 else None)[1]['initial_soc_pct'] for i in range(10)]
            b = [e2.reset(seed=444 if i==0 else None)[1]['initial_soc_pct'] for i in range(10)]
            self.assertEqual(a, b)
            self.assertGreater(len(set(a)), 1)
            self.assertEqual(e1.reset(seed=444)[1]['initial_soc_pct'], b[0])
            with self.assertRaises(ValueError):e1.reset(options={'initial_soc_pct': 60.})
        finally:
            e1.close()
            e2.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
