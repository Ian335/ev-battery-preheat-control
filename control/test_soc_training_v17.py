"""Independent, focused tests for the frozen SOC training/evaluation protocol.

No training data or test grid is used for parameter tuning in these tests.
"""
from dataset_mode import requires_lab_data  # added for public repo
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from learning import evaluate
from soc_training_v17 import (
    FROZEN, FixedSocRule, evaluate_policy, tune_rule, choose_seed,
    create_protocol_record, run_offline_smoke, choose_action, verify_smoke_gate
)


class FrozenProtocolTests(unittest.TestCase):
    def test_splits_are_predeclared_disjoint_and_in_domain(self):
        self.assertEqual(FROZEN['train_range'], [55.0, 79.0])
        val = FROZEN['validation_soc']
        test = FROZEN['test_soc']
        self.assertTrue(set(val).isdisjoint(test))
        self.assertTrue(all(55.0 <= s < 79.0 for s in val + test))
        self.assertEqual(FROZEN['train_seeds'], [11, 17, 23])
        self.assertEqual(FROZEN['reward_mode'], 'terminal')
        self.assertEqual(FROZEN['decision_seconds'], 10.0)
        self.assertEqual(FROZEN['policy_selection_metric'], 'mean_valid_J_s')

    @requires_lab_data
    def test_unmodified_60pct_reference_still_matches(self):
        for a, expected in [(0, 2877.825568282883), (6, 2268.6065886014167)]:
            self.assertAlmostEqual(evaluate_policy(lambda o, s, a=a: a, 60)['J_s'], expected, places=7)

    def test_evaluator_matches_existing_evaluate_and_shifts_off_baseline(self):
        for soc in (55, 60, 75, 78.5):
            for a in (0, 6):
                old = evaluate(lambda obs, a=a: a, initial_soc_pct=soc)['final']
                new = evaluate_policy(lambda o, s, a=a: a, soc)
                self.assertAlmostEqual(old['total_objective_s'], new['J_s'], places=8)
                self.assertAlmostEqual(old['commanded_energy_Wh'], new['commanded_energy_Wh'], places=8)
                self.assertAlmostEqual(old['improvement_over_off_s'], new['improvement_over_off_s'], places=8)
                self.assertEqual(new['action_count'], 133)

    def test_rule_has_monotone_three_region_behavior_and_correct_time_boundary(self):
        rule = FixedSocRule(74., 78.5, 1200.)
        self.assertEqual(rule.action(np.array([1210., 0, 0, 0, 75.]), 70.), 6)
        self.assertEqual(rule.action(np.array([1190., 0, 0, 0, 75.]), 75.), 6)
        self.assertEqual(rule.action(np.array([1200., 0, 0, 0, 75.]), 75.), 0)
        self.assertEqual(rule.action(np.array([0., 0, 0, 0, 78.5]), 78.5), 0)
        self.assertEqual(rule.action(np.array([0., 0, 0, 0, 78.]), 73.), 6)
        self.assertGreaterEqual(rule.off_threshold_soc, rule.stop_threshold_soc)
        with self.assertRaises(ValueError):FixedSocRule(79., 78., 1200.)

    def test_tuning_never_looks_at_test_soc_and_repeats(self):
        with patch('soc_training_v17.evaluate_policy', wraps=evaluate_policy) as spy:
            a = tune_rule()
            self.assertTrue(spy.call_count > 0)
            used = {float(c.args[1]) for c in spy.call_args_list}
            self.assertEqual(used, set(FROZEN['validation_soc']))
            self.assertTrue(used.isdisjoint(FROZEN['test_soc']))
        b = tune_rule()
        self.assertEqual(a, b)
        self.assertTrue(np.isfinite(a['mean_validation_J_s']))

    def test_best_seed_selection_uses_only_validation_records(self):
        records = [
            {'seed': 11, 'mean_valid_J_s': 1900., 'test_J_s': 2000.},
            {'seed': 17, 'mean_valid_J_s': 1850., 'test_J_s': 2500.},
            {'seed': 23, 'mean_valid_J_s': 1850., 'test_J_s': 1500.},
        ]
        self.assertEqual(choose_seed(records), 17)  # fixed tie-break by seed

    @requires_lab_data
    def test_offline_smoke_is_read_only_on_existing_project_and_no_test_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'smoke'
            report = run_offline_smoke(dest)
            self.assertTrue((dest/'protocol.json').exists())
            self.assertTrue((dest/'offline_smoke.json').exists())
            self.assertFalse((dest/'heldout_test_results.csv').exists())
            self.assertTrue(report['passed'])
            self.assertNotIn('test_soc_results', report)
            self.assertEqual(json.loads((dest/'protocol.json').read_text())['protocol']['test_soc'], FROZEN['test_soc'])
            with self.assertRaises(FileExistsError):run_offline_smoke(dest)

    def test_full_training_requires_hash_matching_real_smoke(self):
        with self.assertRaisesRegex(ValueError, 'requires --smoke-report'):
            verify_smoke_gate(None)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            report = root / 'smoke_result.json'
            report.write_text(json.dumps({'mode':'offline_scoring_smoke',
                                          'actual_seed_count':1,
                                          'training_requested_steps':1064,
                                          'test_set_never_accessed':True,
                                          'seeds':[{'actual_train_steps':1064,'best_validation_step':1064}]}))
            (root/'protocol.json').write_text(json.dumps(create_protocol_record()))
            with self.assertRaisesRegex(ValueError,'incomplete or inconsistent'):
                verify_smoke_gate(report)
            # A modified source hash must invalidate even a plausible real record.
            fake = create_protocol_record()
            fake['runner_sha256'] = '0'*64
            (root/'protocol.json').write_text(json.dumps(fake))
            with self.assertRaisesRegex(ValueError,'hashes differ'):
                verify_smoke_gate(report)

    def test_protocol_includes_audit_and_no_fmu_claim(self):
        record = create_protocol_record()
        self.assertFalse(record['qualifications']['physical_validation'])
        self.assertFalse(record['qualifications']['fmu_initial_soc_validated'])
        self.assertEqual(len(record['source_sha256']), 9)  # locked code + numerical assets

    def test_real_sb3_gym_checker_without_training_if_available(self):
        try:
            from stable_baselines3.common.env_checker import check_env
            from learning import gym_env
        except ImportError:
            self.skipTest('SB3/Gymnasium unavailable; use --smoke on the laptop')
        env = gym_env(mode='terminal', initial_soc_range=(55., 79.))
        try:
            check_env(env, warn=True)
        finally:
            env.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
