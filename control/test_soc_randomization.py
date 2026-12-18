"""Independent algebraic/boundary checks for exploratory SOC-offset episodes.

These are not evidence of FMU initialization or physical SOC transfer.
"""
from dataset_mode import requires_lab_data  # added for public repo
import unittest
import json
import sys
import types
from unittest.mock import patch
import numpy as np
from charging_lookup import ChargingLookup
from environment import HistoricalEnv
from learning import FeedbackEnv, evaluate


class SocRandomizationTests(unittest.TestCase):
    @requires_lab_data
    def test_legacy_60pct_reference_objectives_unchanged(self):
        off = evaluate(lambda _: 0, mode='terminal')
        fixed = evaluate(lambda _: 6, mode='terminal')
        self.assertAlmostEqual(off['final']['total_objective_s'], 2877.825568282883, places=8)
        self.assertAlmostEqual(fixed['final']['total_objective_s'], 2268.6065886014167, places=8)
        self.assertEqual(len(off['actions_W']), 133)
        self.assertEqual(len(fixed['actions_W']), 133)
        self.assertAlmostEqual(fixed['final']['commanded_energy_Wh'], 2209., places=8)

    @requires_lab_data
    def test_archived_60pct_baselines_match_all_133_states(self):
        from study import ROOT
        archived = json.loads((ROOT/'runs/20261123_024731_222803/baselines.json').read_text())
        for action in range(7):
            name = f'constant_{action*1000}W'
            actual = evaluate(lambda _: action, 'terminal')
            expected = archived[name]
            self.assertEqual(actual['actions_W'], expected['actions_W'])
            self.assertEqual(actual['states'], expected['states'])
            for key in ('total_objective_s','charge_time_s','improvement_over_off_s',
                        'commanded_energy_Wh','original_return','feedback_return',
                        'reward_identity_error'):
                self.assertEqual(actual['final'][key], expected['final'][key])

    def test_gym_adapter_seed_and_override_using_minimal_contract_stub(self):
        # Tests adapter wiring, not real Gymnasium compatibility.
        class Env:
            def reset(self, *, seed=None):
                if seed is not None or not hasattr(self, 'np_random'):
                    self.np_random = np.random.default_rng(seed)
        class Space:
            def __init__(self,*args,**kwargs): pass
        fake_gym = types.SimpleNamespace(Env=Env,
                       spaces=types.SimpleNamespace(Box=Space,Discrete=Space))
        with patch.dict(sys.modules,{'gymnasium':fake_gym}):
            from learning import gym_env
            x = gym_env('shaped',initial_soc_range=(55.,79.))
            y = gym_env('shaped',initial_soc_range=(55.,79.))
            for i in range(10):
                a, ia = x.reset(seed=12 if i==0 else None)
                b, ib = y.reset(seed=12 if i==0 else None)
                np.testing.assert_array_equal(a,b)
                self.assertEqual(ia['initial_soc_pct'], ib['initial_soc_pct'])
            a, ia = x.reset(options={'initial_soc_pct':75.})
            self.assertEqual(ia['initial_soc_pct'],75.)
            self.assertAlmostEqual(float(a[-1]),0.7500000130767652,places=7)
            with self.assertRaises(ValueError):x.reset(options={'unsupported':1})

    def test_fixed_soc_offset_only_changes_soc(self):
        a, b = HistoricalEnv(), HistoricalEnv(initial_soc_pct=75.)
        oa, _ = a.reset()
        ob, info = b.reset()
        np.testing.assert_array_equal(oa[:4], ob[:4])
        self.assertAlmostEqual(ob[4] - oa[4], 15., places=12)
        self.assertEqual(info['initial_soc_pct'], 75.)
        for action in [6]*10 + [1]*11 + [0]*112:
            a_obs, _, a_done, _, a_info = a.step(action)
            b_obs, _, b_done, _, b_info = b.step(action)
            np.testing.assert_array_equal(a_obs[:4], b_obs[:4])
            self.assertAlmostEqual(b_obs[4] - a_obs[4], 15., places=11)
            self.assertEqual(a_info['commanded_energy_Wh'], b_info['commanded_energy_Wh'])
            self.assertEqual(a_done, b_done)
        self.assertTrue(a_done)

    def test_shifted_off_baseline_is_not_60pct_baseline(self):
        start = 75.
        off = evaluate(lambda _: 0, initial_soc_pct=start)
        fixed = evaluate(lambda _: 6, initial_soc_pct=start)
        base = HistoricalEnv().base
        lookup = ChargingLookup()
        shifted_off_soc = float(base[-1]['BatSoC']) + (start - 60.)
        independently_expected_off_charge = lookup.evaluate(
            temperature_c=float(base[-1]['BatTemp'] - 273.15),
            soc_pct=shifted_off_soc, bounds='error').charging_time_s
        self.assertAlmostEqual(off['final']['charge_time_s'], independently_expected_off_charge, places=8)
        self.assertAlmostEqual(off['final']['improvement_over_off_s'], 0., places=8)
        self.assertAlmostEqual(fixed['final']['improvement_over_off_s'],
                               independently_expected_off_charge - fixed['final']['charge_time_s'], places=8)

    def test_off_beats_fixed_heating_at_82pct_in_exploratory_model(self):
        off = evaluate(lambda _: 0, initial_soc_pct=82.)
        fixed = evaluate(lambda _: 6, initial_soc_pct=82.)
        self.assertAlmostEqual(off['final']['charge_time_s'], 0., places=10)
        self.assertAlmostEqual(off['final']['total_objective_s'], 1325.5, places=8)
        self.assertGreater(fixed['final']['charge_time_s'], 0.)
        self.assertGreater(fixed['final']['total_objective_s'], off['final']['total_objective_s'])

    def test_conditional_shaping_preserves_policy_ranking(self):
        for start in (60., 75., 82.):
            off = evaluate(lambda _: 0, 'shaped', initial_soc_pct=start)['final']
            heat = evaluate(lambda _: 6, 'shaped', initial_soc_pct=start)['final']
            for result in (off, heat):
                self.assertAlmostEqual(result['reward_identity_error'], 0., places=10)
            self.assertAlmostEqual(heat['feedback_return'] - off['feedback_return'],
                                   (off['total_objective_s'] - heat['total_objective_s']) / 1000., places=9)
        self.assertGreater(
            evaluate(lambda _: 0, 'shaped', initial_soc_pct=82.)['final']['feedback_return'],
            evaluate(lambda _: 6, 'shaped', initial_soc_pct=82.)['final']['feedback_return'])

    def test_seeded_reset_samples_repeatably_without_affecting_physics(self):
        def draw(seed):
            env = HistoricalEnv(initial_soc_range=(55., 79.))
            rng = np.random.default_rng(seed)
            result = []
            for _ in range(25):
                obs, info = env.reset(rng=rng)
                self.assertTrue(55. <= info['initial_soc_pct'] < 79.)
                self.assertAlmostEqual(obs[4], info['initial_soc_pct'] + env.base[0]['BatSoC'] - 60., places=11)
                self.assertEqual(obs[0], 0.)
                self.assertEqual(env.energy, 0.)
                result.append(info['initial_soc_pct'])
            return result
        self.assertEqual(draw(121), draw(121))
        self.assertNotEqual(draw(121), draw(122))

    def test_gym_reset_options_and_seed(self):
        try:
            import gymnasium
        except ImportError:
            self.skipTest('Gymnasium not installed in this environment')
        from learning import gym_env
        a = gym_env(mode='shaped', initial_soc_range=(55., 79.))
        b = gym_env(mode='shaped', initial_soc_range=(55., 79.))
        try:
            for i in range(5):
                x, ia = a.reset(seed=5 if i == 0 else None)
                y, ib = b.reset(seed=5 if i == 0 else None)
                np.testing.assert_array_equal(x, y)
                self.assertEqual(ia['initial_soc_pct'], ib['initial_soc_pct'])
            c, info = a.reset(options={'initial_soc_pct': 75.})
            self.assertEqual(info['initial_soc_pct'], 75.)
            self.assertAlmostEqual(float(c[-1]), float((a.inner.core.base[0]['BatSoC'] + 15.)/100.), places=6)
        finally:
            a.close(); b.close()

    def test_invalid_soc_inputs_rejected(self):
        for soc in (-1, 95.1, True, np.nan, np.inf, '75'):
            with self.subTest(soc=soc), self.assertRaises(ValueError):
                HistoricalEnv(initial_soc_pct=soc)
        for bounds in ((79., 55.), (55., 55.), (-1., 82.), (55., 96.), (np.nan, 79.), ('55', 79.)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                HistoricalEnv(initial_soc_range=bounds)
        with self.assertRaises(ValueError):
            HistoricalEnv(initial_soc_range=(55., 79.), initial_soc_pct=75.)

    def test_old_fixed_reference_after_random_reset(self):
        env = HistoricalEnv(initial_soc_range=(55., 82.))
        env.reset(rng=np.random.default_rng(11))
        obs, info = env.reset(initial_soc_pct=60.)
        baseline, _ = HistoricalEnv().reset()
        np.testing.assert_array_equal(obs, baseline)
        self.assertEqual(info['initial_soc_pct'], 60.)
        self.assertEqual(env.energy, 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
