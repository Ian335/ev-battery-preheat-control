import unittest
import numpy as np
from learning import FeedbackEnv,evaluate
class FeedbackTests(unittest.TestCase):
    def test_random_objective_identity(self):
        rng=np.random.default_rng(41);d=evaluate(lambda o:int(rng.integers(0,7)),mode='shaped')
        self.assertLess(abs(d['final']['reward_identity_error']),1e-10)
    def test_preserves_policy_ranking(self):
        a=evaluate(lambda o:0,'shaped')['final'];b=evaluate(lambda o:6,'shaped')['final']
        self.assertGreater(b['feedback_return'],a['feedback_return'])
        self.assertAlmostEqual(b['feedback_return']-a['feedback_return'],(a['total_objective_s']-b['total_objective_s'])/1000)
    def test_modes_same_physics(self):
        a=evaluate(lambda o:3,'shaped');b=evaluate(lambda o:3,'terminal')
        self.assertEqual(a['states'],b['states']);self.assertEqual(a['final'],b['final'])
    def test_invalid_terminal_phi_zero(self):
        e=FeedbackEnv();e.core.delta[:]=1000
        o,r,d,t,i=e.step(0);self.assertTrue(d);self.assertEqual(e.phi,0)
        self.assertLess(r,-999000);self.assertLess(abs(i['reward_identity_error']),1e-8)
    def test_feedback_before_terminal(self):
        e=FeedbackEnv();o,r,d,t,i=e.step(6)
        self.assertFalse(d);self.assertNotEqual(r,0);self.assertEqual(i['original_reward'],0)
    def test_reset_returns_same_potential(self):
        e=FeedbackEnv();p=e.phi;e.step(6);e.reset();self.assertEqual(e.phi,p)
    def test_partial_last_interval(self):
        d=evaluate(lambda o:6);self.assertEqual(len(d['actions_W']),133)
        self.assertAlmostEqual(d['final']['interval_s'],5.5)
if __name__=='__main__':unittest.main()
