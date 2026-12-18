import unittest,copy
import numpy as np
from study import load,audit,fit,predict
from environment import HistoricalEnv
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.traces,cls.meta=load()
    def test_source_audit(self):self.assertEqual(len(audit(self.traces,self.meta)),3)
    def test_timing_corruption(self):
        t=copy.deepcopy(self.traces);t['fixed']['step_start_s'][10]+=1
        with self.assertRaises(ValueError):audit(t,self.meta)
    def test_input_corruption(self):
        t=copy.deepcopy(self.traces);t['fixed']['TargetSpd_applied_kph'][10]+=1
        with self.assertRaises(ValueError):audit(t,self.meta)
    def test_holdout_not_used_for_fit(self):
        m=fit(self.traces,['fixed']);t=copy.deepcopy(self.traces);t['proportional']['BatTemp']+=100
        self.assertEqual(m,fit(t,['fixed']))
    def test_noheat_baseline(self):
        m=fit(self.traces,['fixed']);p=predict(self.traces,'off',m)
        np.testing.assert_array_equal(p[:,2],self.traces['off']['BatSoC'])
    def test_capacity_units(self):
        m=fit(self.traces,['fixed']);self.assertAlmostEqual(m['SOC_pct_per_command_Wh']*m['effective_capacity_Wh'],100)
    def test_horizon_guard(self):
        with self.assertRaises(ValueError):HistoricalEnv(2318.8)
    def test_actions_guard(self):
        e=HistoricalEnv()
        for a in [-1,7,.5,float('nan'),True]:
            with self.assertRaises(ValueError):e.step(a)
    def test_initial_interval_off(self):
        e=HistoricalEnv();o,r,t,tr,i=e.step(6);self.assertAlmostEqual(i['commanded_energy_Wh'],6000*9.9/3600)
    def test_complete_episode_reward(self):
        e=HistoricalEnv();done=False;n=0
        while not done:o,r,done,tr,i=e.step(0);n+=1
        self.assertEqual(n,133);self.assertAlmostEqual(i['interval_s'],5.5)
        self.assertAlmostEqual(i['improvement_over_off_s'],0)
        self.assertAlmostEqual(r,-i['charge_time_s']/1000)
        self.assertAlmostEqual(i['total_objective_s'],1325.5+i['charge_time_s'])
        self.assertEqual(o[1],0)
    def test_reset_and_terminal_guard(self):
        e=HistoricalEnv();e.done=True
        with self.assertRaises(RuntimeError):e.step(0)
        o,_=e.reset();self.assertEqual(o[0],0);self.assertEqual(e.energy,0)
    def test_invalid_terminal_penalty(self):
        e=HistoricalEnv();e.delta[:]=1000;o,r,t,tr,i=e.step(0)
        self.assertTrue(t);self.assertTrue(i['invalid_state']);self.assertEqual(r,-1e6)
    def test_fixed_energy(self):
        e=HistoricalEnv();done=False
        while not done:o,r,done,tr,i=e.step(6)
        self.assertAlmostEqual(i['commanded_energy_Wh'],2209.,places=6)
        self.assertFalse(i['invalid_state'])
if __name__=='__main__':unittest.main(verbosity=2)
