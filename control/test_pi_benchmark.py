from dataset_mode import requires_lab_data  # added for public repo
import unittest
from unittest.mock import patch
import pi_benchmark
from pi_benchmark import PIController, FIXED_PROTOCOL, evaluate_pi, choose_best_pi, run_benchmark

class PITests(unittest.TestCase):
    def test_saturation_and_conditional_antiwindup(self):
        p=PIController(20., 0.002, 20.)
        p.reset()
        for i in range(10):
            self.assertEqual(p.act([float(i*10),0.,0.,0.,60.]),6)
        self.assertAlmostEqual(p.integral,0.)

    def test_cooling_requires_zero_heater(self):
        p=PIController(.5,.0005,5.)
        p.reset()
        for i in range(3):self.assertEqual(p.act([i*10.,0.,20.,0.,60.]),0)

    def test_reproducible_pi(self):
        row1=evaluate_pi(.5,.0005,10.,60.)
        row2=evaluate_pi(.5,.0005,10.,60.)
        self.assertEqual(row1,row2)
        self.assertEqual(row1['action_count'],133)
        self.assertTrue(row1['J_s']>1325.5)

    def test_validation_only_selection(self):
        best=choose_best_pi()
        self.assertEqual(best['validation_soc'],FIXED_PROTOCOL['validation_soc'])
        self.assertEqual(best['candidate_count'],len(FIXED_PROTOCOL['kp_grid'])*len(FIXED_PROTOCOL['ki_grid'])*len(FIXED_PROTOCOL['target_grid_C']))

    def test_new_grid_not_v1_v2_preexisting(self):
        new=set(FIXED_PROTOCOL['evaluation_soc'])
        self.assertTrue(new.isdisjoint(FIXED_PROTOCOL['validation_soc']))
        self.assertTrue(new.isdisjoint(FIXED_PROTOCOL['previous_evaluation_soc']))

    def test_pi_resets_internal_state_and_rejects_reverse_time(self):
        p=PIController(.5,.0005,10.)
        a=p.act([0.,0.,0.,0.,60.])
        p.act([10.,0.,1.,0.,60.])
        with self.assertRaises(ValueError):
            p.act([10.,0.,1.,0.,60.])
        p.reset()
        self.assertEqual(p.act([0.,0.,0.,0.,60.]),a)

    def test_pi_selection_never_evaluates_new_grid(self):
        inspected=[]
        def fake_eval(kp,ki,target,soc):
            inspected.append(soc)
            return {'invalid':False,'J_s':float(target+kp+ki)}
        with patch.object(pi_benchmark,'evaluate_pi',side_effect=fake_eval):
            result=choose_best_pi()
        self.assertEqual(result['candidate_count'],27)
        self.assertEqual(set(inspected),set(FIXED_PROTOCOL['validation_soc']))
        self.assertTrue(set(inspected).isdisjoint(FIXED_PROTOCOL['evaluation_soc']))

    def test_fixed_target_pi_is_soc_invariant_on_this_surrogate(self):
        a=evaluate_pi(.5,.001,15.,58.25,record_actions=True)
        b=evaluate_pi(.5,.001,15.,78.95,record_actions=True)
        self.assertEqual(a['actions_W'],b['actions_W'])
        self.assertNotEqual(a['J_s'],b['J_s'])

    @requires_lab_data
    def test_shared_objective_unchanged(self):
        from soc_training_v17 import evaluate_policy
        r=evaluate_policy(lambda o,s:6,60.)
        self.assertAlmostEqual(r['J_s'],2268.606588942,places=3)

if __name__=='__main__':unittest.main()
