import copy
import unittest
from paper_router.code.e06_h3_accuracy import without_h3, classify
from paper_router.code.test_e06_pipeline import fixture
from paper_router.code.e04_baselines import plan_fixed
from paper_router.code.e04_inputs import partition
from paper_router.code.paths import CODE_DIR
from paper_router.code.pipeline import read

class H3AccuracyTest(unittest.TestCase):
    def test_remove_h3_changes_all_rows_and_factors_without_mutating_parent(self):
        p,*_=fixture();old=copy.deepcopy(p);new=without_h3(p)
        self.assertEqual(p,old)
        self.assertEqual(len(new['manifest']['actions']),2)
        self.assertTrue(all('|H3|' not in r['action'] for r in new['rows']))
        self.assertEqual(set(new['manifest']['actions']),set(new['manifest']['action_factors']))

    def test_fixed_and_uniform_are_reselected_for_reduced_set(self):
        p,texts,*_=fixture();p=without_h3(p)
        for row in p['rows']:row['score']=float('|H2|' in row['action'])
        train=partition(p,texts,'train');roster=read(CODE_DIR/'comparison_strategies_v2.json')
        specs=plan_fixed(train,p['scope'],roster)
        self.assertIn('|H2|',train['actions'][next(s for s in specs if s['policy']=='best_fixed')['choice']])
        self.assertEqual(next(s for s in specs if s['policy']=='uniform_random')['weights'],[.5,.5])
        self.assertEqual(next(s for s in specs if s['policy']=='skillopt_h3')['status'],'unavailable')

    def test_positive_point_is_not_the_same_as_positive_interval(self):
        result=classify(.01,-.02,.04)
        self.assertTrue(result['exceeds_random_point']);self.assertEqual(result['evidence'],'uncertain_or_equal')
        self.assertFalse(classify(0,0,0)['exceeds_random_point'])

if __name__=='__main__':unittest.main()
