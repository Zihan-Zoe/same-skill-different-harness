"""Tests for leakage and estimation semantics, not model inference."""
import unittest
import numpy as np
from paper_router.code.pipeline import crossfit, group_id, split_for, native_score


class Contracts(unittest.TestCase):
    def test_reference_does_not_select_on_heldout_repeat(self):
        # A lucky single success must not become perfect oracle performance.
        x=np.array([[[1.,0.,0.],[0.,1.,1.]]])
        q,actions=crossfit(x)
        self.assertEqual(actions.tolist(), [[1,0,0]])
        self.assertEqual(q.tolist(), [0.])

    def test_related_views_and_articles_share_split(self):
        a=group_id('Hotpot Context','hotpotqa:x',{})
        b=group_id('Hotpot FullWiki','hotpotqa:x',{})
        self.assertEqual(a,b)
        self.assertEqual(split_for(a),split_for(b))
        self.assertEqual(group_id('SQuAD','q1',{'article_id':'a'}),
                         group_id('SQuAD','q2',{'article_id':'a'}))
        self.assertEqual(group_id('Spreadsheet','109-21',{}),
                         group_id('Spreadsheet','109-22',{}))

    def test_score_scale_and_failure_retention(self):
        self.assertEqual(native_score({'hard':0,'error':'failed'}),0)
        self.assertEqual(native_score({'selected':{'evaluation':{'success':True}}}),1)
        with self.assertRaises(ValueError):
            native_score({'exact_match':100})


if __name__ == '__main__':
    unittest.main()
