import unittest
from paper_router.code.refine_e02 import visible_meta, META_TEXT, matrix, metrics
from paper_router.code.cost_audit import extract_measurements


class RefinementContracts(unittest.TestCase):
    def test_meta_never_reads_gold(self):
        item={'choices':[{'text':'visible ordinary option'}],
              'correct_choice':{'text':META_TEXT},'theorem':META_TEXT}
        self.assertFalse(visible_meta(item))
        item['choices'].append({'text':META_TEXT})
        self.assertTrue(visible_meta(item))

    def test_incomplete_and_duplicate_cells_fail(self):
        r=dict(task_id='x',canonical_group='x',action='a',repeat=1,score=1)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            matrix([r],['a'])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            matrix([r,r],['a'])

    def test_fixed_choice_uses_only_training(self):
        def rows(reverse):
            return [dict(task_id='x',canonical_group='x',action=a,repeat=r,
                score=int((a=='a') != reverse)) for a in ('a','b') for r in (1,2,3)]
        result=metrics(rows(False),rows(True),['a','b'])
        self.assertEqual(result['fixed_action'],'a')
        self.assertEqual(result['fixed_quality'],0)

    def test_cost_aliases_and_missing_values(self):
        result={'attempts':[{'interaction':[{'role':'assistant'}],
                            'latency_seconds':3,'token_usage':None}],
                'selected':{'latency_seconds':3},'telemetry':{'latency_seconds':3}}
        cost=extract_measurements('UCSB SOP',result)
        self.assertEqual(cost['observed_attempt_wall_seconds'],3)
        self.assertIsNone(cost['observed_input_tokens'])
        self.assertFalse(cost['verified_total_cost_complete'])
        qa={'usage':[{'prompt_tokens':4,'completion_tokens':2}],
            'grader_records':[{'usage':{'prompt_tokens':100,'completion_tokens':100}}],
            'telemetry':{'turns':1}}
        cost=extract_measurements('SimpleQA',qa)
        self.assertEqual(cost['observed_input_tokens'],4)


if __name__=='__main__':
    unittest.main()
