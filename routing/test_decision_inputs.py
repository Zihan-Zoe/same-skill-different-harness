import json
import unittest
from unittest.mock import patch
from paper_router.code.cross_model_inputs import make_record, sha


class InputContracts(unittest.TestCase):
    def sample(self, telemetry=None):
        raw=json.dumps(dict(task_id='x',harness='H1',arm='no_skill',hard=1,
            telemetry={'turns':1} if telemetry is None else telemetry,
            usage=[dict(prompt_tokens=2,completion_tokens=30)])).encode()
        row=dict(source='sample',benchmark='LiveMath',task_id='x',harness='H1',
                 arm='no_skill',sha256=sha(raw),repeat=1,config={})
        tasks={('LiveMath','x'):dict(split='validation',canonical_group='LiveMath/x')}
        return row,raw,tasks

    def test_gpt_sentinel_not_used_as_cost(self):
        row,raw,tasks=self.sample()
        result=make_record('GPT-5.6',row,raw,tasks,{})
        self.assertIsNone(result['input_tokens'])
        self.assertEqual(result['returned_calls'],1)
        self.assertFalse(result['total_cost_complete'])

    def test_missing_call_count_is_not_zero_or_usage_length(self):
        row,raw,tasks=self.sample({})
        result=make_record('Qwen',row,raw,tasks,{})
        self.assertIsNone(result['returned_calls'])

    def test_source_hash_and_test_partition_guard(self):
        row,raw,tasks=self.sample()
        with self.assertRaisesRegex(ValueError,'SHA mismatch'):
            make_record('Qwen',row,raw+b' ',tasks,{})
        tasks['LiveMath','x']['split']='test'
        with patch('paper_router.code.cross_model_inputs.json.loads',side_effect=AssertionError('score parsed')):
            with self.assertRaisesRegex(ValueError,'Test outcomes'):
                make_record('Qwen',row,raw,tasks,{})


if __name__=='__main__':unittest.main()
