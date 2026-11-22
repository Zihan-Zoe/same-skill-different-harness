"""Leakage and execution-contract tests for E08--E11 extensions."""
import unittest
import numpy as np
from paper_router.code.e08_calibrate import prior,calibrate,predict
from paper_router.code.e09_prepare import stop_rule,gap
from paper_router.code.e09_e11_live import select,totals,REFLECTION
from paper_router.code import e07 as b,e08 as e,e08_learning as l
from paper_router.code.e03_features import visible_text,vectorize
from paper_router.code.e06_inputs import evidence_features

class Followups(unittest.TestCase):
    def test_family_balanced_prior(self):
        np.testing.assert_allclose(prior(np.array([[1,0],[1,0],[0,1.]]),['a','a','b']),[.5,.5])
    def test_stopping_uses_only_present_gap(self):
        np.testing.assert_array_equal(stop_rule([0.,.3],None),[False,False])
        np.testing.assert_array_equal(stop_rule(gap([[.5,.5,.2],[.8,.2,.1]]),.1),[True,False])
    def test_calibration_fixed_boundary_and_k1_accounting_shape(self):
        cal=dict(lambda_='1.0',alpha=0.,anchor=[.2,.8],preference=[0,1])
        pred={'1.0':np.ones((8,2))}
        np.testing.assert_array_equal(predict(cal,pred,'shared_k0',[0,1]),[1,1])
        np.testing.assert_array_equal(predict(cal,pred,'shared_k1',[0,1]),[1]*6)
    def test_unknown_cost_not_zero(self):
        r=dict(usage=None,status='failed',wall_seconds=1.)
        self.assertIsNone(totals([r])['tokens']);self.assertEqual(totals([r])['failed_calls'],1)
    def test_native_h3_prompt_preserved(self):
        for bench in b.BENCHES:
            p=b.load_protocol(bench)
            from pathlib import Path
            self.assertIn(REFLECTION[bench],Path(p.__file__).read_text())
            self.assertEqual(p.system_prompt('skillopt','H2') if bench=='SQuAD' else p.system_prompt('skillopt','context','H2'),p.system_prompt('skillopt','H3') if bench=='SQuAD' else p.system_prompt('skillopt','context','H3'))
    def test_mechanism_branches_share_checkpoint_and_keep_gold_out_of_requests(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from paper_router.code.e09_e11_live import mechanisms
        protocol=b.load_protocol('SQuAD')
        class FakeRecorder:
            def __init__(self,client,cfg,directory):self.config=cfg;self.records=[];self.directory=directory
            def call(self,messages):
                request=dict(messages=messages,max_tokens=self.config['max_tokens'])
                assert 'SECRET_GOLD_SENTINEL' not in str(request)
                answer='<answer>Beta</answer>' if 'outcome-blind reflection' in messages[-1]['content'] else '<answer>Alpha</answer>'
                usage=dict(prompt_tokens=10,completion_tokens=5)
                row=dict(status='ok',request=request,usage=usage,wall_seconds=.01,finish_reason='stop',text=answer)
                self.records.append(row);b.save(self.directory/f'{len(self.records)-1:03d}.json',row)
                return answer,usage
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);results=root/'results';task=dict(benchmark='SQuAD',task_id='one',group='group')
            b.save(results/'E10/private/pilot.json',[task])
            item=dict(question='Which word?',context='Alpha Beta',answers=[{'text':'Beta'},{'text':'SECRET_GOLD_SENTINEL'}])
            with patch.object(b,'ROOT',root),patch.object(b,'RESULTS_DIR',results),patch.object(b,'Recorder',FakeRecorder):
                mechanisms(dict(max_tokens=16384),None,{'SQuAD':({},[],{'one':item},protocol,{})})
            rows=b.read(results/'E10/private/results.json');self.assertEqual(len(rows),16)
            by={r['policy']:r for r in rows}
            self.assertEqual(by['keep']['exact_match'],0)
            self.assertEqual(by['h3_revision']['original_score'],0)
            self.assertEqual(by['h3_revision']['exact_match'],1)
            self.assertEqual(by['h3_revision']['tokens'],30)
            self.assertEqual(by['h3_revision']['extra_tokens'],15)
            self.assertEqual(by['H1_recoveries_3']['calls'],1)
            self.assertEqual(by['H2_recoveries_3']['calls'],1)
    def test_live_probe_accounting_and_prefix_cap_restoration(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from paper_router.code import e09_e11_live as online
        protocol=b.load_protocol('SQuAD')
        class FakeRecorder:
            def __init__(self,client,cfg,directory):self.config=cfg;self.records=[];self.directory=directory
            def call(self,messages):
                assert 'SECRET_GOLD_SENTINEL' not in str(messages)
                used=dict(prompt_tokens=10,completion_tokens=5)
                row=dict(status='ok',usage=used,wall_seconds=.01,finish_reason='stop',request=dict(max_tokens=self.config['max_tokens']))
                self.records.append(row);b.save(self.directory/f'{len(self.records)-1:03d}.json',row)
                return '<answer>Alpha</answer>',used
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);results=root/'results';task=dict(benchmark='SQuAD',task_id='one',group='group')
            b.save(results/'E09/calibrations.json',{'SQuAD':dict(entry={},threshold=.5,probe_probability=1.)})
            item=dict(question='Which word?',context='Alpha Beta',answers=[{'text':'SECRET_GOLD_SENTINEL'}])
            loaded={'SQuAD':({},[],{'one':item},protocol,{})}
            for stage in ('E09','E11'):
                b.save(results/stage/'private/pilot.json',[task])
                with patch.object(b,'ROOT',root),patch.object(b,'RESULTS_DIR',results),patch.object(b,'BENCHES',('SQuAD',)),patch.object(b,'Recorder',FakeRecorder),patch.object(online,'predictors',return_value=None),patch.object(online,'select',return_value=('Qwen|H2|skillopt|Default',.1)):
                    online.routing(stage,dict(max_tokens=16384),None,loaded)
                rows=b.read(results/stage/'private/results.json');self.assertEqual(len(rows),4)
                by={r['policy']:r for r in rows};self.assertEqual(by['fixed_k0']['tokens'],15)
                name='fixed_k1' if stage=='E09' else 'prefix_256'
                self.assertEqual(by[name]['tokens'],30);self.assertEqual(by[name]['probe_tokens'],15)
                if stage=='E11':
                    req=root/'outputs/paper_router/E11'/b.key('SQuAD|one')/'prefix_256/requests'
                    self.assertEqual(b.read(req/'000.json')['request']['max_tokens'],256)
                    self.assertEqual(b.read(req/'001.json')['request']['max_tokens'],16384)
    def test_frozen_live_text_choices_replay(self):
        schedule=b.read(e.DEST/'live_v1/private/schedule.json')
        for bench in b.BENCHES:
            entry=next(r for r in b.read(e.DEST/'fit_manifest.json')['cases'] if r['scenario']=='qwen_main' and r['condition']=='without_h3' and r['benchmark']==bench)
            case=b.checked(entry['model_path'],entry['model_sha256']);kernels=b.checked(entry['kernel_path'],entry['kernel_sha256'])
            _,_,items,_,_=b.sources(bench);tasks=[r for r in schedule if r['benchmark']==bench]
            self.assertNotIn(e.family(bench),case['source_families'])
            texts=[visible_text(bench,{k:items[t['task_id']][k] for k in ('question','context')}) for t in tasks]
            f=np.asarray([evidence_features(t,[]) for t in texts for _ in range(4)])
            pred={'text':l.predict_grid(kernels['text'],vectorize(texts)),'shared01':l.predict_grid(kernels['shared01'],f)}
            for policy in e.POLICIES:
                if policy=='shared_k1':continue
                choices=l.select(case,policy,texts,f,pred)
                for i,t in enumerate(tasks):self.assertEqual(case['actions'][int(choices[i])],next(d['action'] for d in t['decisions'] if d['policy']==policy))
            # Runtime single-task selector sees no item answer or task ID.
            action,_=select((case,kernels),texts[0]);self.assertEqual(action,next(d['action'] for d in tasks[0]['decisions'] if d['policy']=='shared_k0'))

if __name__=='__main__':unittest.main()
