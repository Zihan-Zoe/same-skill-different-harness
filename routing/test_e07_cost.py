import copy
import random
from types import SimpleNamespace
import pytest
from paper_router.code import e07_cost as c


def test_matching_never_extrapolates_or_silently_uses_missing_cost():
    assert c.mixture(150,100,200)=={'status':'available','probability_two':.5}
    assert c.mixture(100,100,100)['probability_two']==0
    for args in [(50,100,200),(250,100,200),(150,100,100),(None,100,200)]:
        assert c.mixture(*args)['status']=='unavailable'


def test_calibration_is_invariant_to_all_quality_labels():
    rows=[dict(benchmark=b,policy=p,tokens=200 if p in ('shared_k1','two_attempt_fixed','two_attempt_random') else 100,exact_match=0)
          for b in c.b.BENCHES for p in c.CAL for _ in range(12)]
    expected=c.calibrate(rows)
    for r in rows:r['exact_match']=1;r['answer']='poison';r['f1']=999
    assert c.calibrate(rows)==expected
    assert all(r['status']=='available' for r in expected)


def test_frozen_calibration_and_evaluation_groups_disjoint():
    cfg=c.b.read(c.DEST/'protocol.json')
    cal=c.b.read(c.DEST/'private/calibration.json');dev=c.b.read(c.DEST/'private/evaluation.json')
    assert len(cal)==len(dev)==24
    assert not {r['group'] for r in cal}&{r['group'] for r in dev}
    assert not {(r['benchmark'],r['task_id']) for r in cal}&{(r['benchmark'],r['task_id']) for r in dev}
    assert {r['id'] for r in c.b.read(c.b.CODE_DIR/'comparison_strategies_v2.json')['strategies']}<={r['policy'] for r in c.b.read(c.DEST/'availability.json')}


def test_retry_pays_both_and_cannot_select_using_correctness(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'RAW',tmp_path)
    class Recorder:
        def __init__(self,*args):self.records=[]
    monkeypatch.setattr(c.b,'Recorder',Recorder)
    def execute(p,bench,item,action,rec):
        n=len(rec.records)
        rec.records.append(dict(usage=dict(prompt_tokens=10,completion_tokens=5),status='ok',wall_seconds=0.,finish_reason='stop'))
        return dict(answer='wrong' if n==0 else 'right',error='',request_end=n+1)
    monkeypatch.setattr(c.b,'execute',execute)
    monkeypatch.setattr(c,'selected',lambda *args:('Qwen|H1|no_skill|Default',0.))
    p=SimpleNamespace(score=lambda answer,gold:dict(exact_match=float(answer==gold[0]),f1=0.))
    task=dict(benchmark='SQuAD',task_id='id',group='group')
    loaded={'SQuAD':({},[],{'id':dict(question='q',context='c',answers=['right'])},p,{})}
    r=c.execution(dict(max_tokens=16384),None,task,'two_attempt_random','evaluation',loaded)
    assert r['answer']=='wrong' and r['exact_match']==0
    assert r['calls']==2 and r['tokens']==30 and r['attempts']==2
    # Durable completed execution is reused only on resume, never a fresh comparison.
    assert c.execution(dict(max_tokens=16384),None,task,'two_attempt_random','evaluation',loaded)==r
