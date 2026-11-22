"""Live-policy boundary, failure accounting, and durable transport checks."""
import json
from pathlib import Path
import random
from types import SimpleNamespace
import pytest
from paper_router.code.e07 import Recorder, execute, selected_action, sources, BENCHES
from paper_router.code.e05_features import sanitize_probe


class Client:
    def __init__(self, responses):
        self.responses=iter(responses);self.chat=SimpleNamespace(completions=self);self.calls=0
    def create(self, **kwargs):
        self.calls+=1;x=next(self.responses)
        if isinstance(x,Exception):raise x
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=x),finish_reason='stop')],
            id='test',usage=SimpleNamespace(model_dump=lambda:{'prompt_tokens':3,'completion_tokens':2}))


def config():return {'model':'test','max_tokens':16384}


def test_durable_call_reuses_completed_request(tmp_path):
    c=Client(['<answer>yes</answer>']);r=Recorder(c,config(),tmp_path)
    assert r.call([{'role':'user','content':'x'}])[0]=='<answer>yes</answer>'
    r=Recorder(c,config(),tmp_path);r.call([{'role':'user','content':'x'}]);assert c.calls==1
    with pytest.raises(ValueError):Recorder(c,config(),tmp_path).call([{'role':'user','content':'changed'}])


def test_unknown_submission_is_not_silently_retried(tmp_path):
    c=Client(['x']);r=Recorder(c,config(),tmp_path);r.call([])
    p=tmp_path/'000.json';d=json.loads(p.read_text());d['status']='started';p.write_text(json.dumps(d))
    with pytest.raises(RuntimeError,match='Indeterminate'):Recorder(c,config(),tmp_path).call([])
    assert c.calls==1


def test_failed_request_usage_is_unknown(tmp_path):
    r=Recorder(Client([TimeoutError()]),config(),tmp_path)
    with pytest.raises(RuntimeError):r.call([])
    assert r.records[0]['usage'] is None and r.records[0]['status']=='failed'


@pytest.mark.parametrize('bench',BENCHES)
def test_harness_recovery_is_interface_only_and_probe_ignores_gold(tmp_path,bench):
    bundle,_,_,p,_=sources(bench)
    item={'question':'Q','context':'C' if bench=='SQuAD' else [{'title':'T','sentences':['C']}]}
    r=Recorder(Client(['invalid','<answer>x</answer>']),config(),tmp_path)
    result=execute(p,bench,item,'Qwen|H2|no_skill|Default',r)
    assert result['answer']=='x' and len(r.records)==2
    r=Recorder(Client(['<answer>x</answer>']),config(),tmp_path/'probe')
    probe=execute(p,bench,item,'Qwen|H1|no_skill|Default',r)
    clean=sanitize_probe(bench,probe,{'conversation.json':probe['messages']})
    probe.update(exact_match=0,score=999,gold_answer='leak')
    assert clean==sanitize_probe(bench,probe,{'conversation.json':probe['messages']})
    a,_=selected_action(bundle,'shared_k1','Question Q',random.Random(42),[clean])
    assert a in bundle['actions'] and '|H3|' not in a


def test_uniform_draw_includes_every_action():
    b={'actions':list('abcdefg')};rng=random.Random(42)
    draws=[selected_action(b,'uniform_random','q',rng)[0] for _ in range(7000)]
    assert all(850<draws.count(a)<1150 for a in b['actions'])
