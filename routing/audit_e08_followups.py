"""Independent artifact replay for calibration and native execution completeness."""
from pathlib import Path
import numpy as np
import json
from paper_router.code import e07 as b,e08 as e,e08_learning as l,e08_calibrate as c
from paper_router.code.e09_e11_live import predictors,select,totals
from paper_router.code.e03_features import visible_text


def calibration():
    ps,bank,_,_=e.load_inputs();ps=[p for p in ps if p['scope']=='cross_model_shared_skills'];probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in b.read(b.RESULTS_DIR/'E05/probes.json')}
    count=0;metrics=b.read(c.D/'performance.json')
    for p in ps:
        bench=p['manifest']['benchmark'];directory=c.D/'private'/b.key(e.family(bench));frozen=b.read(directory/'frozen.json');cal=b.read(directory/'calibrations.json');kernel=b.read(directory/'kernel.json');members=b.read(directory/'source_membership.json')
        assert e.family(bench) not in members['families']
        tr=e.data_for([x for x in ps if e.family(x['manifest']['benchmark'])!=e.family(bench)],bank,probes,'train')
        target=e.data_for([p],bank,probes,'validation');assert not set(tr['groups'])&set(target['groups']);assert members['tasks']==tr['tasks']
        ids=frozen['ids'];pred=l.predict_grid(kernel,target['features'])
        for policy,fit in cal.items():
            np.testing.assert_allclose(fit['anchor'],c.prior(tr['quality'][:,ids],tr['families']))
            best=max(fit['grid'],key=lambda r:(round(r['source_family_macro_quality'],12),-r['alpha'],float(r['lambda_'])))
            assert fit['alpha']==best['alpha'] and fit['lambda_']==best['lambda_']
            choices=c.predict(fit,pred,policy,ids);assert choices.tolist()==frozen['decisions'][policy]
            rep=3 if policy=='shared_k1' else 1;y=np.repeat(target['quality'][:,ids],rep,axis=0)
            q=y[np.arange(len(y)),choices].mean()*100
            row=next(r for r in metrics if r['benchmark']==bench and r['policy']==policy+'_calibrated');assert abs(q-row['performance'])<1e-10
            count+=len(choices)
    b.save(c.D/'validation_manifest.json',dict(status='passed',replayed_choices=count,source_only_membership=True,prior_and_selection_recomputed=True,quality_recomputed=True,final_test_opened=False))


class Playback:
    """Read-only native harness replay: a missing request fails, never calls API."""
    def __init__(self,receipts):self.receipts=receipts;self.records=[]
    def call(self,messages):
        assert len(self.records)<len(self.receipts),'Harness requested an unrecorded call'
        r=self.receipts[len(self.records)]
        assert r['request']['messages']==messages,'Actual native prompt differs from replay'
        self.records.append(r)
        if r['status']!='ok':raise RuntimeError(r.get('error','unknown request failure'))
        return r['text'],r['usage'] or {}


def live(stage):
    D=e.DEST/'live_v1' if stage=='E08' else b.RESULTS_DIR/stage;rawdir=b.ROOT/'outputs/paper_router'/('E08_live_v1' if stage=='E08' else stage)
    cfg=b.read(D/('protocol.json' if stage=='E08' else 'live_protocol.json'));rows=b.read(D/'private/results.json');assert len(rows)==cfg['executions']
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    seen=set();calls=0;known=0;mutable_copies=0;checkpoint_receipts={}
    if stage=='E10':
        for path in rawdir.glob('*/checkpoint.json'):
            checkpoint=b.read(path);physical=[b.read(p) for p in sorted((path.parent/'checkpoint/requests').glob('*.json'))]
            assert len(physical)==len(checkpoint['records'])
            for memory,receipt in zip(checkpoint['records'],physical):
                assert {k:v for k,v in memory.items() if k!='request'}=={k:v for k,v in receipt.items() if k!='request'}
                assert b.sha(json.dumps(receipt['request'],sort_keys=True).encode())==receipt['request_sha256']
                mutable_copies+=int(memory['request']!=receipt['request'])
            checkpoint_receipts[path.parent.name]=physical
            for r in physical:
                assert r['request']['max_tokens']==16384 and r['request']['temperature']==0 and r['status'] in ('ok','failed')
            calls+=len(physical);known+=sum(r['usage'] is not None for r in physical)
    source={bench:b.sources(bench) for bench in b.BENCHES};models={}
    expected={}
    if stage=='E08':
        expected={(t['benchmark'],t['task_id'],d['policy']):d['action'] for t in b.read(D/'private/schedule.json') for d in t['decisions']}
    if stage in ('E09','E11'):models={bench:predictors(v['entry']) for bench,v in b.read(b.RESULTS_DIR/'E09/calibrations.json').items()}
    for r in rows:
        key=(r['benchmark'],r['task_id'],r['policy']);assert key not in seen;seen.add(key)
        directory=rawdir/b.key(r['benchmark']+'|'+r['task_id'])/r['policy'];records=[b.read(p) for p in sorted((directory/'requests').glob('*.json'))]
        for rec in records:
            req=rec['request'];assert b.sha(json.dumps(req,sort_keys=True).encode())==rec['request_sha256']
            assert req['model']=='Qwen/Qwen3.5-9B' and req['temperature']==0 and req['seed']==42
            assert req['extra_body']['chat_template_kwargs']['enable_thinking'] is False
            assert req['max_tokens'] in ([16384] if stage in ('E08','E09') else [256,1024,16384])
            assert rec['status'] in ('ok','failed')
            if rec['usage'] is not None:assert rec['usage']['completion_tokens']<=req['max_tokens']
            calls+=1;known+=int(rec['usage'] is not None)
        if stage=='E10':
            cp=b.read(directory.parent/'checkpoint.json')
            receipts=checkpoint_receipts[directory.parent.name]
            shared=receipts if r['kind']=='revision' else receipts[:1] if r['kind']=='turn' else []
            records=shared+records
        assert totals(records)['tokens']==r['tokens']
        assert len(records)==r['calls']
        _,_,items,p,_=source[r['benchmark']];item=items[r['task_id']]
        visible={k:item[k] for k in ('question','context')}
        answer=r['answer'] if stage=='E10' else r['final']['answer']
        if stage!='E10':
            playback=Playback(records)
            if stage in ('E09','E11') and r['probe_count']:
                probe=b.execute(p,r['benchmark'],visible,b.PROBE,playback)
                assert probe['answer']==r['probe']['answer']
                assert all(x['request']['max_tokens']==r['probe_max_tokens'] for x in playback.records)
            first_final=len(playback.records)
            final=b.execute(p,r['benchmark'],visible,r['action'],playback)
            assert final['answer']==answer and len(playback.records)==len(records)
            assert all(x['request']['max_tokens']==16384 for x in records[first_final:])
            if stage=='E08':assert r['action']==expected[key]
        else:
            if r['kind']=='revision':
                if r['policy']=='keep':replayed=cp['final']['answer']
                else:
                    fresh=records[len(cp['records']):]
                    assert len(fresh)==1
                    replayed=p.extract_answer(fresh[-1]['text'],True) if fresh[-1]['status']=='ok' else ''
                    if r['policy']=='h3_revision' and not replayed:replayed=cp['final']['answer']
            elif r['kind']=='turn':
                replayed=p.extract_answer(records[-1]['text'],True) if records[-1]['status']=='ok' else ''
            else:
                playback=Playback(records);action='Qwen|'+r['policy'].split('_')[0]+'|skillopt|Default'
                replayed=b.execute(p,r['benchmark'],visible,action,playback)['answer'];assert len(playback.records)==len(records)
            assert replayed==answer
        score=p.score(answer,item['answers'] if r['benchmark']=='SQuAD' else item['answer'])['exact_match']
        assert score==r['exact_match']
        if stage in ('E09','E11'):
            visible={k:item[k] for k in ('question','context')};text=visible_text(r['benchmark'],visible)
            view=b.read(directory/'visible_probe.json') if r['probe_count'] else None
            action,_=select(models[r['benchmark']],text,view);assert action==r['action']
    b.save(D/'validation_manifest.json',dict(status='passed',executions=len(rows),unique_tasks=len({(r['benchmark'],r['task_id']) for r in rows}),fresh_requests=calls,known_usage_requests=known,
        source_bindings_verified=True,mutable_checkpoint_request_copies=mutable_copies,request_sha256_verified=True,authoritative_requests='Individual durable requests/*.json; checkpoint copies are resource receipts, not transmitted message payloads',metrics_and_tokens_recomputed=True,online_action_replay=stage in ('E09','E11'),frozen_schedule_verified=stage=='E08',native_response_replay=True,final_test_opened=False,original14_availability=True))

if __name__=='__main__':
    import sys
    calibration() if sys.argv[-1]=='calibration' else live(sys.argv[-1])
