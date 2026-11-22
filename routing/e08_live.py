"""Fresh native execution of frozen source-family Qwen text routers, no H3."""
import json, random, time, os
import numpy as np
import yaml
from openai import OpenAI
from paper_router.code import e07 as b, e07_cost as cost, e08 as e, e08_learning as learn
from paper_router.code.e03_features import visible_text, vectorize
from paper_router.code.e06_inputs import evidence_features
DEST=e.DEST/'live_v1'
RAW=b.ROOT/'outputs/paper_router/E08_live_v1'


def prepare():
    if (DEST/'protocol.json').exists():return b.read(DEST/'protocol.json')
    basepath=b.ROOT/'configs/_base_/default.yaml';base=yaml.safe_load(basepath.read_text())['model']
    for role in ('','optimizer_','target_'):
        assert base[role+'qwen_chat_temperature']==0 and base[role+'qwen_chat_max_tokens']==16384 and base[role+'qwen_chat_enable_thinking'] is False
    cfg=dict(version='E08-live-v1',model='Qwen/Qwen3.5-9B',endpoint='http://127.0.0.1:8100/v1',temperature=0.,top_p=1.,seed=42,split_seed=42,max_tokens=16384,enable_thinking=False,timeout_seconds=700,max_recovery_attempts=3,concurrency=1,gpu_used=0,allowed_gpus=[0,1],
      overrides=['GPU0 only; original server absent, restart same installed model and serve flags; GPU1+ untouched','Full native-adapter DEV: SQuAD52, Hotpot Context55; no final TEST','Source-family E08 fits, no target-family TRAIN or DEV tuning','No H3; task-only policies; random actual uniform seed42 draw'],
      scope='Native SQuAD and Hotpot Context only; other seven benchmarks lack audited native live adapter in this study. Historical DEV, not independent final test.',
      cost='Fresh execution for every available task-text strategy; all requests/recovery paid. Client wall includes shared server queue; no dollar or dedicated GPU cost.',
      command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e08_live run',
      bindings={str(basepath.relative_to(b.ROOT)):b.sha(basepath.read_bytes())})
    schedule=[];availability=[]
    for bench in b.BENCHES:
        bundle,_,items,p,bindings=b.sources(bench);cfg['bindings'].update(bindings)
        assert all(p.CONFIG[k]==cfg[k] for k in ('model','max_tokens','timeout_seconds','max_recovery_attempts'))
        assert p.CONFIG['temperature']==0 and p.CONFIG['generation_seed']==42
        entry=next(x for x in b.read(e.DEST/'fit_manifest.json')['cases'] if x['scenario']=='qwen_main' and x['condition']=='without_h3' and x['benchmark']==bench)
        case=b.checked(entry['model_path'],entry['model_sha256']);kernels=b.checked(entry['kernel_path'],entry['kernel_sha256'])
        for kind in ('model','kernel'):cfg['bindings'][entry[kind+'_path']]=entry[kind+'_sha256']
        assert set(case['actions'])==set(bundle['actions']) and e.family(bench) not in case['source_families']
        # Membership only; never read historical quality to select or filter tasks.
        probes=b.read(b.RESULTS_DIR/'E05/probes.json')
        tasks={r['task_id']:r['canonical_group'] for r in probes if r['benchmark']==bench and r['split']=='validation'}
        tids=sorted(tasks);texts=[visible_text(bench,{k:items[t][k] for k in ('question','context')}) for t in tids]
        features=np.asarray([evidence_features(t,[]) for t in texts for _ in range(4)])
        kp={'text':learn.predict_grid(kernels['text'],vectorize(texts)),'shared01':learn.predict_grid(kernels['shared01'],features)}
        selected={}
        for spec in case['specs']:
            row=dict(benchmark=bench,policy=spec['id'],status=spec['status'],reason=spec.get('reason',''))
            if spec['policy']=='shared_k1' or spec['policy']=='train_modal_shared_k1':row.update(status='unavailable',reason='Task-text execution scope; k1 retained in offline E08')
            availability.append(row)
            if row['status']!='available':continue
            if spec.get('kind')=='learned':choices=learn.select(case,spec['policy'],texts,features,kp);actions=[case['actions'][int(i)] for i in choices]
            elif spec.get('external_action'):actions=[spec['external_action']]*len(tids)
            elif spec.get('weights') is not None:
                assert np.allclose(spec['weights'],np.ones(len(case['actions']))/len(case['actions']))
                actions=[random.Random(b.key('42|e08-live|'+bench+t)).choice(case['actions']) for t in tids]
            else:actions=[case['actions'][spec['choice']]]*len(tids)
            selected[spec['id']]=actions
        for i,t in enumerate(tids):
            policies=sorted(selected);random.Random(b.key('42|order|'+bench+t)).shuffle(policies)
            schedule.append(dict(benchmark=bench,task_id=t,group=tasks[t],decisions=[dict(policy=s,action=selected[s][i],labels_read=False) for s in policies]))
    random.Random(42).shuffle(schedule)
    b.save(DEST/'availability.json',availability);b.save(DEST/'private/schedule.json',schedule)
    b.save(DEST/'default_config_snapshot.json',yaml.safe_load(basepath.read_text()))
    for path in (DEST/'private/schedule.json',b.ROOT/'paper_router/code/e08_live.py',b.ROOT/'paper_router/code/e07.py'):
        cfg['bindings'][str(path.relative_to(b.ROOT))]=b.sha(path.read_bytes())
    cfg['tasks']=len(schedule);cfg['executions']=sum(len(t['decisions']) for t in schedule)
    b.freeze(DEST/'protocol.json',cfg);print(json.dumps(cfg,ensure_ascii=False),flush=True);return cfg


def run():
    cfg=prepare()
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    unset=[]
    for name in list(os.environ):
        if 'QWEN' in name and any(x in name for x in ('TEMPERATURE','THINKING','MAX_TOKENS','BASE_URL','MODEL')):unset.append(name);os.environ.pop(name)
    b.save(DEST/'environment_resolution.json',dict(unset_variables=unset))
    cost.DEST=DEST;cost.runtime(cfg)
    runtime=b.read(DEST/'qwen_runtime_config.json')
    runtime.update(capture_scope='E08 live actual GPU0 restarted service; identical flags and model revision',version_note='Existing installed vLLM; new process started for E08, no installation',server_log='/tmp/e08-vllm.log')
    b.save(DEST/'qwen_runtime_config.json',runtime)
    print(json.dumps(cfg,ensure_ascii=False),flush=True)
    client=OpenAI(base_url=cfg['endpoint'],api_key='EMPTY',timeout=cfg['timeout_seconds'],max_retries=0)
    assert any(m.id==cfg['model'] for m in client.models.list().data)
    loaded={bench:b.sources(bench) for bench in b.BENCHES};rows=[]
    for task in b.read(DEST/'private/schedule.json'):
        bench=task['benchmark'];_,_,items,p,_=loaded[bench];item=items[task['task_id']]
        for dec in task['decisions']:
            directory=RAW/b.key(bench+'|'+task['task_id'])/dec['policy'];path=directory/'result.json'
            if path.exists():rows.append(b.read(path));continue
            if list((directory/'requests').glob('*.json')):raise RuntimeError('Partial strategy requires reconciliation: '+str(directory))
            b.freeze(directory/'decision.json',dec);rec=b.Recorder(client,cfg,directory/'requests');start=time.perf_counter()
            final=b.execute(p,bench,{k:item[k] for k in ('question','context')},dec['action'],rec)
            wall=time.perf_counter()-start
            metric=p.score(final['answer'],item['answers'] if bench=='SQuAD' else item['answer'])
            if final['error']:metric=dict(exact_match=0.,f1=0.)
            known=all(r['usage'] is not None for r in rec.records)
            row=dict(benchmark=bench,task_id=task['task_id'],group=task['group'],**dec,**metric,
                tokens=sum(r['usage']['prompt_tokens']+r['usage']['completion_tokens'] for r in rec.records) if known else None,
                wall_seconds=wall,calls=len(rec.records),failed_calls=sum(r['status']!='ok' for r in rec.records),length_finishes=sum(r.get('finish_reason')=='length' for r in rec.records),final=final)
            b.save(path,row);rows.append(row)
            b.save(DEST/'progress.json',dict(completed=len(rows),expected=cfg['executions'],updated_unix=time.time()))
            print(json.dumps(dict(completed=len(rows),benchmark=bench,policy=dec['policy'],accuracy=metric['exact_match'])),flush=True)
    b.save(DEST/'private/results.json',rows);b.save(DEST/'complete.json',dict(executions=len(rows),calls=sum(r['calls'] for r in rows)))

if __name__=='__main__':
    import sys
    prepare() if sys.argv[-1]=='prepare' else run()
