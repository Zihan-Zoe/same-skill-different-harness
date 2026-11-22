"""Fresh TRAIN-only token calibration and paired DEV execution, no H3.

A calibrated expected-token match is not a hard token cap or a dollar match.
Historical E07 artifacts stay immutable. All target calls reuse GPU0 only.
"""
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import json
import os
import random
import subprocess
import time
import yaml
from openai import OpenAI
from paper_router.code import e07 as b
from paper_router.code.e03_features import visible_text
from paper_router.code.e04_learning import select_actions
from paper_router.code.e07_expand import modal

DEST=b.RESULTS_DIR/'E07/cost_v1'
RAW=b.ROOT/'outputs/paper_router/E07_cost_v1'
MODALS=('additive','joint','joint_df_matched')
CAL=('shared_k0','shared_k1','best_fixed','two_attempt_fixed','uniform_random','two_attempt_random')


def mixture(target,one,two):
    """No extrapolation, clipping or evaluation data. Match TRAIN mean only."""
    if any(x is None for x in (target,one,two)):
        return dict(status='unavailable',reason='Incomplete calibration usage')
    if abs(two-one)<1e-9:
        return dict(status='available',probability_two=0.) if abs(target-one)<1e-9 else dict(status='unavailable',reason='Constant calibration cost does not bracket target')
    p=(target-one)/(two-one)
    if not 0<=p<=1:
        return dict(status='unavailable',reason='Target outside one/two-attempt calibration interval')
    return dict(status='available',probability_two=p)


def partition(probes,bench):
    train={r['task_id']:r['canonical_group'] for r in probes if r['benchmark']==bench and r['split']=='train'}
    dev=[dict(benchmark=bench,task_id=r['task_id'],group=r['group']) for r in b.read(b.RESULTS_DIR/'E07/private/task_schedule.json') if r['benchmark']==bench]
    assert not set(train)&{r['task_id'] for r in dev}
    assert not set(train.values())&{r['group'] for r in dev}
    groups=sorted(set(train.values()),key=lambda g:b.key('42|cost_cal|'+g))
    queues={g:sorted([t for t in train if train[t]==g],key=lambda t:b.key('42|cost_cal|'+t)) for g in groups}
    chosen=[]
    while len(chosen)<12:
        for g in groups:
            if queues[g] and len(chosen)<12:chosen.append(dict(benchmark=bench,task_id=queues[g].pop(0),group=g))
    return chosen,dev,train


def prepare():
    if (DEST/'protocol.json').exists():return b.read(DEST/'protocol.json')
    if DEST.exists():raise ValueError('Inspect partial preparation before rebuilding')
    root=b.ROOT/'configs/_base_/default.yaml';base=yaml.safe_load(root.read_text())['model']
    for prefix in ('','optimizer_','target_'):
        assert base[prefix+'qwen_chat_temperature']==0
        assert base[prefix+'qwen_chat_max_tokens']==16384
        assert base[prefix+'qwen_chat_enable_thinking'] is False
    cfg=dict(version='E07-cost-v1',model='Qwen/Qwen3.5-9B',endpoint='http://127.0.0.1:8100/v1',
        temperature=0.,top_p=1.,seed=42,split_seed=42,max_tokens=16384,enable_thinking=False,timeout_seconds=700,
        max_recovery_attempts=3,concurrency=1,allowed_gpus=[0,1],gpu_used=0,
        calibration='12 TRAIN tasks per benchmark, canonical-group hash round robin, seed42; cost only. TRAIN used for original fits too; DEV groups disjoint.',
        evaluation='Fresh rerun of the frozen original 12+12 E07 DEV pilot tasks, not outcome-selected. Historically inspected DEV, not new unseen test.',
        matching='Target = TRAIN mean shared_k0 or shared_k1 tokens. Baseline mixes one/two complete attempts with probability (target-c1)/(c2-c1). Freeze before DEV; outside interval unavailable; no extrapolation or DEV rematching.',
        retry='Always pay the declared 1 or 2 fresh attempts. First valid nonempty answer else second. Random independently uniform over the seven actions each attempt. No correctness-based choice.',
        stability='Replay all four historical discrepant exact request groups three times, round-robin; diagnostic selection, not population variance estimate. Original request fields unchanged.',
        cost='All prompt/completion tokens including probe/recovery/retry; router CPU and client wall reported separately. No dollar, dedicated GPU-time or same-realized-cost claim.',
        training='Frozen current-candidate E06 fits; new Additive/Joint/capacity-matched modal controls from all TRAIN predictions without labels. No fit, threshold or action tuning on DEV.',
        statistics='Paired canonical-group bootstrap2000 seed42; conditional on frozen calibration, fits and single random seed. Report accuracy and token deltas; point dev gate vs random, not significance requirement.',
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e07_cost run',
        overrides=['Target local Qwen from checked-in native QA protocols; root Qwen role defaults','Reuse existing GPU0:8100, concurrency1, SDK retries0','TRAIN12/bench calibration; original DEV12/bench fresh paired rerun','One/two-attempt stochastic controls; no generation budget changes','Three targeted exact-request repeats'],
        bindings={str(root.relative_to(b.ROOT)):b.sha(root.read_bytes())},date=time.strftime('%Y%m%d'))
    probe_path=b.RESULTS_DIR/'E05/probes.json';probes=b.read(probe_path)
    assert b.sha(probe_path.read_bytes())==b.read(b.RESULTS_DIR/'E06/validation_manifest.json')['frozen_probes_sha256']
    cfg['bindings'][str(probe_path.relative_to(b.ROOT))]=b.sha(probe_path.read_bytes())
    modals={};plans={'calibration':[],'evaluation':[]};av=[];by_stage={k:[] for k in plans}
    for bench in b.BENCHES:
        bundle,_,items,p,bindings=b.sources(bench);cfg['bindings'].update(bindings)
        assert all(p.CONFIG[k]==cfg[k] for k in ('model','max_tokens','timeout_seconds','max_recovery_attempts'))
        assert p.CONFIG['temperature']==0 and p.CONFIG['generation_seed']==42
        cal,dev,train=partition(probes,bench)
        tids=sorted(train);texts=[visible_text(bench,items[t]) for t in tids]
        modals[bench]={}
        for name in MODALS:
            choices=select_actions(bundle['controls'],texts,name)
            counts=Counter(bundle['actions'][int(i)] for i in choices)
            modals[bench]['train_modal_'+name]=dict(action=modal(counts,bundle['actions']),counts=dict(counts),train_tasks=len(tids),labels_used=False)
        prior=b.read(b.RESULTS_DIR/'E07/expanded_v1/train_modal_controls.json')[bench]
        for name in ('train_modal_k0','train_modal_k1'):modals[bench][name]=prior[name]
        entries=b.availability(bundle)
        av.extend(dict(benchmark=bench,**r) for r in entries)
        policies=[r['policy'] for r in entries if r['status'] in ('available','degenerate')]+list(modals[bench])+['two_attempt_random']
        for stage,tasks,pols in [('calibration',cal,CAL),('evaluation',dev,policies)]:
            for t in tasks:
                ordered=list(pols);random.Random(b.key('42|cost_order|'+stage+bench+t['task_id'])).shuffle(ordered)
                t['policies']=ordered
            by_stage[stage].append(tasks)
    for stage,pairs in by_stage.items():
        plans[stage]=[r for pair in zip_longest(*pairs) for r in pair if r is not None]
        b.save(DEST/f'private/{stage}.json',plans[stage])
    b.save(DEST/'train_modal_controls.json',modals);b.save(DEST/'availability.json',av)
    # Freeze exact historical request payloads locally without copying raw text to public results.
    want={r['request_sha256'] for r in b.read(b.RESULTS_DIR/'E07/expanded_v1/identical_request_variation.json')['groups']}
    found={}
    for path in sorted((b.ROOT/'outputs/paper_router/E07_expanded_v1').glob('*/*/requests/*.json')):
        r=b.read(path)
        if r['request_sha256'] in want and r['request_sha256'] not in found:
            found[r['request_sha256']]=dict(source=str(path.relative_to(b.ROOT)),source_sha256=b.sha(path.read_bytes()),request=r['request'])
    assert len(found)==4
    b.save(DEST/'private/stability_requests.json',found)
    for path in [Path(__file__),Path(b.__file__),b.RESULTS_DIR/'E07/private/task_schedule.json',b.RESULTS_DIR/'E07/expanded_v1/train_modal_controls.json',DEST/'train_modal_controls.json',*sorted((DEST/'private').glob('*.json'))]:
        cfg['bindings'][str(path.relative_to(b.ROOT))]=b.sha(path.read_bytes())
    cfg['counts']={s:dict(tasks=len(v),executions=sum(len(r['policies']) for r in v)) for s,v in plans.items()}
    b.freeze(DEST/'protocol.json',cfg)
    print(json.dumps(cfg,ensure_ascii=False,indent=2),flush=True)
    return cfg


def runtime(cfg):
    commands=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
    serve=[s for s in commands if s.startswith('/data/') and '/bin/vllm serve ' in s and '--port 8100 ' in s]
    assert len(serve)==1,'Cannot verify existing GPU0 service'
    import re
    revision=re.search(r'/snapshots/([a-f0-9]+)',serve[0]).group(1)
    prior=b.read(b.RESULTS_DIR/'E07/expanded_v1/qwen_runtime_config.json')
    assert revision==prior['model_revision']
    # All service flags must still match captured service; otherwise inspect rather than assume.
    assert serve[0]==prior['serve_command']
    snap=dict(prior,serve_command=serve[0],capture_unix=time.time(),capture_scope='E07 cost_v1 actual same running service, GPU0 only',
        max_tokens=cfg['max_tokens'],target_temperature=cfg['temperature'],timeout_seconds=cfg['timeout_seconds'],seed=42,
        overrides=cfg['overrides'],version_note='Version inherited for the same unchanged running process; no service restart by this experiment')
    b.save(DEST/'qwen_runtime_config.json',snap)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    b.save(DEST/'gpu_snapshot.json',dict(capture_unix=time.time(),gpu_status=gpu,experiment_gpu=0))


def selected(bundle,policy,text,rng,bench,probes=()):
    if policy.startswith('train_modal_'):
        return b.read(DEST/'train_modal_controls.json')[bench][policy]['action'],0.
    return b.selected_action(bundle,policy,text,rng,probes)


def decision_seed(stage,bench,tid,policy):
    return b.key('42|cost|'+stage+'|'+bench+'|'+tid+'|'+policy)


def execution(cfg,client,task,policy,stage,loaded,match=None):
    bench=task['benchmark'];bundle,_,items,p,_=loaded[bench];item=items[task['task_id']]
    directory=RAW/stage/b.key(bench+'|'+task['task_id'])/policy
    if (directory/'result.json').exists():return b.read(directory/'result.json')
    # A strategy interrupted after a submitted call requires reconciliation, never silently loses wall cost.
    if list((directory/'requests').glob('*.json')):raise RuntimeError('Partial strategy requires explicit reconciliation: '+str(directory))
    rec=b.Recorder(client,cfg,directory/'requests');start=time.perf_counter()
    visible={k:item[k] for k in ('question','context')};text=visible_text(bench,visible)
    rng=random.Random(decision_seed(stage,bench,task['task_id'],policy))
    effective=policy;attempts=1;probe=None;keep=False;router=0.
    if match is not None:
        effective=match['base'];attempts=1+int(rng.random()<match['probability_two'])
    if effective in ('two_attempt_fixed','two_attempt_random'):
        attempts=2;effective='best_fixed' if effective.endswith('fixed') else 'uniform_random'
    if effective in ('shared_k1','fixed_cascade'):
        probe=b.execute(p,bench,visible,b.PROBE,rec)
        if effective=='fixed_cascade':
            keep=bool(probe['answer']) and not probe['error']
            action=b.PROBE if keep else 'Qwen|H2|skillopt|Default'
        else:
            legal=b.sanitize_probe(bench,probe,{'conversation.json':probe['messages']})
            b.save(directory/'visible_probe.json',legal)
            action,router=selected(bundle,effective,text,rng,bench,[legal])
    else:action,router=selected(bundle,effective,text,rng,bench)
    actions=[action]
    if attempts==2:
        second,seconds=selected(bundle,effective,text,rng,bench);router+=seconds;actions.append(second)
    dec=dict(policy=policy,effective=effective,actions=actions,attempts=attempts,keep=keep,
        probe_present=probe is not None,labels_read=False,match=match)
    b.freeze(directory/'decision.json',dec)
    first=probe if keep else b.execute(p,bench,visible,action,rec)
    retry=b.execute(p,bench,visible,actions[1],rec) if attempts==2 else None
    final=retry if retry is not None and (not first['answer'] or first['error']) else first
    wall=time.perf_counter()-start
    metrics=p.score(final['answer'],item['answers'] if bench=='SQuAD' else item['answer'])
    if final['error']:metrics=dict(exact_match=0.,f1=0.)
    uses=[r['usage'] for r in rec.records]
    valid=all(u is not None and all(isinstance(u.get(k),int) for k in ('prompt_tokens','completion_tokens')) for u in uses)
    pt=sum(u['prompt_tokens'] for u in uses) if valid else None
    ct=sum(u['completion_tokens'] for u in uses) if valid else None
    prs=rec.records[:probe['request_end']] if probe else []
    result=dict(benchmark=bench,task_id=task['task_id'],group=task['group'],stage=stage,policy=policy,action=action,actions=actions,attempts=attempts,
        **metrics,tokens=pt+ct if valid else None,prompt_tokens=pt,completion_tokens=ct,wall_seconds=wall,
        router_seconds=router,request_wall_seconds=sum(r['wall_seconds'] for r in rec.records),calls=len(rec.records),
        failed_calls=sum(r['status']!='ok' for r in rec.records),length_finishes=sum(r.get('finish_reason')=='length' for r in rec.records),
        budget_violations=sum((r.get('usage') or {}).get('completion_tokens',0)>cfg['max_tokens'] for r in rec.records),
        probe_tokens=sum(r['usage']['prompt_tokens']+r['usage']['completion_tokens'] for r in prs) if all(r['usage'] for r in prs) else None,
        error=final['error'],answer=final['answer'],first=first,final=final,retry=retry,probe=probe)
    b.save(directory/'result.json',result)
    print(json.dumps(dict(stage=stage,benchmark=bench,policy=policy,calls=len(rec.records))),flush=True)
    return result


def calibrate(rows):
    # Read no accuracy or other outcomes. Only benchmark/policy/tokens consumed here.
    table=[]
    for bench in b.BENCHES:
        costs={p:[r['tokens'] for r in rows if r['benchmark']==bench and r['policy']==p] for p in CAL}
        assert all(len(v)==12 for v in costs.values())
        means={p:sum(v)/len(v) if all(t is not None for t in v) else None for p,v in costs.items()}
        for target in ('shared_k0','shared_k1'):
            for base,two in [('best_fixed','two_attempt_fixed'),('uniform_random','two_attempt_random')]:
                entry=mixture(means[target],means[base],means[two])
                table.append(dict(benchmark=bench,policy='matched_'+target+'_'+base,target=target,base=base,
                    target_train_tokens=means[target],one_train_tokens=means[base],two_train_tokens=means[two],**entry))
    return table


def run():
    cfg=prepare()
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    unset=[]
    for name in list(os.environ):
        if 'QWEN' in name and any(s in name for s in ('TEMPERATURE','MAX_TOKENS','THINKING','BASE_URL','MODEL')):
            unset.append(name);os.environ.pop(name)
    b.save(DEST/'environment_resolution.json',dict(unset_variables=unset,source='Checked-in QA protocols and base defaults; explicit frozen requests'))
    runtime(cfg);print(json.dumps(cfg,ensure_ascii=False),flush=True)
    client=OpenAI(base_url=cfg['endpoint'],api_key='EMPTY',timeout=cfg['timeout_seconds'],max_retries=0)
    models=client.models.list().model_dump();assert any(r['id']==cfg['model'] for r in models['data']);b.save(DEST/'server_models.json',models)
    loaded={bench:b.sources(bench) for bench in b.BENCHES}
    cal=[]
    for task in b.read(DEST/'private/calibration.json'):
        for policy in task['policies']:cal.append(execution(cfg,client,task,policy,'calibration',loaded))
    matches=calibrate(cal);b.freeze(DEST/'calibration.json',dict(rows=matches,rule=cfg['matching']))
    plan=b.read(DEST/'private/evaluation.json')
    for task in plan:
        extra=[r['policy'] for r in matches if r['benchmark']==task['benchmark'] and r['status']=='available']
        task['policies']+=extra
        random.Random(b.key('42|cost_final_order|'+task['benchmark']+task['task_id'])).shuffle(task['policies'])
    b.freeze(DEST/'private/evaluation_frozen.json',plan)
    b.freeze(DEST/'evaluation_freeze.json',dict(calibration_sha256=b.sha((DEST/'calibration.json').read_bytes()),
        schedule_sha256=b.sha((DEST/'private/evaluation_frozen.json').read_bytes()),time_unix=time.time()) if not (DEST/'evaluation_freeze.json').exists() else b.read(DEST/'evaluation_freeze.json'))
    for task in plan:
        for policy in task['policies']:
            match=next((r for r in matches if r['benchmark']==task['benchmark'] and r['policy']==policy),None)
            execution(cfg,client,task,policy,'evaluation',loaded,match)
    wanted=b.read(DEST/'private/stability_requests.json');stability=[]
    for repeat in (1,2,3):
        for digest,entry in sorted(wanted.items()):
            directory=RAW/'stability'/digest/f'repeat_{repeat}'
            if (directory/'000.json').exists():
                r=b.read(directory/'000.json')
                if r['status']=='started':raise RuntimeError('Indeterminate stability request')
            else:
                recorder=b.Recorder(client,cfg,directory)
                try:recorder.call(entry['request']['messages'])
                except RuntimeError:pass
                r=recorder.records[0]
            assert r['request']==entry['request'] and r['request_sha256']==digest
            stability.append(dict(request_sha256=digest,repeat=repeat,status=r['status'],response_sha256=b.sha(r['text'].encode()),
                completion_tokens=(r['usage'] or {}).get('completion_tokens'),prompt_tokens=(r['usage'] or {}).get('prompt_tokens'),finish_reason=r.get('finish_reason'),wall_seconds=r['wall_seconds']))
            print(json.dumps(dict(stage='stability',repeat=repeat,request=digest[:10],finish=r.get('finish_reason'))),flush=True)
    b.save(DEST/'stability.json',dict(rows=stability,scope=cfg['stability']))
    b.save(DEST/'execution_status.json',dict(status='completed',calibration_executions=len(cal),evaluation_executions=sum(len(r['policies']) for r in plan),stability_requests=len(stability),locked_test_used=False))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));args=parser.parse_args()
    (prepare if args.command=='prepare' else run)()
