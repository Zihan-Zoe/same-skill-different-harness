"""Frozen no-H3 live DEV pilot. No historical outcomes are used at execution."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import yaml
from openai import OpenAI
from paper_router.code.paths import ROOT, RESULTS_DIR, CODE_DIR
from paper_router.code.pipeline import read, sha
from paper_router.code.e03_features import INPUTS, visible_text
from paper_router.code.e05_features import SOURCE_PROTOCOLS, sanitize_probe
from paper_router.code.evidence_scaling_router import route
from paper_router.code.e04_learning import select_actions

DEST = RESULTS_DIR/'E07'
RAW = ROOT/'outputs/paper_router/E07'
BENCHES = ('SQuAD', 'Hotpot Context')
PROBE = 'Qwen|H1|no_skill|Default'
LEARNED = ('additive', 'joint', 'joint_df_matched', 'generic_task_only', 'length_rule')
EXTRA = ('shared_k0', 'shared_k1', 'fixed_cascade', 'two_attempt_fixed')


def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(payload); tmp.replace(path)


def freeze(path, value):
    if Path(path).exists():
        if read(path)!=value: raise ValueError('Frozen artifact changed: '+str(path))
    else: save(path,value)


def key(value): return hashlib.sha256(value.encode()).hexdigest()[:16]


def load_protocol(bench):
    path=ROOT/SOURCE_PROTOCOLS[bench]
    spec=importlib.util.spec_from_file_location('e07_'+key(bench),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def checked(path, digest):
    path=ROOT/path
    if sha(path.read_bytes())!=digest: raise ValueError('SHA mismatch: '+str(path))
    return read(path)


def sources(bench):
    name='qwen_main__'+bench.replace(' ','_')
    parent=next(r for r in read(RESULTS_DIR/'E06/fit_manifest.json')['models'] if r['portfolio']==name)
    bundle=checked(parent['model_path'],parent['sha256'])
    entry=next(r for r in read(RESULTS_DIR/'E06/h3_accuracy_v1/fit_manifest.json')['models'] if r['case']=='without_h3__'+name)
    bundle.update(checked(entry['model_path'],entry['sha256']))
    bundle['action_catalog']={a:bundle['action_catalog'][a] for a in bundle['actions']}
    assert len(bundle['actions'])==7 and all('|H3|' not in a for a in bundle['actions'])
    selection=next(r for r in read(RESULTS_DIR/'E06/h3_accuracy_v1/selection_manifest.json')['selections'] if r['case']==entry['case'])
    selected=checked(selection['path'],selection['sha256'])
    # Read only role membership, never saved choices or historical quality.
    candidates=list(zip(selected['tasks'],selected['groups']))
    groups=sorted({g for _,g in candidates},key=lambda g:key('42|'+g))
    queues={g:sorted([t for t,gg in candidates if gg==g],key=lambda t:key('42|'+t)) for g in groups}
    tasks=[]
    while len(tasks)<min(12,len(candidates)):
        for g in groups:
            if queues[g] and len(tasks)<12: tasks.append({'task_id':queues[g].pop(0),'group':g})
    input_path=ROOT/'data'/INPUTS[bench][0]
    rows=read(input_path); items={r['id']:r for r in rows}
    assert all(t['task_id'] in items for t in tasks)
    p=load_protocol(bench)
    skills=p.ARM_PATHS if bench=='SQuAD' else p.SKILLS
    bindings={}
    for a,c in bundle['action_catalog'].items():
        if c['skill']=='no_skill': continue
        path=skills[c['skill']]
        if sha(path.read_bytes())!=c['skill_sha256']: raise ValueError('Skill mismatch: '+a)
        bindings[str(path.relative_to(ROOT))]=sha(path.read_bytes())
    bindings.update({entry['model_path']:entry['sha256'],parent['model_path']:parent['sha256'],
        selection['path']:selection['sha256'],str(input_path.relative_to(ROOT)):sha(input_path.read_bytes()),
        SOURCE_PROTOCOLS[bench]:sha((ROOT/SOURCE_PROTOCOLS[bench]).read_bytes()),
        str((p.HERE/'protocol.json').relative_to(ROOT)):sha((p.HERE/'protocol.json').read_bytes())})
    return bundle,tasks,items,p,bindings


def availability(bundle):
    rows=[]
    for definition in read(CODE_DIR/'comparison_strategies_v2.json')['strategies']:
        name=definition['id']
        if name in LEARNED:
            row=bundle['controls']['policies'][name]
            status=row['status']; reason=row.get('reason','')
        else:
            row=next(r for r in bundle['fixed'] if r['policy']==name)
            status=row['status'];reason=row.get('reason','')
        if name=='simple_fixed':status='available';reason='Supplemental NoSkill H1 direct control outside the seven restart candidates; never charged a probe.'
        if name in ('no_skill_h3','skillopt_h3'):reason='H3 excluded from this pilot; historical H3 comparison retained in E06.'
        if name in ('always_hybrid_max_budget','simple_fixed_low_budget'):reason='Pilot uses Default only; exact Low/High sweep controls not executed.'
        rows.append(dict(policy=name,status=status,reason=reason))
    for name in LEARNED[3:]+EXTRA: rows.append(dict(policy=name,status='available',reason=''))
    rows += [dict(policy='fixed_strong_model',status='overlap',reason='Only Qwen is in scope; use TRAIN-best fixed within Qwen.'),
        dict(policy='same_cost_retry',status='unavailable',reason='No independent live cost calibration; two_attempt_fixed matches attempt caps, not realized tokens or dollars.'),
        dict(policy='fixed_k_gt1',status='unavailable',reason='E06 did not support extra probes; k1 retained.')]
    return rows


def selected_action(bundle, policy, text, rng, probes=()):
    """No correctness argument exists on the policy boundary."""
    started=time.perf_counter()
    if policy.startswith('shared_k'):
        decision=route(bundle,text,list(probes))
        return decision['selected_action']['action'],decision['local_selection_seconds']
    if policy in LEARNED: index=int(select_actions(bundle['controls'],[text],policy)[0])
    elif policy=='simple_fixed': return PROBE,time.perf_counter()-started
    elif policy=='uniform_random':index=rng.randrange(len(bundle['actions']))
    else:
        name='best_fixed' if policy=='two_attempt_fixed' else policy
        index=next(r['choice'] for r in bundle['fixed'] if r['policy']==name)
    return bundle['actions'][index],time.perf_counter()-started


class Recorder:
    """One durable record per request; SDK retries disabled, unknown usage stays unknown."""
    def __init__(self, client, config, directory):
        self.client=client;self.config=config;self.directory=Path(directory);self.records=[]

    def call(self,messages):
        request=dict(model=self.config['model'],messages=messages,temperature=0.0,top_p=1.0,
            max_tokens=self.config['max_tokens'],seed=42,
            extra_body={'chat_template_kwargs':{'enable_thinking':False}})
        path=self.directory/f'{len(self.records):03d}.json'
        request_sha=sha(json.dumps(request,sort_keys=True).encode())
        if path.exists():
            rec=read(path)
            if rec['request_sha256']!=request_sha: raise ValueError('Request changed on resume')
            if rec['status']=='started': raise RuntimeError('Indeterminate previously submitted request; manual reconciliation required: '+str(path))
        else:
            rec=dict(status='started',request_sha256=request_sha,request=request,start_unix=time.time())
            save(path,rec);start=time.perf_counter()
            try:
                response=self.client.chat.completions.create(**request)
                rec.update(status='ok',text=response.choices[0].message.content or '',
                    usage=response.usage.model_dump() if response.usage else None,
                    finish_reason=response.choices[0].finish_reason,request_id=response.id)
            except Exception as exc:
                # A failed request may have consumed unreported tokens. Keep it.
                rec.update(status='failed',error=type(exc).__name__,usage=None,text='')
            rec['wall_seconds']=time.perf_counter()-start;save(path,rec)
        self.records.append(rec)
        if rec['status']!='ok': raise RuntimeError(rec.get('error','unknown request failure'))
        return rec['text'],rec['usage'] or {}


def execute(p,bench,item,action,recorder):
    _,harness,arm,budget=action.split('|')
    if harness not in ('H1','H2') or budget!='Default':raise ValueError('Unbound action')
    prompt=p.user_prompt(item) if bench=='SQuAD' else p.context_prompt(item)
    system=p.system_prompt(arm,harness) if bench=='SQuAD' else p.system_prompt(arm,'context',harness)
    messages=[dict(role='system',content=system),dict(role='user',content=prompt)]
    answer='';usage=[];error='';turns=0;recoveries=0
    before=len(recorder.records)
    try:
        response,used=recorder.call(messages);turns+=1;usage.append(used)
        messages.append(dict(role='assistant',content=response));answer=p.extract_answer(response,True)
        for _ in range(p.CONFIG['max_recovery_attempts'] if harness=='H2' else 0):
            if answer:break
            recoveries+=1
            prompt=('The answer interface was empty or invalid. Return one concise context-supported span inside <answer>...</answer>.' if bench=='SQuAD' else 'No valid final answer was produced. Use available evidence and return <answer>short answer</answer>.')
            messages.append(dict(role='user',content=prompt))
            response,used=recorder.call(messages);turns+=1;usage.append(used)
            messages.append(dict(role='assistant',content=response));answer=p.extract_answer(response,True)
    except RuntimeError as exc:
        if 'Indeterminate' in str(exc):raise
        error=str(exc);answer=''
    result=dict(arm=arm,harness=harness,answer=answer,usage=usage,error=error,
        telemetry=dict(turns=turns,recovery_attempts=recoveries,oracle_feedback=False),
        messages=messages,request_start=before,request_end=len(recorder.records))
    if bench.startswith('Hotpot'):
        result['telemetry']['tool_calls']=[]
    return result


def prepare():
    if DEST.exists() and (DEST/'protocol.json').exists():return read(DEST/'protocol.json')
    base=yaml.safe_load((ROOT/'configs/_base_/default.yaml').read_text())
    m=base['model']
    assert m['target_qwen_chat_temperature']==0 and m['target_qwen_chat_max_tokens']==16384 and m['target_qwen_chat_enable_thinking'] is False
    cfg=dict(version='e07-live-no-h3-pilot-v1',benchmarks=list(BENCHES),tasks_per_benchmark=12,
        selection='Canonical-group round robin; groups/tasks SHA256(seed42|string); E01 router validation only. No new fitting or validation tuning.',
        interpretation='Exploratory reused DEV partition, not fresh independent test; per-benchmark frozen E06 no-H3 models. Final router test locked.',
        candidates='Seven no-H3 E06 restart actions; exact NoSkill H1 probe excluded. Simple fixed/cascade are supplemental outside-space controls.',
        random='One independent uniform action draw per task before execution; seeded42 per benchmark/task/policy; realized quality, not analytic expected quality.',
        cascade='Fresh NoSkill H1; keep if nonempty answer interface and no runtime error, otherwise fresh SkillOpt H2. No correctness transition.',
        retry='two_attempt_fixed executes TRAIN-best fixed twice in fresh conversations; take first valid answer else second. Equal maximum execution count to single-probe, not cost-matched.',
        failures='Zero native quality on final execution failure/timeout. SDK and infrastructure retries disabled (0); H2 bounded interface recovery unchanged. Never drop failed policies.',
        continuation='Probe router always restarts; never reuses probe answer. No model switching in one-model pilot.',
        model='Qwen/Qwen3.5-9B',endpoint='http://127.0.0.1:8100/v1',backend='openai-compatible local vLLM',
        temperature=0.0,top_p=1.0,seed=42,split_seed=42,max_tokens=16384,enable_thinking=False,
        timeout_seconds=700,max_recovery_attempts=3,concurrency=1,allowed_gpus=[0,1],
        service='Reuse existing GPU0 service only; no service/GPU reconfiguration. Shared load may confound latency.',
        optimizer='No new optimizer/training calls; all fits frozen from current-candidate E06 TRAIN.',
        config_sources=['configs/_base_/default.yaml']+[SOURCE_PROTOCOLS[b].replace('protocol.py','protocol.json') for b in BENCHES],
        config_note='Neither benchmark has configs/<benchmark>/default.yaml. Use checked-in benchmark protocol.json for model/harness and root base for Qwen role defaults, checking agreement.',
        overrides=['Pilot task subset and policy schedule','Endpoint binds existing GPU0 service','Concurrency1','SDK/infra retries0 to retain unambiguous resource accounting'],
        cost='Measured prompt/completion tokens and client wall; actual/estimated dollars, dedicated GPU time, queue time and separately billed reasoning tokens unavailable. Local GPU is not free.',
        statistics='Native exact match primary; F1 secondary. Paired task-group percentile bootstrap 2000 seed42, fixed fits, single live random draw; no multiplicity adjustment or general seed variance estimate.',
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e07 run')
    cfg['bindings']={'configs/_base_/default.yaml':sha((ROOT/'configs/_base_/default.yaml').read_bytes())}
    plan=[];av=[]
    for bench in BENCHES:
        bundle,tasks,items,p,bindings=sources(bench);cfg['bindings'].update(bindings)
        assert all(p.CONFIG[k]==cfg[k] for k in ('model','max_tokens','timeout_seconds','max_recovery_attempts'))
        entries=availability(bundle);av += [dict(benchmark=bench,**r) for r in entries]
        policies=[r['policy'] for r in entries if r['status'] in ('available','degenerate')]
        for task in tasks:
            ordered=list(policies);random.Random(key('42|order|'+bench+task['task_id'])).shuffle(ordered)
            plan.append(dict(benchmark=bench,**task,policies=ordered))
    # Alternate benchmarks while preserving each benchmark's hash/group order.
    plan=[row for pair in zip(plan[:12],plan[12:]) for row in pair]
    save(DEST/'private/task_schedule.json',plan);save(DEST/'availability.json',av)
    cfg['schedule_sha256']=sha((DEST/'private/task_schedule.json').read_bytes())
    cfg['implementation_sha256']=sha(Path(__file__).read_bytes())
    freeze(DEST/'protocol.json',cfg)
    print(json.dumps(cfg,ensure_ascii=False,indent=2),flush=True)
    return cfg


def run():
    cfg=prepare()
    for path,digest in cfg['bindings'].items():
        if sha((ROOT/path).read_bytes())!=digest:raise ValueError('Frozen binding changed: '+path)
    if sha(Path(__file__).read_bytes())!=cfg['implementation_sha256']:raise ValueError('Executor changed since freeze')
    if sha((DEST/'private/task_schedule.json').read_bytes())!=cfg['schedule_sha256']:raise ValueError('Schedule changed')
    # Explicit request fields above are the sole environment resolution. Remove
    # conflicting Qwen generation settings; never serialize keys/credentials.
    removed=[]
    for name in list(os.environ):
        if 'QWEN' in name and any(s in name for s in ('TEMPERATURE','MAX_TOKENS','THINKING','BASE_URL','MODEL')):
            removed.append(name);os.environ.pop(name)
    save(DEST/'environment_resolution.json',dict(unset_variables=removed,request_source='Frozen explicit request fields; no environment inference'))
    print(json.dumps(cfg,ensure_ascii=False),flush=True)
    client=OpenAI(base_url=cfg['endpoint'],api_key='EMPTY',timeout=cfg['timeout_seconds'],max_retries=0)
    server=client.models.list().model_dump()
    if not any(m['id']==cfg['model'] for m in server['data']):raise ValueError('Server model mismatch')
    freeze(DEST/'server_models.json',server)
    loaded={b:sources(b) for b in BENCHES}
    plan=read(DEST/'private/task_schedule.json');count=0
    for task in plan:
        bench=task['benchmark'];bundle,_,items,p,_=loaded[bench];item=items[task['task_id']]
        # Only legal fields go to prompt construction or router.
        visible={k:item[k] for k in ('question','context')}
        text=visible_text(bench,visible)
        for policy in task['policies']:
            directory=RAW/key(bench+'|'+task['task_id'])/policy
            result_path=directory/'result.json'
            count+=1
            if result_path.exists():continue
            recorder=Recorder(client,cfg,directory/'requests')
            started=time.perf_counter();probe=None;router_seconds=0.;restart=False;keep=False
            rng=random.Random(key('42|random|'+bench+'|'+task['task_id']+'|'+policy))
            if policy in ('shared_k1','fixed_cascade'):
                probe=execute(p,bench,visible,PROBE,recorder)
                if policy=='fixed_cascade':
                    keep=bool(probe['answer']) and not probe['error']
                    action=PROBE if keep else 'Qwen|H2|skillopt|Default'
                else:
                    legal=sanitize_probe(bench,probe,{'conversation.json':probe['messages']})
                    action,router_seconds=selected_action(bundle,policy,text,rng,[legal]);save(directory/'visible_probe.json',legal)
                restart=not keep
            else:action,router_seconds=selected_action(bundle,policy,text,rng)
            # Commit action before producing/scoring its answer.
            freeze(directory/'decision.json',dict(policy=policy,action=action,probe_present=probe is not None,keep=keep,restart=restart,labels_read=False))
            final=probe if keep else execute(p,bench,visible,action,recorder)
            retry=None
            if policy=='two_attempt_fixed':
                retry=execute(p,bench,visible,action,recorder)
                if not final['answer'] or final['error']:final=retry
            wall=time.perf_counter()-started
            # Hidden gold first accessed after the entire policy is finalized.
            metrics=p.score(final['answer'],item['answers'] if bench=='SQuAD' else item['answer'])
            if final['error']:metrics={'exact_match':0.,'f1':0.}
            usages=[r['usage'] for r in recorder.records]
            complete=all(u is not None and all(isinstance(u.get(k),int) for k in ('prompt_tokens','completion_tokens')) for u in usages)
            total=sum(u['prompt_tokens']+u['completion_tokens'] for u in usages) if complete else None
            probe_records=recorder.records[:probe['request_end']] if probe else []
            probe_tokens=sum(r['usage']['prompt_tokens']+r['usage']['completion_tokens'] for r in probe_records) if all(r['usage'] for r in probe_records) else None
            result=dict(benchmark=bench,task_id=task['task_id'],group=task['group'],policy=policy,action=action,**metrics,
                wall_seconds=wall,request_wall_seconds=sum(r['wall_seconds'] for r in recorder.records),router_seconds=router_seconds,
                calls=len(recorder.records),failed_calls=sum(r['status']!='ok' for r in recorder.records),tokens=total,
                observed_tokens_lower_bound=sum((u or {}).get('prompt_tokens',0)+(u or {}).get('completion_tokens',0) for u in usages),
                probe_tokens=probe_tokens,probe_calls=len(probe_records),restart=restart,keep=keep,model_switch=False,
                length_finishes=sum(r.get('finish_reason')=='length' for r in recorder.records),
                budget_violations=sum((r.get('usage') or {}).get('completion_tokens',0)>cfg['max_tokens'] for r in recorder.records),
                error=final['error'],answer=final['answer'],probe=probe,final=final,retry=retry)
            save(result_path,result)
            print(json.dumps(dict(done=count,benchmark=bench,policy=policy,calls=len(recorder.records)),ensure_ascii=False),flush=True)
    save(DEST/'execution_status.json',dict(status='completed_live_pilot',tasks=len(plan),policy_executions=count,raw_path=str(RAW.relative_to(ROOT)),locked_test_read=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));args=parser.parse_args()
    (prepare if args.command=='prepare' else run)()
