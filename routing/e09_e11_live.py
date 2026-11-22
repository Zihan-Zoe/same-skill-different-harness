"""Sequential E09 stopping, E10 checkpoint mechanisms, E11 bounded-probe pilot.

Only existing GPU0. No future outcomes in choices. Original DEV pilot membership.
"""
import copy,json,random,time,os
from pathlib import Path
import numpy as np
from openai import OpenAI
from paper_router.code import e07 as b,e08 as e,e08_learning as l,e08_live
from paper_router.code.e03_features import visible_text,vectorize
from paper_router.code.e06_inputs import evidence_features
from paper_router.code.e05_features import features_from_visible
from paper_router.code.e09_prepare import gap,stop_rule


def predictors(entry):
    return b.checked(entry['model_path'],entry['model_sha256']),b.checked(entry['kernel_path'],entry['kernel_sha256'])

def select(loaded,text,probe=None):
    case,kernels=loaded
    view=features_from_visible(probe) if probe is not None else None
    f=np.asarray([evidence_features(text,[])]+[evidence_features(text,[view] if view is not None else [])]*3)
    cache=l.predict_grid(kernels['shared01'],f);policy='shared_k1' if probe is not None else 'shared_k0'
    lam=case['policies'][policy]['lambda_'];z=cache[lam][:,case['indices']]
    choice=int(l.select(case,policy,[text],f,{'shared01':cache})[0])
    return case['actions'][choice],float(gap(z[:1])[0])

def totals(records):
    known=all(r.get('usage') is not None for r in records)
    return dict(tokens=sum(r['usage']['prompt_tokens']+r['usage']['completion_tokens'] for r in records) if known else None,
                calls=len(records),failed_calls=sum(r['status']!='ok' for r in records),
                length_finishes=sum(r.get('finish_reason')=='length' for r in records),
                request_wall_seconds=sum(r['wall_seconds'] for r in records))

def metric(p,bench,answer,item):return p.score(answer,item['answers'] if bench=='SQuAD' else item['answer'])

def start_rec(client,cfg,directory):
    if list((directory/'requests').glob('*.json')):raise RuntimeError('Partial execution requires reconciliation: '+str(directory))
    return b.Recorder(client,cfg,directory/'requests')

def pilot():
    return [dict(benchmark=bench,**t) for bench in b.BENCHES for t in b.sources(bench)[1]]

def config(stage):
    cfg=dict(b.read(e08_live.DEST/'protocol.json'))
    cfg.update(version=stage+'-native-v1',parent='E08/live_v1',tasks=24,executions=384 if stage=='E10' else 96,scope='Original deterministic E07 DEV12 per benchmark, not new final TEST',
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e09_e11_live '+stage,
        experiment_overrides={'E09':'kmax1 source-OOF gap stopping; no generation changes','E10':'Same-checkpoint H2/retry/H3/repair; recovery caps0/1/3; separate completion caps256/1024/16384','E11':'Independent bounded H1 probes at absolute completion caps256/1024/16384; fixed E08 k1 used without prefix refitting, final execution Default16384'}[stage])
    cfg['bindings']=dict(cfg['bindings']);cfg['bindings'][str(Path(__file__).relative_to(b.ROOT))]=b.sha(Path(__file__).read_bytes())
    cfg['parent_overrides_history']=cfg['overrides']
    cfg['overrides']=['Reuse running E08 GPU0 service only; no service changes','Native QA/base Qwen defaults with explicit per-request exceptions below','Original E07 DEV12 per benchmark; target router TEST locked',cfg['experiment_overrides']]
    cfg['completion_caps']=[256,1024,16384] if stage in ('E10','E11') else [16384]
    cfg['recovery_caps']=[0,1,3] if stage=='E10' else [3]
    cfg['alternative_api_preflight']={'environment_credentials':False,'local_dotenv_credentials':False,'audit_note':'Presence-only check on 2026-09-10; no credentials displayed'}
    cfg['availability']='Original14 rows retained from E08 live; mechanism-specific strategies supplement, not replace roster. No H3 in routing action space; E10 H3 diagnostic branch only.'
    b.freeze(b.RESULTS_DIR/stage/'private/pilot.json',pilot())
    for path in (b.RESULTS_DIR/stage/'private/pilot.json',b.RESULTS_DIR/'E09/calibrations.json',b.RESULTS_DIR/'E09/protocol.json'):
        cfg['bindings'][str(path.relative_to(b.ROOT))]=b.sha(path.read_bytes())
    b.freeze(b.RESULTS_DIR/stage/'live_protocol.json',cfg)
    b.save(b.RESULTS_DIR/stage/'availability.json',dict(original14=[dict(r,status='reference_only' if r['status']=='available' else r['status'],source_status=r['status'],source='E08 live; not a new stage-specific execution') for r in b.read(e08_live.DEST/'availability.json')],fixed_k2_k3='Unavailable under E08 Shared01 kmax1; E06 historical different fit',
        alternative_probe_models='Not run: no audited alternative-model online probe/cost adapter; no inferred dollar rates',prefix_interpretation='Bounded generation/restart intervention, not slicing a future full trajectory'))
    print(json.dumps(cfg),flush=True);return cfg

def routing(stage,cfg,client,loaded):
    D=b.RESULTS_DIR/stage;raw=b.ROOT/'outputs/paper_router'/stage;rows=[]
    calibrations=b.read(b.RESULTS_DIR/'E09/calibrations.json')
    model={bench:predictors(calibrations[bench]['entry']) for bench in b.BENCHES}
    for task in b.read(D/'private/pilot.json'):
        bench=task['benchmark'];_,_,items,p,_=loaded[bench];item=items[task['task_id']];visible={k:item[k] for k in ('question','context')};text=visible_text(bench,visible)
        policies=['fixed_k0','fixed_k1','adaptive_gap','random_stop_source_matched'] if stage=='E09' else ['fixed_k0','prefix_256','prefix_1024','full_16384']
        random.Random(b.key('42|'+stage+bench+task['task_id'])).shuffle(policies)
        for policy in policies:
            directory=raw/b.key(bench+'|'+task['task_id'])/policy;path=directory/'result.json'
            if path.exists():rows.append(b.read(path));continue
            rec=start_rec(client,cfg,directory);start=time.perf_counter();rs=time.perf_counter();action,g=select(model[bench],text);router_seconds=time.perf_counter()-rs
            cal=calibrations[bench]
            use=(policy=='fixed_k1' or (policy=='adaptive_gap' and bool(stop_rule([g],cal['threshold'])[0])) or
                 (policy=='random_stop_source_matched' and random.Random(b.key('42|random-stop|'+bench+task['task_id'])).random()<cal['probe_probability']) or stage=='E11' and policy!='fixed_k0')
            cap=256 if policy=='prefix_256' else 1024 if policy=='prefix_1024' else 16384
            decision=dict(policy=policy,gap=g,probe=bool(use),probe_max_tokens=cap,labels_read=False,threshold=cal['threshold'] if stage=='E09' else None)
            b.freeze(directory/'acquisition_decision.json',decision);probe=None;probe_count=0
            if use:
                rec.config=dict(cfg,max_tokens=cap);probe=b.execute(p,bench,visible,b.PROBE,rec);probe_count=len(rec.records);rec.config=cfg
                view=b.sanitize_probe(bench,probe,{'conversation.json':probe['messages']});b.save(directory/'visible_probe.json',view)
                rs=time.perf_counter();action,_=select(model[bench],text,view);router_seconds+=time.perf_counter()-rs
            b.freeze(directory/'final_decision.json',dict(action=action,labels_read=False,mode='restart'))
            final=b.execute(p,bench,visible,action,rec)
            row=dict(**task,policy=policy,action=action,probe_count=int(use),probe_max_tokens=cap,probe_tokens=totals(rec.records[:probe_count])['tokens'],probe_length_finishes=sum(r.get('finish_reason')=='length' for r in rec.records[:probe_count]),probe_answer_valid=bool(probe and probe['answer']),
                **metric(p,bench,final['answer'],item),**totals(rec.records),wall_seconds=time.perf_counter()-start,router_seconds=router_seconds,probe=probe,final=final)
            b.save(path,row);rows.append(row);b.save(D/'progress.json',dict(completed=len(rows),expected=96))
            print(stage+' '+str(len(rows))+'/96 '+bench+' '+policy,flush=True)
    b.save(D/'private/results.json',rows);b.save(D/'complete.json',dict(executions=len(rows)))

REFLECTION={'SQuAD':'Perform exactly one outcome-blind reflection. You receive no evaluator result or gold answer. Recheck the context and return only the revised span inside <answer>...</answer>.',
'Hotpot Context':'Reflect once without evaluator output or gold answer. Recheck the evidence and return the revised <answer>...</answer>.'}
REPAIR='Re-execute the evidence check using only the supplied context: locate support for each part of the question, then return a repaired concise answer inside <answer>...</answer>. No evaluator or gold answer is available.'
RECOVERY={'SQuAD':'The answer interface was empty or invalid. Return one concise context-supported span inside <answer>...</answer>.',
'Hotpot Context':'No valid final answer was produced. Use available evidence and return <answer>short answer</answer>.'}

def one(rec,messages,p):
    error=''
    try:response,_=rec.call(messages);answer=p.extract_answer(response,True)
    except RuntimeError as exc:
        if 'Indeterminate' in str(exc):raise
        response='';answer='';error=str(exc)
    return dict(answer=answer,error=error,messages=messages+[dict(role='assistant',content=response)])

def mechanisms(cfg,client,loaded):
    D=b.RESULTS_DIR/'E10';raw=b.ROOT/'outputs/paper_router/E10';rows=[]
    for task in b.read(D/'private/pilot.json'):
        bench=task['benchmark'];_,_,items,p,_=loaded[bench];item=items[task['task_id']];visible={k:item[k] for k in ('question','context')}
        directory=raw/b.key(bench+'|'+task['task_id']);checkpoint=directory/'checkpoint.json'
        if checkpoint.exists():cp=b.read(checkpoint)
        else:
            rec=start_rec(client,cfg,directory/'checkpoint');start=time.perf_counter()
            final=b.execute(p,bench,visible,'Qwen|H2|skillopt|Default',rec)
            cp=dict(final=final,records=rec.records,wall_seconds=time.perf_counter()-start);b.save(checkpoint,cp)
        first_answer=p.extract_answer(cp['final']['messages'][2]['content'],True) if len(cp['final']['messages'])>2 else ''
        jobs=[('keep','revision'),('retry','revision'),('h3_revision','revision'),('repair','revision')]
        jobs += [(f'{h}_recoveries_{cap}','turn') for h in ('H1','H2') for cap in (0,1,3)]
        jobs += [(f'{h}_tokens_{cap}','token') for h in ('H1','H2') for cap in (256,1024,16384)]
        random.Random(b.key('42|e10|'+bench+task['task_id'])).shuffle(jobs)
        for policy,kind in jobs:
            sub=directory/policy;path=sub/'result.json'
            if path.exists():rows.append(b.read(path));continue
            rec=start_rec(client,cfg,sub);start=time.perf_counter();original=cp['final']['answer'];shared=cp['records'];sharedwall=cp['wall_seconds'];error='';answer=original
            b.freeze(sub/'decision.json',dict(policy=policy,kind=kind,checkpoint_sha256=b.sha(checkpoint.read_bytes()),labels_read=False))
            if kind=='revision':
                if policy!='keep':
                    messages=copy.deepcopy(cp['final']['messages'] if policy!='retry' else cp['final']['messages'][:2])
                    if policy!='retry':messages.append(dict(role='user',content=REFLECTION[bench] if policy=='h3_revision' else REPAIR))
                    out=one(rec,messages,p);answer=out['answer'];error=out['error']
                    if policy=='h3_revision' and not answer:answer=original # exact historical H3 empty-revision fallback
            elif kind=='turn':
                h,_,value=policy.split('_');cap=int(value);answer=first_answer;original=first_answer
                shared=cp['records'][:1];sharedwall=sum(r['wall_seconds'] for r in shared);messages=copy.deepcopy(cp['final']['messages'][:3])
                for _ in range(cap if h=='H2' else 0):
                    if answer:break
                    messages.append(dict(role='user',content=RECOVERY[bench]));out=one(rec,messages,p);messages=out['messages'];answer=out['answer'];error=out['error']
            else:
                h,_,value=policy.split('_');cap=int(value);shared=[];sharedwall=0.;rec.config=dict(cfg,max_tokens=cap)
                out=b.execute(p,bench,visible,'Qwen|'+h+'|skillopt|Default',rec);answer=out['answer'];error=out['error']
            wall=time.perf_counter()-start;allrecords=shared+rec.records
            # Legal validator: context-supported nonempty substring; never reads evaluator.
            context=visible['context'] if isinstance(visible['context'],str) else '\n'.join(p['title']+' '+''.join(p['sentences']) for p in visible['context'])
            validator=bool(answer.strip()) and answer.strip().lower() in context.lower()
            retained=answer if validator else original
            row=dict(**task,policy=policy,kind=kind,answer=answer,error=error,**metric(p,bench,answer,item),
                original_score=metric(p,bench,original,item)['exact_match'],validator_score=metric(p,bench,retained,item)['exact_match'],validator_accept=validator,
                **totals(allrecords),extra_tokens=totals(rec.records)['tokens'],wall_seconds=sharedwall+wall,extra_wall_seconds=wall,
                checkpoint_shared=kind!='token',scope='same checkpoint branch' if kind!='token' else 'fresh token-cap execution')
            b.save(path,row);rows.append(row);b.save(D/'progress.json',dict(completed=len(rows),expected=384));print('E10 '+str(len(rows))+'/384 '+policy,flush=True)
    b.save(D/'private/results.json',rows);b.save(D/'complete.json',dict(executions=len(rows)))

def run(stage):
    assert (e08_live.DEST/'complete.json').exists(),'Finish E08 live first'
    assert (e.DEST/'calibration_v1/summary.json').exists(),'Finish E08 calibration first'
    if stage=='E10':assert (b.RESULTS_DIR/'E09/complete.json').exists()
    if stage=='E11':assert (b.RESULTS_DIR/'E10/complete.json').exists()
    cfg=config(stage)
    unset=[]
    for name in list(os.environ):
        if 'QWEN' in name and any(x in name for x in ('TEMPERATURE','THINKING','MAX_TOKENS','BASE_URL','MODEL')):unset.append(name);os.environ.pop(name)
    b.save(b.RESULTS_DIR/stage/'environment_resolution.json',dict(unset_variables=unset,explicit_requests=True))
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    import paper_router.code.e07_cost as cost
    cost.DEST=b.RESULTS_DIR/stage;cost.runtime(cfg)
    runtime=b.read(cost.DEST/'qwen_runtime_config.json');runtime.update(capture_scope=stage+' same E08 GPU0 service',version_note='Existing installed version, actual same serve flags and revision; service restarted for E08');b.save(cost.DEST/'qwen_runtime_config.json',runtime)
    client=OpenAI(base_url=cfg['endpoint'],api_key='EMPTY',timeout=cfg['timeout_seconds'],max_retries=0)
    assert any(m.id==cfg['model'] for m in client.models.list().data)
    loaded={bench:b.sources(bench) for bench in b.BENCHES}
    mechanisms(cfg,client,loaded) if stage=='E10' else routing(stage,cfg,client,loaded)

if __name__=='__main__':
    import sys
    run(sys.argv[-1])
