"""E11 follow-up: activate absolute prefix caps; retain the nonbinding first run."""
import json,random,time,os
from pathlib import Path
import numpy as np
from openai import OpenAI
from paper_router.code import e07 as b,e09_e11_live as o,e08 as e
from paper_router.code.audit_e08_followups import Playback
from paper_router.code.e03_features import visible_text
from paper_router.code.e03_statistics import paired_difference
D=b.RESULTS_DIR/'E11/short_prefix_v2';RAW=b.ROOT/'outputs/paper_router/E11_short_prefix_v2'
CAPS=(8,16,32)


def prepare():
    if (D/'protocol.json').exists():return b.read(D/'protocol.json')
    cfg=dict(b.read(b.RESULTS_DIR/'E11/live_protocol.json'))
    cfg.update(version='E11-short-prefix-v2',tasks=24,executions=72,prefix_caps=list(CAPS),completion_caps=[8,16,32,16384],
      parent_overrides_history=cfg['overrides'],overrides=['Same GPU0 native QA defaults; no router refitting','Fixed absolute probe caps8/16/32, final restart16384','All original24 pilot tasks; no accuracy-selected subset','Original E11 k0/full executions reused as controls, explicit different invocation'],
      motivation='V1 probe completions max27 (SQuAD) and20 (Hotpot), no256-cap hits. Follow-up activates prefix intervention; motivated by DEV resource metadata, not heldout confirmation. All v1 artifacts retained.',
      command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e11_short_prefix run')
    tasks=b.read(b.RESULTS_DIR/'E11/private/pilot.json');b.freeze(D/'private/pilot.json',tasks)
    cfg['bindings']=dict(cfg['bindings'])
    for path in (Path(__file__),D/'private/pilot.json',b.RESULTS_DIR/'E11/live_protocol.json',b.RESULTS_DIR/'E11/private/results.json'):
        cfg['bindings'][str(path.relative_to(b.ROOT))]=b.sha(path.read_bytes())
    b.freeze(D/'protocol.json',cfg);b.save(D/'availability.json',dict(original=b.read(b.RESULTS_DIR/'E11/availability.json'),new_policies=['short_'+str(v) for v in CAPS],controls='Prior E11 k0/full, no new executions',alternative_models='Still unavailable'))
    print(json.dumps(cfg,ensure_ascii=False),flush=True);return cfg


def run():
    cfg=prepare()
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    unset=[]
    for k in list(os.environ):
        if 'QWEN' in k and any(s in k for s in ('TEMPERATURE','THINKING','MAX_TOKENS','BASE_URL','MODEL')):unset.append(k);os.environ.pop(k)
    b.save(D/'environment_resolution.json',dict(unset_variables=unset,explicit_request_fields=True))
    runtime=b.read(b.RESULTS_DIR/'E11/qwen_runtime_config.json');runtime.update(capture_scope='E11 short-prefix v2 same E08-owned service',probe_caps=list(CAPS),final_max_tokens=16384);b.save(D/'qwen_runtime_config.json',runtime)
    print(json.dumps(cfg,ensure_ascii=False),flush=True)
    client=OpenAI(base_url=cfg['endpoint'],api_key='EMPTY',timeout=cfg['timeout_seconds'],max_retries=0)
    assert any(m.id==cfg['model'] for m in client.models.list().data)
    loaded={bench:b.sources(bench) for bench in b.BENCHES};cals=b.read(b.RESULTS_DIR/'E09/calibrations.json');models={bench:o.predictors(cals[bench]['entry']) for bench in b.BENCHES};rows=[]
    for task in b.read(D/'private/pilot.json'):
        bench=task['benchmark'];_,_,items,p,_=loaded[bench];item=items[task['task_id']];visible={k:item[k] for k in ('question','context')};text=visible_text(bench,visible)
        caps=list(CAPS);random.Random(b.key('42|E11short|'+bench+task['task_id'])).shuffle(caps)
        for cap in caps:
            policy='short_'+str(cap);directory=RAW/b.key(bench+'|'+task['task_id'])/policy;path=directory/'result.json'
            if path.exists():rows.append(b.read(path));continue
            rec=o.start_rec(client,cfg,directory);start=time.perf_counter();rs=time.perf_counter();initial,g=o.select(models[bench],text);router=time.perf_counter()-rs
            b.freeze(directory/'acquisition_decision.json',dict(cap=cap,policy=policy,probe=True,labels_read=False,initial_action=initial))
            rec.config=dict(cfg,max_tokens=cap);probe=b.execute(p,bench,visible,b.PROBE,rec);probe_n=len(rec.records);rec.config=cfg
            view=b.sanitize_probe(bench,probe,{'conversation.json':probe['messages']});b.save(directory/'visible_probe.json',view)
            rs=time.perf_counter();action,_=o.select(models[bench],text,view);router+=time.perf_counter()-rs
            b.freeze(directory/'final_decision.json',dict(action=action,mode='restart',labels_read=False))
            final=b.execute(p,bench,visible,action,rec)
            row=dict(**task,policy=policy,action=action,probe_count=1,probe_max_tokens=cap,**o.metric(p,bench,final['answer'],item),**o.totals(rec.records),
                probe_tokens=o.totals(rec.records[:probe_n])['tokens'],probe_completion_tokens=sum(r['usage']['completion_tokens'] for r in rec.records[:probe_n]) if all(r['usage'] for r in rec.records[:probe_n]) else None,
                probe_length_finishes=sum(r.get('finish_reason')=='length' for r in rec.records[:probe_n]),probe_answer_valid=bool(probe['answer']),probe=probe,final=final,router_seconds=router,wall_seconds=time.perf_counter()-start)
            b.save(path,row);rows.append(row);b.save(D/'progress.json',dict(completed=len(rows),expected=72));print('E11-short '+str(len(rows))+'/72 '+bench+' '+policy,flush=True)
    b.save(D/'private/results.json',rows);b.save(D/'complete.json',dict(executions=len(rows)))


def audit_report():
    from paper_router.code import report_e08_followups as report
    cfg=b.read(D/'protocol.json');rows=b.read(D/'private/results.json');assert len(rows)==72
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    cals=b.read(b.RESULTS_DIR/'E09/calibrations.json');models={bench:o.predictors(cals[bench]['entry']) for bench in b.BENCHES};loaded={bench:b.sources(bench) for bench in b.BENCHES};calls=0
    for r in rows:
        directory=RAW/b.key(r['benchmark']+'|'+r['task_id'])/r['policy'];receipts=[b.read(p) for p in sorted((directory/'requests').glob('*.json'))];calls+=len(receipts)
        assert o.totals(receipts)['tokens']==r['tokens'];assert receipts[0]['request']['max_tokens']==r['probe_max_tokens']
        for receipt in receipts:
            req=receipt['request'];assert b.sha(json.dumps(req,sort_keys=True).encode())==receipt['request_sha256'];assert req['temperature']==0 and req['seed']==42 and req['extra_body']['chat_template_kwargs']['enable_thinking'] is False
            if receipt['usage']:assert receipt['usage']['completion_tokens']<=req['max_tokens']
        _,_,items,p,_=loaded[r['benchmark']];item=items[r['task_id']];visible={k:item[k] for k in ('question','context')};reader=Playback(receipts)
        probe=b.execute(p,r['benchmark'],visible,b.PROBE,reader);view=b.sanitize_probe(r['benchmark'],probe,{'conversation.json':probe['messages']})
        assert view==b.read(directory/'visible_probe.json');action,_=o.select(models[r['benchmark']],visible_text(r['benchmark'],visible),view);assert action==r['action']
        final=b.execute(p,r['benchmark'],visible,action,reader);assert len(reader.records)==len(receipts) and final['answer']==r['final']['answer'];assert all(q['request']['max_tokens']==16384 for q in receipts[1:])
        assert o.metric(p,r['benchmark'],final['answer'],item)['exact_match']==r['exact_match']
    audit=dict(status='passed',tasks=24,executions=72,fresh_requests=calls,source_bindings_verified=True,native_response_replay=True,online_action_replay=True,request_sha256_verified=True,metrics_and_tokens_recomputed=True,final_test_opened=False)
    b.save(D/'validation_manifest.json',audit)
    controls=[dict(r,source='Prior E11 native_v1 execution') for r in b.read(b.RESULTS_DIR/'E11/private/results.json') if r['policy'] in ('fixed_k0','full_16384')]
    allrows=rows+controls;metrics=[];contrasts=[]
    for bench in b.BENCHES:
        for policy in sorted({r['policy'] for r in allrows}):
            sub=[r for r in allrows if r['benchmark']==bench and r['policy']==policy]
            metrics.append(dict(benchmark=bench,policy=policy,tasks=len(sub),performance=100*np.mean([r['exact_match'] for r in sub]),mean_tokens=np.mean([r['tokens'] for r in sub]) if all(r['tokens'] is not None for r in sub) else None,
              mean_probe_tokens=np.mean([r['probe_tokens'] for r in sub]) if all(r['probe_tokens'] is not None for r in sub) else None,mean_wall_seconds=np.mean([r['wall_seconds'] for r in sub]),probe_length_finishes=sum(r['probe_length_finishes'] for r in sub),probe_valid_answers=sum(r['probe_answer_valid'] for r in sub),action_counts=dict(__import__('collections').Counter(r['action'] for r in sub))))
        for policy in ('short_8','short_16','short_32'):
            sub={r['task_id']:r for r in allrows if r['benchmark']==bench and r['policy']==policy}
            for baseline in ('fixed_k0','full_16384'):
                base={r['task_id']:r for r in allrows if r['benchmark']==bench and r['policy']==baseline};assert set(base)==set(sub);tids=sorted(sub)
                contrasts.append(dict(benchmark=bench,policy=policy,baseline=baseline,**paired_difference([100*(sub[t]['exact_match']-base[t]['exact_match']) for t in tids],[sub[t]['group'] for t in tids])))
    e.save(D/'performance.json',metrics);e.save(D/'contrasts.json',contrasts)
    out=b.ROOT/'paper_router/report/E11/short_prefix_v2';policies=['fixed_k0','short_8','short_16','short_32','full_16384'];report.plot(metrics,policies,out/'performance');report.plot(metrics,policies,out/'tokens','mean_tokens')
    text='# E11-A：真正触及输出长度的短诊断补充\\n\\n'.replace('\\n','\n')
    text+='第一轮256/1024/16384 cap未触顶（probe最多27/20 tokens），没有比较到实际不同前缀。本轮预先固定8/16/32，覆盖同24题，不按质量选题，不改路由器。由已观察DEV资源信息触发的探索补充，不是独立确认性迁移。\n\n'
    text+=report.table(metrics,['benchmark','policy','tasks','performance','mean_tokens','mean_probe_tokens','probe_length_finishes','probe_valid_answers'])+'\n\n![Accuracy](performance.svg)\n\n![Tokens](tokens.svg)\n\n'
    for bench in b.BENCHES:
        by={r['policy']:r for r in metrics if r['benchmark']==bench}
        for policy in ('short_8','short_16','short_32'):
            r=by[policy];base=by['fixed_k0'];full=by['full_16384'];text+=f"{bench} / {policy}: 相对k0 {r['performance']-base['performance']:+.2f}pp，相对完整H1 {r['performance']-full['performance']:+.2f}pp；触顶 {r['probe_length_finishes']}/12。\n\n"
    text+='## 配置与对照差异\n\n```json\n'+json.dumps(cfg,ensure_ascii=False,indent=2)+'\n```\n\n'
    runtime=b.read(D/'qwen_runtime_config.json');text+='## Qwen Runtime Configuration\n\n'+report.table([dict(field=k,value=v) for k,v in runtime.items() if not isinstance(v,(dict,list))],['field','value'])+'\n\n'
    text+='k0/full控制复用第一轮真实执行，属于不同调用批次；相同GPU0模型、seed42、temperature0、thinking=false。短probe后最终执行始终恢复16384。费用包含probe与重新执行，墙钟含两次CPU路由函数，但不含模型加载；不声称美元或严格同费用。原14策略保留第一轮availability/参考结果。\n\n'
    text+=report.table(contrasts,['benchmark','policy','baseline','mean','ci_low','ci_high'])+'\n\nCI按canonical-group配对bootstrap2000次seed42，条件于当前拟合/执行/随机种子。短输出包含不完整格式和信息变化，模型又是完整H1训练，因此不能把变化全归为纯信息量。\n\n'
    text+='E11-B替代模型成本匹配仍未执行，缺可用API凭据和审计后的probe接口。所有当前结果是DEV探索，最终TEST保持锁定。\n\n独立核验：`'+json.dumps(audit,ensure_ascii=False)+'`。\n'
    report.write('E11','short_prefix_v2',text,['performance','tokens'],runtime)
    e.save(D/'summary.json',dict(rows=len(metrics),active_cap_records=sum(r['probe_length_finishes'] for r in rows),quality_gate='Compare with k0 and retained full-probe controls; no claim of universal prefix benefit',alternative_model_experiment='not run'))

if __name__=='__main__':
    import sys
    prepare() if sys.argv[-1]=='prepare' else audit_report() if sys.argv[-1]=='report' else run()
