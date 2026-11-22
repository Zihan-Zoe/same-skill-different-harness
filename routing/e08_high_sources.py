"""Audit both Qwen skill variants at H2 High on frozen TRAIN/DEV only."""
import json
import numpy as np
from paper_router.code import e08 as e
from paper_router.code import budget_coverage as bc
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.pipeline import native_score


def collect(portfolios, split='validation', arm='skillopt'):
    assert arm in ('skillopt', 'trace2skill')
    assert split in ('train', 'validation')
    old=bc.read(bc.AUDIT)['rows'];out={};audit=[]
    for p in portfolios:
        if p['scope']!='qwen_main':continue
        bench=p['manifest']['benchmark'];slug=next(s for s,(b,_) in bc.BENCHES.items() if b==bench)
        taskids=sorted({r['task_id'] for r in p['rows'] if r['split']==split})
        expected_skill={r['skill_sha256'] for r in p['rows'] if r['model']=='Qwen' and r['skill']==arm}
        assert len(expected_skill)==1
        records=[];cells=[];issues=[]
        for rep in (1,2,3):
            entries=[r for r in old if r['benchmark']==bench and r['stage']=='S9' and r['harness']=='H2' and r['budget']=='High' and r['arm']==arm and r['repeat']==rep]
            if entries:
                meta,errors=bc.old_completion(bench,'High',arm,rep);issues+=errors
                mapping={r['task_id']:r for r in entries}
                paths={tid:(e.ROOT/mapping[tid]['source'],mapping[tid]['sha256']) for tid in taskids if tid in mapping}
                summary=bc.read(e.ROOT/meta['summary']['source'])
                recorded_skill=summary.get('skill_sha256')
                if recorded_skill and recorded_skill not in expected_skill:issues.append('historical_skill_hash_mismatch')
                cells.append(dict(repeat=rep,**meta,skill_binding='matched' if recorded_skill else 'historical S9 provenance; same-skill equivalence not independently established here',runtime='historical; do not relabel as current defaults'))
            else:
                folder=bc.SWEEP/'test'/slug/'H2/High'/f'repeat_{rep}'/arm
                if not (folder/'summary.json').exists():issues.append(f'repeat{rep}_summary_missing');continue
                cfg=bc.read(folder/'effective_config.json');summary=bc.read(folder/'summary.json')
                assert summary['config_sha256']==bc.sha((folder/'effective_config.json').read_bytes())
                assert cfg['budget']==bc.BUDGETS['High'] and cfg['harness']=='H2' and cfg['arm']==arm and cfg['repeat']==rep
                assert cfg['skill_sha256'] in expected_skill
                assert cfg['target_model']=='Qwen/Qwen3.5-9B' and cfg['temperature']==0 and cfg['seed']==42 and cfg['chat_template_kwargs']=={'enable_thinking':False}
                if summary['status']!='complete' or summary.get('infra_errors'):issues.append(f'repeat{rep}_not_complete_or_infra_errors')
                paths={tid:(folder/'tasks'/tid.replace('/','__').replace(':','__')/'result.json',None) for tid in taskids}
                cells.append(dict(repeat=rep,config=bc.evidence(folder/'effective_config.json'),summary=bc.evidence(folder/'summary.json'),skill_binding='matched',resolved_runtime=cfg))
            for tid in taskids:
                if tid not in paths or not paths[tid][0].exists():issues.append(f'repeat{rep}_DEV_result_missing');continue
                path,expected_sha=paths[tid];raw=path.read_bytes();digest=bc.sha(raw)
                if expected_sha:assert digest==expected_sha
                value=json.loads(raw);assert str(value.get('task_id',value.get('id')))==tid
                for field,want in [('harness','H2'),('arm',arm)]:
                    if field in value:assert value[field]==want
                m=extract_measurements(bench,value)
                tok=m['observed_input_tokens']+m['observed_output_tokens'] if m['returned_response_tokens_count_consistent'] else None
                error=str(value.get('error','')).lower()
                context_limit_exceeded=any(t in error for t in ('maximum context length','context_length_exceeded','context limit exceeded'))
                records.append(dict(context_limit_exceeded=context_limit_exceeded,task_id=tid,repeat=rep,score=native_score(value),tokens=tok,source=str(path.relative_to(e.ROOT)),sha256=digest))
        issues=sorted(set(issues));complete=len(records)==len(taskids)*3 and not issues
        out[bench]=dict(tasks=taskids,records=records,complete=complete,issues=issues)
        audit.append(dict(benchmark=bench,model='Qwen',harness='H2',skill=arm,budget=bc.BUDGETS['High'],partition=split,partition_tasks=len(taskids),records=len(records),complete=complete,issues=issues,cells=cells))
    return out,audit


def summarize(data,tasks):
    rows=[r for r in data['records'] if r['task_id'] in set(tasks)]
    if not data['complete'] or len(rows)!=3*len(tasks):
        return dict(performance=None,mean_tokens=None,note='High audit incomplete: '+','.join(data['issues']))
    per_task=[]
    for t in tasks:
        rr=[r for r in rows if r['task_id']==t];assert {r['repeat'] for r in rr}=={1,2,3}
        per_task.append(np.mean([r['tokens'] for r in rr]) if all(r['tokens'] is not None for r in rr) else np.nan)
    known=np.isfinite(per_task)
    return dict(context_limit_executions=sum(r['context_limit_exceeded'] for r in rows),context_limit_tasks=len({r['task_id'] for r in rows if r['context_limit_exceeded']}),evaluated_executions=len(rows),performance=100*np.mean([r['score'] for r in rows]),mean_tokens=float(np.mean(per_task)) if known.all() else None,
                known_token_tasks=int(known.sum()),known_task_mean_tokens=float(np.asarray(per_task)[known].mean()) if known.any() else None,
                note=f'external measured Qwen H2 High; same {len(tasks)} DEV task IDs, 3 repeats; known cost {known.sum()}/{len(tasks)}; see source/config caveats')
