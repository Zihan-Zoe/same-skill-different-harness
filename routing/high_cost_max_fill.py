"""User-requested maximum-based sensitivity for isolated context-limit costs.

Never changes quality, choices, measured costs, training or the final TEST.
"""
import json
from pathlib import Path
import numpy as np
from paper_router.code import e08 as e
from paper_router.code.e08_high_candidate import D,R,HIGH
from paper_router.code.cost_audit import extract_measurements


def run():
    dest=D/'max_fill';cfg=dict(rule='Only one affected DEV task per benchmark, and only context-limit missing repeats. Fill each missing repeat with max(32768 High per-call output cap, recorded input+output subtotal, largest complete H2 High repeat total on same benchmark DEV). Average 3 repeats then tasks. This is a maximum-based proxy sensitivity, NOT measured consumption or a proven whole-run upper bound.',output_cap=32768,scope='Frozen DEV only; no refits/decisions/quality changes',command='uv run --no-sync python -m paper_router.code.high_cost_max_fill')
    print(json.dumps(cfg),flush=True)
    high=e.io.read(D/'private/high_validation.json');vectors=e.io.read(D/'private/vectors.json');original=e.io.read(D/'performance.json');actions=e.io.read(D/'candidate_manifest.json')['actions'];hi=actions.index(HIGH)
    fills=[];estimates={};changedtasks={}
    for b,record in high.items():
        rr=record['records'];missing=[r for r in rr if r['tokens'] is None]
        if not missing:continue
        if len({r['task_id'] for r in missing})!=1 or not all(r['context_limit_exceeded'] for r in missing):continue
        maximum=max(r['tokens'] for r in rr if r['tokens'] is not None)
        working={}
        for r in rr:
            t=r['tokens']
            if t is None:
                path=e.ROOT/r['source'];assert e.io.sha(path.read_bytes())==r['sha256']
                m=extract_measurements(b,e.io.read(path));observed=sum(x for x in (m['observed_input_tokens'],m['observed_output_tokens']) if x is not None)
                t=max(32768,observed,maximum)
                fills.append(dict(benchmark=b,repeat=r['repeat'],known_usage_subtotal=observed,largest_complete_repeat=maximum,estimated_repeat_total=t,source_sha256=r['sha256']))
            working[r['task_id'],r['repeat']]=t
        estimates[b]={tid:np.mean([working[tid,rep] for rep in (1,2,3)]) for tid in record['tasks']}
        changedtasks[b]={r['task_id'] for r in missing}
    bybench={v['benchmark']:v for v in vectors};results=[]
    for row in original:
        r=dict(row,estimated_mean_tokens=row['mean_tokens'],imputed_high_choices=0,cost_is_estimated=False)
        b=r['benchmark'];v=bybench[b]
        if b in estimates:
            assert r['subgroup']=='all'
            c=np.asarray(v['candidate_tokens'],dtype=float);y=np.asarray(v['candidate_quality'],dtype=float)
            tids=[t.removeprefix(b+'::') for t in v['tasks']]
            for i,t in enumerate(tids):c[i,hi]=estimates[b][t]
            n=len(c);policy=r['policy']
            if policy=='observed_oracle':choices=y.argmax(axis=1);tokens=c[np.arange(n),choices];affected=sum(t in changedtasks[b] and choices[i]==hi for i,t in enumerate(tids))
            else:
                f=e.io.read(D/'private'/e.io.key(e.family(b))/(e.io.key(b)+'_decisions.json'));d=f['decisions'][policy]
                if 'weights' in d:
                    tokens=c@np.asarray(d['weights']);affected=sum(t in changedtasks[b] for t in tids) if d['weights'][hi]>0 else 0
                elif 'external_action' in d:tokens=np.asarray(v['tokens'][policy],dtype=float);affected=0
                else:
                    choices=np.asarray(d['choices']);tokens=c[np.arange(n),choices];affected=sum(t in changedtasks[b] and choices[i]==hi for i,t in enumerate(tids))
            r.update(estimated_mean_tokens=float(tokens.mean()) if np.isfinite(tokens).all() else None,imputed_high_choices=int(affected),cost_is_estimated=bool(affected))
        results.append(r)
    e.save(dest/'protocol.json',cfg);e.save(dest/'fills.json',fills);e.save(dest/'performance.json',results)
    assert len(fills)==2
    main=[]
    for b in ('BigCode','SimpleQA'):
        selected={r['policy']:r for r in results if r['benchmark']==b and r['subgroup']=='all'}
        router=selected['router_k0'];h=selected['always_hybrid_max_budget::Qwen']
        main.append(dict(benchmark=b,router_tokens=router['estimated_mean_tokens'],high_estimated_tokens=h['estimated_mean_tokens'],router_relative_token_change_pct=100*(router['estimated_mean_tokens']/h['estimated_mean_tokens']-1)))
    e.save(dest/'summary.json',dict(rows=main,quality_changed=False,decisions_changed=False,original_measurements_changed=False))
    body='## Single-Task Context-Limit Overflow: Max-Fill Cost Imputation (Estimate)\n\nAt the user\'s request, context-limit overflow records are imputed for the single affected task in each benchmark. Each missing repeat takes `max(32768, tokens already recorded for this execution, max total tokens of a complete High execution on the same benchmark)` and is then averaged with the other two repeats. 32768 must not be treated as a physical upper bound on the cost of a whole H2 chain; this section is only an imputation sensitivity analysis and cannot support a claim of a full resource advantage.\n\n| Benchmark | Imputed missing repeat | High mean tokens per task (estimate) | Router mean tokens per task | Router vs High (estimate) |\n|---|---:|---:|---:|---:|\n'
    for r in main:
        value=next(x['estimated_repeat_total'] for x in fills if x['benchmark']==r['benchmark'])
        body+=f"| {r['benchmark']} | {value} | {r['high_estimated_tokens']:.2f} | {r['router_tokens']:.2f} | {r['router_relative_token_change_pct']:+.2f}% |\n"
    body+='\nQuality, failure denominators, fitting, and all selections are unchanged. The original measured tokens remain NA, and the new estimated column does not pose as a measurement. Random, Oracle, and other policies that use this High cost are imputed in the same way; large unrecorded ranges such as Spreadsheet/UCSB do not use this rule. Results are saved in `paper_router/resuslts/E08/high_candidate_v1/max_fill/`.\n'
    for path in (R/'analysis.md',e.ROOT/'paper_router/report/dated/20260910/paper_router_high_candidate_v1.md'):
        text=path.read_text();start='<!-- HIGH_MAX_FILL_START -->';end='<!-- HIGH_MAX_FILL_END -->';block=start+'\n'+body+'\n'+end
        if start in text:
            a,z=text.split(start,1);_,b=z.split(end,1);text=a+block+b
        else:
            first,_,rest=text.partition('\n');text=first+'\n\n'+block+'\n'+rest
        path.write_text(text)
    (R/'max_fill.md').write_text('# High Cost Imputation\n\n'+body)
    print(json.dumps(main),flush=True)

if __name__=='__main__':run()
