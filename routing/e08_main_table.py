"""Add reproducible E08 main tables without refitting or executing models."""
import json
from pathlib import Path
import numpy as np
from paper_router.code import e08 as e

D=e.DEST/'main_table_v3'
R=e.ROOT/'paper_router/report/E08'
COMMAND='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e08_main_table'


def num(x):
    return 'NA' if x is None else f'{x:.2f}'


def table(rows):
    lines=['| Benchmark | Strategy | n | Performance % | Mean total tokens | Known-task mean tokens (coverage) | Context-limit executions / total (tasks) | Status / interpretation |',
           '|---|---|---:|---:|---:|---:|---|---|']
    labels={'shared_k0':'Router k=0', 'shared_k1':'Router k=1', 'shared_k0_calibrated':'Router k=0 calibrated', 'shared_k1_calibrated':'Router k=1 calibrated', 'uniform_random':'Random', 'best_fixed':'TRAIN-best fixed'}
    for r in rows:
        label=labels.get(r['policy'], r['policy'])
        if r['policy'].startswith('always_hybrid_max_budget::'):
            label='H2 + High / SkillOpt / '+r['policy'].split('::')[1]
        partial=(num(r.get('known_task_mean_tokens'))+f" ({r['known_token_tasks']}/{r['tasks']})") if 'known_token_tasks' in r else '—'
        context=f"{r['context_limit_executions']}/{r['evaluated_executions']} ({r['context_limit_tasks']} tasks)" if 'context_limit_executions' in r else 'unaudited / NA'
        lines.append(f"| {r['benchmark']} | {label} | {r['tasks']} | {num(r.get('performance'))} | {num(r.get('mean_tokens'))} | {partial} | {context} | {r.get('note','')} |")
    return '\n'.join(lines)


def attach(path, body):
    start='<!-- E08_MAIN_TABLE_START -->';end='<!-- E08_MAIN_TABLE_END -->'
    s=path.read_text()
    block=start+'\n\n'+body+'\n\n'+end
    if start in s:
        a,rest=s.split(start,1);_,b=rest.split(end,1);s=a+block+b
    else:
        first,sep,rest=s.partition('\n');s=first+'\n\n'+block+'\n'+rest
    path.write_text(s)


def run():
    cfg=dict(command=COMMAND,seed=42,operation='Post-hoc DEV summary only; no fits, API calls or GPU use; no final TEST evaluation.',
        oracle='Per task max over the SAME frozen candidate set, AFTER averaging each action over repeats 1,2,3. No best-repeat selection. Finite-sample optimistic diagnostic, not a deployable policy or true population ceiling.',
        oracle_cost='Selected-action observed execution tokens; quality ties choose lexicographically first action, independent of cost. Includes failed-task actions. Excludes omniscient selection and exhaustive measurement costs; not deployable cost. Missing preserved with coverage.',
        high='Per-model SkillOpt H2 High. Add audited Qwen High as external fixed control on identical DEV IDs without expanding or refitting frozen routers. Historical collection differences explicitly retained. Other models remain unavailable unless measured.',
        costs='Historical observed token subtotals, including probe for k1. Unknown remains NA. No dollars or historical wall time. Live metrics kept separate.',
        baseline='Frozen source-TRAIN best fixed and frozen routers unchanged. All original 14 strategy rows remain in original reports.',
        runtime='No new Qwen runtime. Historical runtime/config retained in parent E08 protocol and runtime audit.')
    print(json.dumps(cfg,ensure_ascii=False),flush=True)
    ps,bank,strata,audit=e.load_inputs()
    old=e.io.read(e.DEST/'performance.json')['rows']
    from paper_router.code.e08_high_reference import collect,summarize
    high,high_audit=collect(ps)
    e.save(D/'high_source_audit.json',high_audit)
    e.save(D/'qwen_runtime_config.json',dict(scope='Historical external H2 High references; no new execution',cells=high_audit))
    e.save(D/'private/high_records.json',high)
    rows=[];oracles={};oraclecost={};oraclechoices=[];checks=[];bindings={}
    for f in e.io.read(e.DEST/'fit_manifest.json')['cases']:
        p=next(p for p in ps if p['scope']==f['scenario'] and p['manifest']['benchmark']==f['benchmark'])
        base=e.partition(p,bank,'validation')
        case=e.io.checked(f['model_path'],f['model_sha256'])
        e.io.checked(f['selection_path'],f['selection_sha256'])
        bindings[f['model_path']]=f['model_sha256'];bindings[f['selection_path']]=f['selection_sha256']
        ids=[base['actions'].index(a) for a in case['actions']]
        y=base['quality'][:,ids];assert np.isfinite(y).all()
        oracle=y.max(axis=1)
        assert case['actions']==sorted(case['actions'])
        choices=np.argmax(y,axis=1)  # deterministic lexicographic tie; never choose by held-out cost
        chosen_tokens=base['tokens'][:,ids][np.arange(len(y)),choices]
        known=np.isfinite(chosen_tokens)
        cost=float(chosen_tokens.mean()) if known.all() else None
        identity={k:f[k] for k in ('scenario','benchmark','condition','model_stratum')}
        key=tuple(identity.values());oracles[key]=float(100*oracle.mean());oraclecost[key]=dict(mean_tokens=cost,known_token_tasks=int(known.sum()),known_task_mean_tokens=float(chosen_tokens[known].mean()) if known.any() else None)
        oraclechoices.append(dict(**identity,tasks=base['tasks'],actions=[case['actions'][i] for i in choices],quality=oracle,tokens=chosen_tokens))
        matching=[r for r in old if all(r[k]==v for k,v in identity.items()) and r['subgroup']=='all']
        selected=[r for r in matching if r['policy'] in ('shared_k0','shared_k1','uniform_random','best_fixed') or r['policy'].startswith('always_hybrid_max_budget')]
        for r in selected:
            assert r['tasks']==len(oracle)
            if r['policy']=='uniform_random':
                assert np.isclose(r['performance'], 100*y.mean()), 'Candidate/task mismatch in Random replay'
            if r['policy']=='best_fixed':
                a=next(iter(r['action_counts']));assert np.isclose(r['performance'],100*base['quality'][:,base['actions'].index(a)].mean())
            assert r['performance']<=100*oracle.mean()+1e-8, (identity,r['policy'])
            rows.append(dict(**identity,policy=r['policy'],tasks=r['tasks'],performance=r['performance'],mean_tokens=r['mean_tokens'],note='deployable; historical resource proxy',actions=r['action_counts']))
            if r['policy'].startswith('always_hybrid_max_budget'):
                hs=summarize(high[f['benchmark']],base['tasks'])
                assert np.isclose(hs['performance'],r['performance'])
                if r['mean_tokens'] is not None:assert np.isclose(hs['mean_tokens'],r['mean_tokens'])
                rows[-1].update({k:hs[k] for k in ('context_limit_executions','context_limit_tasks','evaluated_executions')})
        if not any(r['policy'].startswith('always_hybrid_max_budget') for r in selected):
            models=e.MODELS if f['model_stratum']=='all_models' else [f['model_stratum']]
            for model in models:
                values=summarize(high[f['benchmark']],base['tasks']) if model=='Qwen' else dict(performance=None,mean_tokens=None,note='unavailable: no audited High sweep for this API model')
                rows.append(dict(**identity,policy='H2 + High / SkillOpt / '+model,tasks=len(oracle),**values))
        rows.append(dict(**identity,policy='Observed per-task Oracle [post-hoc]',tasks=len(oracle),performance=100*oracle.mean(),**oraclecost[key],note=f'post-hoc selected-action cost only; known cost {known.sum()}/{len(y)}; {len(ids)} candidates; lexical ties; excludes all-candidate evaluation'))
        checks.append(dict(**identity,tasks=len(oracle),candidates=len(ids),oracle_dominates_all_selected_policies=True))
    cfg['input_audit']=audit;cfg['frozen_bindings']=bindings
    e.save(D/'config.json',cfg);e.save(D/'performance.json',rows)
    e.save(D/'private/oracle_choices.json',oraclechoices)
    # New calibration shares exactly the original all-model no-H3 candidate set.
    cal=e.io.read(e.DEST/'calibration_v1/performance.json');calrows=[]
    for bench in sorted({r['benchmark'] for r in cal}):
        for r in cal:
            if r['benchmark']==bench and r['policy'] in ('shared_k0_calibrated','shared_k1_calibrated','uniform_random','best_fixed'):
                assert r['performance'] <= oracles['cross_model_shared_skills',bench,'without_h3','all_models']+1e-8
                calrows.append(dict(r,note='historical; k1 includes one Qwen probe'))
        n=next(r['tasks'] for r in cal if r['benchmark']==bench)
        calrows.extend([dict(benchmark=bench,policy='H2 + High (SkillOpt; per model)',tasks=n,performance=None,mean_tokens=None,note='unavailable: Default candidate set'),
            dict(benchmark=bench,policy='Observed per-task Oracle [post-hoc]',tasks=n,performance=oracles['cross_model_shared_skills',bench,'without_h3','all_models'],**oraclecost['cross_model_shared_skills',bench,'without_h3','all_models'],note='same 28 candidates; selected-action execution cost only; non-deployable')])
    calrows=[r for r in calrows if r['policy']!='H2 + High (SkillOpt; per model)']
    for r in rows:
        if r['scenario']=='cross_model_shared_skills' and r['condition']=='without_h3' and r['model_stratum']=='all_models' and r['policy'].startswith('H2 + High'):
            calrows.append(r)
    calrows.sort(key=lambda r:r['benchmark'])
    e.save(D/'calibration_main_table.json',calrows)
    live=e.io.read(e.DEST/'live_v1/performance.json');liverows=[]
    for bench in sorted({r['benchmark'] for r in live}):
        for r in live:
            if r['benchmark']==bench and r['policy'] in ('shared_k0','uniform_random','best_fixed'):
                liverows.append(dict(r,note='fresh measured execution; Random is sampled'))
        n=next(r['tasks'] for r in live if r['benchmark']==bench)
        for label,reason in [('H2 + High (SkillOpt; Qwen)','unavailable: no live High execution'),('Observed per-task Oracle [post-hoc]','unavailable: live schedule does not exhaust every task × candidate; historical Oracle is not substituted')]:
            liverows.append(dict(benchmark=bench,policy=label,tasks=n,performance=None,mean_tokens=None,note=reason))
    for bench in sorted({r['benchmark'] for r in live}):
        tasks=high[bench]['tasks']
        liverows.append(dict(benchmark=bench,policy='H2 + High / Qwen [historical DEV supplement]',tasks=len(tasks),**summarize(high[bench],tasks)))
        liverows.append(dict(benchmark=bench,policy='Oracle [historical DEV supplement, NOT live]',tasks=len(tasks),performance=oracles['qwen_main',bench,'without_h3','Qwen'],**oraclecost['qwen_main',bench,'without_h3','Qwen'],note='historical repeat means and selected-action cost; not live execution'))
    liverows.sort(key=lambda r:r['benchmark'])
    e.save(D/'live_main_table.json',liverows)
    intro='## Main table: quality, resources and post-hoc selection space\n\nRouter keeps both k=0 and k=1; TRAIN-best is selected using source TRAIN only. H2 + High fixes SkillOpt and the model, and does not select the model from evaluation scores. The first four categories are deployable policies; Oracle is a separate post-hoc reference and takes no part in training, tuning or model selection. The original 14 comparisons and availability are all retained.\n\nPerformance keeps the native metric of each benchmark; not every benchmark uses binary accuracy. Historical tokens are an observed resource proxy, missing values are NA, and this is not a complete dollar cost. Oracle first averages the three repeats of each action, then takes the per-task maximum; it still carries finite-sample selection optimism and cannot be treated as a strict theoretical upper bound or mixed with the conservative crossfit reference. Oracle tokens are the execution cost of the post-hoc selected action itself; quality ties are broken by lexicographic action name, not by picking the lowest evaluation cost. It excludes the cost of obtaining all candidate scores and does not represent a deployable routing cost; missing costs remain NA, and coverage is reported. H2 + High serves as an external fixed reference on the same tasks and need not be in the frozen routing candidate set; Oracle is therefore not guaranteed to exceed the external High control.\n'
    # Use exactly the same complete benchmarks for the cost of every policy aggregate.
    qr=[r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3']
    policies=('shared_k0','shared_k1','uniform_random','best_fixed','H2 + High / SkillOpt / Qwen','Observed per-task Oracle [post-hoc]')
    complete_benchmarks=sorted(b for b in {r['benchmark'] for r in qr} if all(any(r['benchmark']==b and r['policy']==p and r['mean_tokens'] is not None for r in qr) for p in policies))
    aggregate=[]
    for policy in policies:
        rr=[r for r in qr if r['benchmark'] in complete_benchmarks and r['policy']==policy]
        aggregate.append(dict(policy=policy,benchmarks=len(rr),tasks=sum(r['tasks'] for r in rr),macro_mean_tokens=float(np.mean([r['mean_tokens'] for r in rr])),task_weighted_mean_tokens=sum(r['tasks']*r['mean_tokens'] for r in rr)/sum(r['tasks'] for r in rr)))
    e.save(D/'cost_aggregate.json',dict(scope='Qwen no H3; same complete-case benchmarks for all policies; historical observed token proxy',benchmarks=complete_benchmarks,rows=aggregate,all_nine_complete=False))
    cost_text='\n## Is H2 High actually the most expensive?\n\nCompared only on the common subset where the cost of every policy is complete: '+', '.join(complete_benchmarks)+'. Values below are historical observed tokens and cannot be extrapolated to all nine benchmarks or to dollar cost; equal benchmark weighting gives the small Amazon sample the same weight, so task-weighted means are reported as well.\n\n| Strategy | Benchmark equal-weight tokens | Task-weighted tokens |\n|---|---:|---:|\n'
    for a in aggregate:cost_text+=f"| {a['policy']} | {a['macro_mean_tokens']:.2f} | {a['task_weighted_mean_tokens']:.2f} |\n"
    cost_text+='\nUnder both aggregations on this complete subset, H2 + High is not the highest; Router k=0 and k=1 are both above it. The nine-benchmark total cannot be reliably ranked because of missing costs. High is a cap on per-request output, turns and timeout, not a fixed consumption.\n\n## Context-limit overflows and actual cost\n\nThe main table adds context-limit executions / total executions and the number of affected tasks; this is a final error flag at the task-repeat level, not the number of server-side request rejections. BigCode High is 1/24 executions (1/8 tasks), SimpleQA High is 1/192 (1/64 tasks). Other policies not audited item by item are marked unaudited, not zero.\n\nA context-limit overflow means input length plus the reserved output cap exceeded the server context window; it does not mean actual generation or whole-execution cost reached the maximum. Both errors required at least 32769 input + 32768 reserved output tokens, above the 65536 context limit. Requests can be rejected before generation, and costs of earlier calls that did occur must still be kept; missing usage is filled with neither 0 nor the max budget. Quality keeps the original failure score in the denominator, and cost columns keep completeness flags.\n'
    body=intro+cost_text
    groups=sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in rows})
    for scope,condition,model in groups:
        body+=f'\n### {scope} / {condition} / {model}\n\n'+table([r for r in rows if (r['scenario'],r['condition'],r['model_stratum'])==(scope,condition,model)])+'\n'
    body+='\n## Configuration and validation\n\nCommand: `'+COMMAND+'`. This run only recomputes frozen DEV results, with no new training, inference, sampling overrides or GPU use. split seed=42; the original E08 config and historical Qwen runtime are kept, and historical parameters are not rewritten to current defaults. Source configs: `paper_router/resuslts/E08/protocol.json`, `historical_runtime_audit.json`, `qwen_runtime_config.json`; the config of this run and input hashes: `paper_router/resuslts/E08/main_table_v3/config.json`. The final TEST is not evaluated. Candidate sets, sample counts, frozen model/decision hashes, and that Oracle is not below any same-set policy are each verified.\n'
    body+='\n## Interpretation\n\nThe gap between Oracle and best fixed describes the observed complementarity among configurations; it does not prove that task text can predict this complementarity. The gap between Router and best fixed measures the extra value of the current per-task selection; external Qwen H2 + High measurements on the same DEV tasks are now added; the candidate sets of the original Router/Random/best fixed and Oracle stay frozen, with no High retraining. Uncertainty from different collection batches, implementations, old skill bindings and runtimes is documented in high_source_audit.json, so this is not a strict causal control that changes only the budget. The maximum cap does not guarantee the most tokens or the best quality. Other API models still have no audited High results. The real-execution Oracle lacks full candidate coverage and is not back-filled with historical results. The conservative reference remains in the original E02 report and is not replaced by the optimistic Oracle here.\n'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,scope in zip(axes,('qwen_main','cross_model_shared_skills')):
        subset=[r for r in rows if r['scenario']==scope and r['condition']=='without_h3' and r['model_stratum'] in ('Qwen' if scope=='qwen_main' else 'all_models',)]
        benches=sorted({r['benchmark'] for r in subset})
        for policy,marker in [('shared_k0','o'),('shared_k1','s'),('uniform_random','^'),('best_fixed','D'),('Observed per-task Oracle [post-hoc]','x')]:
            vals=[next(r['performance'] for r in subset if r['benchmark']==b and r['policy']==policy) for b in benches]
            ax.plot(benches,vals,marker=marker,linestyle='none',label=policy,markerfacecolor='none' if policy in ('uniform_random','best_fixed') else None)
        ax.set_title(scope+' / no H3 (frozen candidates)');ax.set_ylabel('Performance (%)');ax.tick_params(axis='x',rotation=20);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=3);fig.tight_layout();fig.savefig(R/'main_table_v1.svg');plt.close(fig)
    svg=R/'main_table_v1.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    body+='\n![Quality comparison on the same candidate set; Oracle is a post-hoc reference](main_table_v1.svg)\n'
    body+='\n## Qwen Runtime Configuration for H2 High\n\n| Source | max tokens / max turns / timeout | Temperature / seed / thinking | Run records and comparability |\n|---|---|---|---|\n| New sweep: BigCode, Hotpot Context, Hotpot FullWiki, SQuAD, SimpleQA | 32768 / 60 / 720s | 0 / 42 / false | effective_config, skill hash and completion records checked; exact config saved in high_source_audit.json |\n| Historical S9: Amazon, LiveMath, Spreadsheet, UCSB | High budget in the per-cell manifest | Historical actual records used; uncaptured items unknown | History not overwritten with current defaults; identity of the old implementation and skill not fully proven here |\n\nModel Qwen/Qwen3.5-9B; vLLM was not started and no new model calls were made in this run. Values not captured by these historical cells, such as vLLM serve flags and model revision, remain unknown. The full source config is saved separately in main_table_v3/qwen_runtime_config.json.\n'
    body+='\n## Actual extent of missing costs\n\nQwen H2 + High performance on all nine benchmarks has three repeats and results on the same DEV tasks; complete mean tokens are available for 5/9. BigCode lacks complete tokens for 1/8 tasks and SimpleQA for 1/64; the table lists known-task means and coverage separately, which must not be read as the overall mean; Spreadsheet and UCSB captured no recoverable complete tokens. The Qwen non-H3 cost of the Oracle is available for 7/9, with Spreadsheet and UCSB still lacking raw measurements. The other three models have no audited High sweep, and nothing is fabricated to fill them in.\n'
    fig,ax=plt.subplots(figsize=(12,5))
    subset=[r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3']
    benches=sorted({r['benchmark'] for r in subset})
    for policy,marker in [('shared_k0','o'),('uniform_random','^'),('best_fixed','D'),('H2 + High / SkillOpt / Qwen','s'),('Observed per-task Oracle [post-hoc]','x')]:
        vals=[next(r['mean_tokens'] for r in subset if r['benchmark']==b and r['policy']==policy) for b in benches]
        ax.plot(benches,[v if v is not None else np.nan for v in vals],marker=marker,linestyle='none',label=policy,markerfacecolor='none' if policy in ('uniform_random','best_fixed','H2 + High / SkillOpt / Qwen') else None)
    ax.set_yscale('log');ax.set_ylabel('Mean observed tokens (log scale)');ax.set_title('Qwen no H3; High external control; Oracle selected-action cost only')
    ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout()
    fig.savefig(R/'main_table_cost.svg');plt.close(fig)
    svg=R/'main_table_cost.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    body+='\n![Resource comparison: missing values not plotted; Oracle shows only the cost of the selected action](main_table_cost.svg)\n'

    (R/'main_table_v1.md').write_text('# E08 five-way main comparison\n\n'+body)
    attach(R/'analysis.md',cost_text+'\n## Five-way main table\n\nThe full historical candidate-set main table for Router / Random / TRAIN-best / H2 + High / Observed Oracle is complete; see [main table and configuration notes](main_table_v1.md). The external Qwen H2 + High baseline on the same DEV tasks and the selected-action tokens of the Oracle are added; Oracle remains non-deployable, and other models stay NA where missing.\n\n'+table([r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3']))
    attach(R/'calibration_v1/analysis.md',intro+'\n'+table(calrows))
    attach(R/'live_v1/analysis.md',intro+'\n'+table(liverows)+'\n\nThe live-run report lists the H2 + High from the historical DEV supplement separately; it is not a new live execution and must not be described as part of the same live batch; tokens in the other live main-table rows are actual records; the original detailed table also includes mean/p95 wall time, which includes queueing and excludes precomputed routing preparation, so it is not full end-to-end time. Historical Oracle values must not be filled into live-run quality columns.')
    note=e.ROOT/'paper_router/report/dated/20260910/paper_router_e08_main_table.md'
    note.write_text('# E08 main table completion\n\n'+body.replace('(main_table_v1.svg)','(paper_router_e08_main_table.svg)').replace('(main_table_cost.svg)','(paper_router_e08_main_table_cost.svg)'))
    (note.parent/'paper_router_e08_main_table.svg').write_bytes((R/'main_table_v1.svg').read_bytes())
    (note.parent/'paper_router_e08_main_table_cost.svg').write_bytes((R/'main_table_cost.svg').read_bytes())
    e.save(D/'validation.json',dict(status='passed',cases=checks,rows=len(rows),calibration_rows=len(calrows),live_rows=len(liverows),final_test_evaluated=False))
    print(json.dumps(dict(status='passed',cases=len(checks),rows=len(rows),high=[dict(benchmark=b,complete=v['complete'],issues=v['issues']) for b,v in high.items()])))

if __name__=='__main__':run()
