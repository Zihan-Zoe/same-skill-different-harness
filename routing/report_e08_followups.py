"""Artifact-derived follow-up reports; only complete experiments may be reported."""
from collections import Counter
import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='paper-router-followups-v1'
import matplotlib.pyplot as plt
from paper_router.code import e07 as b,e08 as e
from paper_router.code.e03_statistics import paired_difference
NOTE=b.ROOT/'paper_router/report/dated/20260910'


def plot(rows,policies,path,y='performance'):
    benches=sorted({r['benchmark'] for r in rows});fig,ax=plt.subplots(figsize=(max(8,len(benches)*1.8),4.7))
    for j,policy in enumerate(policies):
        values=[next((r[y] for r in rows if r['benchmark']==bench and r['policy']==policy),None) for bench in benches]
        x=np.arange(len(benches))+(j-(len(policies)-1)/2)*.055
        color=plt.get_cmap('tab10')(j%10)
        baseline=policy in ('uniform_random','best_fixed','keep','retry','h3_revision','repair') or policy.startswith(('train_modal','modal_','E08_','H1_','H2_')) or 'random_stop' in policy
        label={'fixed_k0':'Shared k=0 (task text)','fixed_k1':'Shared k=1'}.get(policy,policy)
        ax.scatter(x,[np.nan if v is None else v for v in values],s=48,label=label,edgecolors=color,facecolors='none' if baseline else color)
    ax.set_xticks(range(len(benches)),benches);ax.set_ylabel('Accuracy / native performance (%)' if y=='performance' else y);ax.grid(axis='y',alpha=.25);ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('svg','png'):
        dest=path.with_suffix('.'+ext);fig.savefig(dest,dpi=160,metadata={'Date':None} if ext=='svg' else None)
        if ext=='svg':dest.write_text('\n'.join(line.rstrip() for line in dest.read_text().splitlines())+'\n')
    plt.close(fig)


def table(rows,fields):
    def fmt(v):return 'NA' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(fields)+' |\n|'+'|'.join(['---']*len(fields))+'|\n'+'\n'.join('| '+' | '.join(fmt(r.get(f)) for f in fields)+' |' for r in rows)


def write(stage,version,text,figures,runtime=None):
    out=b.ROOT/'paper_router/report'/stage/version;out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.md').write_text(text)
    NOTE.mkdir(parents=True,exist_ok=True);prefix=stage.lower()+'_'+version.replace('/','_')
    note=text
    for name in figures:
        for ext in ('svg','png'):
            src=out/(name+'.'+ext)
            if src.exists():shutil.copyfile(src,NOTE/(prefix+'_'+name+'.'+ext))
        note=note.replace(']('+name+'.svg)',']('+prefix+'_'+name+'.svg)')
    (NOTE/(prefix+'_analysis.md')).write_text(note)
    if runtime:
        b.save(out/'qwen_runtime_config.json',runtime);b.save(NOTE/(prefix+'_qwen_runtime_config.json'),runtime)


def calibration():
    d=e.DEST/'calibration_v1';summary=b.read(d/'summary.json');rows=b.read(d/'performance.json');contrasts=b.read(d/'contrasts.json');cfg=b.read(d/'protocol.json');cals=b.read(d/'calibrations.json')
    out=b.ROOT/'paper_router/report/E08/calibration_v1';policies=['shared_k0','shared_k0_calibrated','shared_k1','shared_k1_calibrated','uniform_random','best_fixed']
    plot(rows,policies,out/'performance');plot(rows,policies,out/'tokens','mean_tokens')
    choices=[dict(benchmark=r['benchmark'],policy=p,alpha=c['alpha'],lambda_=c['lambda_'],source_cv=c['source_family_macro_quality']) for r in cals for p,c in r['calibrations'].items()]
    text='# E08 four-model joint routing: source-family calibration and failure diagnosis\n\n'
    text+='**This calibration did not fix the transfer failure.** Equal-weighted over five benchmarks, k0 went from 39.20% to 40.89% and k1 from 44.45% to 41.60%, still below Random at 45.39% and source TRAIN strong fixed at 50.29%. Calibration parameters are not further chosen based on target DEV.\n\n'
    text+=table([dict(policy=k,performance=v) for k,v in summary['macro'].items()],['policy','performance'])+'\n\n![Performance](performance.svg)\n\n'
    text+='## Configuration and protocol\n\nLeave-one-family-out cross-validation within the four source-family TRAIN jointly selects ridge λ and shrinkage α. Each action score is shrunk toward the family-equal-weighted mean quality of the source families; α=0 is a fixed policy and cannot be called per-task adaptation. Neither TRAIN nor DEV of the outer target family enters fitting or tuning; scoring happens only after all selections are frozen. Shared01 is still the original E08 task-text/single-Qwen-evidence feature model, four models with 28 actions, no H3. The final TEST was not read.\n\n```json\n'+json.dumps(cfg,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+=f"Offline fitting took {summary['elapsed_seconds']:.2f} s, with 0 new target/optimizer calls and 0 GPU use. An independent audit replaying 720 selections passed; test records are in `tests.json`.\n\n"
    text+='| Config | Original E08 | This calibration combination |\n| --- | --- | --- |\n| Candidate set/data | Four models, 28 actions, no H3, source TRAIN | Same |\n| λ candidates | 0.1/1/10/100 | Same |\n| Regularization selection | Shared λ for k0/k1, source task/four-state weighted CV | Separate λ for k0/k1, source-family equal-weighted CV |\n| Score shrinkage | None | α=0/.25/.5/.75/1, source-family mean anchor |\n| Target family in training | No | No |\n\nThis is therefore a comparison of a preset calibration combination; the change cannot be attributed to α shrinkage alone, and scores cannot be treated as calibrated success probabilities.\n\n'
    text+=table(choices,['benchmark','policy','alpha','lambda_','source_cv'])+'\n\n## Per-benchmark results and uncertainty\n\n'+table(rows,['benchmark','policy','tasks','performance','mean_tokens'])+'\n\n'+table(contrasts,['benchmark','policy','baseline','mean','ci_low','ci_high'])+'\n\n'
    text+='CI: each task first averages its three historical executions, then a paired canonical-group bootstrap with 2000 resamples, seed42, 2.5/97.5 percentiles. Conditional on the fitted model and observed executions; excludes retraining/source-family sampling uncertainty.\n\n'
    text+='## Interpretation and limitations\n\nThe original joint routing shows clear model/action shifts on LiveMath/SimpleQA; the source strong fixed for BigCode itself scores 0, and the source strong fixed for SQuAD is below Random, showing source action preferences can also fail to transfer. See per-model and per-action distributions in `diagnosis.json`; these are post-hoc diagnostics and did not enter the calibrator. After calibration it is still clearly below its own source TRAIN-modal, so task adaptation cannot be claimed to beat constant selection. Failures may relate to source distribution differences, sample size and the current feature representation; this comparison cannot identify the causal contribution of each factor.\n\n'
    text+='![Observed token proxy](tokens.svg)\n\nResources are historically observable token subtotals, with k1 adding the Qwen diagnostic cost; missing values stay NA. This is not full dollars, GPU time or an equal-cost gain. No new API calls. All 14 E08 policies and availability are kept; the calibration and its modal are added without overwriting old results.\n\nNext: Qwen no-H3 task-text routing stays the main line; four-model joint routing does not enter the confirmatory main method for now. A new calibration needs an independently pre-registered development hypothesis and cannot be repeatedly screened on these target-family results.\n\nResults: `paper_router/resuslts/E08/calibration_v1/`; code: `paper_router/code/e08_calibrate.py`.\n'
    write('E08','calibration_v1',text,['performance','tokens'])


def live(stage):
    d=e.DEST/'live_v1' if stage=='E08' else b.RESULTS_DIR/stage
    b.read(d/'complete.json');raw=b.read(d/'private/results.json');cfg=b.read(d/('protocol.json' if stage=='E08' else 'live_protocol.json'));runtime=b.read(d/'qwen_runtime_config.json')
    rows=[];contrasts=[]
    for bench in b.BENCHES:
        for policy in sorted({r['policy'] for r in raw if r['benchmark']==bench}):
            subset=[r for r in raw if r['benchmark']==bench and r['policy']==policy];tok=[r['tokens'] for r in subset];wall=[r['wall_seconds'] for r in subset]
            rows.append(dict(benchmark=bench,policy=policy,tasks=len(subset),performance=100*np.mean([r['exact_match'] for r in subset]),mean_tokens=float(np.mean(tok)) if all(t is not None for t in tok) else None,
                mean_router_seconds=float(np.mean([r['router_seconds'] for r in subset])) if all(r.get('router_seconds') is not None for r in subset) else None,mean_wall_seconds=float(np.mean(wall)),p95_wall_seconds=float(np.quantile(wall,.95)),calls=sum(r['calls'] for r in subset),length_finishes=sum(r['length_finishes'] for r in subset),failed_calls=sum(r['failed_calls'] for r in subset),
                mean_probe_count=float(np.mean([r.get('probe_count',0) for r in subset])),action_counts=dict(Counter(r.get('action','mechanism') for r in subset))))
        main='shared_k0' if stage=='E08' else 'adaptive_gap' if stage=='E09' else 'keep' if stage=='E10' else 'fixed_k0'
        ref={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']==main}
        for policy in sorted({r['policy'] for r in raw if r['benchmark']==bench and r['policy']!=main}):
            sub={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']==policy};assert set(ref)==set(sub)
            tids=sorted(ref);groups=[ref[t]['group'] for t in tids]
            contrasts.append(dict(benchmark=bench,policy=policy,baseline=main,metric='accuracy_pp',**paired_difference([100*(sub[t]['exact_match']-ref[t]['exact_match']) for t in tids],groups)))
            if all(sub[t]['tokens'] is not None and ref[t]['tokens'] is not None for t in tids):contrasts.append(dict(benchmark=bench,policy=policy,baseline=main,metric='tokens',**paired_difference([sub[t]['tokens']-ref[t]['tokens'] for t in tids],groups)))
    b.save(d/'performance.json',e.serial(rows));b.save(d/'contrasts.json',e.serial(contrasts))
    # E09/E11 baselines are explicitly earlier E08 executions on the same pilot tasks.
    supplements=[]
    if stage in ('E09','E11'):
        previous=b.read(e.DEST/'live_v1/private/results.json');wanted={(r['benchmark'],r['task_id']) for r in raw}
        for bench in b.BENCHES:
            for policy in ('uniform_random','best_fixed','simple_fixed::Qwen','always_hybrid::Qwen'):
                sub=[r for r in previous if (r['benchmark'],r['task_id']) in wanted and r['benchmark']==bench and r['policy']==policy]
                if not sub:continue
                supplements.append(dict(benchmark=bench,policy='E08_'+policy,tasks=len(sub),performance=100*np.mean([r['exact_match'] for r in sub]),mean_tokens=float(np.mean([r['tokens'] for r in sub])) if all(r['tokens'] is not None for r in sub) else None,source='Earlier E08 fresh execution, same pilot membership; separate invocation/load'))
        b.save(d/'baseline_subset.json',e.serial(supplements))
    policies={'E08':['shared_k0','generic_task_only','additive','joint','joint_df_matched','uniform_random','best_fixed','train_modal_shared_k0'],
        'E09':['fixed_k0','fixed_k1','adaptive_gap','random_stop_source_matched','E08_uniform_random','E08_best_fixed'],
        'E10':['keep','retry','h3_revision','repair'],
        'E11':['fixed_k0','prefix_256','prefix_1024','full_16384','E08_uniform_random','E08_best_fixed']}[stage]
    version='live_v1' if stage=='E08' else 'native_v1';out=b.ROOT/'paper_router/report'/stage/version
    plot(rows+supplements,policies,out/'performance');plot(rows+supplements,policies,out/'tokens','mean_tokens');figures=['performance','tokens']
    main={'E08':'shared_k0','E09':'adaptive_gap','E10':'h3_revision','E11':'prefix_256'}[stage]
    decision=[]
    for bench in b.BENCHES:
        def val(p):return next((r['performance'] for r in rows+supplements if r['benchmark']==bench and r['policy']==p),None)
        decision.append(dict(benchmark=bench,policy=main,performance=val(main),random=val('uniform_random' if stage=='E08' else 'E08_uniform_random'),strong_fixed=val('best_fixed' if stage=='E08' else 'E08_best_fixed')))
    text=f'# {stage} native execution and analysis\n\n'+table(decision,['benchmark','policy','performance','random','strong_fixed'])+'\n\n![Performance](performance.svg)\n\n'
    for bench in b.BENCHES:
        by={r['policy']:r for r in rows+supplements if r['benchmark']==bench}
        if stage=='E08':
            q=by['shared_k0']['performance'];rnd=by['uniform_random']['performance'];fixed=by['best_fixed']['performance'];modal=by['train_modal_shared_k0']['performance']
            text+=f"{bench}: Shared k0 vs Random {q-rnd:+.2f} pp, vs source strong fixed {q-fixed:+.2f} pp, vs its own source TRAIN-modal {q-modal:+.2f} pp. "+('The point estimate beats Random, meeting the development threshold.' if q>rnd else 'The point estimate does not beat Random; the development threshold is not met.')+'\n\n'
        elif stage=='E09':
            a=by['adaptive_gap'];base=by['fixed_k0'];text+=f"{bench}: adaptive vs k0 {a['performance']-base['performance']:+.2f} pp, mean probe count {a['mean_probe_count']:.3f}. "
            if a['mean_tokens'] is not None and base['mean_tokens']:text+=f"Token change {100*(a['mean_tokens']/base['mean_tokens']-1):+.1f}%. "
            text+='This is only a point estimate from the 24-task pilot; paired CIs are in the table below.\n\n'
        elif stage=='E11':
            for name in ('prefix_256','prefix_1024'):
                a=by[name];base=by['fixed_k0'];full=by['full_16384'];text+=f"{bench} / {name}: vs k0 {a['performance']-base['performance']:+.2f} pp, vs full probe {a['performance']-full['performance']:+.2f} pp.\n\n"
    audit=b.read(d/'validation_manifest.json') if (d/'validation_manifest.json').exists() else {'status':'not yet audited'}
    text+='Independent verification: `'+json.dumps(audit,ensure_ascii=False)+'`. E10 physical request counts include the shared checkpoint only once; each branch cost still includes its own starting sunk cost.\n\n'
    text+='The completion token cap is the generation limit of a single request, not a total token limit for the whole policy; H2 recovery and post-diagnosis restarts accumulate the cost of multiple requests.\n\n'
    if stage=='E08':
        variation=[]
        for bench in b.BENCHES:
            groups={}
            for r in raw:
                if r['benchmark']==bench:groups.setdefault((r['task_id'],r['action']),[]).append(r)
            repeated=[rs for rs in groups.values() if len(rs)>1]
            varied=[rs for rs in repeated if len({r['exact_match'] for r in rs})>1]
            router={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']=='shared_k0'}
            modal={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']=='train_modal_shared_k0'}
            changes=sum(router[t]['action']!=modal[t]['action'] for t in router)
            variation.append(dict(benchmark=bench,repeated_task_action_groups=len(repeated),groups_with_accuracy_variation=len(varied),router_action_changes_from_own_modal=changes))
        b.save(d/'execution_variation.json',variation);text+=table(variation,['benchmark','repeated_task_action_groups','groups_with_accuracy_variation','router_action_changes_from_own_modal'])+'\n\nScore differences between repeated executions of the same task-action cannot be counted as routing gains; temperature 0/seed42 does not guarantee identical server output on every run. This is an execution-stability diagnostic, not an independent-repeat confidence interval.\n\n'
    text+='## Configuration and execution scope\n\nGPU0 only, Qwen3.5-9B, temperature 0, seed42, thinking=false; native QA interfaces and bound skills are used. E08 covers the full 52+55 development tasks; later stages use a pre-fixed 12+12 exploratory pilot. Underlying raw directory names may contain test, but the current E01 role is DEV; the final router TEST stays locked throughout. Source families exclude the target family, and both Hotpot views are excluded together. Target skills remain bound to that benchmark\'s historically optimized files; only router transfer is validated here, not zero-shot transfer of the whole system and skills.\n\n```json\n'+json.dumps(cfg,ensure_ascii=False,indent=2)+'\n```\n\n## Qwen Runtime Configuration\n\n'+table([dict(field=k,value=v) for k,v in runtime.items() if not isinstance(v,(dict,list))],['field','value'])+'\n\n'
    text+='All original 14 policies are kept in availability; non-executable H3/High/Low are not substituted by Default. The E08-prefixed controls in E09/E11 come from earlier independent calls on the same pilot tasks, with execution batch/load differences, and were not run concurrently with this round.\n\n## Quality and resources per policy\n\n'+table(rows,['benchmark','policy','tasks','performance','mean_tokens','mean_router_seconds','mean_wall_seconds','p95_wall_seconds','mean_probe_count','failed_calls','length_finishes'])+'\n\n'
    if supplements:text+=table(supplements,['benchmark','policy','tasks','performance','mean_tokens','source'])+'\n\n'
    text+='![Tokens](tokens.svg)\n\n'+table(contrasts,['benchmark','policy','baseline','metric','mean','ci_low','ci_high'])+'\n\nCIs are paired canonical-group bootstrap percentile intervals with 2000 resamples, seed42, conditional on this round\'s fit/execution/random seed, excluding retraining uncertainty. Random here uses real equal-probability sampling, not the offline expected Random. performance is exact match; failures stay in the denominator and unknown tokens stay NA. Wall clock includes queueing and tokens include diagnosis and recovery; neither is dollars or dedicated GPU time.\n\n'
    if stage in ('E09','E11'):
        probe_rows=[]
        for bench in b.BENCHES:
            for policy in sorted({r['policy'] for r in raw}):
                full=[r for r in raw if r['benchmark']==bench and r['policy']==policy]
                for k in (0,1):
                    sub=[r for r in full if r['probe_count']==k]
                    if not sub:continue
                    tok=[r['probe_tokens'] for r in sub]
                    probe_rows.append(dict(benchmark=bench,policy=policy,k=k,tasks=len(sub),probability=len(sub)/len(full),performance=100*np.mean([r['exact_match'] for r in sub]),mean_probe_tokens=float(np.mean(tok)) if all(v is not None for v in tok) else None,p95_probe_tokens=float(np.quantile(tok,.95)) if all(v is not None for v in tok) else None))
        b.save(d/'probe_allocation.json',e.serial(probe_rows));text+='## Probe allocation and group performance\n\n'+table(probe_rows,['benchmark','policy','k','tasks','probability','performance','mean_probe_tokens','p95_probe_tokens'])+'\n\n`fixed_k0 / fixed_k1` only fix the number of diagnoses; Shared01 still selects the final executed action, so they are not strong fixed configurations; strong fixed is E08_best_fixed. In the figures, routers use filled points and fixed/random controls hollow points. Stopping groups differ, so quality differences between groups are not interpreted causally.\n\n'
    if stage=='E08':
        text+='## Conclusion boundary\n\nThis round completed a cross-family real-execution check on two native interfaces, which does not mean all nine benchmarks are covered online. E08 actions were batch-frozen before execution; the per-row wall covers the execution stage and excludes precomputed routing CPU, so it is not a full online end-to-end latency. Per-task gains must be compared against both strong fixed and the router\'s own TRAIN-modal; beating Random is the development threshold, and falling below strong fixed is allowed. Training/action selection was frozen before execution; historical DEV had already been viewed, so this is not a new independent transfer confirmation. See also the negative four-model calibration_v1 result; local Qwen results cannot be extrapolated to joint routing.\n'
    elif stage=='E09':
        text+='## Stopper and decision\n\n'+table([dict(benchmark=k,**{x:v[x] for x in ('threshold','probe_probability','source_cost_complete','objective')}) for k,v in b.read(d/'calibrations.json').items()],['benchmark','threshold','probe_probability','source_cost_complete','objective'])+'\n\nSource cost coverage is incomplete, so the threshold was actually selected by the quality objective; a net-cost-optimal stopper cannot be claimed. A maximum of 1 probe is an explicitly restricted prototype, not complete k≤3 full adaptivity. Fixed 2/3 keep the E06 historical availability. Random stopping only matches the source mean probe count; the target distribution may drift, and it is not token matching. If net gain does not improve, keep the k0 main line and do not escalate to RL.\n'
    elif stage=='E10':
        mech=[]
        for bench in b.BENCHES:
            for pol in ('retry','h3_revision','repair'):
                sub=[r for r in raw if r['benchmark']==bench and r['policy']==pol]
                mech.append(dict(benchmark=bench,policy=pol,tasks=len(sub),repair=100*np.mean([r['original_score']==0 and r['exact_match']==1 for r in sub]),regression=100*np.mean([r['original_score']==1 and r['exact_match']==0 for r in sub]),net=100*np.mean([r['exact_match']-r['original_score'] for r in sub]),validator_performance=100*np.mean([r['validator_score'] for r in sub])))
        b.save(d/'repair_regression.json',e.serial(mech))
        text+='## Interpretation of mechanism results\n\nOn the 12 SQuAD tasks, retry, H3 and evidence re-check did not change accuracy but increased tokens. On Hotpot, H3 net-repaired 1 task relative to the same starting point (58.33%→66.67%), retry regressed 1 task, and re-check repaired 1 and regressed 1, for a net change of 0. Hotpot\'s post-H3-revision 66.67% only ties the source strong fixed on the same pilot (see the E08_best_fixed subset in E09); it does not beat strong fixed. The context-substring keep rule avoided retry/re-check regressions on these 12 tasks, but it is not a correctness judge. This small pilot supports heterogeneous gains; it cannot establish that H3 is generally effective or ineffective, nor that costly revision is worth using by default.\n\n'
        for bench in b.BENCHES:
            by={r['policy']:r for r in rows if r['benchmark']==bench};base=by['keep'];revision=by['h3_revision']
            text+=f"{bench}: total token change of H3 vs the kept starting point {100*(revision['mean_tokens']/base['mean_tokens']-1):+.1f}%.\n\n"
        text+='## Single-dimension budget results\n\nOn SQuAD, all token and recovery caps give the same quality. On Hotpot, allowing H2 one interface recovery raises 50.00% to 58.33%, and allowing three gives no further gain; H1 does not support recovery, so its recovery caps are coinciding controls. H1\'s 256-token cap is 8.33 pp below 1024/16384; all three H2 token caps give 58.33%, but shorter caps trigger more recoveries, so total tokens are actually higher. Only the QA interface budget under SkillOpt is tested here; this is not a renamed historical Low/Medium/High sweep.\n\n'
        for kind,names in [('recovery',[f'{h}_recoveries_{v}' for h in ('H1','H2') for v in (0,1,3)]),('token',[f'{h}_tokens_{v}' for h in ('H1','H2') for v in (256,1024,16384)])]:
            for metric,name in [('performance','accuracy'),('mean_tokens','tokens')]:
                fname='budget_'+kind+'_'+name;plot(rows,names,out/fname,metric);figures.append(fname);text+=f'![Budget {kind} {name}]({fname}.svg)\n\n'
        text+='## Same-checkpoint repair / regression\n\nThe starting point is fixed to `Qwen|H2|skillopt|Default`, not the source TRAIN-best fixed; this action is pre-specified in the frozen execution code. Budget controls also fix SkillOpt and only change the harness and the specified single resource cap.\n\n'+table(mech,['benchmark','policy','tasks','repair','regression','net','validator_performance'])+'\n\nThe request audit is based on per-request on-disk logs and SHAs. The old Recorder\'s in-memory checkpoint copies append messages as the session continues, so those copies are not treated as the actually sent payload; usage, request IDs, responses and costs were checked field by field against the immutable per-request logs, and historical checkpoints were not modified. The validator makes no extra model calls, but the CPU time of its string check was not recorded separately, so full end-to-end time closure is not claimed. H3 uses the native outcome-blind prompt with empty-revision fallback; retry is one fresh generation, and repair is one same-context evidence re-check with no new retrieval tool. The extra call cap is the same but actual tokens differ, so this cannot be called equal cost. The validator only checks for a non-empty context substring, independent of correctness, and is not a reliable correctness verifier. Branches share the actual H2 checkpoint and its sunk cost; repair is not inferred across independent re-runs.\n\nBudget turn controls share the real first response; H1 does not support recovery, so H1 variants with different recovery caps are coinciding controls. Token controls are fresh independent generations that change only the token cap, with timeout and recovery rules unchanged. Token/turn cap hits and actual consumption are in the results; causality cannot be inferred from the cap-hit subset alone. This round only explains QA interface recovery and same-context re-check, and does not yet cover tool-turn mechanisms for FullWiki retrieval or code execution.\n'
    else:
        text+='## Meaning of prefixes and coverage gaps\n\nIn this round probes generated at most 27 (SQuAD) / 20 (Hotpot) tokens, so none of 256/1024/16384 was hit and all three levels actually completed the full H1. This round therefore provides no real prefix-length scaling evidence; the 8/16/32 supplement added afterwards is saved in E11/short_prefix_v2.\n\nAbsolute generation caps of 256/1024/16384 are used: the restricted H1 output is actually obtained first, then the fixed E08 router restarts the final action; outputs that already finished are kept, with no slicing by future total length or keeping only surviving samples. Changing the cap may itself change the output, so this is a restricted-diagnosis policy comparison, not an intervention-free truncation of the same full trajectory. The fixed k1 model is trained on full H1, so short outputs also have feature distribution shift, which is not attributed to a pure information effect.\n\nE11-B multi-model cost matching has still not been run: there is no audited online probe interface for alternative models and no fully comparable diagnostic cost. E11 cannot be declared fully complete, and cheap/expensive is not inferred from model names. The main line can keep k0, with the alternative-model comparison as an explicit gap.\n'
    text+='\nResults: `'+str(d.relative_to(b.ROOT))+'`; raw responses are kept only in ignored outputs and were not uploaded.\n'
    b.save(d/'summary.json',e.serial(dict(decision=decision,rows=len(rows),strategies=len({r['policy'] for r in raw}),tasks=len({(r['benchmark'],r['task_id']) for r in raw}))))
    write(stage,version,text,figures,runtime)

def overview():
    dirs={'E08':e.DEST/'live_v1',**{s:b.RESULTS_DIR/s for s in ('E09','E10','E11')},'E11_short':b.RESULTS_DIR/'E11/short_prefix_v2'}
    checks={s:b.read(d/'validation_manifest.json') for s,d in dirs.items()}
    assert all(x['status']=='passed' for x in checks.values())
    stages=[dict(stage=s,tasks=x.get('unique_tasks',x.get('tasks')),records=x['executions'],physical_requests=x['fresh_requests'],status='Completed current native scope') for s,x in checks.items()]
    text='# E08-E11 execution summary report (2026-09-10)\n\n**The currently executable scope is complete: E08 two native live runs and four-model offline calibration, E09 single-probe stopping prototype, E10 QA mechanism comparison, E11-A restricted diagnosis. E11-B was not run, so E11 cannot be called fully complete.**\n\n'+table(stages,['stage','tasks','records','physical_requests','status'])+'\n\n'
    cleanup=dirs['E11_short']/'gpu_cleanup.json'
    cleanup_note='The GPU0 server exited and released GPU memory after all runs completed.' if cleanup.exists() else 'GPU cleanup record not yet saved.'
    text+=f"This round made {sum(x['fresh_requests'] for x in checks.values())} actual model generation requests in total, and all per-request accounts passed verification. {cleanup_note}\n\n"
    text+='E08 covers 52 SQuAD and 55 Hotpot Context DEV tasks; E09-E11 each use the previously frozen 12+12 pilot. Only GPU0 was used, and the final router TEST was not unsealed. E08 online interfaces for the other 7 benchmarks are not yet in place; four-model online probe interfaces and API credentials are still missing.\n\n'
    live=b.read(dirs['E08']/'summary.json')['decision'];text+='## E08: live task-text routing runs\n\n'+table(live,['benchmark','performance','random','strong_fixed'])+'\n\nBoth router point estimates beat uniform Random, meeting the user-specified development threshold, but both paired intervals cross zero. On SQuAD, 15 tasks got actions different from the router\'s own TRAIN-modal, averaging 1.92 pp lower; on Hotpot all actions match modal. It therefore cannot be claimed that per-task selection has been shown to beat strong fixed. After four-model calibration, k0=40.89% and k1=41.60%, still below Random at 45.39%: joint cross-model transfer is unresolved.\n\n'
    text+='## E09: adaptive stopping\n\nThe threshold selected on source data stops at k0 for every pilot task, adding neither accuracy nor tokens; SQuAD 91.67%, Hotpot 66.67%. This is a negative result that degenerates to text routing and shows no adaptive-diagnosis gain. At most one probe; source costs are incomplete, so the threshold was actually chosen by quality and is not called net-cost optimal.\n\n'
    text+='## E10: same-state revision and single-dimension budgets\n\nThe starting point is SkillOpt+H2, not TRAIN strong fixed. On SQuAD, revision gives no quality gain; on Hotpot, H3 repairs 1/12 tasks with no regressions, 58.33%→66.67%, but still only ties strong fixed, with tokens roughly doubled. Retry regresses 1 task, and re-check repairs and regresses 1 each; the legal context-substring keep rule avoided the corresponding regressions in this pilot.\n\nOne interface recovery for Hotpot H2 helps, and increasing to three gives no extra gain. H1\'s 256-token cap lowers accuracy; the three H2 generation caps give the same accuracy, but the 256 cap triggers more recoveries, so actual total tokens are higher. A cap is not actual consumption, nor full dollar cost.\n\n'
    rows=b.read(dirs['E11']/'performance.json');text+='## E11-A: diagnosis under absolute generation caps\n\n'+table(rows,['benchmark','policy','performance','mean_tokens','mean_router_seconds','mean_wall_seconds'])+'\n\n'
    for bench in b.BENCHES:
        by={r['policy']:r for r in rows if r['benchmark']==bench}
        for name in ('prefix_256','prefix_1024','full_16384'):
            r=by[name];base=by['fixed_k0'];text+=f"{bench} / {name}: vs k0 {r['performance']-base['performance']:+.2f} pp, token change {100*(r['mean_tokens']/base['mean_tokens']-1):+.1f}%.\n\n"
    short=b.read(dirs['E11_short']/'performance.json')
    text+='In the first round none of the three levels was hit (probes at most 27/20 tokens), so it is not a comparison of actual prefix lengths. A supplement with pre-registered 8/16/32 caps keeps the original router and all 24 tasks; this supplement was triggered by DEV resource observations and is exploratory only.\n\n'+table(short,['benchmark','policy','performance','mean_tokens','probe_length_finishes','probe_valid_answers'])+'\n\n'
    refs=[r for r in b.read(b.RESULTS_DIR/'E09/baseline_subset.json') if r['policy'] in ('E08_uniform_random','E08_best_fixed')]
    text+='Random/strong fixed references from earlier real executions on the same pilot:\n\n'+table(refs,['benchmark','policy','performance','mean_tokens'])+'\n\n'
    text+='This is an experiment that restarts after an actually restricted H1 generation, not reading future trajectories and slicing by percentage; a router trained on full H1 has distribution shift when used on short probes. E11-B lacks usable alternative-model API credentials and an audited online probe/cost interface and has not been run; scattered historical tokens or model names cannot substitute for cost-matching evidence.\n\n'
    text+='## Written decisions and limitations\n\nKeep Qwen no-H3 task-text k0 as the main development setting; four-model joint routing, extra probes and H3 remain as controls, and local gains from this round are not promoted to general conclusions. The existing 14 policy definitions are kept; E09-E11 mechanism prototypes and the original E08 reference controls are clearly distinguished in availability. Per-task adaptation gains still need independent confirmation, and the E13 final TEST stays locked.\n\nCIs use a canonical-group paired bootstrap with 2000 resamples, seed42, conditional on the current fit, execution and random seed. Tokens include actual requests, and wall clock includes server queueing; E08 precomputed routing CPU and E10 string-validator CPU are not fully timed, so full end-to-end time/dollar closure is not claimed. Target skills are historical benchmark-specific training artifacts, so only router transfer is tested here.\n\n'
    text+='## Artifacts\n\n'
    links=[('E08 live runs','E08/live_v1/analysis.md'),('E08 four-model calibration','E08/calibration_v1/analysis.md'),('E09 stopper','E09/native_v1/analysis.md'),('E10 mechanisms and budgets','E10/native_v1/analysis.md'),('E11 first round (caps not hit)','E11/native_v1/analysis.md'),('E11 short-prefix supplement','E11/short_prefix_v2/analysis.md')]
    for label,path in links:text+=f'- [{label}]({path})\n'
    text+='\nCode is in `paper_router/code/` and results in `paper_router/resuslts/`; raw responses are in ignored `outputs/paper_router/` and are not uploaded. 8 tests passed, and per-request SHA, native response, score and cost audits passed for every stage. 25 in-memory request copies in E10 show appended-session messages; the actually sent logs are complete, costs were checked against per-request logs, and checkpoints were not rewritten.\n'
    (b.ROOT/'paper_router/report/E08_E11_summary.md').write_text(text)
    note=text
    for _,path in links:note=note.replace(']('+path+')','](../../../report/'+path+')')
    (NOTE/'paper_router_e08_e11_summary.md').write_text(note)
    b.save(b.RESULTS_DIR/'E08_E11_sequence/final_summary.json',dict(stages=stages,final_test_opened=False,remaining=['E08 other7 native adapters','E09 k2/k3 not evaluated under this fit','E11B alternative-model cost-matched probes'],complete_scope='Available preregistered native substudies, not all possible plan conditions'))


if __name__=='__main__':
    import sys
    calibration() if sys.argv[-1]=='calibration' else overview() if sys.argv[-1]=='overview' else live(sys.argv[-1])
