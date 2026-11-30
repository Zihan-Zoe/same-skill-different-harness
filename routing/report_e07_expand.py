"""Audit expanded E07; separate new DEV executions from previously inspected pilot."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code import report_e07 as old
from paper_router.code import e07_expand as ex
from paper_router.code.e07 import read,save,BENCHES,key
from paper_router.code.paths import ROOT,RESULTS_DIR
from paper_router.code.pipeline import sha
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e06_inputs import evidence_features
from paper_router.code.e05_features import features_from_visible
from paper_router.code.e06_learning import select_scaling_actions
from paper_router.code.e03_features import visible_text

REPORT=ROOT/'paper_router/report/E07/expanded_v1'
CORE=('uniform_random','best_fixed','shared_k0','shared_k1','train_modal_k0','train_modal_k1')
LABEL=dict(old.LABELS,train_modal_k0='TRAIN-modal k0 fixed',train_modal_k1='TRAIN-modal k1 fixed')
SOLID={'shared_k0','shared_k1','additive','joint','joint_df_matched','generic_task_only','length_rule'}


def audit():
    old.DEST=ex.DEST;old.RAW=ex.RAW;old.sources=ex.expanded_sources;old.selected_action=ex.selected_action
    rows=old.audit()
    plan=read(ex.DEST/'private/task_schedule.json')
    pilot=read(RESULTS_DIR/'E07/private/task_schedule.json')
    assert len(rows)==1494 and len(plan)==83
    assert not {(r['benchmark'],r['task_id']) for r in plan}&{(r['benchmark'],r['task_id']) for r in pilot}
    for b in BENCHES:
        source=next(m for m in read(RESULTS_DIR/'E06/h3_accuracy_v1/selection_manifest.json')['selections'] if m['case']=='without_h3__qwen_main__'+b.replace(' ','_'))
        allids=set(read(ROOT/source['path'])['tasks'])
        assert {r['task_id'] for r in plan+pilot if r['benchmark']==b}==allids
    verify_train_modal()
    manifest=read(ex.DEST/'validation_manifest.json')
    manifest.update(all_remaining_dev_verified=True,no_pilot_task_overlap=True,train_modal_recomputed=True)
    save(ex.DEST/'validation_manifest.json',manifest)
    return rows


def verify_train_modal():
    probe_bank=read(RESULTS_DIR/'E05/probes.json')
    mode_audit=[]
    for b in BENCHES:
        bundle,_,items,_,_=ex.ORIGINAL_SOURCES(b)
        train=[r for r in probe_bank if r['benchmark']==b and r['split']=='train']
        tids=sorted({r['task_id'] for r in train})
        for k in (0,1):
            if k==0:
                features=[evidence_features(visible_text(b,items[t]),[],bundle['feature_schema']) for t in tids]
            else:
                features=[evidence_features(visible_text(b,items[r['task_id']]),[features_from_visible(r['visible'])],bundle['feature_schema']) for r in train]
            choices=select_scaling_actions(bundle['scaling'],features,k=k,policy='shared')
            counts=dict(Counter(bundle['actions'][int(i)] for i in choices))
            control=read(ex.DEST/'train_modal_controls.json')[b]['train_modal_k'+str(k)]
            assert counts==control['prediction_counts']
            assert ex.modal(counts,bundle['actions'])==control['action']
            mode_audit.append(dict(benchmark=b,k=k,train_tasks=len(tids),predictions=len(choices),modal_action=control['action'],counts=counts))
    save(ex.DEST/'train_modal_validation.json',dict(status='passed',recomputed_from_train_only=True,rows=mode_audit))


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['benchmark'],r['policy']].append(r)
    summaries=[];contrasts=[]
    for (b,p),rs in sorted(groups.items()):
        rs.sort(key=lambda r:r['task_id']);all_tokens=all(r['tokens'] is not None for r in rs)
        summaries.append(dict(benchmark=b,policy=p,tasks=len(rs),groups=len({r['group'] for r in rs}),
            accuracy=100*float(np.mean([r['exact_match'] for r in rs])),f1=100*float(np.mean([r['f1'] for r in rs])),
            mean_tokens=float(np.mean([r['tokens'] for r in rs])) if all_tokens else None,
            mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in rs])),median_wall_seconds=float(np.median([r['wall_seconds'] for r in rs])),
            p95_wall_seconds=float(np.quantile([r['wall_seconds'] for r in rs],.95)),
            p99_wall_seconds=float(np.quantile([r['wall_seconds'] for r in rs],.99)),max_wall_seconds=max(r['wall_seconds'] for r in rs),
            mean_router_ms=1000*float(np.mean([r['router_seconds'] for r in rs])),
            calls=sum(r['calls'] for r in rs),failed_calls=sum(r['failed_calls'] for r in rs),final_errors=sum(bool(r['error']) for r in rs),
            empty_answers=sum(not r['answer'] for r in rs),length_finishes=sum(r['length_finishes'] for r in rs),
            budget_violations=sum(r['budget_violations'] for r in rs),probe_tokens=sum(r['probe_tokens'] or 0 for r in rs) if all(r['probe_tokens'] is not None for r in rs) else None,
            probe_share=sum(r['probe_tokens'] or 0 for r in rs)/sum(r['tokens'] for r in rs) if all_tokens else None,
            restarts=sum(r['restart'] for r in rs),keeps=sum(r['keep'] for r in rs),action_counts=dict(Counter(r['action'] for r in rs))))
        if p in SOLID:
            for baseline in ('uniform_random','best_fixed','train_modal_k0','train_modal_k1','shared_k0'):
                if p==baseline:continue
                ref=sorted(groups[b,baseline],key=lambda r:r['task_id'])
                assert [r['task_id'] for r in rs]==[r['task_id'] for r in ref]
                for metric in ('exact_match','tokens'):
                    if any(r[metric] is None for r in rs+ref):continue
                    factor=100 if metric=='exact_match' else 1
                    stat=paired_difference([factor*(r[metric]-s[metric]) for r,s in zip(rs,ref)],[r['group'] for r in rs])
                    contrasts.append(dict(benchmark=b,policy=p,baseline=baseline,metric=metric,**stat))
    return summaries,contrasts


def figures(summaries):
    REPORT.mkdir(parents=True,exist_ok=True)
    policies=sorted({r['policy'] for r in summaries});colors={p:plt.get_cmap('tab20')(i) for i,p in enumerate(policies)}
    fig,ax=plt.subplots(figsize=(13,6))
    for i,p in enumerate(policies):
        rs=[next(r for r in summaries if r['benchmark']==b and r['policy']==p) for b in BENCHES]
        ax.scatter(np.arange(2)+(i-(len(policies)-1)/2)*.024,[r['accuracy'] for r in rs],s=65,
            facecolors=[colors[p]] if p in SOLID else 'none',edgecolors=[colors[p]],label=LABEL.get(p,p))
    ax.set(xticks=[0,1],xticklabels=['SQuAD (40 tasks)','Hotpot Context (43 tasks)'],ylabel='Fresh exact-match accuracy (%)',ylim=(-3,103),title='E07 expansion: all remaining DEV tasks, no H3')
    ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(REPORT/f'accuracy.{ext}',dpi=160)
    plt.close(fig)
    for field,name,xlabel in [('mean_tokens','quality_tokens','Mean total measured tokens'),('mean_wall_seconds','quality_wall','Mean client wall time (s; shared GPU load)')]:
        fig,axs=plt.subplots(1,2,figsize=(12,5))
        for ax,b in zip(axs,BENCHES):
            for r in summaries:
                if r['benchmark']!=b or r[field] is None:continue
                p=r['policy'];ax.scatter(r[field],r['accuracy'],s=65,facecolors=[colors[p]] if p in SOLID else 'none',edgecolors=[colors[p]],label=LABEL.get(p,p))
                if p in ('shared_k0','shared_k1','uniform_random'):ax.annotate(LABEL[p],(r[field],r['accuracy']),fontsize=7,xytext=(3,5),textcoords='offset points')
            ax.set(title=b,xlabel=xlabel,ylabel='Accuracy (%)');ax.grid(alpha=.2)
        handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.16),ncol=4,fontsize=7);fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(REPORT/f'{name}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    for f in REPORT.glob('*.svg'):f.write_text('\n'.join(line.rstrip() for line in f.read_text().splitlines())+'\n')


def main():
    rows=audit();summaries,contrasts=summarize(rows);figures(summaries)
    cfg=read(ex.DEST/'protocol.json');controls=read(ex.DEST/'train_modal_controls.json')
    save(ex.DEST/'summary.json',dict(status='completed_expanded_dev',rows=summaries));save(ex.DEST/'contrasts.json',contrasts)
    identical=defaultdict(list)
    for task in read(ex.DEST/'private/task_schedule.json'):
        for policy in task['policies']:
            folder=ex.RAW/key(task['benchmark']+'|'+task['task_id'])/policy/'requests'
            for path in sorted(folder.glob('*.json')):
                q=read(path)
                if q['status']=='ok':
                    identical[q['request_sha256']].append(dict(benchmark=task['benchmark'],task_hash=key(task['task_id']),policy=policy,response_sha256=sha(q['text'].encode()),finish_reason=q['finish_reason'],completion_tokens=(q['usage'] or {}).get('completion_tokens')))
    variations=[dict(request_sha256=h,calls=len(v),response_variants=len({r['response_sha256'] for r in v}),records=v) for h,v in identical.items() if len(v)>1 and len({r['response_sha256'] for r in v})>1]
    save(ex.DEST/'identical_request_variation.json',dict(interpretation='Exact same serialized request fields and same endpoint produced different responses; underlying cause not isolated. Do not attribute this to different routing decisions.',request_groups_with_variation=len(variations),groups=variations))
    length_cases=[dict(benchmark=r['benchmark'],policy=r['policy'],task_hash=key(r['task_id']),action=r['action'],length_finishes=r['length_finishes'],tokens=r['tokens'],wall_seconds=r['wall_seconds'],accuracy=r['exact_match']) for r in rows if r['length_finishes']]
    save(ex.DEST/'length_finish_audit.json',length_cases)
    failures=[dict(benchmark=r['benchmark'],policy=r['policy'],task_hash=key(r['task_id']),action=r['action'],accuracy=r['exact_match'],f1=r['f1'],error=r['error'],empty=not bool(r['answer'])) for r in rows if r['exact_match']!=1 or r['error']]
    save(ex.DEST/'failure_audit.json',failures)
    def tab(headers,rs):return old.table(headers,rs)
    primary=tab(['Benchmark','Policy','Accuracy','Mean tokens','Wall median / P95 / max(s)'],[
        [r['benchmark'],LABEL[r['policy']],f"{r['accuracy']:.2f}%",'NA' if r['mean_tokens'] is None else f"{r['mean_tokens']:.1f}",f"{r['median_wall_seconds']:.2f} / {r['p95_wall_seconds']:.2f} / {r['max_wall_seconds']:.2f}"] for r in summaries if r['policy'] in CORE])
    comparison=tab(['Benchmark','Router','Reference','Δ Accuracy (pp)','95% paired CI'],[
        [r['benchmark'],LABEL[r['policy']],LABEL[r['baseline']],f"{r['mean']:+.2f}",f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"] for r in contrasts if r['metric']=='exact_match' and r['policy'] in ('shared_k0','shared_k1')])
    learned_rows=[]
    for r in summaries:
        if r['policy'] in ('additive','joint'):
            c=next(x for x in contrasts if x['benchmark']==r['benchmark'] and x['policy']==r['policy'] and x['baseline']=='best_fixed' and x['metric']=='exact_match')
            learned_rows.append([r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",len(r['action_counts']),f"{c['mean']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]"])
    learned_table=tab(['Benchmark','Text router','Accuracy','Actions','Δ pp vs strong fixed [95% CI]'],learned_rows)
    cost_rows=[]
    for b in BENCHES:
        r=next(x for x in summaries if x['benchmark']==b and x['policy']=='shared_k1')
        r0=next(x for x in summaries if x['benchmark']==b and x['policy']=='shared_k0')
        probe=r['probe_tokens']/r['tasks'] if r['probe_tokens'] is not None else None
        final=r['mean_tokens']-probe if r['mean_tokens'] is not None and probe is not None else None
        cost_rows.append([b,round(probe,2) if probe is not None else 'NA',round(final,2) if final is not None else 'NA',round(r0['mean_tokens'],2) if r0['mean_tokens'] is not None else 'NA'])
    cost_table=tab(['Benchmark','k1 probe mean tokens','k1 final mean tokens','k0 final mean tokens'],cost_rows)
    full=tab(['Benchmark','Policy','Accuracy','F1','Mean tokens','Actions'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['f1']:.2f}%",'NA' if r['mean_tokens'] is None else f"{r['mean_tokens']:.1f}",len(r['action_counts'])] for r in summaries])
    conclusions=[];actions=[]
    for b in BENCHES:
        rs={r['policy']:r for r in summaries if r['benchmark']==b}
        r=rs['shared_k1'];r0=rs['shared_k0'];rnd=rs['uniform_random'];fixed=rs['best_fixed'];mode=rs['train_modal_k1']
        extra=100*(r['mean_tokens']/r0['mean_tokens']-1) if r['mean_tokens'] is not None and r0['mean_tokens'] else None
        conclusions.append(f"- **{b}**: k=1 {r['accuracy']:.2f}%, random {rnd['accuracy']:.2f}%, strong fixed {fixed['accuracy']:.2f}%, TRAIN-modal k1 fixed {mode['accuracy']:.2f}%. "
            +('Meets the development threshold of beating the random point estimate.' if r['accuracy']>rnd['accuracy'] else 'Does not meet the development threshold of beating the random point estimate.')
            +f" k=1 vs k=0 accuracy change {r['accuracy']-r0['accuracy']:+.2f} pp; token change "+('NA' if extra is None else f'{extra:+.1f}%')+'.'
            +f" k=0/k=1 use {len(r0['action_counts'])}/{len(r['action_counts'])} distinct actions, respectively.")
        for name,control in controls[b].items():actions.append([b,name,control['action'],control['train_tasks'],control['predictions_per_task'],json.dumps(control['prediction_counts'])])
    long_table=tab(['Benchmark','Policy','Task hash','Truncations','Total tokens','Wall(s)','EM'],[[r['benchmark'],r['policy'],r['task_hash'],r['length_finishes'],r['tokens'],round(r['wall_seconds'],2),r['accuracy']] for r in length_cases]) if length_cases else 'No length finish in this run.'
    coverage=tab(['Scope','Status this run','Remaining work'],[
        ['SQuAD','40 new + 12 first-round = all 52 DEV','Final test locked; not new-family generalization'],
        ['Hotpot Context','43 new + 12 first-round = all 55 DEV','Final test locked; not new-family generalization'],
        ['Amazon / BigCode / Hotpot FullWiki / LiveMath / SimpleQA / Spreadsheet / UCSB SOP','Not run this round','No E07 native adapter with audited per-request accounting integrated yet; does not mean the original benchmark experiments are missing'],
        ['Four models / H3 / High-Low','Not run this round','Original definitions and availability kept; not substituted by Default'],
        ['Equal-cost retry / dollar cost','Not done','Evaluate after independent DEV calibration; no post-hoc cost matching this round']])
    av=read(ex.DEST/'availability.json')
    avtable=tab(['Benchmark','Policy','Status','Note'],[[r['benchmark'],r['policy'],r['status'],r['reason'] or 'Independently executed'] for r in av])
    totals=dict(tasks=83,executions=len(rows),requests=sum(r['calls'] for r in rows),failed_requests=sum(r['failed_calls'] for r in rows),final_errors=sum(bool(r['error']) for r in rows),budget_violations=sum(r['budget_violations'] for r in rows),length_finishes=sum(r['length_finishes'] for r in rows))
    save(ex.DEST/'completion_summary.json',totals)
    coverage_rows=[dict(benchmark=b,e07_executed=b in BENCHES,scope='all remaining router DEV' if b in BENCHES else 'native live adapter not integrated/audited in this expansion',historical_experiment_completeness='not reassessed by this live-adapter coverage table') for b in ('Amazon','BigCode','Hotpot Context','Hotpot FullWiki','LiveMath','SQuAD','SimpleQA','Spreadsheet','UCSB SOP')]
    save(ex.DEST/'benchmark_coverage.json',coverage_rows)
    runtime=read(ex.DEST/'qwen_runtime_config.json');save(REPORT/'qwen_runtime_config.json',runtime)
    examples=[]
    for b in BENCHES:
        index={(r['task_id'],r['policy']):r for r in rows if r['benchmark']==b}
        for tid in sorted({r['task_id'] for r in rows if r['benchmark']==b}):
            vals=[index[tid,p]['exact_match'] for p in ('shared_k1','uniform_random','best_fixed','train_modal_k1')]
            if len(set(vals))>1:examples.append([b,key(tid),*vals,index[tid,'shared_k1']['action']])
    examples_table=tab(['Bench','Task hash','k1','Random','Strong fixed','TRAIN-modal k1','Router action'],examples)
    groups={b:len({r['group'] for r in rows if r['benchmark']==b}) for b in BENCHES}
    body=f'''# E07 expansion: all remaining DEV and TRAIN-modal fixed controls

This round completed **83 newly executed DEV tasks, 18 policies, {len(rows)} policy executions, and {totals['requests']} model requests**. There is strictly no task-ID overlap with the 24 first-round tasks; the E01 router DEV of both benchmarks has now been fully executed. The original 16 shared policies cover all 107 tasks; the two new TRAIN-modal controls were run only on this round's 83 tasks and were not backfilled for the 24 first-round tasks. Main results compare this round's 83 tasks only; first-round and expansion time windows are not mixed for tuning or latency computation.

## Main results and conclusions

{primary}

{chr(10).join(conclusions)}

Beating the random point estimate is the user-specified development threshold; falling below strong fixed is allowed. The CI describes the strength of evidence. If the router picks the same action as the TRAIN-modal fixed control, beating random cannot be read as value from per-task routing. Even if some repeated executions score differently, differences under the same selection rule should first be treated as run noise, not adaptation gains. Candidates, seed, threshold and sample size were not adjusted based on results.

{comparison}

Paired CIs use per-task differences, E01 canonical group bootstrap with 2000 resamples, seed42, 2.5/97.5 percentiles; SQuAD has {groups['SQuAD']} groups, Hotpot Context {groups['Hotpot Context']} groups. The fitted model and a single random draw are fixed; retraining, variation across random seeds, shared-server time windows and multiple comparisons are not covered. Random is a real uniform-sampling execution over the same seven actions, not an analytic expectation or a cost-matched mixture.

![accuracy](accuracy.svg)

## Other text routers: not evidence that all routing is ineffective

{learned_table}

The constant-selection conclusion for Shared k0/k1 does not replace the Additive/Joint results. Joint on SQuAD and Additive on Hotpot have locally positive point estimates; their CIs against strong fixed still include zero. The new TRAIN-modal controls correspond only to Shared k0/k1 and cannot stand in for Additive/Joint modal controls; the final method is not chosen post hoc from these DEV results.

## Execution variation for identical requests

This round found {len(variations)} groups of byte-identical serialized API requests that returned different answers (same model/messages/temperature/seed/max_tokens/thinking parameters, same endpoint; verified by request SHA). A summary is in `identical_request_variation.json`; raw text is not uploaded. The cause has not been located, so quality or cost differences for the same action are not interpreted as router adaptation gains. Shared server load is a recorded uncontrolled factor, but these records alone do not establish it as the cause.

## TRAIN-modal controls: testing the value of per-task selection

{tab(['Benchmark','Policy','Fixed action','TRAIN tasks','Predictions per task','TRAIN action counts'],actions)}

k0 predicts once per TRAIN task; k1 predicts once for each of the task's three historical legal probes, with tasks weighted equally. The most frequent action becomes the fixed control, with ties broken by the frozen candidate order. Only TRAIN text/legal probes are used; quality labels, DEV predictions and DEV scores are not read. Both controls run the fixed configuration directly, pay no probe, and train no new model. They may coincide with strong fixed but are kept by definition and executed independently.

## Full baselines and resources

{full}

![quality-tokens](quality_tokens.svg)

![quality-wall](quality_wall.svg)

{cost_table}

The total token difference cannot be attributed entirely to probes: on Hotpot, k1 final also used more than k0 final this round even though the selected action was the same; long-output variation on identical requests affected this part. 700 s is the per-request timeout, not a total time limit for the full k1 policy.

Filled markers are learned policies; fixed/random/cascade are hollow markers in different colors. Per-policy action counts, probe share, restart/keep counts, failures, router milliseconds and P95 are stored in `summary.json`. In this round k1 always restarts from scratch after probing; direct configurations pay no probe. The fixed cascade transitions only on answer-interface validity and never reads correctness; two_attempt_fixed always runs the fixed configuration twice and picks the answer by a pre-declared valid-interface rule. **It matches the execution-count cap, not actual tokens or dollar cost.**

The GPU0 server is shared with the budget sweep, concurrency 1; the GPU1 sweep is untouched, and GPU2 and above are not used. Client wall time includes shared-server waiting and cannot separate queueing, exclusive GPU seconds or pure inference time. Tokens in the figures are a resource proxy, not dollar cost; there is no actual/estimated dollar data or separate reasoning-token billing, and no claim of free local compute or equal-cost Pareto advantage.

Infrastructure failures: {totals['failed_requests']}; final run errors: {totals['final_errors']}; per-request completion cap exceeded: {totals['budget_violations']}; length finishes: {totals['length_finishes']}. SDK/infra retries 0; H2 allows at most 3 interface recoveries. Final errors are kept with score zero; unreported tokens are recorded as unknown, not zero. Every request is accounted for independently, and coinciding policies do not reuse answers.

## Executions that hit the token cap

{long_table}

Hitting the per-request completion cap is not a budget violation; whether a valid answer exists after truncation is scored by the native rules, H2 may perform the frozen interface recovery, and all extra requests are billed/accounted. A wrong answer after long output is still a real failure and is not removed. P95 can miss a few extremely slow samples, so the maximum is also reported, and the summary additionally stores P99.

## Improvement, regression and failure audit

{examples_table}

The table lists every task where k1/random/strong fixed/TRAIN-modal differ in per-task EM, not just improvements. Full non-perfect records are in `failure_audit.json`, checked by run error, empty interface and non-empty wrong answer. The root cause of non-empty wrong answers cannot be asserted from this classification alone. Raw answers and request logs are kept only in local outputs.

## Configuration and frozen protocol

| Field | SQuAD | Hotpot Context |
| --- | --- | --- |
| Original Router TRAIN tasks / groups | 168 / 27 | 181 / 181 |
| DEV tasks / groups this round | 40 / {groups['SQuAD']} | 43 / {groups['Hotpot Context']} |
| DEV executed in first round | 12 | 12 |
| Router final TEST used this round | 0 | 0 |
| Model / temperature / seed | Qwen3.5-9B / 0 / 42 | Qwen3.5-9B / 0 / 42 |
| Per-request max tokens / timeout | 16384 / 700 s | 16384 / 700 s |
| H1 / H2 max requests | 1 / 4 | 1 / 4 |
| Skill | Per-benchmark frozen NoSkill/Direct/SkillOpt/Trace2Skill | Same definitions, own packages |
| Action set | Same E06 no-H3 seven restart actions | Same E06 no-H3 seven restart actions |
| Execution deviation | Shared GPU0 time-window load | Shared GPU0 time-window load |

The effective configuration is copied from `paper_router/resuslts/E07/expanded_v1/protocol.json`, including commands, the current base/benchmark protocol, and skill/model/selection/probe-bank/executor code SHAs. The two benchmarks have no `configs/<benchmark>/default.yaml`; Qwen defaults were checked against the checked-in benchmark protocol and the root base. Defaults are thinking=false, top_p 1; Qwen reasoning_effort is not used as the thinking setting. Default is not the same as sweep Medium.

Overrides cover only the task scope, the two TRAIN-modal controls, scheduling order, endpoint 8100, concurrency 1, and SDK/infra retries 0; model, skill, harness, budget and E06 fit are unchanged. The optimizer is not called; there is no new epoch/batch/reflection/gate/slow-update/meta-skill/checkpoint selection, and historical training configs remain as recorded. Conflicting environment entries are removed by the original executor with variable names recorded; no credentials are stored.

DEV is the same E01 validation partition previously used for E06 development analysis; these 83 tasks are new real executions this round, **not fresh unseen development data or a final test**. Task groups may overlap with the first round, so the two are not treated as independent groups. The final router test remains locked; the benchmark "test" in source file names does not change the E01 router split role.

### Qwen Runtime Configuration

{tab(['Field','Actual value'],[[k,str(v)] for k,v in runtime.items() if k!='serve_command'])}

The full actual serve command, model snapshot, vLLM version and local resource limits are in `qwen_runtime_config.json` in the same directory.

## Availability and completion boundary

{coverage}

{avtable}

This E07 expansion completes full-DEV execution for the two auditable benchmarks and the "is it just a good fixed action?" control. **It cannot be marked as completing all nine benchmarks, four models, H3, or the full equal-cost E07.** The remaining native adapters each need their grader, tool/code environment isolation, legal probes and per-request resource logs checked; they are not replaced with the existing QA prompts.

Next, based on this table, keep the k0/simple fixed references that beat random, and specifically re-check the identical-request output variation found. Until its cause and repeat variance are understood, small quality rankings or single-run cost rankings between same-action policies are not treated as stable method advantages. If the modal control already explains the router's gain, first state the lack of per-task selection value before running E08 cross-family validation; these results cannot show that complex probe methods are superior. A full equal-cost E07 needs a reserved independent calibration partition to set budget/mixture ratios, then evaluation on a development partition not used for calibration; ratios are not picked post hoc on these 83 tasks.

## Reproduction and artifacts

```bash
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e07_expand
```

New tests cover modal tie-breaking, input independence, no pilot-task overlap in the full remaining DEV, and retention of the 14-item roster. An independent audit replays each of the {len(rows)} selections, recomputes native EM/F1, checks per-request configuration and resources, and verifies source hashes and full DEV coverage; see `validation_manifest.json`. Failures must not be removed from the denominator.

- Execution code: `paper_router/code/e07_expand.py`; uses the unmodified E07 executor.
- Results: `paper_router/resuslts/E07/expanded_v1/`; report and three SVG/PNG figures: `paper_router/report/E07/expanded_v1/`.
- Raw executions: `outputs/paper_router/E07_expanded_v1/`; local task/hash manifests: `private/` in the results directory. These are not uploaded.
- First-round E07 code, tasks, results and reports are kept unchanged; all expansion files are stored separately.
'''
    (REPORT/'analysis.md').write_text(body)
    notes=ROOT/'paper_router/report/dated/20260909';notes.mkdir(parents=True,exist_ok=True)
    (notes/'paper_router_e07_expanded_analysis.md').write_text(body.replace('(accuracy.svg)','(../../../report/E07/expanded_v1/accuracy.svg)').replace('(quality_tokens.svg)','(../../../report/E07/expanded_v1/quality_tokens.svg)').replace('(quality_wall.svg)','(../../../report/E07/expanded_v1/quality_wall.svg)').replace('`qwen_runtime_config.json` in the same directory','`e07_expanded_qwen_runtime_config.json` in the same notes directory'))
    save(notes/'e07_expanded_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(totals=totals,core=[r for r in summaries if r['policy'] in CORE]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
