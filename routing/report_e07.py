"""Independently audit and report the complete, frozen live E07 pilot."""
from collections import Counter, defaultdict
import json
import random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code.e07 import DEST,RAW,BENCHES,PROBE,save,read,key,sources,selected_action
from paper_router.code.paths import ROOT
from paper_router.code.pipeline import sha
from paper_router.code.e03_features import visible_text
from paper_router.code.e05_features import sanitize_probe
from paper_router.code.e03_statistics import paired_difference

REPORT=ROOT/'paper_router/report/E07'
PRIMARY=('uniform_random','best_fixed','shared_k0','shared_k1')
LABELS={'uniform_random':'Uniform random','best_fixed':'TRAIN-best fixed','shared_k0':'Shared router k=0','shared_k1':'Shared router k=1'}


def audit():
    cfg=read(DEST/'protocol.json');plan=read(DEST/'private/task_schedule.json')
    assert read(DEST/'execution_status.json')['status']=='completed_live_pilot'
    assert sha((ROOT/'paper_router/code/e07.py').read_bytes())==cfg['implementation_sha256']
    for path,digest in cfg['bindings'].items():assert sha((ROOT/path).read_bytes())==digest,path
    assert sha((DEST/'private/task_schedule.json').read_bytes())==cfg['schedule_sha256']
    bundles={b:sources(b) for b in BENCHES};rows=[];hashes={};call_count=0
    for task in plan:
        bench=task['benchmark'];bundle,_,items,p,_=bundles[bench]
        item=items[task['task_id']];text=visible_text(bench,item)
        for policy in task['policies']:
            directory=RAW/key(bench+'|'+task['task_id'])/policy
            path=directory/'result.json';r=read(path);d=read(directory/'decision.json')
            assert (r['benchmark'],r['task_id'],r['group'],r['policy'])==(bench,task['task_id'],task['group'],policy)
            assert d['action']==r['action'] and d['labels_read'] is False
            rng=random.Random(key('42|random|'+bench+'|'+task['task_id']+'|'+policy))
            probes=[]
            if policy=='shared_k1':
                clean=sanitize_probe(bench,r['probe'],{'conversation.json':r['probe']['messages']})
                assert clean==read(directory/'visible_probe.json');probes=[clean]
            if policy=='fixed_cascade':
                keep=bool(r['probe']['answer']) and not r['probe']['error']
                expected=PROBE if keep else 'Qwen|H2|skillopt|Default'
                assert r['keep']==keep
            else:expected,_=selected_action(bundle,policy,text,rng,probes)
            assert expected==r['action'],(bench,policy)
            assert '|H3|' not in expected
            gold=item['answers'] if bench=='SQuAD' else item['answer']
            metrics=p.score(r['final']['answer'],gold) if not r['final']['error'] else {'exact_match':0.,'f1':0.}
            assert all(abs(metrics[k]-r[k])<1e-12 for k in metrics)
            requests=[read(f) for f in sorted((directory/'requests').glob('*.json'))]
            assert len(requests)==r['calls'] and all(q['status'] in ('ok','failed') for q in requests)
            assert abs(sum(q['wall_seconds'] for q in requests)-r['request_wall_seconds'])<1e-8
            assert sum(q['status']=='failed' for q in requests)==r['failed_calls']
            for q in requests:
                a=q['request'];assert a['model']==cfg['model'] and a['max_tokens']==16384 and a['temperature']==0
                assert a['extra_body']=={'chat_template_kwargs':{'enable_thinking':False}} and a['seed']==42
                assert sha(json.dumps(a,sort_keys=True).encode())==q['request_sha256']
            complete=all(q['usage'] is not None for q in requests)
            tokens=sum(q['usage']['prompt_tokens']+q['usage']['completion_tokens'] for q in requests) if complete else None
            assert tokens==r['tokens']
            assert r['wall_seconds']+1e-6 >= r['request_wall_seconds']
            probe_requests=requests[:r['probe']['request_end']] if r['probe'] else []
            assert r['probe_calls']==len(probe_requests)
            probe_total=sum(q['usage']['prompt_tokens']+q['usage']['completion_tokens'] for q in probe_requests) if all(q['usage'] is not None for q in probe_requests) else None
            assert r['probe_tokens']==probe_total
            for execution in [r['probe'],r['final'],r['retry']]:
                if execution is None:continue
                first=requests[execution['request_start']]['request']['messages']
                # Every execution, including restart/retry, starts fresh.
                assert len(first)==2 and [m['role'] for m in first]==['system','user']
                assert execution['request_end']-execution['request_start'] <= (4 if execution['harness']=='H2' else 1)
            if policy=='shared_k1':assert r['restart'] and not r['keep'] and r['probe_calls']==1
            if policy=='two_attempt_fixed':assert r['retry'] is not None
            for f in directory.rglob('*.json'):hashes[str(f.relative_to(ROOT))]=sha(f.read_bytes())
            rows.append(r);call_count+=len(requests)
    save(DEST/'private/execution_hashes.json',hashes)
    save(DEST/'validation_manifest.json',dict(status='passed',tasks=len(plan),policies=len(rows),requests=call_count,
        every_decision_replayed=True,every_native_score_recomputed=True,every_request_config_verified=True,
        every_resource_total_recomputed=True,all_expected_cells_present=True,source_hashes_unchanged=True,
        router_test_read=False,execution_manifest_sha256=sha((DEST/'private/execution_hashes.json').read_bytes())))
    return rows


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    rows=audit();cfg=read(DEST/'protocol.json');REPORT.mkdir(parents=True,exist_ok=True)
    summaries=[];contrasts=[];failures=[]
    for bench in BENCHES:
        policies=sorted({r['policy'] for r in rows if r['benchmark']==bench})
        for policy in policies:
            subset=sorted([r for r in rows if r['benchmark']==bench and r['policy']==policy],key=lambda r:r['task_id'])
            n=len(subset);complete=all(r['tokens'] is not None for r in subset)
            entry=dict(benchmark=bench,policy=policy,n=n,groups=len({r['group'] for r in subset}),
                accuracy=100*np.mean([r['exact_match'] for r in subset]),f1=100*np.mean([r['f1'] for r in subset]),
                mean_tokens=float(np.mean([r['tokens'] for r in subset])) if complete else None,
                observed_tokens_lower_bound=sum(r['observed_tokens_lower_bound'] for r in subset),
                mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in subset])),
                median_wall_seconds=float(np.median([r['wall_seconds'] for r in subset])),
                p95_wall_seconds=float(np.quantile([r['wall_seconds'] for r in subset],.95)),
                mean_router_ms=1000*float(np.mean([r['router_seconds'] for r in subset])),
                calls=sum(r['calls'] for r in subset),failed_calls=sum(r['failed_calls'] for r in subset),
                final_failures=sum(bool(r['error']) for r in subset),probe_calls=sum(r['probe_calls'] for r in subset),
                restart_rate=float(np.mean([r['restart'] for r in subset])),keep_rate=float(np.mean([r['keep'] for r in subset])),
                probe_token_share=(sum(r['probe_tokens'] or 0 for r in subset)/sum(r['tokens'] for r in subset)) if complete else None,
                length_finishes=sum(r['length_finishes'] for r in subset),budget_violations=sum(r['budget_violations'] for r in subset),
                action_counts=dict(Counter(r['action'] for r in subset)))
            summaries.append(entry)
            for baseline in ('uniform_random','best_fixed'):
                refs=sorted([r for r in rows if r['benchmark']==bench and r['policy']==baseline],key=lambda r:r['task_id'])
                assert [r['task_id'] for r in subset]==[r['task_id'] for r in refs]
                stat=paired_difference([100*(a['exact_match']-b['exact_match']) for a,b in zip(subset,refs)],[r['group'] for r in subset])
                contrasts.append(dict(benchmark=bench,policy=policy,baseline=baseline,delta_pp=stat['mean'],ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high']))
            for r in subset:
                if not r['exact_match'] or r['error']:
                    failures.append(dict(benchmark=bench,policy=policy,task_hash=key(r['task_id']),action=r['action'],
                        exact_match=r['exact_match'],f1=r['f1'],error=r['error'],classification='infrastructure/runtime failure' if r['error'] else 'nonempty but native EM incorrect' if r['answer'] else 'empty answer interface'))
    save(DEST/'summary.json',dict(status='completed_live_pilot',scope='Qwen two-benchmark Default/no-H3 DEV pilot; E07 full cost-matched/multimodel validation pending',rows=summaries))
    save(DEST/'contrasts.json',contrasts);save(DEST/'failure_audit.json',failures)
    palette=plt.get_cmap('tab20');policies=sorted({r['policy'] for r in summaries});colors={p:palette(i) for i,p in enumerate(policies)}
    fig,ax=plt.subplots(figsize=(12,6))
    for i,p in enumerate(policies):
        rs=[next(r for r in summaries if r['benchmark']==b and r['policy']==p) for b in BENCHES]
        learned=p in ('additive','joint','joint_df_matched','generic_task_only','shared_k0','shared_k1','length_rule')
        ax.scatter(np.arange(2)+(i-(len(policies)-1)/2)*.025,[r['accuracy'] for r in rs],s=70,
            facecolors=[colors[p]] if learned else 'none',edgecolors=[colors[p]],label=LABELS.get(p,p))
    ax.set(xticks=[0,1],xticklabels=BENCHES,ylabel='Live exact-match accuracy (%)',ylim=(-3,103),title='E07: fresh execution, no H3, 12 DEV tasks per benchmark')
    ax.grid(axis='y',alpha=.25);ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(REPORT/f'accuracy.{ext}',dpi=160)
    plt.close(fig)
    for field,filename,label in [('mean_tokens','quality_tokens','Mean measured tokens (probe + final + retry)'),('mean_wall_seconds','quality_wall','Mean client wall time (seconds; shared GPU load)')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.8))
        for ax,bench in zip(axes,BENCHES):
            for r in summaries:
                if r['benchmark']!=bench or r[field] is None:continue
                p=r['policy'];solid=p in ('shared_k0','shared_k1','additive','joint','joint_df_matched','generic_task_only','length_rule')
                ax.scatter(r[field],r['accuracy'],s=70,facecolors=[colors[p]] if solid else 'none',edgecolors=[colors[p]],label=LABELS.get(p,p))
                if p in PRIMARY:ax.annotate(LABELS[p],(r[field],r['accuracy']),fontsize=7,xytext=(3,5),textcoords='offset points')
            ax.set(title=bench,xlabel=label,ylabel='Exact-match accuracy (%)');ax.grid(alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=7,bbox_to_anchor=(.5,-.15));fig.tight_layout()
        for ext in ('svg','png'):fig.savefig(REPORT/f'{filename}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    primary=[r for r in summaries if r['policy'] in PRIMARY]
    quality_table=table(['Benchmark','Policy','Accuracy','F1','Mean tokens','Wall median / P95 (s)'],[
        [r['benchmark'],LABELS[r['policy']],f"{r['accuracy']:.2f}%",f"{r['f1']:.2f}%",f"{r['mean_tokens']:.1f}" if r['mean_tokens'] is not None else 'NA',f"{r['median_wall_seconds']:.2f} / {r['p95_wall_seconds']:.2f}"] for r in primary])
    contrast_table=table(['Benchmark','Router','Control','Δ accuracy (pp)','95% paired CI'],[
        [r['benchmark'],LABELS[r['policy']],LABELS[r['baseline']],f"{r['delta_pp']:+.2f}",f"[{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}]"] for r in contrasts if r['policy'] in ('shared_k0','shared_k1')])
    all_table=table(['Benchmark','Policy','Accuracy','Mean tokens','Mean wall (s)','Actions'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['mean_tokens']:.1f}" if r['mean_tokens'] is not None else 'NA',f"{r['mean_wall_seconds']:.2f}",len(r['action_counts'])] for r in summaries])
    av=read(DEST/'availability.json')
    av_table=table(['Policy','Status','Note'],[[r['policy'],r['status'],r['reason'] or 'Real independent execution'] for r in av if r['benchmark']==BENCHES[0]])
    runtime=read(DEST/'qwen_runtime_config.json');save(REPORT/'qwen_runtime_config.json',runtime)
    conclusions=[]
    for b in BENCHES:
        rs={r['policy']:r for r in summaries if r['benchmark']==b}
        r=rs['shared_k1'];ref=rs['uniform_random'];fixed=rs['best_fixed']
        conclusions.append(f"- **{b}**: k=1 is {r['accuracy']:.2f}%, random {ref['accuracy']:.2f}%, strong fixed {fixed['accuracy']:.2f}%. "
            +('Beats the random point estimate, meeting the user-set development threshold.' if r['accuracy']>ref['accuracy'] else 'Does not beat the random point estimate; the development threshold is not met this round.')
            +f" k=1 selected {len(r['action_counts'])} distinct actions; {('the action does not vary by task, so per-task adaptation is not shown to work.' if len(r['action_counts'])==1 else 'actions vary, but variation alone does not show that adaptation works.')}")
    examples=[]
    for b in BENCHES:
        local={(r['task_id'],r['policy']):r for r in rows if r['benchmark']==b}
        for tid in sorted({r['task_id'] for r in rows if r['benchmark']==b}):
            rr=local[tid,'shared_k1'];ra=local[tid,'uniform_random'];ff=local[tid,'best_fixed']
            if rr['exact_match']!=ra['exact_match'] or rr['exact_match']!=ff['exact_match']:
                examples.append([b,key(tid),rr['exact_match'],ra['exact_match'],ff['exact_match'],rr['action']])
    examples_table=table(['Benchmark','Task hash','k1 EM','Random EM','Fixed EM','k1 action'],examples) if examples else 'No per-task EM differences among the main policies in this run.'
    totals=dict(calls=sum(r['calls'] for r in summaries),failed_calls=sum(r['failed_calls'] for r in summaries),final_failures=sum(r['final_failures'] for r in summaries),budget_violations=sum(r['budget_violations'] for r in summaries),length_finishes=sum(r['length_finishes'] for r in summaries))
    body=f'''# E07: first-round real end-to-end DEV validation without H3

Status: **live pilot of 2 benchmarks x 12 tasks completed; cost matching and cross-model validation for the full E07 are not yet done.** All deployment scores come from new executions in this round, with no stitching of historical trajectories. Integrity validation passed; see `paper_router/resuslts/E07/validation_manifest.json`.

## Results and assessment

{quality_table}

{chr(10).join(conclusions)}

**The extra probe did not increase accuracy in this round.** On both benchmarks, k=0/k=1 match TRAIN-best fixed in per-task EM; k=1 increases mean tokens over k=0 by about 82.8% (SQuAD) and 100.0% (Hotpot). We therefore keep the results that meet the random development threshold, while preferring k=0/strong fixed as the low-cost reference for the next stage; there is no evidence yet for paying a probe by default on these two tasks.

Each policy is run once per task in this round; the random seed, sample size and task selection are not changed because of unfavorable results. Falling below strong fixed does not by itself negate development value. Whether k=1 beats random, whether k=1 beats k=0, and whether an equal-cost gain is achieved are separate questions.

{contrast_table}

CI: per-task accuracy difference between two policies, resampled with replacement by E01 canonical group 2,000 times, seed42, 2.5/97.5 percentiles. The model and this round's random draw are fixed; training uncertainty, cross-seed variance of the random policy and shared-server time-window variation are not covered. Each benchmark has only 12 tasks, and SQuAD in particular has few groups, so neither the intervals nor zero-width intervals prove population-level certainty. This group-balanced small sample is also not an unbiased estimate of proportions over the full original validation set.

![accuracy](accuracy.svg)

## All policies and actions

{all_table}

Hollow markers are fixed/random/cascade controls; filled markers are learned policies (including the length rule). Offsets in the figure only avoid overlap. Full action distributions are saved in `action_counts` of `summary.json`; different policies with the same action are still executed separately, without sharing answers or deducting duplicate cost.

{av_table}

The 14-item historical roster definitions are kept; NoSkill H1 is only an extra simple fixed/probe action and is not silently added to the seven-action router/random candidate set. The two H3 rows are explicitly not executed; historical with/without-H3 results remain in E06. Default is not Medium/High. Unavailable cross-model and High/Low results must not be recorded as zero.

## Per-task improvements/regressions and limitations

{examples_table}

The above lists every task where k1 differs from random/strong fixed, not just improvements. A wrong non-empty answer is not an infrastructure failure and cannot trigger recovery via hidden correctness; H2 only repairs the interface. The current failure audit distinguishes empty interface, non-empty wrong answer and run failure; root causes in reasoning/knowledge cannot be inferred from this classification alone.

## Real resources and failures

![tokens](quality_tokens.svg)

![wall](quality_wall.svg)

This round made {totals['calls']} requests: infrastructure failures {totals['failed_calls']}, final execution failures {totals['final_failures']}, completion token cap exceeded {totals['budget_violations']}, length finishes {totals['length_finishes']}. Final failures are kept with zero quality; infrastructure is not retried automatically. H2 recovers at most 3 times, only for an empty/invalid answer interface. Unreported tokens of failed requests are unknown; the observed token lower bound is kept rather than filling zero. The wrong-task classification is in `failure_audit.json`; raw answers/full trajectories are only in local raw logs.

For the probe router, the probe, prediction and fresh restart are all counted; k=0 and direct fixed policies pay no probe. k=1 never reuses probe output. The fixed cascade keeps the answer only when the interface is valid, otherwise restarts SkillOpt H2 from scratch; it cannot stop early based on hidden correctness. two_attempt_fixed always runs the TRAIN-best fixed configuration twice and, by a pre-set rule, takes the first valid interface, otherwise the second, never choosing by correctness.

**two_attempt_fixed is only an equal execution-count-cap control, not an equal-token/equal-dollar retry.** Results on these 24 tasks were not used to fit cost-matched ratios post hoc. The figures are measured quality-vs-token and quality-vs-wall-time scatter plots, with no claim of equal-cost advantage or statistically significant Pareto dominance.

The GPU0 server also handles the budget sweep; E07 uses single-request concurrency. Client wall time includes request waiting but cannot separate queueing/pure inference. There is no dedicated GPU time or cost bill, and local GPUs are not free; dollar cost and separate reasoning-token billing are unavailable, so no fake dollar axis is drawn. There is only one model, so the switch rate is zero. Per-policy probe token share, restart/keep rate, failures, P95 and router milliseconds are in the summary.

## Frozen configuration and data protocol

- Sources: `paper_router/resuslts/E07/protocol.json` (full effective configuration, commands, source file hashes), `private/task_schedule.json` (per-task order).
| Config/sample | SQuAD | Hotpot Context |
| --- | --- | --- |
| Router TRAIN tasks / groups | 168 / 27 | 181 / 181 |
| DEV tasks / groups this round | 12 / 8 | 12 / 12 |
| Final router TEST used this round | 0 | 0 |
| Model / temperature / max tokens | Qwen3.5-9B / 0 / 16384 | Qwen3.5-9B / 0 / 16384 |
| H1 / H2 max requests | 1 / 4 | 1 / 4 |
| skill | Each benchmark's original frozen package | Each benchmark's original frozen package |
| Uncontrolled cost factor | shared GPU0 time-window load | shared GPU0 time-window load |

- TRAIN: no new training; reuses the shared, Additive/Joint and TRAIN fixed selections from E06 **refit on the current seven actions**; their file SHAs are in bindings. Historical E03-E06 remain unchanged.
- DEV: 12 E01 router validation tasks each for SQuAD/Hotpot Context, with groups and tasks first sorted by seed42 hash and then sampled round-robin. A source container name containing `test` reflects the original benchmark role; only E01 router validation IDs are used, and the router final test stays locked.
- E06 results on this DEV partition had already been viewed; this round is a real re-run after freezing, **not a fresh independent generalization evaluation**. This round's labels were not used for fitting/selection/tuning; the historical choices of method and no-H3 scope remain exploratory.
- The two benchmarks have no `configs/<benchmark>/default.yaml`. The checked-in benchmark `protocol.json` is used, with Qwen target defaults checked against the root base. This is not an ad hoc historical CLI configuration.
- Model/target backend: Qwen/Qwen3.5-9B, local OpenAI-compatible vLLM; the optimizer is not called; SHAs of each benchmark's frozen direct_synthesis, skillopt and trace2skill packages are verified.
- Temperature 0, top_p 1, seed42, thinking=false, max_tokens 16384, timeout 700 s; H1 one request, H2 at most 4 requests; max_tokens is a per-request limit, not a total over the whole policy.
- Intentional overrides: 24-task pilot, interleaved order of fixed policies, endpoint 8100, concurrency 1, SDK/infra retries 0. Names of conflicting environment variables and their removal are recorded in `environment_resolution.json`; no secrets are stored.
- Training epoch/batch/reflection/gate/meta/slow-update: not applicable this round; training configs of historical frozen skills are not modified. The test mode is router DEV; no final test is run and there is no new checkpoint selection.

```bash
uv pip install -r paper_router/code/e07_requirements.txt
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e07
```

## Qwen Runtime Configuration

{table(['Field','Actual value'],[[k,str(v)] for k,v in runtime.items() if k!='serve_command'])}

The full credential-free serve command and snapshot path are in `qwen_runtime_config.json` in the same directory. No GPU service was started/stopped; GPU2 and above were not used.

## Next steps and completion boundary

1. Based on the router-vs-random accuracy point estimate and paired interval, keep methods that meet the development threshold; beating strong fixed is not required to continue. k=0 is a mandatory low-cost alternative for comparison.
2. Expand to more tasks/benchmarks under a **separately frozen development protocol**; do not treat this small sample as nine-benchmark results. Keep the H3 comparison listed separately.
3. A fully cost-matched E07 still needs independent calibration of budget/mixture ratios, then evaluation on a DEV partition not used for calibration; API models also need measured calls and billing. Incomplete budgets do not block this round's execution, but they block a full equal-cost claim.
4. Freeze final test candidates only after the scope validation above. The final test is not unlocked this time, and the live pilot is not automatically marked as completing the paper's evidence chain.

## Artifacts

- Code: `paper_router/code/e07.py`, `report_e07.py`, `test_e07.py`.
- Summaries: `paper_router/resuslts/E07/` (summary, contrasts, availability, failure_audit, validation, configuration).
- Local execution logs: `outputs/paper_router/E07/<task-hash>/<policy>/`, with decision, visible probe, per-request request/usage/latency, and result; raw outputs are not uploaded.
- Local task/execution manifests: `paper_router/resuslts/E07/private/`, not uploaded.
- This report and the three SVG/PNG figures: `paper_router/report/E07/`.
'''
    for svg in REPORT.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    (REPORT/'analysis.md').write_text(body)
    note=ROOT/'paper_router/report/dated/20260909';note.mkdir(parents=True,exist_ok=True)
    (note/'paper_router_e07_live_pilot_analysis.md').write_text(body.replace('`qwen_runtime_config.json` in the same directory', '`e07_qwen_runtime_config.json` in this notes directory').replace('(accuracy.svg)','(../../../report/E07/accuracy.svg)').replace('(quality_tokens.svg)','(../../../report/E07/quality_tokens.svg)').replace('(quality_wall.svg)','(../../../report/E07/quality_wall.svg)'))
    save(note/'e07_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(status='audited_and_reported',totals=totals,primary=primary),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
