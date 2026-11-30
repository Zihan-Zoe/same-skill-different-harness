"""Independent request/decision/resource audit and cost-calibrated E07 report."""
from collections import Counter,defaultdict
import json
import random
import shutil
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code import e07_cost as c
from paper_router.code.e03_statistics import paired_difference
b=c.b
REPORT=b.ROOT/'paper_router/report/E07/cost_v1'
LEARNED=set(b.LEARNED)|{'shared_k0','shared_k1'}
CORE=('shared_k0','shared_k1','uniform_random','best_fixed','additive','joint')


class Replay:
    def __init__(self,records,cfg):self.source=records;self.records=[];self.cfg=cfg
    def call(self,messages):
        r=self.source[len(self.records)]
        expected=dict(model=self.cfg['model'],messages=messages,temperature=0.,top_p=1.,max_tokens=self.cfg['max_tokens'],seed=42,
            extra_body={'chat_template_kwargs':{'enable_thinking':False}})
        assert expected==r['request']
        assert b.sha(json.dumps(expected,sort_keys=True).encode())==r['request_sha256']
        self.records.append(r)
        if r['status']!='ok':raise RuntimeError(r.get('error','unknown request failure'))
        return r['text'],r['usage'] or {}


def audit():
    cfg=b.read(c.DEST/'protocol.json');status=b.read(c.DEST/'execution_status.json');assert status['status']=='completed'
    for path,digest in cfg['bindings'].items():assert b.sha((b.ROOT/path).read_bytes())==digest,path
    ef=b.read(c.DEST/'evaluation_freeze.json')
    assert b.sha((c.DEST/'calibration.json').read_bytes())==ef['calibration_sha256']
    assert b.sha((c.DEST/'private/evaluation_frozen.json').read_bytes())==ef['schedule_sha256']
    probe_bank=b.read(b.RESULTS_DIR/'E05/probes.json');controls=b.read(c.DEST/'train_modal_controls.json')
    loaded={bench:b.sources(bench) for bench in b.BENCHES}
    for bench in b.BENCHES:
        bundle,_,items,_,_=loaded[bench]
        cal,dev,train=c.partition(probe_bank,bench)
        texts=[b.visible_text(bench,items[t]) for t in sorted(train)]
        for name in c.MODALS:
            choices=c.select_actions(bundle['controls'],texts,name)
            counts=dict(Counter(bundle['actions'][int(i)] for i in choices))
            assert counts==controls[bench]['train_modal_'+name]['counts']
            assert c.modal(counts,bundle['actions'])==controls[bench]['train_modal_'+name]['action']
    hashes={};rows=[];decisions=0;calls=0
    for stage,filename in [('calibration','calibration'),('evaluation','evaluation_frozen')]:
        plan=b.read(c.DEST/f'private/{filename}.json')
        for task in plan:
            bench=task['benchmark'];bundle,_,items,p,_=loaded[bench];item=items[task['task_id']]
            visible={k:item[k] for k in ('question','context')};text=b.visible_text(bench,visible)
            for policy in task['policies']:
                directory=c.RAW/stage/b.key(bench+'|'+task['task_id'])/policy
                r=b.read(directory/'result.json');dec=b.read(directory/'decision.json')
                requests=[b.read(path) for path in sorted((directory/'requests').glob('*.json'))]
                assert r['benchmark']==bench and r['task_id']==task['task_id'] and r['group']==task['group'] and r['policy']==policy
                assert all(q['status'] in ('ok','failed') for q in requests)
                if stage=='evaluation':assert all(q['start_unix']>=ef['time_unix'] for q in requests)
                replay=Replay(requests,cfg);rng=random.Random(c.decision_seed(stage,bench,task['task_id'],policy))
                effective=policy;attempts=1;match=dec['match'];probe=None;keep=False
                if match:
                    entry=next(x for x in b.read(c.DEST/'calibration.json')['rows'] if x['benchmark']==bench and x['policy']==policy)
                    assert match==entry and match['status']=='available'
                    effective=match['base'];attempts=1+int(rng.random()<match['probability_two'])
                if effective in ('two_attempt_fixed','two_attempt_random'):
                    attempts=2;effective='best_fixed' if effective.endswith('fixed') else 'uniform_random'
                if effective in ('shared_k1','fixed_cascade'):
                    probe=b.execute(p,bench,visible,b.PROBE,replay)
                    if effective=='fixed_cascade':
                        keep=bool(probe['answer']) and not probe['error'];action=b.PROBE if keep else 'Qwen|H2|skillopt|Default'
                    else:
                        legal=b.sanitize_probe(bench,probe,{'conversation.json':probe['messages']})
                        assert legal==b.read(directory/'visible_probe.json')
                        action,_=c.selected(bundle,effective,text,rng,bench,[legal])
                else:action,_=c.selected(bundle,effective,text,rng,bench)
                actions=[action]
                if attempts==2:actions.append(c.selected(bundle,effective,text,rng,bench)[0])
                assert actions==dec['actions']==r['actions'] and attempts==dec['attempts']==r['attempts']
                assert dec['labels_read'] is False and keep==dec['keep']
                first=probe if keep else b.execute(p,bench,visible,actions[0],replay)
                second=b.execute(p,bench,visible,actions[1],replay) if attempts==2 else None
                final=second if second is not None and (not first['answer'] or first['error']) else first
                assert final['answer']==r['answer'] and final['error']==r['error']
                metrics=p.score(final['answer'],item['answers'] if bench=='SQuAD' else item['answer'])
                if final['error']:metrics=dict(exact_match=0.,f1=0.)
                assert all(abs(r[k]-v)<1e-12 for k,v in metrics.items())
                assert len(replay.records)==len(requests)==r['calls']
                complete=all(q['usage'] is not None for q in requests)
                for field in ('prompt_tokens','completion_tokens'):
                    total=sum(q['usage'][field] for q in requests) if complete else None
                    assert r[field]==total
                assert r['tokens']==(r['prompt_tokens']+r['completion_tokens'] if complete else None)
                assert abs(r['request_wall_seconds']-sum(q['wall_seconds'] for q in requests))<1e-8
                assert r['wall_seconds']+1e-6>=r['request_wall_seconds']
                pr=requests[:probe['request_end']] if probe else []
                pt=sum(q['usage']['prompt_tokens']+q['usage']['completion_tokens'] for q in pr) if all(q['usage'] for q in pr) else None
                assert pt==r['probe_tokens']
                assert r['budget_violations']==sum((q['usage'] or {}).get('completion_tokens',0)>cfg['max_tokens'] for q in requests)
                assert r['length_finishes']==sum(q.get('finish_reason')=='length' for q in requests)
                for path in [directory/'result.json',directory/'decision.json',*sorted((directory/'requests').glob('*.json'))]:
                    hashes[str(path.relative_to(b.ROOT))]=b.sha(path.read_bytes())
                rows.append(r);decisions+=1;calls+=len(requests)
    assert c.calibrate([r for r in rows if r['stage']=='calibration'])==b.read(c.DEST/'calibration.json')['rows']
    stable=b.read(c.DEST/'stability.json')['rows'];assert len(stable)==12
    for q in stable:
        path=c.RAW/'stability'/q['request_sha256']/f"repeat_{q['repeat']}"/'000.json';r=b.read(path)
        expected=b.read(c.DEST/'private/stability_requests.json')[q['request_sha256']]
        assert r['request']==expected['request']
        assert b.sha(json.dumps(r['request'],sort_keys=True).encode())==q['request_sha256']
        assert b.sha(r['text'].encode())==q['response_sha256']
        assert r['wall_seconds']==q['wall_seconds'] and r['status']==q['status']
        hashes[str(path.relative_to(b.ROOT))]=b.sha(path.read_bytes())
    b.save(c.DEST/'private/execution_hashes.json',hashes)
    manifest=dict(status='passed',decision_replays=decisions,request_replays=calls,stability_requests=12,
        train_dev_groups_disjoint=True,calibration_recomputed_from_train_tokens_only=True,modal_recomputed_on_train=True,
        calibration_frozen_before_dev=True,native_scores_recomputed=True,resources_reconciled=True,locked_test_used=False,
        raw_hash_manifest_sha256=b.sha((c.DEST/'private/execution_hashes.json').read_bytes()))
    b.save(c.DEST/'validation_manifest.json',manifest)
    return rows


def summarize(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['benchmark'],r['policy']].append(r)
    out=[];contrasts=[]
    for (bench,policy),rs in sorted(grouped.items()):
        rs.sort(key=lambda r:r['task_id'])
        cost=[r['tokens'] for r in rs]
        out.append(dict(benchmark=bench,policy=policy,tasks=len(rs),groups=len({r['group'] for r in rs}),
            accuracy=100*float(np.mean([r['exact_match'] for r in rs])),f1=100*float(np.mean([r['f1'] for r in rs])),
            mean_tokens=float(np.mean(cost)) if all(v is not None for v in cost) else None,
            mean_prompt_tokens=float(np.mean([r['prompt_tokens'] for r in rs])) if all(v is not None for v in cost) else None,
            mean_completion_tokens=float(np.mean([r['completion_tokens'] for r in rs])) if all(v is not None for v in cost) else None,
            mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in rs])),median_wall_seconds=float(np.median([r['wall_seconds'] for r in rs])),
            p95_wall_seconds=float(np.quantile([r['wall_seconds'] for r in rs],.95)),max_wall_seconds=max(r['wall_seconds'] for r in rs),
            mean_router_ms=1000*float(np.mean([r['router_seconds'] for r in rs])),calls=sum(r['calls'] for r in rs),
            failed_calls=sum(r['failed_calls'] for r in rs),final_errors=sum(bool(r['error']) for r in rs),length_finishes=sum(r['length_finishes'] for r in rs),
            budget_violations=sum(r['budget_violations'] for r in rs),mean_probe_tokens=float(np.mean([r['probe_tokens'] for r in rs])) if all(r['probe_tokens'] is not None for r in rs) else None,
            action_counts=dict(Counter(r['action'] for r in rs)),two_attempts=sum(r['attempts']==2 for r in rs)))
        baselines=[]
        if policy in LEARNED:
            baselines=['uniform_random','best_fixed']
            own={'shared_k0':'train_modal_k0','shared_k1':'train_modal_k1'}.get(policy,'train_modal_'+policy)
            if (bench,own) in grouped:baselines.append(own)
            if policy=='shared_k1':baselines.append('shared_k0')
            if policy in ('shared_k0','shared_k1'):
                baselines += [p for bb,p in grouped if bb==bench and p.startswith('matched_'+policy+'_')]
        for baseline in baselines:
            ref=sorted(grouped[bench,baseline],key=lambda r:r['task_id']);assert [r['task_id'] for r in rs]==[r['task_id'] for r in ref]
            for metric in ('exact_match','tokens'):
                if any(r[metric] is None for r in rs+ref):continue
                factor=100 if metric=='exact_match' else 1
                contrasts.append(dict(benchmark=bench,policy=policy,baseline=baseline,metric=metric,
                    **paired_difference([factor*(r[metric]-s[metric]) for r,s in zip(rs,ref)],[r['group'] for r in rs])))
    return out,contrasts


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x).replace('|',' / ') for x in row)+' |' for row in rows])


def figures(summary):
    policies=list(CORE)+['train_modal_additive','train_modal_joint']+sorted({r['policy'] for r in summary if r['policy'].startswith('matched_')})
    colors={p:plt.get_cmap('tab20')(i) for i,p in enumerate(policies)}
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,bench in zip(axs,b.BENCHES):
        for r in summary:
            p=r['policy']
            if r['benchmark']!=bench or p not in colors:continue
            ax.scatter(r['mean_tokens'],r['accuracy'],s=70,edgecolors=[colors[p]],facecolors=[colors[p]] if p in LEARNED else 'none',label=p)
        ax.set(title=bench+' (12 DEV tasks)',xlabel='Mean total tokens (actual)',ylabel='Exact match (%)');ax.grid(alpha=.2)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.22),ncol=3,fontsize=7)
    fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(REPORT/f'quality_tokens.{ext}',bbox_inches='tight',dpi=160)
    plt.close(fig)
    # Full roster in the benchmark panel; token panel focuses on the core contrasts.
    policies=sorted({r['policy'] for r in summary})
    palette=[plt.get_cmap('tab20')(i) for i in range(20)]+[plt.get_cmap('Set3')(i) for i in range(12)]
    colors=dict(zip(policies,palette))
    fig,ax=plt.subplots(figsize=(15,7))
    for i,p in enumerate(policies):
        rs=[next((r for r in summary if r['benchmark']==bench and r['policy']==p),None) for bench in b.BENCHES]
        xs=[j+(i-(len(policies)-1)/2)*.025 for j,r in enumerate(rs) if r]
        ax.scatter(xs,[r['accuracy'] for r in rs if r],s=60,edgecolors=[colors[p]],facecolors=[colors[p]] if p in LEARNED else 'none',label=p)
    ax.set(xticks=[0,1],xticklabels=list(b.BENCHES),ylabel='Exact match (%)',ylim=(-3,103),title='E07 cost_v1: fresh paired DEV, no H3')
    ax.legend(bbox_to_anchor=(1.02,1),fontsize=7);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(REPORT/f'accuracy.{ext}',dpi=160)
    plt.close(fig)
    for path in REPORT.glob('*.svg'):
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def main():
    rows=audit();cfg=b.read(c.DEST/'protocol.json');dev=[r for r in rows if r['stage']=='evaluation']
    summary,contrasts=summarize(dev);cal=b.read(c.DEST/'calibration.json')['rows'];stable=b.read(c.DEST/'stability.json')['rows']
    b.save(c.DEST/'summary.json',dict(rows=summary));b.save(c.DEST/'contrasts.json',contrasts)
    lookup={(r['benchmark'],r['policy']):r for r in summary}
    matchrows=[]
    for m in cal:
        x=dict(m)
        if m['status']=='available':
            observed=lookup[m['benchmark'],m['policy']]['mean_tokens'];target=lookup[m['benchmark'],m['target']]['mean_tokens']
            x.update(dev_tokens=observed,dev_target_tokens=target,dev_relative_gap=(observed-target)/target,
                dev_gap_interpretation='Observed drift, not retuned. No same-realized-cost claim.')
        matchrows.append(x)
    b.save(c.DEST/'cost_match_validation.json',matchrows)
    stability=[]
    old={g['request_sha256']:g for g in b.read(b.RESULTS_DIR/'E07/expanded_v1/identical_request_variation.json')['groups']}
    for digest in sorted(old):
        rs=[r for r in stable if r['request_sha256']==digest];ok=[r for r in rs if r['status']=='ok']
        stability.append(dict(request_sha256=digest,old_variants=old[digest]['response_variants'],new_calls=len(rs),
            new_variants=len({r['response_sha256'] for r in ok}),completion_tokens=[r['completion_tokens'] for r in rs],
            length_finishes=sum(r['finish_reason']=='length' for r in rs),failed_calls=len(rs)-len(ok),max_wall_seconds=max(r['wall_seconds'] for r in rs)))
    b.save(c.DEST/'stability_summary.json',stability)
    # Attribution: how often each learned action differs from its TRAIN-only modal, and paired quality there.
    adaptation=[]
    for bench in b.BENCHES:
        for p in ('shared_k0','shared_k1',*c.MODALS):
            mp={'shared_k0':'train_modal_k0','shared_k1':'train_modal_k1'}.get(p,'train_modal_'+p)
            rs=sorted([r for r in dev if r['benchmark']==bench and r['policy']==p],key=lambda r:r['task_id'])
            refs=sorted([r for r in dev if r['benchmark']==bench and r['policy']==mp],key=lambda r:r['task_id'])
            differences=[(r,s) for r,s in zip(rs,refs) if r['action']!=s['action']]
            stat=next(x for x in contrasts if x['benchmark']==bench and x['policy']==p and x['baseline']==mp and x['metric']=='exact_match')
            adaptation.append(dict(benchmark=bench,policy=p,modal_policy=mp,changed_actions=len(differences),tasks=len(rs),
                changed_correct_gains=sum(r['exact_match']>s['exact_match'] for r,s in differences),
                changed_correct_losses=sum(r['exact_match']<s['exact_match'] for r,s in differences),**{k:stat[k] for k in ('mean','ci_low','ci_high')}))
    b.save(c.DEST/'adaptation.json',adaptation)
    b.save(c.DEST/'failures.json',[dict(benchmark=r['benchmark'],task_hash=b.key(r['task_id']),stage=r['stage'],policy=r['policy'],accuracy=r['exact_match'],error=r['error'],length_finishes=r['length_finishes']) for r in rows if r['error'] or r['length_finishes'] or r['exact_match']!=1])
    REPORT.mkdir(parents=True,exist_ok=True);figures(summary)
    runtime=b.read(c.DEST/'qwen_runtime_config.json');b.save(REPORT/'qwen_runtime_config.json',runtime)
    status=b.read(c.DEST/'execution_status.json')
    primary=table(['Benchmark','Strategy','Accuracy','Mean tokens','Wall median / P95 / max(s)'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['mean_tokens']:.1f}",f"{r['median_wall_seconds']:.2f} / {r['p95_wall_seconds']:.2f} / {r['max_wall_seconds']:.2f}"] for r in summary if r['policy'] in CORE])
    full=table(['Benchmark','Strategy','Accuracy','F1','Mean tokens','Action count'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['f1']:.2f}%",f"{r['mean_tokens']:.1f}",len(r['action_counts'])] for r in summary])
    matching=table(['Bench','Target / baseline','TRAIN target / one / two tokens','P(two)','DEV target / control tokens','DEV gap'],[
        [r['benchmark'],r['target']+' / '+r['base'],f"{r['target_train_tokens']:.1f} / {r['one_train_tokens']:.1f} / {r['two_train_tokens']:.1f}",
         f"{r['probability_two']:.4f}" if r['status']=='available' else 'NA',
         f"{r['dev_target_tokens']:.1f} / {r['dev_tokens']:.1f}" if r['status']=='available' else r['reason'],
         f"{100*r['dev_relative_gap']:+.1f}%" if r['status']=='available' else 'NA'] for r in matchrows])
    matched_quality=table(['Bench','Strategy','DEV accuracy','Actual mean tokens'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['mean_tokens']:.1f}"]
        for r in summary if r['policy']=='shared_k1' or r['policy'].startswith('matched_shared_k1_')])
    ci=table(['Bench','Router','Reference','Accuracy delta pp [95% CI]'],[
        [r['benchmark'],r['policy'],r['baseline'],f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"] for r in contrasts if r['metric']=='exact_match'])
    adapt=table(['Bench','Router','Different from own modal','Wins / losses on changed tasks','All-task delta pp [95% CI]'],[
        [r['benchmark'],r['policy'],f"{r['changed_actions']}/{r['tasks']}",f"{r['changed_correct_gains']} / {r['changed_correct_losses']}",f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"] for r in adaptation])
    st=table(['Request hash','Historical variants','Fresh variants /3','Completion tokens','Length finishes','Max wall(s)'],[
        [r['request_sha256'][:12],r['old_variants'],r['new_variants'],str(r['completion_tokens']),r['length_finishes'],f"{r['max_wall_seconds']:.2f}"] for r in stability])
    avail=b.read(c.DEST/'availability.json')
    av=table(['Benchmark','Original roster policy','Status','Reason'],[[r['benchmark'],r['policy'],r['status'],r.get('reason','')] for r in avail if r['policy'] in {x['id'] for x in b.read(b.CODE_DIR/'comparison_strategies_v2.json')['strategies']}])
    decisions=[]
    for bench in b.BENCHES:
        k0=lookup[bench,'shared_k0'];k1=lookup[bench,'shared_k1'];rd=lookup[bench,'uniform_random'];fx=lookup[bench,'best_fixed']
        decisions.append(f"- **{bench}**: k0/k1 accuracy {k0['accuracy']:.2f}% / {k1['accuracy']:.2f}%, Random {rd['accuracy']:.2f}%, strong fixed {fx['accuracy']:.2f}%. k1 vs k0 tokens {100*(k1['mean_tokens']/k0['mean_tokens']-1):+.1f}%. Shared action counts {len(k0['action_counts'])}/{len(k1['action_counts'])}; a point estimate above Random does not by itself prove a per-task selection gain.")
    stagecost=table(['Stage','Policy executions','Requests','Tokens','Sum client wall(s)','Failures','Length finishes'],[
        [stage,len(rs),sum(r['calls'] for r in rs),sum(r['tokens'] for r in rs) if all(r['tokens'] is not None for r in rs) else 'unknown',f"{sum(r['wall_seconds'] for r in rs):.2f}",sum(r['failed_calls'] for r in rs),sum(r['length_finishes'] for r in rs)]
        for stage in ('calibration','evaluation') for rs in [[r for r in rows if r['stage']==stage]]])
    text=f'''# E07: TRAIN cost calibration, real DEV comparison and stability re-check

This round completed {status['calibration_executions']} TRAIN calibration policy executions, {status['evaluation_executions']} DEV policy executions and 12 targeted stability requests. DEV is a new execution of the previously frozen 12 SQuAD + 12 Hotpot Context tasks; latencies are not pooled with the two earlier rounds from different time windows. The final router TEST was not used. An independent audit replayed all selections, native execution interfaces, scoring and per-request costs.

## Main results and decisions

{chr(10).join(decisions)}

{primary}

![Accuracy](accuracy.svg)

## Three cost measures

- **Tokens**: actual per-policy prompt + completion, including probes, restarts, recoveries and forced second executions; the input/output split is in summary.json. This is a resource proxy, not a dollar bill. Router CPU outside model calls has no tokens and is timed separately.
- **Time**: client wall time includes routing computation, requests and server waiting; mean/median/P95/max and router milliseconds are all kept. The GPU server is shared, so exclusive GPU seconds cannot be inferred; median latency cannot substitute for total cost.
- **Money**: neither actual nor estimated dollars are available. Local GPUs are not free, but there is no reliable GPU amortization/rate, so no conversion is fabricated. Cross-API models need input, output, cache and other billing items recorded separately, with the rate/bill at the time.

{stagecost}

The 12 stability requests are counted separately (see stability.json); calibration, research audit and per-task deployment costs are kept separate. Offline fitting or calibration cost is not hidden inside a free deployment.

## Equal-expected-token calibration and actual drift

For each benchmark, 12 tasks are fixed from E01 TRAIN by canonical-group hash round robin. Only the costs of these 24 tasks are read to set ratios, not their quality. For k0/k1, one/two full executions of the fixed or random policy are mixed: `p(two)=(target-c1)/(c2-c1)`. The execution order is fixed; the first valid-interface answer is chosen, otherwise the second; hidden correctness is never accessed. Each random draw is an independent uniform sample over the same seven configurations and does not rename or replace the original Uniform random.

{matching}

{matched_quality}

In this round, k1 and both calibrated retry controls have equal accuracy. On Hotpot, the fixed two-execution control has the same actual tokens as k1 and quality is still equal; the SQuAD matched control shows clear cost drift and cannot be called a strict equal-cost comparison. Both k0 token targets are below the calibrated single random execution mean cost, so "run random once or twice" alone cannot reach the target; these two NAs are feasible-range limits.

Outside the one/two range the policy is unavailable; p is not clipped, Default is not borrowed as Low/High, and DEV ratios are not changed post hoc. DEV started only after the calibration SHA was frozen. **This policy matches expected tokens on TRAIN; DEV cost deviations cannot still be called a strict equal-cost advantage.** Calibration uses only 12 tasks and one random draw, so the cost range/mixture ratio is itself uncertain, and this round's CIs are conditional on the frozen ratio; recalibration or random-seed variation is not covered. Some p values very close to 1 are not forcibly rounded.

![Quality vs measured tokens](quality_tokens.svg)

## Per-task selection value: each router against its own TRAIN-modal

The new Additive, Joint and capacity-matched Joint modal controls each use the modal action predicted over all TRAIN text; quality labels, DEV selections and DEV scores are not used. Shared k0/k1 keep the same already-verified TRAIN rule. All fixed controls are re-executed for real and do not reuse router answers. Strong fixed is the configuration with the highest TRAIN mean quality, while modal is the configuration most often predicted on TRAIN; the definitions differ and both are reported even when they coincide.

{adapt}

In this round, Shared, Joint and capacity-matched Joint never changed action relative to their own TRAIN-modal. Additive changed action on 7/12 tasks only on SQuAD, yielding 0 improvements and 2 regressions, with accuracy 16.67 percentage points lower; "did select dynamically" must not be written as "dynamic selection works". The locally positive results on the earlier 83 tasks are kept; those are different tasks from this round, and these 12-task results are not used to dismiss all routers.

Action changes are only a necessary sign of per-task adaptation; the resulting quality change must also be compared. Wins/losses on changed actions are a mechanism diagnostic, and this post-hoc subset cannot replace the full DEV main comparison. If there is no improvement over modal, beating Random cannot be attributed entirely to adaptation. Models, hyperparameters and candidate sets are not re-chosen based on DEV.

## Paired uncertainty

{ci}

Per-task differences use an E01 canonical group bootstrap with 2000 resamples, seed42, 2.5/97.5 percentiles; tasks are weighted equally and related tasks are resampled as groups. This is only a 24-task development re-check on data already viewed, not a new independent test; training, calibration and serving variation are not covered, and no confirmatory multiple-comparison claims are made. The user's development threshold remains a router accuracy point estimate above Random, with falling below strong fixed allowed; the CI describes evidence strength.

## Identical-request stability

All 4 historical anomalous request groups are replayed 3 times each with the same model/messages/seed/temperature/max_tokens/thinking, without changing the server, in round-robin order. These tasks were selected because of historical anomalies, so they cannot be used to estimate the anomaly rate of the whole benchmark.

{st}

In this round, each of the four request groups produced identical output across its three runs, and none hit the completion cap. Within-group variation was not reproduced; the server was not modified, and neither the root cause nor a fix of the historical issue was demonstrated.

If the three new answers agree, we can only say these three runs did not reproduce the same-round variation; this does not prove server determinism has been fixed, and the historical conflicting records are kept. If they still disagree, repeat variation in cost/answers persists. The actual cause has not been isolated by single-variable server experiments; it cannot be attributed directly to GPU load, and vLLM is not modified or other GPUs used on this basis. Hitting the 16384 completion cap is truncation by budget, not exceeding the budget; recovery requests are fully accounted.

## All policies and availability

{full}

{av}

The original 14 definitions are kept in full; High/Low/H3 in the Default-only/no-H3 scope are explicitly unavailable and not filled with zero. Also kept: generic, length rule, Shared0/1, cascade, two-attempt-fixed, Shared modal; newly added: two random-attempt controls, three text modal controls and calibratable matched policies. Only the original seven no-H3 restart actions are tested; NoSkill H1 is an extra simple fixed/probe control.

## Configuration and sources

Effective values come from this round's protocol.json, the current checked-in native protocol.json and configs/_base_/default.yaml. The two benchmarks have no configs/<bench>/default.yaml; this round re-parses and validates from the sources above and does not reuse historical ad hoc CLI sampling parameters. Every role uses Qwen temp 0, thinking=false, max_tokens 16384; seed/split 42, top_p 1, request timeout 700, H2 at most 3 interface recoveries, SDK retries 0, client concurrency 1. Only GPU0:8100 is reused; the GPU1 budget sweep is untouched, and GPU2+ is not used.

| Item | SQuAD | Hotpot Context |
| --- | --- | --- |
| Router TRAIN / all DEV | 168 / 52 | 181 / 55 |
| Cost-calibration TRAIN this round | 12 | 12 |
| Real DEV re-run this round | 12 | 12 |
| Final TEST used | 0 | 0 |
| Candidates | Frozen seven no-H3 Default | Same definition |
| Model / backend | Qwen3.5-9B / local vLLM | Same |
| Skill source | Frozen Direct/SkillOpt/Trace2Skill, each package SHA-bound | Same definition, own packages |
| Uncontrolled differences | Server time window/shared load vs earlier rounds | Same, plus historical long-output variation |

Source data paths and snapshot/skill/model-fit SHAs are in protocol.json bindings. "test" in source file names does not change the E01 router train/dev partition role; matching-calibration and evaluation task IDs and canonical groups do not overlap. The frozen E06 current-candidate TRAIN fit is used, with no new optimizer/epochs/batch/reflection/edit/gate/slow-update/meta-skill/checkpoint selection; these fields are N/A this round and historical training configs are unchanged. DEV/test were not used for checkpoint selection.

### Qwen Runtime Configuration

{table(['Field','Effective value'],[[k,str(v)] for k,v in runtime.items() if k!='serve_command'])}

The full current serve command is saved separately in qwen_runtime_config.json in the same directory, without credentials; the launch command and snapshot were checked to be consistent. The source of version records is stated in the runtime config. Names of conflicting Qwen environment variables are in environment_resolution.json and were removed; no secrets are stored.

## Failure, improvement and regression records

Infrastructure failures, final errors, truncations and budget violations are all counted as planned, and no tasks are removed. The per-task non-perfect and truncation index is in failures.json; not every non-perfect score can be attributed to interface errors. Per-router improvement/regression counts relative to modal are in adaptation.json. Raw answers, gold labels and messages are kept only in local outputs; no raw outputs were uploaded.

## Next steps and completion boundary

This round completed a targeted stability re-check for the two QA benchmarks, a real DEV comparison after TRAIN calibration, and per-task gain checks against each router's own modal. Failure/drift of expected-cost matching is also a result and cannot be fixed by post-hoc ratios. Keep k0, Additive, Joint and strong fixed/Random; k1 still needs an extra quality gain to justify its diagnostic overhead. Selecting different actions on one benchmark does not justify declaring general adaptation success.

Next, E08 should freeze a leave-one-family-out development protocol: related variants are held out together, and fitting/tuning/calibration happen only on source families; target-family scores do not enter fitting. Keep all comparison definitions and the incompatible-action fallback, and distinguish benchmark-level fixed selection from per-task routing. **This round did not run E08, nor did it complete the full E07 across nine benchmarks/four models/H3/dollar cost.** The final TEST remains reserved for E13.

## Reproduction and artifacts

```bash
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e07_cost
```

- code: paper_router/code/e07_cost.py, report_e07_cost.py, test_e07_cost.py.
- public results: paper_router/resuslts/E07/cost_v1/; report and figures: paper_router/report/E07/cost_v1/.
- private: results private/ holds the fixed partitions, exact requests and checksum manifests; outputs/paper_router/E07_cost_v1/ holds all raw executions. Neither is uploaded.
- validation_manifest.json: independent decision/native request replay, score recomputation, TRAIN calibration/modal recomputation, cost and SHA checks.
'''
    (REPORT/'analysis.md').write_text(text)
    notes=b.ROOT/'paper_router/report/dated'/cfg['date'];notes.mkdir(parents=True,exist_ok=True)
    note_text=text.replace('(accuracy.svg)','(e07_cost_accuracy.svg)').replace('(quality_tokens.svg)','(e07_cost_quality_tokens.svg)')
    (notes/'paper_router_e07_cost_analysis.md').write_text(note_text)
    for name in ('accuracy','quality_tokens'):
        for ext in ('svg','png'):shutil.copyfile(REPORT/f'{name}.{ext}',notes/f'e07_cost_{name}.{ext}')
    b.save(notes/'e07_cost_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(audit=b.read(c.DEST/'validation_manifest.json'),summary=[r for r in summary if r['policy'] in CORE],stability=stability),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
