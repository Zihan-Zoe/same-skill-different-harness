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
        decisions.append(f"- **{bench}**：k0/k1 accuracy {k0['accuracy']:.2f}% / {k1['accuracy']:.2f}%，Random {rd['accuracy']:.2f}%，强固定 {fx['accuracy']:.2f}%。k1 相对 k0 token {100*(k1['mean_tokens']/k0['mean_tokens']-1):+.1f}%。Shared 动作数 {len(k0['action_counts'])}/{len(k1['action_counts'])}；超过 Random 的点估计不自动证明逐题选择收益。")
    stagecost=table(['Stage','Policy executions','Requests','Tokens','Sum client wall(s)','Failures','Length finishes'],[
        [stage,len(rs),sum(r['calls'] for r in rs),sum(r['tokens'] for r in rs) if all(r['tokens'] is not None for r in rs) else 'unknown',f"{sum(r['wall_seconds'] for r in rs):.2f}",sum(r['failed_calls'] for r in rs),sum(r['length_finishes'] for r in rs)]
        for stage in ('calibration','evaluation') for rs in [[r for r in rows if r['stage']==stage]]])
    text=f'''# E07：TRAIN 成本校准、真实 DEV 对比与稳定性复核

本轮完成 {status['calibration_executions']} 次 TRAIN 校准策略执行、{status['evaluation_executions']} 次 DEV 策略执行、12 次定向稳定性请求。DEV 为原先冻结的 SQuAD12题＋Hotpot Context12题的新执行；不与前两轮不同时间段的延迟混算。最终 router TEST 未使用。独立审计已重放所有选择、原生执行接口、评分和逐请求成本。

## 主要结果和决策

{chr(10).join(decisions)}

{primary}

![Accuracy](accuracy.svg)

## 三种成本口径

- **Token**：逐策略实际 prompt＋completion，包含 probe、重启、恢复与强制第二次执行；输入/输出分列见 summary.json。它是资源代理，不是美元账单。模型调用以外的 router CPU 没有 token，单独计时。
- **时间**：client wall 包含路由计算、请求及服务等待；mean/median/P95/max 与 router 毫秒均保留。共享 GPU 服务，不能反推独占 GPU 秒数；不能用中位耗时替代总费用。
- **金钱**：actual/estimated dollars 都不可得。本地 GPU 不免费，但没有可靠 GPU 分摊/费率，未伪造折算。跨 API 模型需分别记录输入、输出、缓存等计费项和当次费率/账单。

{stagecost}

12 次稳定性请求另计，见 stability.json；校准、研究审计和部署单题成本分开。没有将离线拟合或校准成本隐藏在免费部署中。

## 同预期 token 校准及实际漂移

每 benchmark 从 E01 TRAIN 按 canonical-group hash round robin 固定选12题。只读取这24题的成本，不读取质量来定比例。对 k0/k1，分别将固定或随机策略的一次/两次完整执行做混合：`p(two)=(target-c1)/(c2-c1)`。固定先后执行次数，选首个有效接口答案，否则第二个；不访问 hidden correctness。随机每次在同七配置内独立均匀抽样，不更名替换原始 Uniform random。

{matching}

{matched_quality}

本轮 k1 与两种校准重试控制的 accuracy 均持平。Hotpot 的固定两次执行实际 token 与 k1 相同，质量仍持平；SQuAD 的匹配控制存在明显成本漂移，不能称严格同成本比较。两项 k0 的 token 目标均低于校准的单次随机平均成本，无法仅靠“随机执行一次或两次”降到目标，故这两项 NA 是可行区间限制。

在 one/two 区间外即 unavailable；不截断 p、不借用 Default 充当 Low/High、不事后改变 DEV 比例。校准后 SHA 冻结才开始 DEV。**这是 TRAIN 上预期 token 匹配的策略，不能把 DEV 成本偏离仍称为严格同成本优势。** 只用12题校准且一次随机抽样，成本区间/混合比例本身有不确定性，本轮 CI 条件于该冻结比例；没有覆盖重新校准或随机 seed 波动。部分 p 很接近1也不强行四舍五入。

![Quality vs measured tokens](quality_tokens.svg)

## 逐题选择价值：每个 router 对应自己的 TRAIN-modal

新 Additive、Joint、Joint 容量匹配版 modal 分别使用全部 TRAIN 文本预测的众数动作；不使用质量标签、DEV 选择或 DEV 得分。Shared k0/k1 沿用已核对的同一 TRAIN 规则。所有固定对照重新真实执行，不复用 router 答案。强固定是 TRAIN 平均质量最高配置，modal 是 TRAIN 预测动作频数最高配置，定义不同，重合时仍报告。

{adapt}

本轮 Shared、Joint、容量匹配 Joint 均未相对自身 TRAIN-modal 改变动作。Additive 只在 SQuAD 有7/12题改变动作，带来0题改善、2题退化，accuracy 低16.67个百分点；不能将“确实动态选择了”写成“动态选择有效”。先前83题中的局部正向结果仍保留，它们与本轮任务不同；这里不以12题的结果否定所有 router。

动作变化只是逐题适配的必要迹象；还需比较它带来的质量变化。不同动作上的 wins/losses 是机制诊断，不能拿这个事后子集的表现替代全部 DEV 主比较。若相对 modal 不改善，不能把超过 Random 全部解释为适配。这里不基于 DEV 重新挑模型、调参或改候选集合。

## 配对不确定性

{ci}

同题差值按 E01 canonical group bootstrap2000、seed42、2.5/97.5百分位；任务等权，相关任务成组重采样。仅24题开发复核，历史上已查看，不能称新独立测试；不覆盖训练、校准或服务波动，不做多重比较确认性宣称。用户开发门槛仍为 router accuracy 点估计超过 Random，允许低于强固定；CI 描述证据强弱。

## 相同请求稳定性

固定重放历史全部4组异常请求，各3次，相同模型/messages/seed/temperature/max_tokens/thinking，不改服务，round robin 次序。任务因为历史异常被选择，不能据此估计整个 benchmark 的异常率。

{st}

四组请求在本轮各自三次输出完全一致，均未达到 completion 上限。本轮没有复现组内波动；没有修改服务，也没有证明历史问题的根因或修复。

若三个新回答一致，只能说这三次没有复现同轮差异，不能证明服务确定性已经修复；历史矛盾记录保留。若仍不一致，成本/回答重复波动仍存在。实际原因没有通过单变量服务实验隔离；不能直接归因于 GPU 负载，也不据此修改 vLLM 或占用其他 GPU。达到16384 completion cap 是按预算截断，不是超过预算；恢复请求完整计账。

## 全部策略与可用性

{full}

{av}

原14项定义完整保留；Default-only/no-H3 范围中的 High/Low/H3 明确 unavailable，未用零补缺。另保留 generic、length rule、Shared0/1、cascade、two-attempt-fixed、Shared modal；新增两个随机尝试、三个文本 modal 和可校准匹配策略。只检验原七 no-H3 restart 动作；NoSkill H1 为额外简单固定/probe 对照。

## 配置与来源

有效值来自本轮 protocol.json、当前 checked-in native protocol.json 与 configs/_base_/default.yaml。两项无 configs/<bench>/default.yaml；本轮从上述源重新解析和验证，没有沿用历史临时 CLI 采样参数。每角色 Qwen temp0、thinking=false、max_tokens16384；seed/split42、top_p1、请求timeout700、H2最多3次接口恢复、SDK重试0、客户端并发1。仅复用 GPU0:8100，GPU1预算 sweep 不调整，不用GPU2+。

| 项目 | SQuAD | Hotpot Context |
| --- | --- | --- |
| Router TRAIN / 全部 DEV | 168 / 52 | 181 / 55 |
| 本轮成本校准 TRAIN | 12 | 12 |
| 本轮 DEV真实重跑 | 12 | 12 |
| 最终 TEST 使用 | 0 | 0 |
| 候选 | 冻结七 no-H3 Default | 同定义 |
| 模型 / 后端 | Qwen3.5-9B / local vLLM | 相同 |
| Skill 来源 | 冻结 Direct/SkillOpt/Trace2Skill，各包 SHA 绑定 | 同定义、各自包 |
| 不可控差异 | 与旧轮次的服务时间段/共享负载 | 相同，另有历史长输出波动 |

源数据路径和 snapshot/skill/模型拟合 SHA 在 protocol.json bindings。源文件名 test 不改变 E01 router train/dev 分区角色；匹配校准与评价 task ID、canonical group 均不交叉。使用冻结 E06 当前候选 TRAIN 拟合，没有新增 optimizer/epochs/batch/reflection/edit/gate/slow-update/meta-skill/checkpoint selection；这些字段本轮为 N/A，历史训练配置不变。没有用 DEV/test 作 checkpoint 选择。

### Qwen Runtime Configuration

{table(['Field','Effective value'],[[k,str(v)] for k,v in runtime.items() if k!='serve_command'])}

完整当前 serve command 另存同目录 qwen_runtime_config.json，无凭证；启动命令、snapshot核对一致。版本记录来源在 runtime 中明确。冲突 Qwen 环境变量名见 environment_resolution.json，已移除；不存密钥。

## 失败、改善与退化记录

基础设施失败、最终错误、截断与 budget violation 全部按原计划计入，不删除任务。逐题非满分和截断索引见 failures.json；不是所有非满分都可归因于接口错误。每个 router 相对 modal 的改善/退化计数见 adaptation.json。原答案、金标准和消息只保存在本地 outputs；没有上传原始输出。

## 下一步与完成边界

本轮完成两项 QA 的定向稳定性复核、TRAIN 校准后真实 DEV 对比、各自 modal 的逐题收益检查。期望成本匹配失败/漂移也是结果，不能通过事后配比修复。保留 k0、Additive、Joint 与强固定/Random；k1 尚需额外质量收益证明其诊断开销。不能用一个 benchmark 上选择了不同动作就宣布普遍适配成功。

E08 下一步应冻结 leave-one-family-out 开发协议：相关变体整体留出，只在来源家族拟合/调参/校准；目标家族分数不参与拟合。保留全部比较定义和不兼容动作 fallback，区分 benchmark 固定选择与逐题路由。**本轮没有执行 E08，也没有完成九 benchmark/四模型/H3/美元成本的整个 E07。** 最终 TEST 继续留到 E13。

## 复现和产物

```bash
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e07_cost
```

- code：paper_router/code/e07_cost.py、report_e07_cost.py、test_e07_cost.py。
- public results：paper_router/resuslts/E07/cost_v1/；报告与图：paper_router/report/E07/cost_v1/。
- private：结果 private/ 包含固定分区、精确请求和校验清单；outputs/paper_router/E07_cost_v1/ 包含所有原始执行。均不上传。
- validation_manifest.json：独立决策/原生请求重放、评分重算、TRAIN校准/众数重算、成本和 SHA 检查。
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
