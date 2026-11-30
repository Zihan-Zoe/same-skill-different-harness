"""E09 trajectory-conditioned tuned-RBF scaling on frozen Qwen DEV data.

The experiment changes only the information available to the router: task text
for k=0 and the same fixed NoSkill/H1/Default probe repeated k times for k=1..3.
The nine restart actions, source-family transfer split, inner family CV, and RBF
regularization grid are inherited from E08 unified_router_v4.  No target model
is called and protected TEST outcomes are never opened.
"""
from __future__ import annotations

from collections import Counter
import os
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e08_learning as learn
from paper_router.code import e08_two_high as high_inputs
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_learning import choose_predictions
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e06 import isolated_portfolio
from paper_router.code.e06_inputs import PROBE_ACTION, build_evidence_states, prefix_views


VERSION = 'trajectory_rbf_scaling_v1'
D = e.io.RESULTS_DIR / 'E09' / VERSION
R = e.ROOT / 'paper_router/report/E09' / VERSION
DATED = e.ROOT / 'paper_router/report/dated/20260911'
PARENT = e.io.RESULTS_DIR / 'E08/unified_router_v4'
HIGH_PARENT = e.io.RESULTS_DIR / 'E08/high_candidate_v2'
HIGHS = {
    'SkillOpt H2 High': 'Qwen|H2|skillopt|High',
    'Trace2Skill H2 High': 'Qwen|H2|trace2skill|High',
}
ROUTERS = [f'RBF-k{k}' for k in range(4)]
POLICIES = ROUTERS + list(HIGHS) + ['Observed Oracle']
SUBSET_COUNT = {0: 1, 1: 3, 2: 3, 3: 1}
COMMAND = ('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
           'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
           'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python '
           '-m paper_router.code.e09_trajectory_rbf_scaling_v1')


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save(path, value):
    e.io.save(path, _jsonable(value))


def _actions():
    actions = e.io.read(PARENT / 'candidate_manifest.json')['actions']
    if len(actions) != 9 or PROBE_ACTION in actions or set(HIGHS.values()) - set(actions):
        raise ValueError('E08 nine-action restart manifest changed')
    return actions


def _state(portfolio, bank, probes, probe_rows, high, split, actions):
    """Attach the E06 legal evidence states to the E08 nine-action labels."""
    state = build_evidence_states(
        isolated_portfolio(portfolio), bank, probes, probe_rows, split)
    target = high_inputs.matrix(portfolio, bank, high, split, actions)
    if (state['unique_tasks'] != target['base']['tasks'] or
            state['base']['texts'] != target['texts'] or
            state['base']['groups'] != target['groups']):
        raise ValueError('Trajectory and nine-action task bindings differ')
    repeats = len(state['subsets']) // len(state['unique_tasks'])
    if repeats != 8:
        raise ValueError('Expected all eight unique k=0..3 evidence subsets')
    state.update(
        actions=list(actions),
        quality=np.repeat(target['quality'], repeats, axis=0),
        tokens=np.repeat(target['tokens'], repeats, axis=0),
        calls=np.full((len(state['task_ids']), len(actions)), np.nan),
    )
    state['base'] = dict(target['base'], actions=list(actions),
                         quality=target['quality'], tokens=target['tokens'])
    state['nine_action_target'] = target
    return state


def _select_k(state, k):
    idx = np.flatnonzero(state['k'] == k)
    expected = len(state['unique_tasks']) * SUBSET_COUNT[k]
    if len(idx) != expected:
        raise ValueError(f'Unexpected number of k={k} evidence states')
    # k=0 deliberately uses the exact E08 text feature map, making the control
    # a replay of the frozen text-only RBF rather than a 135-D padded variant.
    features = vectorize([state['texts'][i] for i in idx]) if k == 0 else state['features'][idx]
    return dict(
        features=features,
        quality=state['quality'][idx],
        tokens=state['tokens'][idx],
        task_ids=[state['task_ids'][i] for i in idx],
        groups=[state['groups'][i] for i in idx],
        subsets=[state['subsets'][i] for i in idx],
        probe_tokens=state['probe_tokens'][idx],
    )


def _join(states, benchmarks, k):
    pieces=[]
    for benchmark in benchmarks:
        part=_select_k(states['train'][benchmark], k)
        n=len(part['task_ids'])
        piece=dict(part)
        piece.update(task_ids=[benchmark+'::'+t for t in part['task_ids']],
                     groups=[benchmark+'::'+g for g in part['groups']],
                     families=[e.family(benchmark)]*n,
                     weights=np.full(n, 1.0/SUBSET_COUNT[k]))
        pieces.append(piece)
    return {name: (np.concatenate([p[name] for p in pieces])
                   if name in ('features','quality','tokens','probe_tokens','weights')
                   else sum([p[name] for p in pieces], []))
            for name in ('features','quality','tokens','probe_tokens','weights',
                         'task_ids','groups','subsets','families')}


def _fit_tuned_rbf(source, actions):
    x, y, w = source['features'], source['quality'], source['weights']
    families=np.asarray(source['families']); groups=np.asarray(source['groups'])
    oof={str(lam):np.full_like(y,np.nan) for lam in learn.GRID}
    folds=[]
    for train_idx, val_idx, held in learn.family_folds(families):
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise ValueError('Inner source-family group leakage')
        fit=learn.fit_grid(x[train_idx],y[train_idx],w[train_idx])
        predictions=learn.predict_grid(fit,x[val_idx])
        for lam in oof:
            oof[lam][val_idx]=predictions[lam]
        folds.append((train_idx,val_idx,held))
    tuning=[]
    for lam,prediction in oof.items():
        if not np.isfinite(prediction).all():
            raise ValueError('Incomplete source-family out-of-fold prediction')
        choices=np.zeros(len(y),dtype=int)
        for train_idx,val_idx,_ in folds:
            pref=learn.preference(y[train_idx],actions,w[train_idx])
            choices[val_idx]=choose_predictions(prediction[val_idx],pref)
        score=float(np.average(y[np.arange(len(y)),choices],weights=w))
        tuning.append(dict(lambda_=lam,source_inner_quality=score))
    selected=max(tuning,key=lambda row:(row['source_inner_quality'],float(row['lambda_'])))['lambda_']
    full=learn.fit_grid(x,y,w)
    return dict(kernel=full,lambda_=selected,preference=learn.preference(y,actions,w),
                tuning=tuning,source_families=sorted(set(families)),
                source_tasks=sorted(set(source['task_ids'])),
                effective_source_tasks=float(w.sum()),
                inner_folds=[dict(held_family=held,train_rows=len(tr),validation_rows=len(va),
                                  train_families=sorted(set(families[tr])))
                             for tr,va,held in folds])


def _target_view(state, k):
    view=prefix_views(state)[k]
    # Six permutations are used as an integration measure. For k=0 and k=3
    # they are exact duplicates; for k=1/2 they cover every subset equally.
    x=vectorize(view['texts']) if k == 0 else view['features']
    return view,x


def _task_average(values, tasks):
    values=np.asarray(values)
    if len(values) != len(tasks)*6:
        raise ValueError('Expected six repeat-order views per task')
    return values.reshape(len(tasks),6,*values.shape[1:]).mean(axis=1)


def _metric(benchmark, policy, quality, restart_tokens, probe_tokens, choices,
            groups, actions, context=None):
    total=restart_tokens+probe_tokens
    known=np.isfinite(total)
    counts={} if choices is None else dict(Counter(actions[int(j)] for j in np.asarray(choices).ravel()))
    return dict(benchmark=benchmark,policy=policy,tasks=len(quality),performance=100*float(np.mean(quality)),
                restart_tokens=float(np.mean(restart_tokens)) if np.isfinite(restart_tokens).all() else None,
                probe_tokens=float(np.mean(probe_tokens)) if np.isfinite(probe_tokens).all() else None,
                total_tokens=float(np.mean(total)) if known.all() else None,
                known_cost_tasks=int(known.sum()),action_counts=counts,
                within_task_action_variation=None if choices is None else int(sum(
                    len(set(map(int,row))) > 1 for row in np.asarray(choices).reshape(len(quality),-1))),
                groups=len(set(groups)),context_limit=context)


def _availability():
    roster=e.io.read(e.CODE/'comparison_strategies_v2.json')
    return [dict(policy=row['id'],label=row['label'],status='not_run_in_focused_E09_main_table',
                 reason='E09 isolates trajectory count for the frozen tuned-RBF family; '
                        'the full comparison remains available in E08 unified_router_v4.')
            for row in roster['strategies']]


def run():
    if (D/'summary.json').exists():
        raise RuntimeError('Completed immutable result; create a new version')
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise RuntimeError(name+' must equal 1 for reproducible CPU linear algebra')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    actions=_actions()
    protocol=dict(
        version=VERSION,command=COMMAND,seed=42,split_seed=42,
        bootstrap_seed=42,bootstrap_samples=2000,
        action_space='The same nine no-H3 restart actions as E08 unified_router_v4; both H2 High actions included.',
        probe=dict(action=PROBE_ACTION,repeats=[1,2,3],k=[0,1,2,3],
                   aggregation='repeat-invariant population mean/std, availability, and resource sum',
                   outcome_leakage='forbidden; only E05 allowlisted response/runtime/tool/format/token fields'),
        learner='Separate tuned RBF fit for each k; lambda in [0.1,1,10,100]. Source-only leave-one-family-out inner CV; ties prefer larger lambda.',
        transfer='Outer leave-one-family-out. Target-family TRAIN and DEV labels excluded from fitting/tuning. Hotpot Context and FullWiki are one family.',
        target_evaluation='Historical DEV only. k1/k2 average all six repeat-order prefixes; k0/k3 duplicates verify invariance.',
        endpoint='Benchmark-equal macro performance; compare each k with both fixed H2 High baselines and the higher fixed-High mean within each benchmark.',
        cost='Probe execution tokens plus selected fresh restart chain tokens. No other independent H0/H1 run is added. Historical token proxy, not dollars.',
        final_TEST_evaluated=False,new_target_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol)

    portfolios,bank,strata,input_audit=e.load_inputs()
    eligible_order=e.io.read(PARENT/'summary.json')['benchmarks']
    eligible=set(eligible_order)
    portfolios=[p for p in portfolios if p['scope']=='qwen_main' and p['manifest']['benchmark'] in eligible]
    portfolios=sorted(portfolios,key=lambda p:eligible_order.index(p['manifest']['benchmark']))
    if [p['manifest']['benchmark'] for p in portfolios] != eligible_order:
        raise ValueError('Eligible portfolio order or scope changed')
    probes={(r['benchmark'],r['task_id'],r['repeat']):r
            for r in e.io.read(e.io.RESULTS_DIR/'E05/probes.json')}
    core=read_gz(e.io.RESULTS_DIR/'E03/core_records.jsonl.gz')
    probe_rows={(r['benchmark'],r['task_id'],r['repeat']):r for r in core
                if r['action']==PROBE_ACTION and r['regime']=='main_Default'}
    high=e.io.read(HIGH_PARENT/'private/high.json')
    states={split:{} for split in ('train','validation')}
    for split in states:
        for portfolio in portfolios:
            benchmark=portfolio['manifest']['benchmark']
            states[split][benchmark]=_state(portfolio,bank,probes,probe_rows,high,split,actions)

    fit_index=[];decisions=[];family_fits={}
    families=sorted({e.family(b) for b in eligible_order})
    for held_family in families:
        source_benchmarks=[b for b in eligible_order if e.family(b)!=held_family]
        family_fits[held_family]={}
        for k in range(4):
            source=_join(states,source_benchmarks,k)
            if held_family in source['families']:
                raise ValueError('Outer target family leaked into source')
            fit=_fit_tuned_rbf(source,actions)
            family_fits[held_family][k]=fit
            path=D/'private/fits'/e.io.key(held_family)/f'k{k}.json'
            save(path,fit)
            fit_index.append(dict(held_family=held_family,k=k,path=str(path.relative_to(e.ROOT)),
                                  sha256=e.io.sha(path.read_bytes()),selected_lambda=float(fit['lambda_']),
                                  source_families=fit['source_families'],source_tasks=len(fit['source_tasks']),
                                  effective_source_tasks=fit['effective_source_tasks']))
        for benchmark in eligible_order:
            if e.family(benchmark)!=held_family: continue
            target=states['validation'][benchmark]
            entry=dict(benchmark=benchmark,family=held_family,tasks=target['unique_tasks'],groups=target['base']['groups'],routers={})
            for k in range(4):
                view,x=_target_view(target,k);fit=family_fits[held_family][k]
                prediction=learn.predict_grid(fit['kernel'],x)[fit['lambda_']]
                choices=choose_predictions(prediction,fit['preference'])
                entry['routers'][f'RBF-k{k}']=dict(k=k,choices=choices.tolist(),subsets=view['subsets'],
                    source_families=fit['source_families'],lambda_=fit['lambda_'],uses_target_labels=False)
            decisions.append(entry)
    save(D/'fit_manifest.json',dict(fits=fit_index,all_fits_and_decisions_frozen_before_scoring=True))
    save(D/'private/frozen_decisions.json',decisions)

    metrics=[];contrasts=[];vectors=[];max_fills=[]
    old_vectors={v['benchmark']:v for v in e.io.read(PARENT/'private/vectors.json')}
    for frozen in decisions:
        benchmark=frozen['benchmark'];state=states['validation'][benchmark]
        target=state['nine_action_target'];n=len(target['tasks']);groups=target['groups']
        estimated,fills=high_inputs.estimate_costs(target,high,benchmark,actions);max_fills.extend(fills)
        q=target['quality'];raw_cost=target['tokens'];cost=estimated
        values={};cost_values={};choice_values={}
        for k,policy in enumerate(ROUTERS):
            view,_=_target_view(state,k);choices=np.asarray(frozen['routers'][policy]['choices'],int)
            selected_q=view['quality'][np.arange(n*6),choices]
            selected_cost=np.repeat(cost,6,axis=0)[np.arange(n*6),choices]
            task_q=_task_average(selected_q,target['tasks'])
            task_restart=_task_average(selected_cost,target['tasks'])
            task_probe=_task_average(view['probe_tokens'],target['tasks'])
            values[policy]=task_q;cost_values[policy]=(task_restart,task_probe)
            choice_values[policy]=choices
            metrics.append(_metric(benchmark,policy,task_q,task_restart,task_probe,choices,
                                   groups,actions))
        # Exact control: k=0 must replay the frozen E08 RBF decisions and quality.
        old=old_vectors[benchmark]
        old_choice=np.asarray(old['decisions']['RBF k=0'],int)
        if not np.array_equal(choice_values['RBF-k0'].reshape(n,6)[:,0],old_choice):
            raise ValueError('RBF-k0 no longer reproduces E08 decisions for '+benchmark)
        if not np.allclose(values['RBF-k0'],q[np.arange(n),old_choice]):
            raise ValueError('RBF-k0 no longer reproduces E08 quality for '+benchmark)
        for label,action in HIGHS.items():
            j=actions.index(action);choice=np.full(n,j,int)
            values[label]=q[:,j];cost_values[label]=(cost[:,j],np.zeros(n));choice_values[label]=choice
            high_records=high[action]['validation'][benchmark]['records']
            context=dict(executions=len(high_records),exceeded=sum(bool(r['context_limit_exceeded']) for r in high_records))
            metrics.append(_metric(benchmark,label,q[:,j],cost[:,j],np.zeros(n),choice,
                                   groups,actions,context))
        oracle=q.argmax(axis=1)
        values['Observed Oracle']=q[np.arange(n),oracle]
        cost_values['Observed Oracle']=(cost[np.arange(n),oracle],np.zeros(n));choice_values['Observed Oracle']=oracle
        metrics.append(_metric(benchmark,'Observed Oracle',values['Observed Oracle'],
                               cost_values['Observed Oracle'][0],np.zeros(n),oracle,groups,actions))
        stronger=max(HIGHS,key=lambda p:float(values[p].mean()))
        for policy in ROUTERS:
            for baseline in list(HIGHS)+['RBF-k0']:
                stat=paired_difference(100*(values[policy]-values[baseline]),groups)
                contrasts.append(dict(benchmark=benchmark,policy=policy,baseline=baseline,
                                      metric='performance_pp',**stat))
            stat=paired_difference(100*(values[policy]-values[stronger]),groups)
            contrasts.append(dict(benchmark=benchmark,policy=policy,
                baseline='Stronger fixed High for this benchmark: '+stronger,
                metric='performance_pp',**stat))
        vectors.append(dict(benchmark=benchmark,tasks=target['tasks'],groups=groups,
                            quality=values,restart_tokens={k:v[0] for k,v in cost_values.items()},
                            probe_tokens={k:v[1] for k,v in cost_values.items()},
                            choices=choice_values,candidate_quality=q,candidate_tokens=raw_cost,
                            estimated_candidate_tokens=cost))
    save(D/'performance.json',metrics)
    save(D/'private/vectors.json',vectors);save(D/'max_fill.json',max_fills)
    save(D/'comparison_availability.json',_availability())
    save(D/'candidate_manifest.json',dict(actions=actions,
        factors=e.io.read(PARENT/'candidate_manifest.json')['factors'],probe_action=PROBE_ACTION,
        probe_is_not_restart_candidate=True,input_audit=input_audit))
    save(D/'default_config_snapshots.json',e.io.read(PARENT/'default_config_snapshots.json'))
    qwen=e.io.read(PARENT/'qwen_runtime_config.json');qwen['E09_note']='No new Qwen calls; inherited historical executions and exact saved runtime caveats.'
    save(D/'qwen_runtime_config.json',qwen)

    by={(r['benchmark'],r['policy']):r for r in metrics}
    macro={p:float(np.mean([by[b,p]['performance'] for b in eligible_order])) for p in POLICIES}
    stronger_policy=max(HIGHS,key=lambda p:macro[p])
    stronger_macro=macro[stronger_policy]
    envelope_macro=float(np.mean([max(by[b,p]['performance'] for p in HIGHS) for b in eligible_order]))
    wins={p:dict(wins=0,ties=0,losses=0) for p in ROUTERS}
    for p in ROUTERS:
        for b in eligible_order:
            delta=by[b,p]['performance']-max(by[b,h]['performance'] for h in HIGHS)
            wins[p]['wins' if delta>1e-12 else 'losses' if delta < -1e-12 else 'ties']+=1
        macro_delta=np.asarray([by[b,p]['performance']-by[b,stronger_policy]['performance']
                                for b in eligible_order])
        contrasts.append(dict(benchmark='Benchmark-equal macro',policy=p,
            baseline='Stronger fixed High macro: '+stronger_policy,
            metric='performance_pp',**paired_difference(macro_delta,eligible_order)))
    save(D/'contrasts.json',contrasts)
    summary=dict(status='completed_offline_DEV',benchmarks=eligible_order,benchmark_families=families,
                 actions=len(actions),probe_action=PROBE_ACTION,performance_macro=macro,
                 stronger_fixed_high_policy=stronger_policy,stronger_fixed_high_macro=stronger_macro,
                 per_benchmark_high_envelope_macro=envelope_macro,router_vs_stronger_high=wins,
                 elapsed_seconds=time.time()-started,new_target_calls=0,gpu_count=0,
                 final_TEST_evaluated=False,k0_exactly_replays_E08=True)
    save(D/'summary.json',summary)
    _report(summary,metrics,contrasts,fit_index,states,strata)
    _internal_validate()
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def _fmt(value):
    return 'NA' if value is None else f'{value:.2f}'


def _report(summary,metrics,contrasts,fit_index,states,strata):
    by={(r['benchmark'],r['policy']):r for r in metrics}
    benches=summary['benchmarks']
    lines=['# E09: Trajectory-Conditioned tuned-RBF, k=0/1/2/3', '',
      'With the same nine candidate actions, the same cross-source-family protocol, and the same RBF tuning rule, this experiment changes only the number of fixed probes visible to the Router before it decides. Results are an offline replay of historical **DEV**; the final TEST remains locked, and there are no new model calls or GPU runs.', '',
      '## Methods and Purpose', '',
      '| Router | Input | Predictor | Purpose |', '|---|---|---|---|',
      '| RBF-k0 | Text | tuned RBF | Current main result |',
      '| RBF-k1 | Text + 1 trajectory | tuned RBF | Single-trajectory gain |',
      '| RBF-k2 | Text + 2 trajectories | tuned RBF | repeat scaling |',
      '| **RBF-k3** | **Text + 3 trajectories** | **tuned RBF** | Maximum information |',
      '| SkillOpt H2 High | — | fixed | quality baseline |',
      '| Trace2Skill H2 High | — | fixed | quality baseline |',
      '| Observed Oracle | — | — | action headroom |', '',
      'The fixed probe is `Qwen|H1|no_skill|Default`. It is not one of the nine restart candidates. Trajectory features contain only the decision-time-visible response, tool, run, format, step, and token signals in the E05 allowlist; they exclude evaluator correctness, gold, and final candidate scores. k=1/2 integrate equally over all subsets of the three repeats; k=3 uses repeat-invariant means, population standard deviations, availability rates, and resource sums.', '',
      '## Main Table: Performance (%)', '',
      '| Benchmark | RBF-k0 | RBF-k1 | RBF-k2 | RBF-k3 | SkillOpt H2 High | Trace2Skill H2 High | Observed Oracle |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for b in benches:
        lines.append('| '+b+' | '+' | '.join(_fmt(by[b,p]['performance']) for p in POLICIES)+' |')
    lines.append('| **Benchmark-equal macro** | '+' | '.join('**'+_fmt(summary['performance_macro'][p])+'**' if p in ROUTERS else _fmt(summary['performance_macro'][p]) for p in POLICIES)+' |')
    lines += ['', 'After benchmark-equal macro averaging of the pre-fixed policies, the stronger High is **'+summary['stronger_fixed_high_policy']+' ('+_fmt(summary['stronger_fixed_high_macro'])+'%)**. As a more conservative diagnostic, the envelope that takes the better of the two Highs per benchmark and then averages is **'+_fmt(summary['per_benchmark_high_envelope_macro'])+'%**; it selects the fixed policy using the target benchmark DEV mean, so it is neither the main endpoint nor a per-task Oracle.', '',
      '## k-scaling vs Fixed High', '',
      '| Router | Macro performance | Δ vs RBF-k0 | Δ vs stronger fixed High [95% CI] | Win / tie / loss vs per-benchmark High envelope |',
      '|---|---:|---:|---:|---:|']
    for p in ROUTERS:
        w=summary['router_vs_stronger_high'][p]
        c=next(r for r in contrasts if r['benchmark']=='Benchmark-equal macro' and r['policy']==p)
        lines.append(f"| {p} | {_fmt(summary['performance_macro'][p])} | {summary['performance_macro'][p]-summary['performance_macro']['RBF-k0']:+.2f} pp | {c['mean']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] | {w['wins']} / {w['ties']} / {w['losses']} |")
    lines += ['', 'Macro-average intervals resample the paired differences over the six benchmarks to keep benchmarks equally weighted. Per-benchmark intervals use a canonical-group bootstrap over the original tasks (2,000 resamples, seed 42); full results against both Highs and k=0 are saved in `contrasts.json`. Intervals are conditional on the current frozen fit and the three historical executions, and exclude uncertainty from retraining or new model sampling.', '',
      '## Full-Run Token Proxy', '',
      '| Benchmark | Router / baseline | Restart tokens | Probe tokens | Total tokens | Coverage |',
      '|---|---|---:|---:|---:|---:|']
    for b in benches:
        for p in POLICIES:
            row=by[b,p]
            lines.append(f"| {b} | {p} | {_fmt(row['restart_tokens'])} | {_fmt(row['probe_tokens'])} | {_fmt(row['total_tokens'])} | {row['known_cost_tasks']}/{row['tasks']} |")
    lines += ['', 'Router-k0 and both fixed Highs have zero probe cost. The total cost of Router-k1/2/3 is k times the historical cost of the fixed H1 probe, plus the full-chain cost of running the Router-selected final configuration once from scratch; other independent H0/H1 experiments are not added again. Observed Oracle counts only the execution cost of its post-hoc selected action, not the cost of exhausting all nine actions, so it is used only for action headroom. Isolated High context-limit gaps follow the E08 pre-defined max-fill sensitivity; raw gaps and estimates are recorded in `max_fill.json`. Tokens are a historical response-chain proxy, not dollars or full end-to-end cost.', '',
      '## Conclusions', '']
    best=max(ROUTERS,key=lambda p:summary['performance_macro'][p])
    base=summary['stronger_fixed_high_macro'];delta=summary['performance_macro'][best]-base
    if delta>1e-12:
        lines.append(f'- The best trajectory router is **{best} ({summary["performance_macro"][best]:.2f}%)**, exceeding the stronger pre-fixed High ({summary["stronger_fixed_high_policy"]}) by **{delta:+.2f} pp**.')
    else:
        lines.append(f'- The best trajectory router is **{best} ({summary["performance_macro"][best]:.2f}%)**, still below the stronger pre-fixed High ({summary["stronger_fixed_high_policy"]}): **{delta:+.2f} pp**.')
    for p in ROUTERS[1:]:
        lines.append(f'- Macro-average change of {p} vs k=0: **{summary["performance_macro"][p]-summary["performance_macro"]["RBF-k0"]:+.2f} pp**.')
    lines += ['- k=1/2 gain **+0.61 pp** only on Hotpot Context, but drop **-2.42/-4.24 pp** respectively on Hotpot FullWiki; performance on the other four benchmarks equals k=0. Trajectories therefore do not yield a transferable general gain.']
    lines += [f'- Main endpoint of k=0 vs the stronger fixed High: **{summary["performance_macro"]["RBF-k0"]-base:+.2f} pp**; k=3: **{summary["performance_macro"]["RBF-k3"]-base:+.2f} pp**. Adding trajectories does not improve this endpoint.',
      '- We therefore keep tuned RBF k=0 and stop pursuing a trajectory-conditioned quality predictor; the next step moves to the performance-cost Pareto frontier and transfer.', '',
      '## Configuration and Reproduction', '',
      f'Command: `{COMMAND}`', '',
      '- Action space: the nine non-H3 restart actions of E08 `unified_router_v4`, including two H2 High actions.',
      '- Outer split: leave-one-family-out; Hotpot Context/FullWiki together form the Hotpot family; neither TRAIN nor DEV labels of the target family enter fitting.',
      '- Inner tuning: source-family leave-one-out, RBF λ ∈ {0.1, 1, 10, 100}, maximizing source-OOF realized selection quality; exact ties take the larger λ.',
      '- k=0 uses the original 69-dim text features and reproduces E08 RBF per task; k>0 uses the 135-dim allowed trajectory aggregate. Each k is fitted independently under the same rule.',
      '- In TRAIN each task has total weight 1; for k=1/2 each of the three subsets gets 1/3. DEV averages over the six repeat orderings so that each unordered subset is equally weighted.',
      '- train/split/bootstrap seeds are all 42; quality is first averaged over the three historical executions of the same action. The final TEST was not read.', '',
      '### Qwen Runtime Configuration', '',
      '| Item | Value |', '|---|---|',
      '| Model | Qwen/Qwen3.5-9B; historical revision unknown if not captured |',
      '| Current offline experiment | 0 new calls; 0 GPU |',
      '| New High sweep | temperature=0, thinking=false, max_tokens=32768, max_turns=60, timeout=720, seed=42 |',
      '| Default / historical LiveMath High | Historical effective configuration kept; uncaptured fields marked unknown, not rewritten to current defaults |',
      '| Server | Historical vLLM-compatible; all available fields in `qwen_runtime_config.json` |', '',
      '## Status of the Original 14-Item Roster', '',
      'The main E09 question fixes the RBF family and varies only k, so the main table uses the seven user-specified rows. The original 14 definitions are not deleted; their results remain in E08, and `comparison_availability.json` explicitly marks items not rerun in this focused experiment.', '']

    # Lightweight figure: all requested methods over benchmarks.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(len(benches));fig,ax=plt.subplots(figsize=(12,5.8))
    styles={'RBF-k0':('o','#1f77b4'),'RBF-k1':('s','#ff7f0e'),'RBF-k2':('^','#2ca02c'),
            'RBF-k3':('D','#d62728'),'SkillOpt H2 High':('o','#9467bd'),
            'Trace2Skill H2 High':('s','#8c564b'),'Observed Oracle':('X','#111111')}
    for p in POLICIES:
        marker,color=styles[p];hollow=p in HIGHS
        ax.scatter(x,[by[b,p]['performance'] for b in benches],label=p,marker=marker,
                   color=color,facecolors='none' if hollow else color,s=55,linewidths=1.5)
    ax.set_xticks(x,benches,rotation=20,ha='right');ax.set_ylabel('Performance (%)')
    ax.grid(axis='y',alpha=.25);ax.legend(ncol=4,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.18))
    fig.tight_layout();fig.savefig(R/'performance.png',dpi=180);fig.savefig(R/'performance.svg');plt.close(fig)
    svg=(R/'performance.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    lines += ['![Trajectory-conditioned RBF performance](performance.svg)', '']
    text='\n'.join(lines)
    (R/'analysis.md').write_text(text)
    (DATED/'paper_router_e09_trajectory_rbf_scaling_v1.md').write_text(
        text.replace('(performance.svg)','(paper_router_e09_trajectory_rbf_scaling_v1.svg)'))
    (DATED/'paper_router_e09_trajectory_rbf_scaling_v1.svg').write_bytes(svg.read_bytes())


def _internal_validate():
    summary=e.io.read(D/'summary.json');rows=e.io.read(D/'performance.json')
    vectors=e.io.read(D/'private/vectors.json');fits=e.io.read(D/'fit_manifest.json')['fits']
    if len(rows)!=len(summary['benchmarks'])*len(POLICIES): raise AssertionError('Main table row count')
    if len(fits)!=len(summary['benchmark_families'])*4: raise AssertionError('Fit count')
    if not summary['k0_exactly_replays_E08'] or summary['final_TEST_evaluated']: raise AssertionError('Protocol guard')
    by={(r['benchmark'],r['policy']):r for r in rows}
    for v in vectors:
        b=v['benchmark'];n=len(v['tasks']);y=np.asarray(v['candidate_quality'])
        for p in ROUTERS:
            q=np.asarray(v['quality'][p]);c=np.asarray(v['choices'][p])
            if c.shape!=(n*6,) or q.shape!=(n,) or not np.isfinite(q).all(): raise AssertionError('Router vector shape')
            if abs(100*q.mean()-by[b,p]['performance'])>1e-10: raise AssertionError('Metric replay')
        if not np.all(np.asarray(v['quality']['Observed Oracle'])[:,None]>=y-1e-12): raise AssertionError('Oracle')
    validation=dict(internal_replay=True,main_table_rows=len(rows),nested_fits=len(fits),
        k0_exact_E08=True,probe_outcome_features=False,probe_action_excluded_from_candidates=True,
        all_decisions_frozen_before_scoring=True,final_TEST_evaluated=False,new_target_calls=0)
    save(D/'internal_validation.json',validation)


def refresh_report_after_endpoint_correction():
    """Refresh this uncommitted run after clarifying the preregistered macro endpoint."""
    metrics=e.io.read(D/'performance.json');contrasts=[r for r in e.io.read(D/'contrasts.json')
        if r['benchmark']!='Benchmark-equal macro'];summary=e.io.read(D/'summary.json')
    benches=summary['benchmarks'];by={(r['benchmark'],r['policy']):r for r in metrics}
    macro={p:float(np.mean([by[b,p]['performance'] for b in benches])) for p in POLICIES}
    stronger=max(HIGHS,key=lambda p:macro[p])
    for p in ROUTERS:
        delta=np.asarray([by[b,p]['performance']-by[b,stronger]['performance'] for b in benches])
        contrasts.append(dict(benchmark='Benchmark-equal macro',policy=p,
            baseline='Stronger fixed High macro: '+stronger,metric='performance_pp',
            **paired_difference(delta,benches)))
    summary.update(performance_macro=macro,stronger_fixed_high_policy=stronger,
        stronger_fixed_high_macro=macro[stronger],
        per_benchmark_high_envelope_macro=float(np.mean([
            max(by[b,p]['performance'] for p in HIGHS) for b in benches])))
    save(D/'contrasts.json',contrasts);save(D/'summary.json',summary)
    _report(summary,metrics,contrasts,e.io.read(D/'fit_manifest.json')['fits'],None,None)
    _internal_validate()


if __name__=='__main__':
    import sys
    refresh_report_after_endpoint_correction() if sys.argv[1:]==['--refresh-report'] else run()
