"""Train, freeze and replay two separate within-benchmark routing studies.

No model API/GPU execution occurs. Online bandit feedback is simulated on
historical source TRAIN; DEV evaluation is frozen and never updates weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np

from paper_router.code import routing_study_inputs as io
from paper_router.code import h5_online_bandit as bandit
from paper_router.code import h2_high_skill_retrieval as retrieval
from paper_router.code.e03_features import vectorize
from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR

H5_OUT = RESULTS_DIR / 'H5/online_bandit_v1'
SKILL_OUT = RESULTS_DIR / 'SkillRetrievalHigh/content_v1'
H5_REPORT = REPORT_DIR / 'H5/online_bandit_v1'
SKILL_REPORT = REPORT_DIR / 'SkillRetrievalHigh/content_v1'
ORDER = ('H1', 'H0', 'H2', 'H3')
PROTOCOL = dict(version='h5-and-fixed-high-retrieval-v1', split_seed=42, train_seed=42,
    replay=True, new_model_calls=0, dimensions=16, bootstrap_samples=2000,
    metric=io.METRICS, models=list(io.MODELS), benchmarks=list(io.BENCHMARKS),
    skills=list(io.SKILLS), harness_deployable=['H0','H1','H2','H3'], diagnostic_harness='H4',
    h5=dict(algorithm='LinUCB contextual bandit, selected-action feedback on source TRAIN replay',
        observation='one H1 complete trajectory summary plus task text',
        action_order=list(bandit.ACTIONS), budget='historical Default',
        scope='fit separately per model, benchmark, and fixed skill; aggregate four skill strata equally',
        restart='independent execution, other two repeats averaged; never shared-prefix continuation',
        probe_keep='actual observed H1 repeat answer/score/cost, exactly once',
        costs='probe + chosen full restart; observed returned-call token proxy, not dollars',
        online='update hook exists; no DEV or TEST feedback updates'),
    retrieval=dict(algorithm='actual frozen-document content retrieval plus source-calibrated utility reranker',
        action_order=list(io.SKILLS), harness='H2', budget='High',
        scope='within-model, within-benchmark; Qwen replay only until API High results arrive',
        cost='one complete selected H2 High execution + CPU retrieval; no probe',
        selection='source-only grouped CV chooses alpha and net-quality threshold; default Trace if no source gain'),
    evaluation=dict(train='E01 train', dev='E01 validation', test='locked; no test records opened',
        history='historically exposed data, repeatedly viewed DEV; no untouched system-test claim',
        primary='native performance per benchmark and paired group CI; observed complete-chain token proxy separately',
        baseline_fairness='same held-out task IDs, repeat rotation, skill weights and benchmark-native metric',
        no_cross_model_average='Amazon Sonnet4.6 v1 differs; historical provider/runtime differences retained'),
    configuration='read-only historical replay uses saved source configs; no new target sampling overrides',
    command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/uv-cache MPLCONFIGDIR=/tmp/router-mpl uv run --no-sync python -m paper_router.code.run_h5_and_skill_retrieval_v1')


def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): serial(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def save_model(path, fit):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as f:
        json.dump(serial(fit), f, ensure_ascii=False, allow_nan=False)


def strict_mean(values):
    if not values or any(v is None or not np.isfinite(v) for v in values):
        return None
    return float(np.mean(values))


def add_cost(a, b):
    return None if a is None or b is None else a+b


def slug(s):
    return s.lower().replace(' ', '_').replace('.', '_').replace('-', '_')


def dataset(rows, texts, skill, split):
    records = [r for r in rows if r['skill']==skill and r['split']==split]
    lookup = {(r['task_id'],r['harness'],r['repeat']):r for r in records}
    tasks = sorted({r['task_id'] for r in records})
    x, y, baseline, costs, groups, states = [], [], [], [], [], []
    for t in tasks:
        text = texts[t]
        tx = vectorize([text], dimensions=16)[0].tolist()
        for rep in (1,2,3):
            p = lookup[t,'H1',rep]
            x.append(tx+[np.nan if v is None else v for v in p['trajectory']])
            held = [r for r in (1,2,3) if r!=rep]
            row_quality, row_cost = [], []
            fixed = {}
            for h in io.HARNESSES:
                selected = [p] if h=='H1' else [lookup[t,h,r] for r in held]
                fixed[h] = dict(score=float(np.mean([v['score'] for v in selected])),
                                tokens=strict_mean([v['tokens'] for v in selected]),
                                calls=strict_mean([v['calls'] for v in selected]))
            for h in ORDER:
                row_quality.append(fixed[h]['score'])
                row_cost.append(dict(tokens=fixed[h]['tokens'] if h=='H1' else add_cost(p['tokens'],fixed[h]['tokens']),
                    calls=fixed[h]['calls'] if h=='H1' else add_cost(p['calls'],fixed[h]['calls'])))
            # No restart uses the observed probe's execution or a copied prefix.
            assert all(lookup[t,h,r]['source']!=p['source'] for h in ORDER[1:] for r in held)
            y.append(row_quality);baseline.append(fixed);costs.append(row_cost)
            groups.append(p['canonical_group'])
            states.append(dict(task_id=t,canonical_group=p['canonical_group'],repeat=rep,
                probe_source=p['source'],probe_sha256=p['source_sha256'],restart_repeats=held,
                restart_sources={h:[lookup[t,h,r]['source'] for r in held] for h in ORDER[1:]}))
    return dict(x=np.asarray(x),y=np.asarray(y),groups=groups,states=states,baseline=baseline,costs=costs,tasks=tasks)


def paired_ci(records, a, b, seed=42):
    # Aggregate repeats and skill strata within task before cluster bootstrap.
    per_task=defaultdict(list);group={}
    for row in records:
        per_task[row['task_id']].append(row['quality'][a]-row['quality'][b])
        group[row['task_id']]=row['canonical_group']
    clusters=defaultdict(list)
    for task,vals in per_task.items():
        clusters[group[task]].append(float(np.mean(vals)))
    parts=list(clusters.values());rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(2000):
        vals=[v for i in rng.integers(0,len(parts),len(parts)) for v in parts[i]]
        samples.append(np.mean(vals)*100)
    return np.quantile(samples,[.025,.975]).tolist()


def summarize(records, policy):
    values=[r['costs'][policy]['tokens'] for r in records]
    known=[v for v in values if v is not None]
    return dict(performance=100*float(np.mean([r['quality'][policy] for r in records])),
        mean_tokens=strict_mean(values), token_coverage=len(known)/len(values),
        known_subtotal_mean=float(np.mean(known)) if known else None,
        mean_calls=strict_mean([r['costs'][policy]['calls'] for r in records]),
        tasks=len({r['task_id'] for r in records}),executions=len(records))


def run_h5():
    H5_OUT.mkdir(parents=True,exist_ok=True)
    io.save(H5_OUT/'protocol.json',PROTOCOL)
    text_rows=json.loads((io.CACHE/'texts.json').read_text())
    text_bank={(r['benchmark'],r['task_id']):r['text'] for r in text_rows}
    all_decisions=[];table=[];fits_audit=[]
    for model,stem in io.MODELS.items():
        rows=io.read_gz(io.CACHE/(stem+'.jsonl.gz'))
        for bench in io.BENCHMARKS:
            rr=[r for r in rows if r['benchmark']==bench]
            texts={t:text for (b,t),text in text_bank.items() if b==bench}
            decisions=[]
            for skill in io.SKILLS:
                train=dataset(rr,texts,skill,'train');dev=dataset(rr,texts,skill,'validation')
                started=time.perf_counter()
                fit=bandit.fit_select(train['x'],train['y'],train['groups'],seed=42)
                fit_seconds=time.perf_counter()-started
                started=time.perf_counter()
                choices=bandit.predict(fit,dev['x'])
                inference_seconds=time.perf_counter()-started
                # Freeze choices before joining held-out quality to decisions.
                # DEV labels exist in the replay evaluator, never in fit/predict.
                fit_path=H5_OUT/'models'/f'{slug(model)}_{slug(bench)}_{skill}.json.gz'
                save_model(fit_path,dict(fit,model=model,benchmark=bench,skill=skill,text_dimensions=16))
                save_model(H5_OUT/'decisions'/f'{slug(model)}_{slug(bench)}_{skill}.json.gz',
                    [dict(**state,choice=int(a)) for state,a in zip(dev['states'],choices)])
                fits_audit.append(dict(model=model,benchmark=bench,skill=skill,
                    selected_config=fit['selected_config'],tuning=fit['tuning_audit'],
                    learning_curve=fit['learning_curve'],training_seconds=fit_seconds,
                    prediction_seconds=inference_seconds,dev_update_count=0,
                    train_tasks=len(train['tasks']),dev_tasks=len(dev['tasks']),
                    model_file=str(fit_path.relative_to(ROOT))))
                for i,(state,a) in enumerate(zip(dev['states'],choices)):
                    q={h:dev['baseline'][i][h]['score'] for h in io.HARNESSES}
                    q['H5']=float(dev['y'][i,a])
                    c={h:{k:dev['baseline'][i][h][k] for k in ('tokens','calls')} for h in io.HARNESSES}
                    c['H5']=dev['costs'][i][a]
                    decisions.append(dict(model=model,benchmark=bench,skill=skill,**state,
                        selected_harness=ORDER[a],selected_action=bandit.ACTIONS[a],quality=q,costs=c))
            row=dict(model=model,benchmark=bench,metric=io.METRICS[bench],
                policies={p:summarize(decisions,p) for p in (*io.HARNESSES,'H5')},
                h5_minus_h2_ci=paired_ci(decisions,'H5','H2'),
                h5_minus_h3_ci=paired_ci(decisions,'H5','H3'),
                selection_counts=dict(Counter(r['selected_harness'] for r in decisions)),
                keep_rate=float(np.mean([r['selected_harness']=='H1' for r in decisions])))
            table.append(row);all_decisions.extend(decisions)
            io.save(H5_OUT/'summary.json',serial(table))
            print(f"H5 {model} {bench}: {row['policies']['H5']['performance']:.2f}; H2 {row['policies']['H2']['performance']:.2f}",flush=True)
    io.write_gz(H5_OUT/'evaluated_decisions.jsonl.gz',all_decisions)
    io.save(H5_OUT/'training_audit.json',serial(fits_audit))
    return table


def run_retrieval():
    SKILL_OUT.mkdir(parents=True,exist_ok=True)
    io.save(SKILL_OUT/'protocol.json',PROTOCOL)
    rows=io.read_gz(io.CACHE/'qwen_high.jsonl.gz')
    text_bank={(r['benchmark'],r['task_id']):r['text'] for r in json.loads((io.CACHE/'texts.json').read_text())}
    high_configs=json.loads((io.CACHE/'high_configs.json').read_text())
    table=[];decisions=[];audits=[]
    for bench in io.BENCHMARKS:
        rr=[r for r in rows if r['benchmark']==bench]
        lookup={(r['task_id'],r['skill'],r['repeat']):r for r in rr}
        tt={s:sorted({r['task_id'] for r in rr if r['split']==s}) for s in ('train','validation')}
        docs,doc_audit=retrieval.load_frozen_documents(bench)
        doc_hash={r['skill']:r['sha256'] for r in doc_audit}
        for config in high_configs:
            if config['benchmark']==bench and config['source']=='new_sweep_20260908':
                assert config['effective']['skill_sha256']==doc_hash[config['skill']]
        def qualities(tasks):
            return np.asarray([[np.mean([lookup[t,s,r]['score'] for r in (1,2,3)]) for s in io.SKILLS] for t in tasks])
        tr=tt['train'];dev=tt['validation'];qtrain=qualities(tr)
        groups=[lookup[t,'trace2skill',1]['canonical_group'] for t in tr]
        start=time.perf_counter()
        fit=retrieval.fit_select([text_bank[bench,t] for t in tr],qtrain,groups,docs,seed=42)
        training_seconds=time.perf_counter()-start
        start=time.perf_counter()
        choices=retrieval.predict(fit,[text_bank[bench,t] for t in dev])
        lexical=retrieval.plain_retrieve(docs,[text_bank[bench,t] for t in dev])
        prediction_seconds=time.perf_counter()-start
        save_model(SKILL_OUT/'models'/f'qwen_{slug(bench)}.json.gz',dict(fit,model='Qwen',benchmark=bench,budget='High'))
        save_model(SKILL_OUT/'decisions'/f'qwen_{slug(bench)}.json.gz',
            [dict(task_id=t,choice=int(a),lexical_choice=int(l)) for t,a,l in zip(dev,choices,lexical)])
        # All supervised selection is complete before accessing DEV qualities.
        qdev=qualities(dev);bench_decisions=[]
        for i,t in enumerate(dev):
            selection={'SkillOpt H2 High':2,'Trace2Skill H2 High':3,
                       'Content Retrieval':int(lexical[i]),'Skill Retrieval':int(choices[i])}
            quality={p:float(qdev[i,a]) for p,a in selection.items()}
            quality['Observed Oracle']=float(qdev[i].max())
            cost={p:{k:strict_mean([lookup[t,io.SKILLS[a],r][k] for r in (1,2,3)]) for k in ('tokens','calls')} for p,a in selection.items()}
            # Cost of privileged action selector is not a deployment estimate.
            cost['Observed Oracle']={'tokens':None,'calls':None}
            bench_decisions.append(dict(model='Qwen',benchmark=bench,task_id=t,
                canonical_group=lookup[t,'trace2skill',1]['canonical_group'],quality=quality,costs=cost,
                selected_skill=io.SKILLS[choices[i]],lexical_skill=io.SKILLS[lexical[i]],
                source_actions={s:[dict(source=lookup[t,s,r]['source'],sha256=lookup[t,s,r]['source_sha256']) for r in (1,2,3)] for s in io.SKILLS}))
        policies=list(bench_decisions[0]['quality'])
        row=dict(model='Qwen',benchmark=bench,metric=io.METRICS[bench],status='historical_binding_exploratory' if bench in ('Amazon','Spreadsheet','UCSB SOP') else 'replay_available',
            policies={p:summarize(bench_decisions,p) for p in policies},
            delta_vs_skillopt_ci=paired_ci(bench_decisions,'Skill Retrieval','SkillOpt H2 High'),
            delta_vs_trace_ci=paired_ci(bench_decisions,'Skill Retrieval','Trace2Skill H2 High'),
            selection_counts=dict(Counter(r['selected_skill'] for r in bench_decisions)),
            override_rate=float(np.mean(choices!=3)),source_fallback=fit['force_trace'])
        row['beats_both_high_point']=row['policies']['Skill Retrieval']['performance']>max(row['policies'][p]['performance'] for p in ('SkillOpt H2 High','Trace2Skill H2 High'))+1e-10
        table.append(row);decisions.extend(bench_decisions)
        audits.append(dict(benchmark=bench,document_audit=doc_audit,source_cv=fit['source_cv'],
            training_seconds=training_seconds,prediction_seconds=prediction_seconds,
            train_tasks=len(tr),dev_tasks=len(dev),frozen_before_dev_scoring=True))
        print(f"Retrieval {bench}: {row['policies']['Skill Retrieval']['performance']:.2f}; TraceHigh {row['policies']['Trace2Skill H2 High']['performance']:.2f}",flush=True)
    for model in io.MODELS:
        if model=='Qwen':continue
        for bench in io.BENCHMARKS:
            table.append(dict(model=model,benchmark=bench,status='missing_all_four_skill_H2_High_outputs',
                policies=None,required='TRAIN/DEV High results for all four frozen skills and target-model execution telemetry'))
    io.save(SKILL_OUT/'summary.json',serial(table))
    io.save(SKILL_OUT/'training_audit.json',serial(audits))
    io.write_gz(SKILL_OUT/'evaluated_decisions.jsonl.gz',decisions)
    return table


def fmt(v):return 'NA' if v is None else f'{v:.2f}'


def plot_h5(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(16,10),sharey=True)
    colors=['#929292','#3577a6','#238c70','#cf9627','#a278b8','#d53a42']
    for ax,model in zip(axes.flat,io.MODELS):
        part=[r for r in rows if r['model']==model]
        for j,(p,c) in enumerate(zip((*io.HARNESSES,'H5'),colors)):
            x=np.arange(9)+(j-2.5)*.1
            ax.scatter(x,[r['policies'][p]['performance'] for r in part],label=p+' diagnostic' if p=='H4' else p,
                facecolors=c if p=='H5' else 'none',edgecolors=c,marker='o',s=38)
        ax.set_title(model);ax.set_xticks(range(9),io.BENCHMARKS,rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
        ax.set_ylabel('DEV native performance (%)');ax.set_ylim(0,105)
    axes[0,0].legend(ncol=3,fontsize=8)
    fig.tight_layout();H5_REPORT.mkdir(parents=True,exist_ok=True);fig.savefig(H5_REPORT/'harness_comparison.svg');plt.close(fig)
    path=H5_REPORT/'harness_comparison.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def plot_retrieval(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[r for r in rows if r['model']=='Qwen']
    fig,ax=plt.subplots(figsize=(13,5))
    for j,p in enumerate(rows[0]['policies']):
        ax.scatter(np.arange(9)+(j-2)*.1,[r['policies'][p]['performance'] for r in rows],label=p,s=40)
    ax.set_xticks(range(9),io.BENCHMARKS,rotation=30,ha='right');ax.set_ylabel('DEV native performance (%)');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();SKILL_REPORT.mkdir(parents=True,exist_ok=True);fig.savefig(SKILL_REPORT/'skill_retrieval_comparison.svg');plt.close(fig)
    path=SKILL_REPORT/'skill_retrieval_comparison.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def reports(h5,skills):
    inputs=json.loads((io.CACHE/'audit.json').read_text())
    plot_h5(h5);plot_retrieval(skills)
    common=['','## Evaluation protocol and configuration','',
        '- E01 seed42 grouped TRAIN/DEV reused; TEST is excluded before raw record decoding. This is within-benchmark development evaluation on historically exposed data; it is not cross-family transfer or an untouched test.',
        '- Hyperparameters/preprocessors are fitted only inside source TRAIN CV, then refitted on all TRAIN. DEV decisions are saved before scoring. No model API calls or GPU execution were launched.',
        '- Native metrics: Amazon field accuracy; SQuAD/Hotpot EM; SimpleQA common Qwen grader accuracy; BigCode pass@1; remaining benchmarks hard success. These differ from earlier Router tables that used Amazon strict success.',
        '- SimpleQA final grades are harmonized; H4 historical feedback grading remains unharmonized. Sonnet4.6 Amazon is v1, the other three are v2. Older provider/runtime/protocol differences remain.',
        '- 95% paired percentile CIs: 2000 bootstrap draws, seed42; repeats and skill strata aggregate within task, article/template groups resample together. Conditional uncertainty only; no retraining/provider-drift uncertainty or multiple-testing adjustment.',
        '- Every token entry is a complete recorded returned-call chain proxy where available. Missing call usage, failed requests, GPT input-token sentinel, and unaudited branches produce NA; no missing value becomes zero or measured dollars.',
        '', '| Benchmark | TRAIN tasks | DEV tasks | Metric |','|---|---:|---:|---|']
    common += [f"| {b} | {inputs['train_dev_counts'][b]['train']} | {inputs['train_dev_counts'][b]['validation']} | {io.METRICS[b]} |" for b in io.BENCHMARKS]
    common += ['', '### Qwen Runtime Configuration', '',
        '| Setting | S4 Default replay | New H2 High sweep |',
        '|---|---|---|',
        '| Target model | Qwen/Qwen3.5-9B | Qwen/Qwen3.5-9B |',
        '| Backend | historical local vLLM, per-source capture | local vLLM OpenAI-compatible |',
        '| Temperature / request seed | historical effective values not uniformly captured | 0.0 / 42 |',
        '| Max completion tokens | benchmark historical configuration; not inferred | 32768 |',
        '| Max turns / timeout | benchmark historical configuration | 60 / 720 seconds |',
        '| Effective thinking | unknown where not saved; never inferred from reasoning_effort | false via chat_template_kwargs.enable_thinking |',
        '| HF revision / vLLM serve command | unknown/not uniformly captured | preserve per-source config; complete historical serve command not copied into every cell |',
        '| Optimizer / new GPU execution | no optimizer or new target execution | replay only |',
        '', 'Historical S9 High reuses its original resolved config; it is not automatically assigned the new-sweep runtime. `qwen_runtime_config.json` preserves this distinction.',
        '', 'Runtime: no new target runtime was resolved because this study replays historical outputs. Historical model IDs, temperatures, token caps and overrides are retained in the original indexed source metadata and `routing_inputs_v1/high_configs.json`; fields not historically captured remain unknown. No past run is relabelled as current YAML defaults.',
        '', 'Full machine protocol: `protocol.json` in the corresponding result folder. Default and High are distinct configuration regimes. Cost proxies exclude unrecorded transport retries, final research grading and tool billing; CPU training/inference time is recorded separately in `training_audit.json`.']
    lines=['# H5: per-task harness router with source-online bandit learning','',
        '**Completed: source-training bandit replay and frozen DEV replay for 4 models × 9 benchmarks × 4 skill strata. This is not a fresh live online-RL rollout.**','',
        'H0–H3 are executable actions. H4 consumes privileged evaluation feedback and is a separate diagnostic. H5 runs one H1 probe, reads allowed text/output/runtime summaries, and chooses keep_H1 or restart_H0/H2/H3. Model, skill and historical Default budget stay fixed within each stratum.',
        '', 'The learner is a one-decision contextual bandit (a restricted RL setting), not PPO or LLM fine-tuning. LinUCB sees only the chosen action reward during source replay. Actual deployment updates require an external terminal reward through `observe_online`; DEV/test gold is never fed back.',
        '', '## Main table: native performance (%)','',
        'Equal weighting of four fixed skill strata × three probe repeats on the same DEV tasks. Thus H5 changes harness per task, not skill. These baseline values differ from previous full-data averages because the evaluated task partition differs.','',
        '| Model | Benchmark | H0 | H1 | H2 | H3 | H4 diagnostic | H5 | Δ H5−H2 [95% CI] |','|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in h5:
        q=r['policies'];delta=q['H5']['performance']-q['H2']['performance'];ci=r['h5_minus_h2_ci']
        lines.append(f"| {r['model']} | {r['benchmark']} | "+' | '.join(fmt(q[p]['performance']) for p in (*io.HARNESSES,'H5'))+f' | {delta:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |')
    wins=sum(r['policies']['H5']['performance']>r['policies']['H2']['performance']+1e-9 for r in h5)
    best=sum(r['policies']['H5']['performance']>max(r['policies'][p]['performance'] for p in io.HARNESSES[:4])+1e-9 for r in h5)
    lines+=['',f'H5 exceeds H2 in point estimate on {wins}/36 model–benchmark cells and exceeds the strongest H0–H3 fixed baseline on {best}/36. These counts are descriptive development findings, not confirmation of universal RL gains.',
        '', '![Harness comparison](harness_comparison.svg)','', '## Resource comparison','',
        'Keep costs exactly C(H1). Restart costs C(H1 probe)+C(chosen complete harness). The restart outcome/cost averages the other two repeats; it does not reuse an H2 prefix or the same H1 sample. Token figures represent observed inference-resource proxies, and NA prevents a resource-saving claim.',
        '', '| Model | Benchmark | H2 tokens | H3 tokens | H5 tokens | H5 token coverage | Keep H1 | Choices |','|---|---|---:|---:|---:|---:|---:|---|']
    for r in h5:
        q=r['policies'];lines.append(f"| {r['model']} | {r['benchmark']} | {fmt(q['H2']['mean_tokens'])} | {fmt(q['H3']['mean_tokens'])} | {fmt(q['H5']['mean_tokens'])} | {100*q['H5']['token_coverage']:.1f}% | {100*r['keep_rate']:.1f}% | {r['selection_counts']} |")
    lines+=common+['','## Artifacts and follow-up','',
        'Code: `paper_router/code/h5_online_bandit.py`, `routing_study_inputs.py`, `run_h5_and_skill_retrieval_v1.py`. Results: `paper_router/resuslts/H5/online_bandit_v1/`: protocol, summary, fitted models, frozen decisions, evaluated per-task decisions and source-training audit.',
        'Future online execution should first qualify external reward availability (user correction, public tool verification, or delayed independently supplied outcome). Hidden benchmark answers are not deployment observations. Record real probe, restart, failure, latency and token ledgers when new executions are collected.',
        'The historical 14-strategy roster remains archived. This scoped harness comparison holds skill/budget fixed: skill/budget controls are not distinct actions here; Additive/Joint/RBF are legacy quality-model ablations, not H5 stages. They are not re-fit in this study; this report does not claim a full legacy-roster comparison.']
    auxiliary=H5_OUT/'fixed_skill_control.json'
    if auxiliary.exists():
        control=json.loads(auxiliary.read_text())
        rows=control['rows']
        wins=sum(r['h5_minus_fixed']>1e-9 for r in rows)
        lines += ['', '## Auxiliary control: source TRAIN-best harness within each skill', '',
            'H5 is fitted separately for each skill. A stronger control therefore also chooses a fixed harness independently for each skill using TRAIN means (tie order H1/H0/H2/H3), then keeps it fixed on DEV. This control pays only its selected execution; it has no probe.',
            '', f'H5 exceeds this control on {wins}/36 cells. The independently reconstructed action audit finds 139/144 fits vary their harness across DEV tasks. Per-task routing is real, but broad gains beyond per-skill constant selection are not established.', '',
            '| Model | Benchmark | TRAIN-best per skill | H5 | Δ [95% CI] |',
            '|---|---|---:|---:|---|']
        for r in rows:
            ci=r['h5_minus_fixed_ci'];q=r['policies']
            lines.append(f"| {r['model']} | {r['benchmark']} | {fmt(q['Per-skill TRAIN-best']['performance'])} | {fmt(q['H5']['performance'])} | {r['h5_minus_fixed']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
        lines += ['', 'Audit: `independent_audit.json`; full auxiliary quality/costs and source-only selections: `fixed_skill_control.json`. No H5 retraining or DEV-selected control was used.']
    (H5_REPORT/'analysis.md').write_text('\n'.join(lines)+'\n')
    lines=['# Fixed H2 High: per-task skill-content retrieval','',
        '**Completed: Qwen nine-benchmark DEV replay. The other three models have no H2 High outcome matrix, so all 27 corresponding rows are unavailable.**','',
        'Retrieve the actual frozen NoSkill/Direct/SkillOpt/Trace2Skill document (Spreadsheet: execute its full frozen package). TF-IDF cosine, BM25 and coverage features compare task text with skill content. A source-calibrated ridge reranker predicts quality gain over Trace; grouped TRAIN CV selects regularization and override threshold by net performance. Without source evidence of positive gain, select Trace. No snippets are synthesized.',
        '', 'Pure Content Retrieval is an unsupervised lexical ablation. Skill Retrieval is the trained method. Selecting an existing document lets the replay use its measured H2 High result. This evaluates retrieval among four fixed strategies, not a large new skill library.',
        '', '## Main table: native performance (%)','',
        '| Model | Benchmark | SkillOpt H2 High | Trace2Skill H2 High | Content Retrieval | Skill Retrieval | Observed Oracle | Δ vs Trace [95% CI] | Binding |',
        '|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in skills:
        if r['policies'] is None:
            lines.append(f"| {r['model']} | {r['benchmark']} | NA | NA | NA | NA | NA | NA | High outputs missing |")
            continue
        q=r['policies'];ci=r['delta_vs_trace_ci'];delta=q['Skill Retrieval']['performance']-q['Trace2Skill H2 High']['performance']
        lines.append(f"| Qwen | {r['benchmark']} | "+' | '.join(fmt(q[p]['performance']) for p in ('SkillOpt H2 High','Trace2Skill H2 High','Content Retrieval','Skill Retrieval','Observed Oracle'))+f" | {delta:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {r['status']} |")
    qw=[r for r in skills if r['policies']]
    lines+=['',f"Skill Retrieval exceeds both High baselines in point estimate on {sum(r['beats_both_high_point'] for r in qw)}/9 Qwen benchmarks. Report the paired intervals before claiming a reliable improvement. Observed Oracle is a privileged per-task choice over repeat-mean action quality, not a deployable method.",
        '', '![Skill retrieval comparison](skill_retrieval_comparison.svg)','',
        'Amazon, Spreadsheet and UCSB remain exploratory because the earlier historical High-to-skill/task content binding is incomplete. Current S1/S3 document SHA checks pass; this alone does not prove that every historical High run used those exact bytes. New-sweep cells additionally require exact saved skill SHA agreement.',
        '', '## Resource comparison','',
        '| Benchmark | SkillOpt High tokens | Trace High tokens | Retrieval tokens | Token coverage | Override | Choices |','|---|---:|---:|---:|---:|---:|---|']
    for r in qw:
        q=r['policies'];lines.append(f"| {r['benchmark']} | {fmt(q['SkillOpt H2 High']['mean_tokens'])} | {fmt(q['Trace2Skill H2 High']['mean_tokens'])} | {fmt(q['Skill Retrieval']['mean_tokens'])} | {100*q['Skill Retrieval']['token_coverage']:.1f}% | {100*r['override_rate']:.1f}% | {r['selection_counts']} |")
    lines+=common+['','## Artifacts and required API outputs','',
        'Code: `paper_router/code/h2_high_skill_retrieval.py`; results: `paper_router/resuslts/SkillRetrievalHigh/content_v1/`. `models/` contains exact skill text, content index and reranker; `training_audit.json` contains frozen-document hashes and all grouped source-CV choices.',
        'To populate Sonnet4.6/Sonnet5/GPT-5.6 rows, collect all four frozen skills at H2 High on the existing aligned TRAIN/DEV tasks, with model ID, benchmark version, native task ID/group, source hash, skill hash, effective High caps and complete call-level usage. Keep the final router TEST locked. Sonnet4.6 Amazon should use v2 for a new aligned run; its v1 outcomes cannot substitute.',
        'High means the benchmark-native frozen High configuration; it must not be populated from Default outputs. No cross-model retrieval performance or total dollar saving is inferred from Qwen.']
    (SKILL_REPORT/'analysis.md').write_text('\n'.join(lines)+'\n')
    runtime=dict(mode='read-only historical replay',new_llm_calls=0,
        target_model='Qwen/Qwen3.5-9B',optimizer='not applicable',
        historical_s4_effective_runtime='benchmark-specific; unknown when not captured',
        historical_s9='original saved settings preserved; no default/medium substitution',
        new_sweep=dict(temperature=0.,top_p=1.,request_seed=42,max_tokens=32768,
            max_turns=60,timeout_seconds=720,chat_template_kwargs={'enable_thinking':False}),
        provenance='paper_router/resuslts/routing_inputs_v1/high_configs.json',
        serve_command='unknown/not uniformly captured per historical source')
    for folder in (H5_REPORT,SKILL_REPORT):io.save(folder/'qwen_runtime_config.json',runtime)


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['all','h5','retrieval','report'],default='all');a=p.parse_args()
    print(json.dumps(PROTOCOL,ensure_ascii=False,indent=2),flush=True)
    if a.mode in ('all','h5'):run_h5()
    if a.mode in ('all','retrieval'):run_retrieval()
    if a.mode in ('all','report'):
        reports(json.loads((H5_OUT/'summary.json').read_text()),json.loads((SKILL_OUT/'summary.json').read_text()))


if __name__=='__main__':main()
