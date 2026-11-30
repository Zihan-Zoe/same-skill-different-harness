"""E17 Stage A: legal H1-trajectory signal for restricted H1->H2 escalation.

This is an offline, source-TRAIN-only diagnostic.  It never reads router DEV or
TEST outcomes and makes no model calls.  Each observation is one legal
Trace2Skill/H1/Default trajectory; its target is the mean H2-H1 gain on the
other two repeats of the same task.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_features import vectorize
from paper_router.code.e05_features import (RESOURCE_FEATURES, TELEMETRY_FEATURES,
    digest, sanitize_probe, features_from_visible, feature_registry)
from paper_router.code.e05_learning import fit_preprocessor, transform_features


VERSION = 'restricted_selective_escalation_v1'
D = e.io.RESULTS_DIR/'E17'/VERSION/'stage_a'
R = e.ROOT/'paper_router/report/E17'/VERSION/'stage_a'
CORE = e.io.RESULTS_DIR/'E03/core_records.jsonl.gz'
E14 = e.io.RESULTS_DIR/'E14A/trace_trajectory_signal_v1'
PROBE_ACTION = 'Qwen|H1|trace2skill|Default'
TARGET_ACTION = 'Qwen|H2|trace2skill|Default'
LAMBDAS = (.1, 10., 1000.)
HASH_DIM = 64
VIEWS = ('text_only', 'trajectory_only', 'text_plus_semantic',
         'text_plus_mechanism', 'text_plus_shuffled')
FITTED_VIEWS = VIEWS[:-1]
PRIMARY = 'text_plus_semantic'
COMMAND = ('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
    'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl '
    'uv run --no-sync python -m paper_router.code.e17_restricted_escalation_stage_a')


def serial(x):
    if isinstance(x, np.ndarray): return serial(x.tolist())
    if isinstance(x, dict): return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [serial(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)): return x.item()
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    return x


def save(path, value): e.io.save(path, serial(value))


def frozen_protocol():
    return dict(
        version=VERSION, date='2026-09-20', command=COMMAND, seed=42,
        split_seed=42, bootstrap_seed=42, bootstrap_samples=2000,
        question='Can a legal Trace2Skill H1 trajectory predict cross-fitted H1-to-H2 gain beyond task text?',
        scope='Qwen source TRAIN only; nine benchmarks; Hotpot Context and FullWiki form one family',
        probe_action=PROBE_ACTION, target_action=TARGET_ACTION, k=1,
        target=('For H1 repeat r, mean over r_prime != r of '
                '[score(H2,r_prime)-score(H1,r_prime)]. Current-repeat H1 score and all H2 trajectories are prohibited inputs.'),
        views=list(VIEWS), primary_view=PRIMARY, semantic_hash_dimension=HASH_DIM,
        model='Weighted ridge regression on continuous cross-fitted H1-to-H2 gain',
        lambdas=list(LAMBDAS),
        weighting='Each task has total weight one; each of its three legal H1 trajectory observations has weight one third.',
        outer='Leave one benchmark family out. Held family is absent from fitting, preprocessing, and lambda selection.',
        inner='Leave one remaining source family out; choose lambda by benchmark-equal gain-weighted AUPRC.',
        shuffled=('Within held benchmark and repeat, cyclic derangement of semantic trajectory; '
                  'task text stays fixed and the fitted real semantic model is reused.'),
        stage_b_gate=(
            'Primary Text+semantic AUPRC minus Text-only and minus Text+shuffled must each have '
            'task-cluster/benchmark-equal bootstrap 95% lower bound > 0; primary macro AUROC > 0.5.'),
        mechanism_features=(
            'Existing legal 5 resource + 15 telemetry fields, plus observable-failure, actionable-feedback, '
            'locally-correctable, repeated-error and inverse-call-count proxies. Exact remaining turn budget '
            'was not consistently captured and is marked unavailable rather than fabricated.'),
        protected_DEV_read=False, protected_TEST_read=False, new_model_calls=0, gpu_count=0,
        stage_b_policy='Run prospective execution only if the frozen Stage A gate passes.',
    )


def prepare():
    D.mkdir(parents=True, exist_ok=True); R.mkdir(parents=True, exist_ok=True)
    path = D/'resolved_analysis_config.json'
    cfg = frozen_protocol()
    if path.exists() and e.io.read(path) != cfg:
        raise RuntimeError('Existing frozen protocol differs')
    save(path, cfg)
    print(path)


def _sidecars(row, path):
    names = (['base_solution.py'] if row['benchmark'] == 'Spreadsheet' else
             ['conversation.json'] if row['benchmark'] in
             {'Hotpot Context','Hotpot FullWiki','LiveMath','SQuAD','SimpleQA'} else [])
    sidecars, provenance = {}, []
    for name in names:
        adjacent = path.parent/name
        if adjacent.is_file():
            content = adjacent.read_bytes()
            sidecars[name] = json.loads(content) if name.endswith('.json') else content.decode(errors='replace')
            provenance.append(dict(path=str(adjacent.relative_to(e.ROOT)), sha256=digest(content)))
        else:
            provenance.append(dict(path=str(adjacent.relative_to(e.ROOT)), status='unavailable'))
    return sidecars, provenance


def semantic_text(visible):
    parts = []
    for value in visible.get('assistant_texts') or []:
        if isinstance(value, str): parts.append(value)
    for key in ('final_output', 'code'):
        value = visible.get(key)
        if isinstance(value, str): parts.append(value)
    for call in visible.get('tool_calls') or []:
        if not isinstance(call, dict): continue
        parts.append('TOOL_' + str(call.get('name', 'unknown')))
        if call.get('error'): parts.append('TOOL_ERROR')
    if visible.get('protocol_rejection_count'): parts.append('PROTOCOL_REJECTION')
    if visible.get('explicit_length_finish_count'): parts.append('LENGTH_FINISH')
    return '\n'.join(parts)


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+(?:\.\d+)?|[^\s]", re.UNICODE)


def hashed_semantic(text, dim=HASH_DIM):
    tokens = [x.lower() for x in TOKEN_RE.findall(text)]
    grams = tokens + [tokens[i]+'::'+tokens[i+1] for i in range(len(tokens)-1)]
    out = np.zeros(dim, float)
    for token in grams:
        raw = hashlib.sha256(token.encode('utf-8', errors='replace')).digest()
        j = int.from_bytes(raw[:4], 'big') % dim
        out[j] += 1. if raw[4] & 1 else -1.
    out = np.sign(out)*np.log1p(np.abs(out))
    norm = np.linalg.norm(out)
    return out/norm if norm else out


def structured_vector(feature):
    transforms = {r['name']:r['recommended_transform'] for r in feature_registry()['features']}
    values = []
    for group, keys in (('resource_features', RESOURCE_FEATURES), ('telemetry_features', TELEMETRY_FEATURES)):
        for key in keys:
            value = feature[group].get(key)
            values.append(np.nan if value is None else np.log1p(value) if transforms[key] == 'log1p' else float(value))
    return np.asarray(values, float)


def mechanism_vector(feature):
    base = structured_vector(feature)
    r, t = feature['resource_features'], feature['telemetry_features']
    def val(key, default=0.):
        x = t.get(key)
        return default if x is None else float(x)
    calls = r.get('returned_calls')
    errors = val('tool_error_count') + val('protocol_rejection_count') + val('code_syntax_invalid')
    missing = val('final_output_missing_or_empty')
    length = val('explicit_length_finish_count')
    observable = float(errors > 0 or missing > 0 or length > 0)
    actionable = float(val('tool_error_count') > 0 or val('protocol_rejection_count') > 0 or val('code_syntax_invalid') > 0)
    local = float(actionable and length == 0)
    repeated = max(val('tool_repeat_fraction'), val('repeated_line_fraction'))
    inverse_calls = np.nan if calls is None else 1.0/(1.0+float(calls))
    return np.r_[base, observable, actionable, local, repeated, inverse_calls]


def trace_probes(rows):
    selected = [r for r in rows if r.get('regime') == 'main_Default' and r['model'] == 'Qwen'
                and r['harness'] == 'H1' and r['skill'] == 'trace2skill' and r['split'] == 'train']
    bank, coverage, sources = {}, defaultdict(int), []
    for row in selected:
        key = row['benchmark'], row['task_id'], int(row['repeat'])
        if key in bank: raise ValueError('duplicate H1 probe')
        path = e.ROOT/row['source']; raw_bytes = path.read_bytes()
        if digest(raw_bytes) != row['source_sha256']: raise ValueError('H1 source SHA mismatch')
        raw = json.loads(raw_bytes); sidecars, provenance = _sidecars(row, path)
        visible = sanitize_probe(row['benchmark'], raw, sidecars, expected_skill='trace2skill')
        feat = features_from_visible(visible)
        bank[key] = dict(semantic=hashed_semantic(semantic_text(visible)), mechanism=mechanism_vector(feat),
                         source=row['source'], source_sha256=row['source_sha256'], sidecars=provenance,
                         canonical_group=row['canonical_group'])
        coverage[row['benchmark']] += 1; sources.append((row['source'], row['source_sha256'], provenance))
    expected = {(b,t,r) for b,t,_ in bank for r in (1,2,3)}
    if set(bank) != expected: raise ValueError('H1 probe roster incomplete across repeats')
    return bank, dict(records=len(bank), tasks=len({(b,t) for b,t,_ in bank}), coverage=dict(coverage),
        source_manifest_sha256=hashlib.sha256(json.dumps(sorted(sources), sort_keys=True).encode()).hexdigest())


def gain_bank(rows):
    selected = [r for r in rows if r.get('regime') == 'main_Default' and r['model'] == 'Qwen'
                and r['skill'] == 'trace2skill' and r['harness'] in {'H1','H2'} and r['split'] == 'train']
    raw = {(r['benchmark'],r['task_id'],r['harness'],int(r['repeat'])): float(r['score']) for r in selected}
    tasks = {(b,t) for b,t,_,_ in raw}; out = {}
    for b,t in tasks:
        for repeat in (1,2,3):
            others = [r for r in (1,2,3) if r != repeat]
            out[b,t,repeat] = float(np.mean([raw[b,t,'H2',r]-raw[b,t,'H1',r] for r in others]))
    required = {(b,t,h,r) for b,t in tasks for h in ('H1','H2') for r in (1,2,3)}
    if set(raw) != required: raise ValueError('H1/H2 target roster incomplete')
    return out


def make_data(portfolios, text_bank, probes, gains):
    parts = []
    for portfolio in sorted(portfolios, key=lambda p:p['manifest']['benchmark']):
        b = portfolio['manifest']['benchmark']; base = e.partition(portfolio, text_bank, 'train')
        text = vectorize(base['texts']); local = {k:[] for k in
            ('text','semantic','mechanism','target','positive_gain','tasks','groups','families','benchmarks','repeats','sources')}
        for i, task in enumerate(base['tasks']):
            for repeat in (1,2,3):
                p = probes[b,task,repeat]
                if p['canonical_group'] != base['groups'][i]: raise ValueError('canonical group mismatch')
                target = gains[b,task,repeat]
                local['text'].append(text[i]); local['semantic'].append(p['semantic']); local['mechanism'].append(p['mechanism'])
                local['target'].append(target); local['positive_gain'].append(max(0., target))
                local['tasks'].append(b+'::'+task); local['groups'].append(base['groups'][i]); local['families'].append(e.family(b))
                local['benchmarks'].append(b); local['repeats'].append(repeat)
                local['sources'].append(dict(source=p['source'], sha256=p['source_sha256'], sidecars=p['sidecars']))
        for k in ('text','semantic','mechanism','target','positive_gain','repeats'): local[k] = np.asarray(local[k])
        parts.append(local)
    out = {}
    for k in parts[0]: out[k] = np.concatenate([p[k] for p in parts]) if isinstance(parts[0][k],np.ndarray) else sum((p[k] for p in parts),[])
    return out


def take(data, idx):
    idx = np.asarray(idx, int)
    return {k:(v[idx] if isinstance(v,np.ndarray) else [v[i] for i in idx]) for k,v in data.items()}


def features(data, view, shuffled=None):
    semantic = data['semantic'] if shuffled is None else shuffled
    if view == 'text_only': return data['text']
    if view == 'trajectory_only': return semantic
    if view in ('text_plus_semantic','text_plus_shuffled'): return np.column_stack((data['text'],semantic))
    if view == 'text_plus_mechanism': return np.column_stack((data['text'],data['mechanism']))
    raise KeyError(view)


def weights(data): return np.ones(len(data['target']), float)/3.


def fit_ridge(x, y, w, lam):
    pp = fit_preprocessor(x, list(range(x.shape[1])), w); z = transform_features(pp,x)
    mean = np.average(z,axis=0,weights=w); scale = np.sqrt(np.average((z-mean)**2,axis=0,weights=w)); scale[scale<1e-12]=1
    design = np.column_stack((np.ones(len(z)),(z-mean)/scale)); root=np.sqrt(w)[:,None]
    reg=np.eye(design.shape[1]); reg[0,0]=0
    a=(design*root).T@(design*root)+lam*reg; b=(design*root).T@(y*root[:,0])
    coef=np.linalg.solve(a,b)
    return dict(preprocessor=pp, mean=mean, scale=scale, coefficient=coef, lambda_=lam)


def predict(model,x):
    z=transform_features(model['preprocessor'],x)
    return np.column_stack((np.ones(len(z)),(z-model['mean'])/model['scale']))@model['coefficient']


def binary_metrics(label,score,sample_weight,gain):
    label=np.asarray(label,bool);score=np.asarray(score,float);w=np.asarray(sample_weight,float);gain=np.asarray(gain,float)
    prevalence=float(np.average(label,weights=w))
    if not label.any() or label.all(): return dict(auprc=None,auroc=None,prevalence=prevalence,gain_weighted_auprc=None,rmse=None)
    def ap(local_w):
        total=local_w[label].sum(); value=0.; tp=fp=0.
        for s in sorted(set(score),reverse=True):
            ix=score==s; old=tp; tp+=local_w[ix&label].sum(); fp+=local_w[ix&~label].sum()
            value+=(tp/(tp+fp))*(tp-old)/total
        return float(value)
    pos=w[label].sum(); neg=w[~label].sum(); wins=lower=0.
    for s in sorted(set(score)):
        ix=score==s; pw=w[ix&label].sum(); nw=w[ix&~label].sum(); wins+=pw*(lower+.5*nw); lower+=nw
    return dict(auprc=ap(w),auroc=float(wins/(pos*neg)),prevalence=prevalence,
                gain_weighted_auprc=ap(w*(.01+gain)))


def score_view(data,pred):
    out=binary_metrics(data['target']>0,pred,weights(data),data['positive_gain'])
    out['rmse']=float(np.sqrt(np.average((pred-data['target'])**2,weights=weights(data))))
    return out


def tune_lambda(all_data, source_families, view):
    scores={lam:[] for lam in LAMBDAS}; folds=[]
    fam=np.asarray(all_data['families'])
    for held in source_families:
        tr=np.flatnonzero((fam!=held)&np.isin(fam,source_families)); va=np.flatnonzero(fam==held)
        bank,target=take(all_data,tr),take(all_data,va)
        if set(bank['groups'])&set(target['groups']): raise ValueError('inner family leakage')
        for lam in LAMBDAS:
            model=fit_ridge(features(bank,view),bank['target'],weights(bank),lam)
            pred=predict(model,features(target,view))
            for b in sorted(set(target['benchmarks'])):
                ix=np.flatnonzero(np.asarray(target['benchmarks'])==b)
                value=score_view(take(target,ix),pred[ix])['gain_weighted_auprc']
                if value is not None: scores[lam].append(value)
        folds.append(dict(held_family=held,train_families=sorted(set(source_families)-{held}),
                          training_tasks=len(set(bank['tasks'])),validation_tasks=len(set(target['tasks']))))
    rows=[dict(lambda_=lam,source_oof_gain_weighted_auprc=float(np.mean(vals))) for lam,vals in scores.items()]
    best=max(rows,key=lambda x:(x['source_oof_gain_weighted_auprc'],x['lambda_']))
    return best['lambda_'],rows,folds


def shuffled_semantic(data, seed):
    out=np.empty_like(data['semantic']); mapping=[]; rng=np.random.default_rng(seed)
    b=np.asarray(data['benchmarks']); r=np.asarray(data['repeats'])
    for benchmark in sorted(set(b)):
        for repeat in (1,2,3):
            idx=np.flatnonzero((b==benchmark)&(r==repeat)); order=rng.permutation(idx); src=np.roll(order,1) if len(order)>1 else order
            out[order]=data['semantic'][src]
            mapping.extend(dict(target=int(i),source=int(j),benchmark=benchmark,repeat=repeat,different_task=bool(i!=j)) for i,j in zip(order,src))
    return out,mapping


def macro_metrics(data,predictions,benchmarks):
    rows=[]
    for b in benchmarks:
        ix=np.flatnonzero(np.asarray(data['benchmarks'])==b); local=take(data,ix)
        for view in VIEWS: rows.append(dict(benchmark=b,view=view,tasks=len(set(local['tasks'])),observations=len(ix),**score_view(local,predictions[view][ix])))
    for view in VIEWS:
        cells=[x for x in rows if x['view']==view]
        rows.append(dict(benchmark='Benchmark-equal macro',view=view,tasks=sum(x['tasks'] for x in cells),observations=sum(x['observations'] for x in cells),
            **{k:(float(np.mean([x[k] for x in cells if x[k] is not None])) if any(x[k] is not None for x in cells) else None)
               for k in ('auprc','auroc','prevalence','gain_weighted_auprc','rmse')}))
    return rows


def cluster_contrast(data,left,right,seed=42,samples=2000):
    rng=np.random.default_rng(seed); benchmarks=sorted(set(data['benchmarks'])); bvec=np.asarray(data['benchmarks']); tasks=np.asarray(data['tasks'])
    target=np.asarray(data['target']); gain=np.asarray(data['positive_gain'])
    def metric(idx,pred):
        idx=np.asarray(idx,int)
        return binary_metrics(target[idx]>0,pred[idx],np.ones(len(idx))/3.,gain[idx])['auprc']
    task_indices={b:{t:np.flatnonzero(tasks==t) for t in np.unique(tasks[bvec==b])} for b in benchmarks}
    point=[]
    for b in benchmarks:
        ix=np.flatnonzero(bvec==b); a=metric(ix,left); c=metric(ix,right)
        if a is not None and c is not None: point.append(a-c)
    if not point: raise ValueError('AUPRC contrast has no benchmark with both classes')
    draws=[]
    for _ in range(samples):
        selected_b=rng.choice(benchmarks,len(benchmarks),replace=True); vals=[]
        for b in selected_b:
            groups=task_indices[b]; unique=np.asarray(list(groups)); chosen=rng.choice(unique,len(unique),replace=True); ix=np.concatenate([groups[t] for t in chosen])
            a=metric(ix,left); c=metric(ix,right)
            if a is not None and c is not None: vals.append(a-c)
        if vals: draws.append(float(np.mean(vals)))
    return dict(mean=float(np.mean(point)),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),
                bootstrap_samples=len(draws),unit='task clusters within benchmark; benchmark-equal resampling')


def figures(summary, metrics):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels={'text_only':'Text only','trajectory_only':'H1 trajectory','text_plus_semantic':'Text + semantic H1',
            'text_plus_mechanism':'Text + mechanism H1','text_plus_shuffled':'Text + shuffled H1'}
    macro={x['view']:x for x in metrics if x['benchmark']=='Benchmark-equal macro'}
    fig,ax=plt.subplots(figsize=(9,4.6)); x=np.arange(len(VIEWS)); w=.25
    for j,(key,name) in enumerate((('auprc','AUPRC'),('auroc','AUROC'),('gain_weighted_auprc','Gain-weighted AUPRC'))):
        ax.bar(x+(j-1)*w,[100*(macro[v][key] or 0) for v in VIEWS],w,label=name)
    ax.set_xticks(x,[labels[v] for v in VIEWS],rotation=18,ha='right');ax.set_ylabel('Metric (%)');ax.legend(frameon=False)
    fig.tight_layout();path=R/'stage_a_signal.svg';fig.savefig(path,metadata={'Date':None});plt.close(fig)
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def report(summary, metrics, contrasts, fits):
    label={'text_only':'Text only','trajectory_only':'H1 trajectory only','text_plus_semantic':'Text + raw/semantic H1 trajectory',
           'text_plus_mechanism':'Text + mechanism features','text_plus_shuffled':'Text + shuffled H1 trajectory'}
    macro={x['view']:x for x in metrics if x['benchmark']=='Benchmark-equal macro'}
    pct=lambda x:'NA' if x is None else f'{100*x:.2f}%'
    out=['# E17 Stage A — Restricted H1→H2 Escalation Signal','',
         'This experiment tests only whether a single `Trace2Skill + H1 + Default` trajectory, legally visible at deployment, can predict the cross-fitted gain of escalating to H2. Main results come from source-TRAIN nested leave-one-family-out over nine benchmarks; Router DEV/TEST was not read, and there were no new model calls.','',
         '## Main Results','',
         '| Input | AUPRC | AUROC | Gain-weighted AUPRC | RMSE |','|---|---:|---:|---:|---:|']
    for v in VIEWS:
        x=macro[v];out.append(f"| {label[v]} | {pct(x['auprc'])} | {pct(x['auroc'])} | {pct(x['gain_weighted_auprc'])} | {x['rmse']:.4f} |")
    out += ['','### Frozen Stage B gate','', '| Contrast | AUPRC Δ [task-cluster 95% CI] | Result |','|---|---:|---|']
    for c in contrasts:
        out.append(f"| {label[c['left']]} − {label[c['right']]} | {100*c['mean']:+.2f} pp [{100*c['ci_low']:+.2f}, {100*c['ci_high']:+.2f}] | {'PASS' if c['ci_low']>0 else 'FAIL'} |")
    out += ['',f"**Stage B gate: {'PASS' if summary['stage_b_enabled'] else 'FAIL'}.** " +
            ('Real prospective execution may start after freezing the predictor/threshold.' if summary['stage_b_enabled'] else 'Per the pre-registered protocol, real prospective execution is not started, and the classifier is not swapped on the same data.'),'',
            '### Secondary Diagnostic of the Pre-declared Mechanism View','']
    secondary_path=D/'secondary_diagnostic_contrasts.json'
    if secondary_path.exists():
        secondary={x['right']:x for x in e.io.read(secondary_path)}
        a=secondary['text_only'];s=secondary['text_plus_shuffled']
        out += [f"The AUPRC point estimate of `Text + mechanism features` is **{pct(macro['text_plus_mechanism']['auprc'])}**, above Text-only **{pct(macro['text_only']['auprc'])}**. But after task-cluster bootstrap, its difference vs Text-only is **{100*a['mean']:+.2f} pp**, 95% CI **[{100*a['ci_low']:+.2f}, {100*a['ci_high']:+.2f}]**; vs the shuffled semantic control it is **{100*s['mean']:+.2f} pp**, 95% CI **[{100*s['ci_low']:+.2f}, {100*s['ci_high']:+.2f}]**. Neither lower bound exceeds zero.",'',
                'This suggests that mechanism features such as `observable/actionable/locally-correctable/repeated-error` deserve independent confirmation on new data, but they do not meet this round\'s start criterion of "clearly exceeding Text-only and shuffled". It cannot be used post hoc to change the Stage B gate to PASS.','']
    else: out += ['The secondary task-cluster contrast has not been generated yet; it does not affect the frozen gate.','']
    out += ['## Per Benchmark','',
            '| Benchmark | Positive gain prevalence | Text AUPRC | Trajectory AUPRC | Text+semantic AUPRC | Text+mechanism AUPRC | Shuffled AUPRC |','|---|---:|---:|---:|---:|---:|---:|']
    for b in summary['benchmarks']:
        z={x['view']:x for x in metrics if x['benchmark']==b}
        out.append(f"| {b} | {pct(z['text_only']['prevalence'])} | {pct(z['text_only']['auprc'])} | {pct(z['trajectory_only']['auprc'])} | {pct(z['text_plus_semantic']['auprc'])} | {pct(z['text_plus_mechanism']['auprc'])} | {pct(z['text_plus_shuffled']['auprc'])} |")
    out += ['','## Conclusions','',summary['conclusion'],'',
            '## Protocol and Interpretation Boundaries','',
            '- The target for each current H1 repeat is the mean `H2−H1` over the other two repeats of the same task; the current H1 score, grader, gold, H2 trajectory, and future information never enter the input.',
            '- The outer held family takes no part in preprocessing, fitting, or λ selection; Hotpot Context/FullWiki are held out together as one family.',
            '- `Text + shuffled` applies a strict cyclic derangement within the same benchmark and repeat and reuses the real semantic predictor; it controls for benchmark identity, length, and generic output style.',
            '- The mechanism view builds observable/actionable/locally-correctable/repeated-error proxies from online-visible telemetry. Historical logs did not consistently save the remaining turn budget, so that variable was not fabricated.',
            '- This is a signal diagnostic, not deployable Router performance. Only if the gate passes is it eligible to run Stage B and compare Always H1/H2, TRAIN-best, cost-matched random, Router, and Oracle.','',
            '## Nested fits','', '| Held family | Source tasks | Target tasks | Text λ | Trajectory λ | Semantic λ | Mechanism λ |','|---|---:|---:|---:|---:|---:|---:|']
    for x in fits:
        l=x['selected_lambda'];out.append(f"| {x['held_family']} | {x['source_tasks']} | {x['target_tasks']} | {l['text_only']} | {l['trajectory_only']} | {l['text_plus_semantic']} | {l['text_plus_mechanism']} |")
    out += ['','## Reproducibility','',f'- Command: `{COMMAND}`',f"- Tasks: {summary['tasks']}; trajectory observations: {summary['observations']}.",
            '- GPU/model calls: 0/0. This stage reuses SHA-verified historical TRAIN artifacts.','',
            '![Stage A signal comparison](stage_a_signal.svg)','']
    (R/'analysis.md').write_text('\n'.join(out).rstrip()+'\n')


def run():
    if not (D/'resolved_analysis_config.json').exists(): raise RuntimeError('Run --prepare first to freeze the effective analysis config')
    if (D/'summary.json').exists(): raise RuntimeError('Immutable completed result exists')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key) != '1': raise RuntimeError(key+' must be 1')
    started=time.time(); D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
    portfolios,text_bank,_,audit=e.load_inputs(); selected=[p for p in portfolios if p['scope']=='qwen_main']
    benchmarks=sorted(p['manifest']['benchmark'] for p in selected)
    rows=read_gz(CORE); probes,probe_audit=trace_probes(rows); gains=gain_bank(rows)
    data=make_data(selected,text_bank,probes,gains); families=sorted(set(data['families'])); n=len(data['target'])
    predictions={v:np.full(n,np.nan) for v in VIEWS}; fits=[]; shuffle_mapping=[]
    fam=np.asarray(data['families'])
    for held in families:
        source=sorted(set(families)-{held}); tr=np.flatnonzero(fam!=held); te=np.flatnonzero(fam==held)
        bank,target=take(data,tr),take(data,te); selected_lambda={}; tuning={}; models={}; inner=None
        for view in FITTED_VIEWS:
            lam,rows_tune,folds=tune_lambda(data,source,view);selected_lambda[view]=lam;tuning[view]=rows_tune;inner=folds
            model=fit_ridge(features(bank,view),bank['target'],weights(bank),lam);models[view]=model
            predictions[view][te]=predict(model,features(target,view))
        shuffled,mapping=shuffled_semantic(target,42)
        predictions['text_plus_shuffled'][te]=predict(models[PRIMARY],features(target,'text_plus_semantic',shuffled))
        shuffle_mapping.extend(dict(held_family=held,**m) for m in mapping)
        full=dict(held_family=held,source_families=source,source_tasks=len(set(bank['tasks'])),target_tasks=len(set(target['tasks'])),
                  selected_lambda=selected_lambda,tuning=tuning,inner_folds=inner,models=models)
        folder=D/'private/fits'/e.io.key(held);save(folder/'fit.json',full);path=folder/'fit.json'
        fits.append(dict(held_family=held,source_families=source,source_tasks=full['source_tasks'],target_tasks=full['target_tasks'],
                         selected_lambda=selected_lambda,tuning=tuning,inner_folds=inner,path=str(path.relative_to(e.ROOT)),sha256=e.io.sha(path.read_bytes())))
    if any(not np.isfinite(x).all() for x in predictions.values()): raise ValueError('incomplete OOF prediction')
    save(D/'fit_manifest.json',dict(fits=fits,all_outer_predictions_frozen_before_metric_computation=True))
    metrics=macro_metrics(data,predictions,benchmarks); macro={x['view']:x for x in metrics if x['benchmark']=='Benchmark-equal macro'}
    contrasts=[]
    for right in ('text_only','text_plus_shuffled'):
        contrasts.append(dict(left=PRIMARY,right=right,metric='auprc',**cluster_contrast(data,predictions[PRIMARY],predictions[right],42,2000)))
    enabled=all(x['ci_low']>0 for x in contrasts) and macro[PRIMARY]['auroc'] is not None and macro[PRIMARY]['auroc']>.5
    conclusion=(
        'The real H1 trajectory beats both text-only and the shuffled control in the frozen cross-family test; Stage A supports moving to Stage B.'
        if enabled else
        'The real H1 trajectory does not significantly beat both text-only and the shuffled control. Currently legal pre-intervention information is insufficient to start a prospective Router; Oracle headroom is still not predictable headroom.')
    code_paths=[Path(__file__),e.ROOT/'paper_router/code/e05_features.py',e.ROOT/'paper_router/code/e05_learning.py',e.ROOT/'paper_router/code/e03_features.py']
    protocol=frozen_protocol();protocol['code_sha256']={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in code_paths}
    save(D/'protocol.json',protocol);save(D/'probe_audit.json',probe_audit);save(D/'performance.json',metrics);save(D/'contrasts.json',contrasts)
    save(D/'feature_registry.json',dict(semantic=dict(kind='signed SHA-256 word/bigram hashing',dimension=HASH_DIM),
        structured=feature_registry(),mechanism_extra=['observable_failure_proxy','actionable_feedback_proxy','locally_correctable_proxy','repeated_error_proxy','inverse_call_count_proxy'],
        exact_budget_remaining='unavailable in heterogeneous historical H1 logs'))
    save(D/'availability.json',dict(stage_a='complete',stage_b='enabled' if enabled else 'blocked_by_frozen_signal_gate',
        continuation='not evaluated',restart='not evaluated',DEV='not read',TEST='not read'))
    save(D/'private/vectors.json',dict(tasks=data['tasks'],groups=data['groups'],families=data['families'],benchmarks=data['benchmarks'],repeats=data['repeats'],
         cross_fitted_gain=data['target'],positive_gain=data['positive_gain'],outer_predictions=predictions,probe_sources=data['sources'],shuffle_mapping=shuffle_mapping))
    save(D/'source_manifest.json',dict(source_sha256={str(CORE.relative_to(e.ROOT)):e.io.sha(CORE.read_bytes()),**audit['source_sha256']},
         protected_DEV_read=False,protected_TEST_read=False))
    if (E14/'default_config_snapshots.json').exists(): save(D/'default_config_snapshots.json',e.io.read(E14/'default_config_snapshots.json'))
    if (E14/'qwen_runtime_config.json').exists(): save(D/'qwen_runtime_config.json',e.io.read(E14/'qwen_runtime_config.json'))
    summary=dict(status='completed_source_TRAIN_nested_LOFO',benchmarks=benchmarks,families=families,tasks=len(set(data['tasks'])),observations=n,
        macro_metrics=macro,primary_contrasts=contrasts,stage_b_enabled=enabled,conclusion=conclusion,elapsed_seconds=time.time()-started,
        protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)
    save(D/'summary.json',summary);save(D/'validation.json',dict(h1_sources_sha_verified=True,target_cross_fitted_across_repeats=True,
        current_repeat_score_prohibited=True,outer_family_excluded=True,inner_family_selection=True,shuffle_deranged_within_benchmark_repeat=True,
        task_cluster_bootstrap=True,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0))
    figures(summary,metrics);report(summary,metrics,contrasts,fits);print(json.dumps(serial(summary),ensure_ascii=False))


def refresh():
    s=e.io.read(D/'summary.json');m=e.io.read(D/'performance.json');c=e.io.read(D/'contrasts.json');f=e.io.read(D/'fit_manifest.json')['fits']
    figures(s,m);report(s,m,c,f)


if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--refresh-report',action='store_true');args=ap.parse_args()
    if args.prepare: prepare()
    elif args.refresh_report: refresh()
    else: run()
