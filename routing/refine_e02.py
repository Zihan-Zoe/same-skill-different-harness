"""Development-only E02 refinements; keep the original protocol/results frozen."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from paper_router.code.pipeline import action_ids, crossfit, csv_write, read, sha, write, native_score
from paper_router.code.paths import ROOT, E01_DIR, E02_DIR, REFINEMENT_DIR

DEST = REFINEMENT_DIR
ITEMS = ROOT / 'data/livemathematicianbench_skillopt_val10_ch8_split/test/items.json'
META_TEXT = 'One of the remaining options is correct, but a stronger result can be proven'


def visible_meta(item):
    """Only visible choices: never use correct_choice or theorem/solution fields."""
    choices = item['choices']
    return any(META_TEXT in (str(c.get('text', '')) if isinstance(c, dict) else str(c)) for c in choices)


def dev_records():
    frozen = read(E01_DIR/'freeze_manifest.json')
    result = {}
    for split in ('train', 'validation'):
        p = E01_DIR/f'{split}_outcomes.json'
        if sha(p.read_bytes()) != frozen['partition_sha256'][split]:
            raise ValueError('Frozen development partition changed')
        result[split] = read(p)
    return frozen, result


def matrix(rows, actions):
    tids = sorted({r['task_id'] for r in rows})
    positions = {t:i for i,t in enumerate(tids)}
    x = np.full((len(tids),len(actions),3),np.nan)
    groups = {}
    for r in rows:
        if r['action'] not in actions:
            continue
        ix = (positions[r['task_id']], actions.index(r['action']),r['repeat']-1)
        if np.isfinite(x[ix]):
            raise ValueError('Duplicate execution')
        x[ix] = r['score']
        groups[r['task_id']] = r['canonical_group']
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Incomplete paired action/repeat matrix')
    return x, [groups[t] for t in tids]


def ci(differences, groups):
    clustered = defaultdict(list)
    for group, value in zip(groups,differences):
        clustered[group].append(value)
    keys = sorted(clustered)
    rng = np.random.default_rng(42)
    draws = [np.mean([v for i in rng.integers(0,len(keys),len(keys)) for v in clustered[keys[i]]])
             for _ in range(2000)]
    return (100*np.quantile(draws,[.025,.975])).tolist()


def metrics(train, validation, actions, global_fixed=None):
    tr, _ = matrix(train, actions)
    x, groups = matrix(validation, actions)
    fixed = int(tr.mean(axis=(0,2)).argmax())
    reference, chosen = crossfit(x)
    fixed_q = x[:,fixed,:].mean(axis=1)
    # Tie sensitivity: preferences depend on training tasks, never validation scores.
    order = np.argsort(-tr.mean(axis=(0,2)),kind='stable')
    preference_reference, _ = crossfit(x[:,order,:])
    low, high = ci(reference-fixed_q,groups)
    return dict(train_tasks=len(tr),validation_tasks=len(x),actions=len(actions),
        fixed_action=actions[fixed],fixed_quality=float(fixed_q.mean()),
        global_fixed_quality=float(x[:,actions.index(global_fixed),:].mean()) if global_fixed else None,
        uniform_random_quality=float(x.mean()),reference_quality=float(reference.mean()),
        headroom_pp=float(100*(reference-fixed_q).mean()),ci_low_pp=low,ci_high_pp=high,
        training_preferred_ties_reference_quality=float(preference_reference.mean()),
        unstable_choice_fraction=float(np.mean(np.any(chosen!=chosen[:,:1],axis=1))))


def main_refinement():
    frozen, dev = dev_records()
    label = {x['id']:'meta' if visible_meta(x) else 'non_meta' for x in read(ITEMS)}
    config = dict(version='e02-refinement-dev-v1',parent_protocol=frozen['protocol_sha256'],
        inputs={s:frozen['partition_sha256'][s] for s in dev},
        livemath_items_sha256=sha(ITEMS.read_bytes()),meta_rule=META_TEXT,
        test_scores_read=False,grouping='reuse v1 splits, no repartition',
        fixed_selection='train only; benchmark or subgroup conditional baseline',
        interpretation='post-v1 exploratory; subgroup results do not change suite macro weights',
        bootstrap_seed=42,bootstrap_samples=2000)
    freeze(DEST/'main_refinement_freeze.json',config)
    global_fixed=read(E02_DIR/'headroom_summary.json')['fixed_action']
    rows=[]
    for b in sorted({r['benchmark'] for r in dev['train']}):
        tr=[r for r in dev['train'] if r['benchmark']==b]
        va=[r for r in dev['validation'] if r['benchmark']==b]
        rows.append(dict(benchmark=b,subgroup='all',**metrics(tr,va,action_ids(),global_fixed)))
        if b=='LiveMath':
            for subgroup in ('meta','non_meta'):
                rows.append(dict(benchmark=b,subgroup=subgroup,**metrics(
                    [r for r in tr if label[r['task_id']]==subgroup],
                    [r for r in va if label[r['task_id']]==subgroup],action_ids(),global_fixed)))
    csv_write(DEST/'main_refinement.csv',rows)
    counts=[]
    for split in ('train','validation','test'):
        for subgroup in ('meta','non_meta'):
            counts.append(dict(split=split,subgroup=subgroup,tasks=sum(
                v==subgroup and frozen['splits']['LiveMath/'+t]==split for t,v in label.items())))
    csv_write(DEST/'livemath_subgroup_counts.csv',counts)
    print('Main refinement:',json.dumps([r for r in rows if r['benchmark']=='LiveMath']),flush=True)


def freeze(path,config):
    if path.exists() and read(path)!=config:
        raise ValueError('Frozen refinement inputs changed; create a new namespace')
    write(path,config)


def budget_refinement():
    """Consume the independent coverage gate; no reads of protected score files."""
    frozen, dev = dev_records()
    payload=read(DEST/'budget_source_index.json')
    index=payload['rows'] if isinstance(payload,dict) else payload
    if not index:
        print('No complete budget matrix available');return
    lookup={(r['benchmark'],r['task_id']):r['canonical_group'] for rs in dev.values() for r in rs}
    benches=sorted({r['benchmark'] for r in index})
    actions=sorted(f'{h}/{a}/{b}' for h in ('H1','H2') for a in (
        'no_skill','direct_synthesis','skillopt','trace2skill') for b in ('Low','Medium','High'))
    protocol=dict(version='qwen-budget-headroom-dev-v2',benches=benches,actions=actions,
        comparator='same sweep records; Medium-only 8 actions vs all-budget 24 actions',
        coverage_records_sha256=sha(json.dumps(index,sort_keys=True).encode()),
        parent_split_sha256=sha((E01_DIR/'splits.json').read_bytes()),
        inclusion='all complete matrices at coverage snapshot, selected without quality filtering',
        cost='quality only; no cost-matched claims',test_scores_read=False,
        limits='mixed old/new runtime provenance where applicable; not a causal budget estimate')
    freeze(DEST/'budget_refinement_freeze.json',protocol)
    records={s:[] for s in ('train','validation')}
    for r in index:
        group=lookup.get((r['benchmark'],r['task_id']))
        if group is None:
            # All IDs were checked by coverage audit; test scores remain unopened here.
            continue
        split=frozen['splits'][group]
        raw=(ROOT/r['source']).read_bytes()
        if sha(raw)!=r['sha256']:
            raise ValueError('Budget source changed')
        records[split].append(dict(benchmark=r['benchmark'],task_id=r['task_id'],
            canonical_group=group,action=f"{r['harness']}/{r['arm']}/{r['budget']}",
            repeat=r['repeat'],score=native_score(json.loads(raw))))
    rows=[]
    label={x['id']:'meta' if visible_meta(x) else 'non_meta' for x in read(ITEMS)}
    for bench in benches:
        tr=[r for r in records['train'] if r['benchmark']==bench]
        va=[r for r in records['validation'] if r['benchmark']==bench]
        for subgroup in (('all','meta','non_meta') if bench=='LiveMath' else ('all',)):
            ts=tr if subgroup=='all' else [r for r in tr if label[r['task_id']]==subgroup]
            vs=va if subgroup=='all' else [r for r in va if label[r['task_id']]==subgroup]
            for scope in ('Medium_only','all_budgets'):
                acts=[a for a in actions if scope=='all_budgets' or a.endswith('/Medium')]
                rows.append(dict(benchmark=bench,subgroup=subgroup,scope=scope,
                    **metrics([r for r in ts if r['action'] in acts],
                              [r for r in vs if r['action'] in acts],acts)))
    csv_write(DEST/'budget_headroom.csv',rows)
    print('Budget refinement complete:',benches,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('step',choices=['main','budget'])
    a=p.parse_args()
    (main_refinement if a.step=='main' else budget_refinement)()
