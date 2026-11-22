"""Offline E00/E01/E02. No model requests, GPU changes, or raw-source writes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from paper_router.code.paths import (
    CODE_DIR, ROOT, RESULTS_DIR, E00_DIR, E01_DIR, E02_DIR,
    REFINEMENT_DIR, DECISION_DIR, REPORT_DIR,
)

HERE = CODE_DIR
OUT = RESULTS_DIR  # Compatibility export; use explicit step directories below.
AUDIT = ROOT / 'outputs/paper1_integrity_audit_20260907/qwen.json'
GRADE = ROOT / 'outputs/simpleqa_common_qwen_grader_20260907/regraded_results.jsonl.gz'
N = {'SimpleQA': 300, 'SQuAD': 300, 'Hotpot Context': 300,
     'Hotpot FullWiki': 300, 'LiveMath': 124, 'Spreadsheet': 280,
     'UCSB SOP': 175, 'Amazon': 50, 'BigCode': 43}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def cfg():
    return read(HERE / 'protocol.json')


def action_ids():
    p = cfg()
    return sorted(f'{h}/{a}' for h in p['harnesses'] for a in p['arms'])


def group_id(benchmark, task, data):
    # Related Hotpot views share IDs; SQuAD articles and spreadsheet templates
    # are grouped more conservatively than individual questions.
    if benchmark.startswith('Hotpot'):
        return 'Hotpot/' + task
    if benchmark == 'SQuAD':
        if not data.get('article_id'):
            raise ValueError('SQuAD article grouping unavailable')
        return 'SQuAD/' + data['article_id']
    if benchmark == 'Spreadsheet':
        return benchmark + '/' + task.split('-')[0]
    return benchmark + '/' + task


def split_for(group):
    value = int(sha(f"{cfg()['split_seed']}:{group}".encode())[:16], 16) / 2**64
    train, val, _ = cfg()['split_proportions']
    return 'train' if value < train else 'validation' if value < train + val else 'test'


def native_score(data):
    if 'hard' in data:
        score = float(data['hard'])
    elif 'exact_match' in data:
        score = float(data['exact_match'])
    else:
        score = float(data['selected']['evaluation']['success'])
    if not 0 <= score <= 1:
        raise ValueError(f'Unexpected native score scale: {score}')
    return score


def e00():
    started = time.time()
    index = read(AUDIT)
    graders = {}
    with gzip.open(GRADE, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['model'].lower() == 'qwen':
                graders[r['source']] = r
    candidates = [r for r in index['rows'] if r['stage'] == 'S4'
                  and r['harness'] in cfg()['harnesses'] and r['benchmark'] in N]
    if len(candidates) != sum(N.values()) * 24:
        raise ValueError('Unexpected source coverage; do not silently choose a subset')
    records, seen, cells = [], set(), defaultdict(set)
    for r in candidates:
        b, task = r['benchmark'], r['task_id']
        key = (b, task, r['harness'], r['arm'], r['repeat'])
        if key in seen:
            raise ValueError(f'Duplicate execution {key}')
        seen.add(key)
        raw = (ROOT / r['source']).read_bytes()
        if sha(raw) != r['sha256']:
            raise ValueError(f"Source changed: {r['source']}")
        data = json.loads(raw)
        score = native_score(data)
        evaluator = 'historical native scorer; see source metadata'
        if b == 'SimpleQA':
            g = graders[r['source']]
            if g['source_sha256'] != r['sha256']:
                raise ValueError('Common grader source mismatch')
            score = g['new_hard']
            evaluator = 'common Qwen final-answer grader 20260907'
        # Top-level usage is only an observed field, NOT a claim that all
        # target, tool, grader and retry costs were captured.
        usage = data.get('usage')
        usage = usage if isinstance(usage, list) else [usage] if isinstance(usage, dict) else []
        def tokens(name):
            return sum(u[name] for u in usage) if usage and all(
                isinstance(u, dict) and isinstance(u.get(name), (int, float)) for u in usage) else None
        row = dict(benchmark=b, task_id=task, canonical_group=group_id(b, task, data),
                   action=f"{r['harness']}/{r['arm']}", repeat=r['repeat'],
                   model=cfg()['model'], budget_label=r['budget'],
                   effective_config_captured=r['config'], source=r['source'], source_sha256=r['sha256'],
                   evaluator=evaluator, score=score, error=data.get('error') or None,
                   observed_input_tokens=tokens('prompt_tokens'),
                   observed_output_tokens=tokens('completion_tokens'),
                   total_cost=None, total_latency=None, cost_complete=False)
        records.append(row)
        cells[(b, row['action'], row['repeat'])].add(task)
    coverage = []
    for b in N:
        reference = None
        for a in action_ids():
            for repeat in cfg()['repeats']:
                ids = cells[(b, a, repeat)]
                if len(ids) != N[b] or (reference is not None and ids != reference):
                    raise ValueError(f'Incomplete or mismatched cell {b, a, repeat}')
                reference = ids
                coverage.append(dict(benchmark=b, action=a, repeat=repeat,
                                     expected=N[b], observed=len(ids), missing=0))
    E00_DIR.mkdir(parents=True, exist_ok=True)
    import io
    with gzip.GzipFile(filename=str(E00_DIR / 'run_manifest.jsonl.gz'), mode='wb', mtime=0) as gz, io.TextIOWrapper(gz) as f:
        for row in sorted(records, key=lambda r: (r['benchmark'], r['task_id'], r['action'], r['repeat'])):
            f.write(json.dumps(row) + '\n')
    csv_write(E00_DIR / 'coverage.csv', coverage)
    csv_write(E00_DIR / 'missing_runs.csv', [dict(scope='Qwen S4 H1/H2', missing=0,
        excluded='all S9, H0/H3/H4, API models; not asserted complete')])
    write(E00_DIR / 'source_metadata.json', index['metadata'])
    write(E00_DIR / 'audit_summary.json', dict(records=len(records), cells=len(cells),
        errors_retained=sum(bool(r['error']) for r in records),
        complete_cost_records=0, source_audit_sha256=sha(AUDIT.read_bytes()),
        common_grader_sha256=sha(GRADE.read_bytes()), elapsed_seconds=time.time()-started,
        limitations=['Runtime/config fields not captured remain unknown; metadata archived separately',
                    'Skill/task content hashes and skill-development isolation need further semantic audit',
                    'Error results retained; error causality not reclassified by this analysis']))
    print('E00:', len(records), 'verified records', flush=True)


def load_records():
    with gzip.open(E00_DIR / 'run_manifest.jsonl.gz', 'rt') as f:
        return [json.loads(line) for line in f]


def e01():
    records = load_records()
    splits = {r['canonical_group']: split_for(r['canonical_group']) for r in records}
    freeze = dict(protocol=cfg(), protocol_sha256=sha((HERE/'protocol.json').read_bytes()),
                  manifest_sha256=sha((E00_DIR/'run_manifest.jsonl.gz').read_bytes()),
                  actions=action_ids(), splits=splits)
    for split in ('train','validation','test'):
        path = E01_DIR/f'{split}_outcomes.json'
        expected = [r for r in records if splits[r['canonical_group']] == split]
        payload = json.dumps(expected, indent=2, ensure_ascii=False) + '\n'
        freeze.setdefault('partition_sha256', {})[split] = sha(payload.encode())
    old = E01_DIR / 'freeze_manifest.json'
    if old.exists() and read(old) != freeze:
        raise ValueError('Frozen inputs changed: use a new version/output directory')
    write(old, freeze)
    write(E01_DIR / 'splits.json', splits)
    counts = Counter()
    tasks = set()
    for r in records:
        task = (r['benchmark'], r['task_id'])
        if task not in tasks:
            counts[(r['benchmark'], splits[r['canonical_group']])] += 1
            tasks.add(task)
    csv_write(E01_DIR/'split_counts.csv', [dict(benchmark=b, split=s, tasks=counts[b,s])
              for b in N for s in ('train','validation','test')])
    # Physically separate score tables; E02 only opens train/validation.
    for split in ('train','validation','test'):
        write(E01_DIR/f'{split}_outcomes.json', [r for r in records if splits[r['canonical_group']] == split])
    print('E01: frozen', len(splits), 'groups; test outcomes excluded from E02', flush=True)


def crossfit(values):
    """values: tasks x actions x repeats. Never select using held-out repeat."""
    held, selected = [], []
    for r in range(3):
        selection = values[:, :, [j for j in range(3) if j != r]].mean(axis=2)
        best = selection.argmax(axis=1)
        held.append(values[np.arange(len(values)), best, r])
        selected.append(best)
    return np.stack(held, axis=1).mean(axis=1), np.stack(selected, axis=1)


def e02():
    frozen = read(E01_DIR/'freeze_manifest.json')
    if frozen['protocol_sha256'] != sha((HERE/'protocol.json').read_bytes()):
        raise ValueError('Protocol changed after freeze')
    actions = frozen['actions']
    matrices = {}
    for split in ('train', 'validation'):
        path = E01_DIR/f'{split}_outcomes.json'
        if sha(path.read_bytes()) != frozen['partition_sha256'][split]:
            raise ValueError('Frozen outcome partition changed')
        rows = read(path)
        if any(frozen['splits'][r['canonical_group']] != split for r in rows):
            raise ValueError('Split leakage')
        groups = defaultdict(list)
        for r in rows:
            groups[r['benchmark']].append(r)
        matrices[split] = {}
        for b, rs in groups.items():
            tasks = sorted({r['task_id'] for r in rs})
            positions = {t:i for i,t in enumerate(tasks)}
            x = np.full((len(tasks),len(actions),3), np.nan)
            gids = {}
            for r in rs:
                x[positions[r['task_id']],actions.index(r['action']),r['repeat']-1] = r['score']
                gids[r['task_id']] = r['canonical_group']
            if not np.isfinite(x).all():
                raise ValueError('Incomplete candidate matrix')
            matrices[split][b] = (x, [gids[t] for t in tasks])
    if set(matrices['train']) != set(N) or set(matrices['validation']) != set(N):
        raise ValueError('At least one benchmark has no training/validation task')
    # Fixed configuration chosen on training tasks only; report on validation.
    # These names describe router-development partitions, not original skill splits.
    fixed = int(np.stack([v[0].mean(axis=(0,2)) for v in matrices['train'].values()]).mean(axis=0).argmax())
    rows, cluster_records = [], defaultdict(list)
    for b, (x,gids) in matrices['validation'].items():
        reference, selected = crossfit(x)
        fixed_q = x[:,fixed,:].mean(axis=1)
        uniform = x.mean(axis=(1,2))
        for i,g in enumerate(gids):
            cluster_records[g].append((b,float(reference[i]-fixed_q[i])))
        rows.append(dict(benchmark=b,tasks=len(x), fixed_action=actions[fixed],
                         fixed_quality=float(fixed_q.mean()),
                         uniform_random_quality=float(uniform.mean()),
                         crossfit_reference_quality=float(reference.mean()),
                         headroom_pp=float(100*(reference-fixed_q).mean()),
                         unstable_selection_fraction=float(np.mean(np.any(selected != selected[:,:1],axis=1)))))
    # Stratify by benchmark family, resample canonical groups. Both Hotpot
    # variants travel together, and SQuAD article/template clusters stay intact.
    families = defaultdict(list)
    for g in cluster_records:
        families[g.split('/')[0]].append(g)
    rng = np.random.default_rng(cfg()['bootstrap_seed'])
    boot = []
    for _ in range(cfg()['bootstrap_samples']):
        samples = defaultdict(list)
        for gs in families.values():
            for g in rng.choice(gs, len(gs), replace=True):
                for b,d in cluster_records[g]:
                    samples[b].append(d)
        boot.append(100*np.mean([np.mean(samples[b]) for b in N]))
    csv_write(E02_DIR/'headroom.csv', rows)
    summary = dict(scope='Qwen S4 H1/H2 quality-only retrospective development pilot',
        fixed_action=actions[fixed], validation_tasks=sum(r['tasks'] for r in rows),
        macro_headroom_pp=float(np.mean([r['headroom_pp'] for r in rows])),
        task_cluster_bootstrap_95ci_pp=np.quantile(boot,[.025,.975]).tolist(),
        bootstrap_samples=cfg()['bootstrap_samples'],
        cost_matched_mixture_status='not estimable: complete comparable costs unavailable',
        full_E02_status='quality pilot complete; cost-sensitive gate pending cost audit',
        test_outcomes_read=False,
        interpretation='Crossfit noisy reference, not an attainable policy or exact oracle upper bound')
    write(E02_DIR/'headroom_summary.json',summary)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="410">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="15" y="25" font-size="17">Qwen development: crossfit reference − fixed quality (pp)</text>']
    for i,r in enumerate(rows):
        y=55+i*36; end=410+r['headroom_pp']*10
        svg.extend([f'<text x="15" y="{y+15}">{r["benchmark"]}</text>',
          f'<rect x="{min(410,end)}" y="{y}" width="{max(abs(end-410),.2)}" height="22" fill="#277da8"/>',
          f'<text x="680" y="{y+15}">{r["headroom_pp"]:.2f}</text>'])
    svg.append('<line x1="410" y1="40" x2="410" y2="385" stroke="black"/></svg>')
    (E02_DIR/'headroom.svg').write_text('\n'.join(svg))
    print('E02:',json.dumps(summary),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step', choices=['e00','e01','e02','all'])
    args=parser.parse_args()
    for name,fn in [('e00',e00),('e01',e01),('e02',e02)]:
        if args.step in (name,'all'):
            fn()
