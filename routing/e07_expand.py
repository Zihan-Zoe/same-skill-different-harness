"""E07 expansion on every remaining DEV task; immutable pilot, TRAIN-modal controls."""
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import copy
import json
import random
import time
from paper_router.code import e07 as base
from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.e03_features import INPUTS,visible_text
from paper_router.code.evidence_scaling_router import route
from paper_router.code.pipeline import sha

DEST=RESULTS_DIR/'E07/expanded_v1'
RAW=ROOT/'outputs/paper_router/E07_expanded_v1'
ORIGINAL_SOURCES=base.sources
ORIGINAL_SELECT=base.selected_action
MODES=('train_modal_k0','train_modal_k1')


def modal(counts,actions):
    """TRAIN prediction frequency; deterministic current action-order tie break."""
    if not counts or not set(counts)<=set(actions):raise ValueError('Invalid TRAIN counts')
    return max(actions,key=lambda a:(counts.get(a,0),-actions.index(a)))


def expanded_sources(bench):
    bundle,_,items,p,bindings=ORIGINAL_SOURCES(bench)
    name='without_h3__qwen_main__'+bench.replace(' ','_')
    sm=next(r for r in base.read(RESULTS_DIR/'E06/h3_accuracy_v1/selection_manifest.json')['selections'] if r['case']==name)
    selected=base.checked(sm['path'],sm['sha256'])
    pilot=base.read(RESULTS_DIR/'E07/private/task_schedule.json')
    excluded={r['task_id'] for r in pilot if r['benchmark']==bench}
    tasks=[dict(task_id=t,group=g) for t,g in zip(selected['tasks'],selected['groups']) if t not in excluded]
    tasks.sort(key=lambda r:base.key('42|expanded|'+r['task_id']))
    controls=base.read(DEST/'train_modal_controls.json')[bench]
    bundle['train_modal_controls']=controls
    assert all(v['action'] in bundle['actions'] for v in controls.values())
    return bundle,tasks,items,p,bindings


def selected_action(bundle,policy,text,rng,probes=()):
    if policy in MODES:
        started=time.perf_counter()
        return bundle['train_modal_controls'][policy]['action'],time.perf_counter()-started
    return ORIGINAL_SELECT(bundle,policy,text,rng,probes)


def prepare():
    if (DEST/'protocol.json').exists():return base.read(DEST/'protocol.json')
    if DEST.exists():raise ValueError('Partial preparation exists; inspect before rebuilding')
    cfg=copy.deepcopy(base.read(RESULTS_DIR/'E07/protocol.json'))
    probe_path=RESULTS_DIR/'E05/probes.json'
    old_audit=base.read(RESULTS_DIR/'E06/validation_manifest.json')
    assert sha(probe_path.read_bytes())==old_audit['frozen_probes_sha256']
    probes=base.read(probe_path);controls={};counts={}
    for bench in base.BENCHES:
        bundle,_,items,p,bindings=ORIGINAL_SOURCES(bench)
        train=[r for r in probes if r['benchmark']==bench and r['split']=='train']
        tasks=sorted({r['task_id'] for r in train})
        assert len(train)==3*len(tasks)
        lookup={(r['task_id'],r['repeat']):r for r in train}
        for t in tasks:assert all((t,k) in lookup for k in (1,2,3))
        c0=Counter();c1=Counter()
        for tid in tasks:
            text=visible_text(bench,items[tid])
            c0[route(bundle,text,[])['selected_action']['action']]+=1
            for k in (1,2,3):
                c1[route(bundle,text,[lookup[tid,k]['visible']])['selected_action']['action']]+=1
        controls[bench]={name:dict(action=modal(counter,bundle['actions']),prediction_counts=dict(counter),
            train_tasks=len(tasks),predictions_per_task=k,labels_used=False,
            rule='Modal TRAIN predicted action; k1 equal three recorded probes/task; tie by frozen candidate order. No validation/test predictions or correctness used.')
            for name,counter,k in [(MODES[0],c0,1),(MODES[1],c1,3)]}
        cfg['bindings'].update(bindings)
    base.save(DEST/'train_modal_controls.json',controls)
    cfg.update(version='e07-expanded-live-no-h3-v1',tasks_per_benchmark=None,
        selection='Every remaining E01 router validation task excluding the 24 E07 pilot tasks; fixed hash order. No outcome filtering. Canonical groups may overlap pilot; not a new independent test.',
        interpretation='Expanded exploratory DEV execution; historical E06 DEV was inspected. No outcome-dependent stopping, no refitting on DEV; final test locked.',
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e07_expand run',
        new_controls='Two direct fixed configurations: most frequent k0 / k1 router TRAIN prediction. Each run is fresh, pays no probe and is not selected using DEV outcomes.',
        completion_scope='Full remaining DEV for the two audited stateless adapters. Seven other Qwen benchmarks, API models, H3 and live cost-matching remain explicit coverage gaps.',
        training='Reuse the same candidate-specific E06 fits/strong fixed selections; only TRAIN-modal constants newly selected.',
        cost='Measured complete client tokens and request wall; no dollar or dedicated GPU cost claim. No posthoc matching on evaluation outcomes.')
    cfg['bindings'][str(probe_path.relative_to(ROOT))]=sha(probe_path.read_bytes())
    cfg['bindings'][str((RESULTS_DIR/'E07/private/task_schedule.json').relative_to(ROOT))]=sha((RESULTS_DIR/'E07/private/task_schedule.json').read_bytes())
    cfg['bindings'][str((DEST/'train_modal_controls.json').relative_to(ROOT))]=sha((DEST/'train_modal_controls.json').read_bytes())
    cfg['bindings'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__).read_bytes())
    schedule=[];by_bench=[];av=[]
    for bench in base.BENCHES:
        bundle,tasks,items,p,bindings=expanded_sources(bench)
        entries=base.availability(bundle)+[dict(policy=k,status='available',reason='TRAIN-modal direct fixed configuration; no probe charge') for k in MODES]
        av.extend(dict(benchmark=bench,**r) for r in entries)
        policies=[r['policy'] for r in entries if r['status'] in ('available','degenerate')]
        rows=[]
        for task in tasks:
            ordered=list(policies);random.Random(base.key('42|expanded_order|'+bench+task['task_id'])).shuffle(ordered)
            rows.append(dict(benchmark=bench,**task,policies=ordered))
        by_bench.append(rows);counts[bench]=dict(tasks=len(tasks),groups=len({r['group'] for r in tasks}),policies=len(policies))
    for pair in zip_longest(*by_bench):schedule.extend(r for r in pair if r is not None)
    base.save(DEST/'private/task_schedule.json',schedule);base.save(DEST/'availability.json',av)
    cfg['schedule_sha256']=sha((DEST/'private/task_schedule.json').read_bytes());cfg['coverage']=counts
    cfg['overrides']=['All remaining two-benchmark DEV tasks; exclude pilot IDs','Two TRAIN-modal direct controls','GPU0 endpoint8100; concurrency1','SDK/infra retries0; benchmark request/harness defaults unchanged']
    base.freeze(DEST/'protocol.json',cfg)
    print(json.dumps(cfg,ensure_ascii=False,indent=2),flush=True)
    return cfg


def bind():
    base.DEST=DEST;base.RAW=RAW;base.sources=expanded_sources;base.selected_action=selected_action;base.prepare=prepare


def run():
    prepare();bind();base.run()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));args=parser.parse_args()
    (prepare if args.command=='prepare' else run)()
