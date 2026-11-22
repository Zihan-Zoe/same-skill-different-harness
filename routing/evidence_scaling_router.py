"""Select a fresh configuration from task text and zero to three legal probes."""
import argparse
import json
from pathlib import Path
import time

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import read, sha
from paper_router.code.e03_features import visible_text
from paper_router.code.e05_features import features_from_visible
from paper_router.code.e06_inputs import evidence_features, PROBE_ACTION
from paper_router.code.e06_learning import select_scaling_actions


def route(bundle, text, visible_probes, policy='shared'):
    if not isinstance(visible_probes, list) or len(visible_probes) > 3:
        raise ValueError('Supply zero to three separately recorded visible probes')
    started = time.perf_counter()
    measurements = []
    for visible in visible_probes:
        if visible.get('benchmark') != bundle['benchmark']:
            raise ValueError('Probe benchmark differs from portfolio')
        measurements.append(features_from_visible(visible))
    features = evidence_features(text, measurements, bundle['feature_schema'])
    index = int(select_scaling_actions(bundle['scaling'], [features],
                                      k=len(measurements), policy=policy)[0])
    action = bundle['actions'][index]
    if action == PROBE_ACTION:
        raise ValueError('The diagnostic probe cannot be reused as a restart outcome')
    tokens = [m['resource_features']['total_tokens'] for m in measurements]
    return dict(portfolio=bundle['portfolio'], policy=policy, decision='restart',
        observations_used=len(measurements), required_probe=bundle['probe_config'],
        selected_action=bundle['action_catalog'][action], probe_output_reuse=False,
        observed_probe_tokens=sum(tokens) if all(t is not None for t in tokens) else None,
        local_selection_seconds=time.perf_counter()-started, target_calls=0,
        execution_note='Selection only; the caller binds fresh task environments and separately recorded probes to the declared recipe.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_DIR/'E06')
    parser.add_argument('--portfolio')
    parser.add_argument('--list-portfolios', action='store_true')
    parser.add_argument('--probe-json', type=Path, action='append', default=[])
    parser.add_argument('--policy', choices=('shared', 'per_k'), default='shared')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--text'); source.add_argument('--task-json', type=Path)
    args = parser.parse_args()
    manifest = read(args.results/'fit_manifest.json')
    if args.list_portfolios:
        print(json.dumps([r['portfolio'] for r in manifest['models']], indent=2)); return
    entries = [r for r in manifest['models'] if r['portfolio'] == args.portfolio]
    if len(entries) != 1:
        parser.error('Select a known --portfolio')
    if len(set(p.resolve() for p in args.probe_json)) != len(args.probe_json):
        parser.error('Do not duplicate one probe file to manufacture evidence')
    path = ROOT/entries[0]['model_path']
    if sha(path.read_bytes()) != entries[0]['sha256']:
        raise ValueError('Frozen model SHA mismatch')
    bundle = read(path)
    text = args.text if args.task_json is None else visible_text(bundle['benchmark'], read(args.task_json))
    records = [read(path) for path in args.probe_json]
    try:
        result = route(bundle, text, [r.get('visible', r) for r in records], args.policy)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
