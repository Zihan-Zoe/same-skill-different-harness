"""Choose a restart or two-action keep gate from one legal H1 observation."""
import argparse
import json
from pathlib import Path
import time

from paper_router.code.paths import ROOT,RESULTS_DIR
from paper_router.code.pipeline import read,sha
from paper_router.code.e03_features import visible_text
from paper_router.code.e05_features import features_from_visible
from paper_router.code.e05_inputs import state_features
from paper_router.code.e05_learning import select_actions


def route(bundle,text,visible,mode='restart',policy='text_resource_telemetry'):
    if not isinstance(text,str) or not text.strip():raise ValueError('Nonempty legal task text required')
    if visible.get('benchmark')!=bundle['benchmark']:raise ValueError('Probe benchmark differs from portfolio')
    if mode not in ('restart','gate'):raise ValueError('Mode must be restart or gate')
    started=time.perf_counter()
    measurements=features_from_visible(visible)
    features=[state_features(text,measurements,bundle['resource_keys'],bundle['telemetry_keys'])]
    model=bundle['probe'] if mode=='restart' else bundle['gate']
    index=int(select_actions(model,features,policy,rule_flags=[measurements['rule_flag']])[0])
    selected=model['actions'][index]
    keep=mode=='gate' and selected=='keep_current'
    action=bundle['gate_restart_action'] if mode=='gate' and not keep else selected
    return dict(portfolio=bundle['portfolio'],benchmark=bundle['benchmark'],policy=policy,mode=mode,
        decision='keep_current' if keep else 'restart',
        selected_action=None if keep else bundle['action_catalog'][action],
        observations_used=1,required_probe=bundle['probe_config'],
        probe_output_reuse=keep,observed_probe_tokens=measurements['resource_features']['total_tokens'],
        observed_probe_returned_calls=measurements['resource_features']['returned_calls'],
        local_selection_seconds=time.perf_counter()-started,target_calls=0,
        cost_scope='Probe has already been paid; restart adds full fresh execution. Missing tokens stay unknown.',
        execution_note='This interface selects an action and does not execute targets or reconstruct continuation checkpoints.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULTS_DIR/'E05')
    parser.add_argument('--portfolio');parser.add_argument('--list-portfolios',action='store_true')
    parser.add_argument('--probe-json',type=Path,help='Sanitized pre-evaluation visible payload, or an E05 probe record containing visible')
    inputs=parser.add_mutually_exclusive_group();inputs.add_argument('--text');inputs.add_argument('--task-json',type=Path)
    parser.add_argument('--mode',choices=('restart','gate'),default='restart')
    parser.add_argument('--policy',choices=('task_only','text_resource','text_resource_telemetry','simple_error_rule'),default='text_resource_telemetry')
    args=parser.parse_args();manifest=read(args.results/'fit_manifest.json')
    if args.list_portfolios:print(json.dumps([r['portfolio'] for r in manifest['models']],indent=2));return
    entries=[r for r in manifest['models'] if r['portfolio']==args.portfolio]
    if len(entries)!=1 or args.probe_json is None:parser.error('Select a known --portfolio and one --probe-json')
    path=ROOT/entries[0]['model_path']
    if sha(path.read_bytes())!=entries[0]['sha256']:raise ValueError('Frozen model SHA mismatch')
    bundle=read(path);record=read(args.probe_json);visible=record.get('visible',record)
    text=args.text if args.task_json is None else visible_text(bundle['benchmark'],read(args.task_json))
    try:result=route(bundle,text,visible,args.mode,args.policy)
    except ValueError as exc:parser.error(str(exc))
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
