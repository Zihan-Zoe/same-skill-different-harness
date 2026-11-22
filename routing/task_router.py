"""Select a frozen action from legal task text, with no model/API execution."""
import argparse
import json
from pathlib import Path
import time

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import read
from paper_router.code.e03_features import visible_text
from paper_router.code.e04_learning import select_actions
from paper_router.code.e04_resources import predict_resource_policies


def route(bundle, text, policy='generic_task_only', fixed_model=None):
    if not isinstance(text,str) or not text.strip(): raise ValueError('A nonempty legal task text is required')
    started=time.perf_counter(); actions=bundle['actions']; weights=None
    if policy in bundle['policies']:
        index=int(select_actions(bundle,[text],policy)[0])
    elif policy in bundle.get('token_router',{}).get('policies',{}):
        prediction=predict_resource_policies(bundle['token_router'],bundle,[text])['policies'][policy]
        if prediction['status']!='available': raise ValueError(prediction['reason'])
        if prediction.get('choices') is not None: index=prediction['choices'][0]
        else: weights=prediction['weights']
    else:
        matches=[p for p in bundle.get('fixed_policies',[]) if p['policy']==policy and (fixed_model is None or p.get('model')==fixed_model)]
        if len(matches)!=1:raise ValueError('Unknown/ambiguous policy; specify --fixed-model for per-model controls')
        plan=matches[0]
        if plan['status']!='available':raise ValueError(plan['reason'])
        if plan.get('choice') is not None:index=plan['choice']
        else:weights=plan['weights']
    result=dict(portfolio=bundle['portfolio'],benchmark=bundle['benchmark'],policy=policy,
        input='pre-execution task text only',execution_mode='restart',target_calls=0,
        local_selection_seconds=time.perf_counter()-started)
    if weights is None:
        result['selected_action']=bundle['action_catalog'][actions[index]]
    else:
        result['action_distribution']=[dict(probability=w,execution_spec=bundle['action_catalog'][a]) for a,w in zip(actions,weights) if w>0]
        result['selection_semantics']='Draw once from these fixed probabilities before execution; no correctness-based selection'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULTS_DIR/'E04')
    parser.add_argument('--portfolio')
    parser.add_argument('--list-portfolios',action='store_true')
    parser.add_argument('--policy',default='generic_task_only')
    parser.add_argument('--fixed-model')
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--text'); inputs.add_argument('--text-file',type=Path); inputs.add_argument('--task-json',type=Path)
    args=parser.parse_args()
    manifest=read(args.results/'fit_manifest.json')
    if args.list_portfolios:
        print(json.dumps([p['portfolio'] for p in manifest['models']],ensure_ascii=False,indent=2));return
    matches=[m for m in manifest['models'] if m['portfolio']==args.portfolio]
    if len(matches)!=1:parser.error('Select one known benchmark/portfolio with --portfolio; see --list-portfolios')
    path=Path(matches[0]['model_path']); path=path if path.is_absolute() else ROOT/path
    bundle=read(path)
    text=args.text
    if args.text_file:text=args.text_file.read_text()
    if args.task_json:text=visible_text(bundle['benchmark'],read(args.task_json))
    try:result=route(bundle,text,args.policy,args.fixed_model)
    except ValueError as exc:parser.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
