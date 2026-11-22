"""Predict a frozen High-candidate action from task text; no gold or trajectories.

Example: uv run python -m paper_router.code.route_high_candidate --benchmark SQuAD --input /tmp/texts.json
Input is a JSON array of task-text strings. Uses server-local private fitted weights.
"""
import argparse
import json
import numpy as np
from paper_router.code import e08 as e
from paper_router.code.e08_high_candidate import D
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import choose_predictions


def route(benchmark,texts):
    if not isinstance(texts,list) or not texts or not all(isinstance(x,str) and x.strip() for x in texts):
        raise ValueError('Expected a nonempty JSON array of nonempty task text strings')
    summary=e.io.read(D/'summary.json')
    if benchmark not in summary['benchmarks']:raise ValueError('No audited frozen fold for this benchmark')
    path=D/'private'/e.io.key(e.family(benchmark))/'fit.json'
    rel=str(path.relative_to(e.ROOT));manifest=e.io.read(D/'frozen_manifest.json')
    fit=e.io.checked(rel,manifest['bindings'][rel]);assert e.family(benchmark) not in fit['source_families']
    candidate=e.io.read(D/'candidate_manifest.json');actions=candidate['actions']
    scores=e.learn.predict_grid(fit['kernel'],vectorize(texts))[fit['models']['router_k0']['lambda_']]
    choices=choose_predictions(scores,fit['preference'])
    return [dict(action=actions[int(i)],**candidate['factors'][actions[int(i)]],probe_count=0) for i in choices]


def main():
    p=argparse.ArgumentParser();p.add_argument('--benchmark',required=True);p.add_argument('--input',required=True)
    a=p.parse_args()
    with open(a.input) as f:texts=json.load(f)
    print(json.dumps(route(a.benchmark,texts),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
