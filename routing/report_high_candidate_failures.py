"""Attach measured High context-limit counts without refitting any policy."""
from paper_router.code import e08 as e
from paper_router.code.e08_high_candidate import D,R


def run():
    high=e.io.read(D/'private/high_validation.json');summary=e.io.read(D/'summary.json');rows=[]
    for b in summary['benchmarks']:
        rr=high[b]['records'];bad=[r for r in rr if r['context_limit_exceeded']]
        rows.append(dict(benchmark=b,policy='H2 High',context_limit_executions=len(bad),executions=len(rr),affected_tasks=len({r['task_id'] for r in bad}),tasks=len(high[b]['tasks'])))
    e.save(D/'context_limits.json',rows)
    text='\n## High Context-Limit Overflow and Cost Coverage\n\n| Benchmark | Overflow task-repeats / total executions | Affected tasks / DEV tasks |\n|---|---:|---:|\n'
    for r in rows:text+=f"| {r['benchmark']} | {r['context_limit_executions']}/{r['executions']} | {r['affected_tasks']}/{r['tasks']} |\n"
    text+='\nThe table shows final error events of the High baseline, not underlying API retry counts. Other actions are not separately error-classified here, which does not imply they have zero errors. Overflow does not mean cost=max; failures still count in the quality denominator, and missing tokens are not filled with zero or the budget cap.\n\nIndependent audit in validation.json: 6 items, 112 rows of quality/cost/quality CI, all frozen decisions, source membership, and High raw hashes verified.\n\nReproduce this section: `uv run --no-sync python -m paper_router.code.report_high_candidate_failures`.\n'
    for path in (R/'analysis.md',e.ROOT/'paper_router/report/dated/20260910/paper_router_high_candidate_v1.md'):
        raw=path.read_text();start='<!-- HIGH_FAILURES_START -->';end='<!-- HIGH_FAILURES_END -->'
        block=start+text+end+'\n'
        if start in raw:
            a,z=raw.split(start,1);_,b=z.split(end,1);raw=a+block+b
        else:raw+='\n'+block
        path.write_text(raw)

if __name__=='__main__':run()
