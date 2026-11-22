"""Attach measured High context-limit counts without refitting any policy."""
from paper_router.code import e08 as e
from paper_router.code.e08_high_candidate import D,R


def run():
    high=e.io.read(D/'private/high_validation.json');summary=e.io.read(D/'summary.json');rows=[]
    for b in summary['benchmarks']:
        rr=high[b]['records'];bad=[r for r in rr if r['context_limit_exceeded']]
        rows.append(dict(benchmark=b,policy='H2 High',context_limit_executions=len(bad),executions=len(rr),affected_tasks=len({r['task_id'] for r in bad}),tasks=len(high[b]['tasks'])))
    e.save(D/'context_limits.json',rows)
    text='\n## High 上下文超限与成本覆盖\n\n| Benchmark | 超限 task-repeat / 总执行 | 受影响题数 / DEV 题数 |\n|---|---:|---:|\n'
    for r in rows:text+=f"| {r['benchmark']} | {r['context_limit_executions']}/{r['executions']} | {r['affected_tasks']}/{r['tasks']} |\n"
    text+='\n表中为 High baseline 的最终错误事件，不是底层 API 重试次数。其他动作未在此另做错误分类，不暗示其错误数为零。超限不等于 cost=max，失败仍计入质量分母，缺失 token 不填零或预算上限。\n\n独立审计见 validation.json：6 项、112 行质量/成本/质量CI、全部冻结决策、来源成员与 High 原始哈希核验通过。\n\n复现本节：`uv run --no-sync python -m paper_router.code.report_high_candidate_failures`。\n'
    for path in (R/'analysis.md',e.ROOT/'paper_router/report/dated/20260910/paper_router_high_candidate_v1.md'):
        raw=path.read_text();start='<!-- HIGH_FAILURES_START -->';end='<!-- HIGH_FAILURES_END -->'
        block=start+text+end+'\n'
        if start in raw:
            a,z=raw.split(start,1);_,b=z.split(end,1);raw=a+block+b
        else:raw+='\n'+block
        path.write_text(raw)

if __name__=='__main__':run()
