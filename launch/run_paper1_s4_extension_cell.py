#!/usr/bin/env python3
"""Run one benchmark × arm qualification or S4 cell, fail closed."""
from __future__ import annotations

import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
HARNESSES=("H0","H1","H2","H3","H4")
SKILLS={
 ("amazon","skillopt"):REPO/"outputs/evolution/amazon_sop_bench/skillopt_seed42_train30_method_val10/native_run/frozen_candidate/final_skill.md",
 ("amazon","trace2skill"):REPO/"outputs/evolution/amazon_sop_bench/trace2skill_seed42_train30_method_val10/native_run/frozen_candidate/final_skill.md",
 ("hotpot_fullwiki","skillopt"):REPO/"outputs/evolution/hotpotqa/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("hotpot_fullwiki","trace2skill"):REPO/"outputs/evolution/hotpotqa/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("hotpot_context","skillopt"):REPO/"outputs/evolution/hotpotqa/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("hotpot_context","trace2skill"):REPO/"outputs/evolution/hotpotqa/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("bigcode","skillopt"):REPO/"outputs/evolution/bigcodebench_hard/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("bigcode","trace2skill"):REPO/"outputs/evolution/bigcodebench_hard/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("simpleqa","skillopt"):REPO/"outputs/evolution/simpleqa/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("simpleqa","trace2skill"):REPO/"outputs/evolution/simpleqa/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("squad","skillopt"):REPO/"outputs/evolution/squad_v1_1/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
 ("squad","trace2skill"):REPO/"outputs/evolution/squad_v1_1/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
}
QUALIFICATION={
 "amazon":REPO/"outputs/paper1_final/amazon_sop_bench/aircraft_val10_eval42_v1/S3/qualification_freeze.json",
 "hotpot_fullwiki":REPO/"outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1/S3/qualification_freeze.json",
 "hotpot_context":REPO/"outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1/S3/qualification_freeze.json",
 "bigcode":REPO/"outputs/paper1_final/bigcodebench_hard/qwen35_9b_seed42_eval42_v1/S3/qualification_freeze.json",
 "simpleqa":REPO/"outputs/paper1_final/simpleqa/val15_eval42_v1/S3/qualification_freeze.json",
 "squad":REPO/"outputs/paper1_final/squad_v1_1/val15_eval42_v1/S3/qualification_freeze.json",
}


def load(path:Path): return json.loads(path.read_text())
def safe(text:str): return text.replace("/","__").replace(":","__")


def configure(benchmark:str,arm:str,role:str):
    skill=SKILLS.get((benchmark,arm))
    if skill is not None and not skill.is_file(): raise FileNotFoundError(f"missing frozen skill: {skill}")
    if benchmark=="amazon":
        from AmazonSOPBench.paper1_final.paper1_aircraft_final import protocol as p
        rows=load(REPO/f"data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50/{role}/items.json")
        if skill: p.ARM_PATHS[arm]=skill
        return p,rows,None
    if benchmark in {"hotpot_context","hotpot_fullwiki"}:
        from HotpotQA.paper1_final.paper1_hotpotqa_final import protocol as p
        view=benchmark.removeprefix("hotpot_")
        rows=load(REPO/f"data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/{view}/{role}/items.json")
        if skill: p.SKILL=skill
        return p,rows,view
    if benchmark=="bigcode":
        from BigCodeBench.paper1_final.paper1_bigcodebench_hard_final import protocol as p
        split=REPO/"data/bigcodebench_hard_train70_methodval20_harnessval15_test43"
        rows=load(split/f"{role}/items.json"); p.PRIVATE=load(split/f"{role}/evaluator_private.json")
        if skill: p.SKILL=skill
        return p,rows,None
    if benchmark=="simpleqa":
        from SimpleQA.paper1_final.paper1_simpleqa_final import protocol as p
        if skill: p.ARM_PATHS[arm]=skill
        return p,load(REPO/"data/simpleqa_paper1_train70_methodval20_harnessval15_test300/test/items.json"),None
    if benchmark=="squad":
        from SQuAD.paper1_final.paper1_squad_final import protocol as p
        if skill: p.ARM_PATHS[arm]=skill
        return p,load(REPO/"data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300/test/items.json"),None
    raise ValueError(benchmark)


def main():
    q=argparse.ArgumentParser(); q.add_argument("--benchmark",choices=("amazon","hotpot_context","hotpot_fullwiki","bigcode","simpleqa","squad"),required=True)
    q.add_argument("--arm",choices=("no_skill","direct_synthesis","skillopt","trace2skill"),required=True); q.add_argument("--repeat",type=int,choices=(1,2,3),required=True)
    q.add_argument("--phase", choices=("S2", "S4"), default="S4")
    q.add_argument("--endpoint",required=True); q.add_argument("--root",type=Path,required=True); q.add_argument("--workers",type=int,default=24); a=q.parse_args()
    if a.phase=="S4":
        freeze=QUALIFICATION[a.benchmark]
        if not freeze.is_file(): raise SystemExit(f"missing S3 qualification: {freeze}")
        qualified=load(freeze)
        if qualified.get("status") != "qualified_code_and_interface_only" or a.arm not in qualified.get("arms",[]):
            raise SystemExit(f"arm is not qualified by S3: {a.benchmark}/{a.arm}")
    role="harness_val" if a.phase=="S2" else "test"
    if a.phase=="S2" and a.repeat != 1: raise SystemExit("S2 qualification uses repeat 1 only")
    p,rows,view=configure(a.benchmark,a.arm,role); summary_path=a.root/"summaries"/f"{a.benchmark}_{a.arm}_repeat{a.repeat}.json"
    if summary_path.is_file() and load(summary_path).get("status")=="complete": print(summary_path); return
    work=[]
    for h in HARNESSES:
        for item in rows:
            tid=str(item.get("id") or item.get("task_id")); out=a.root/role/a.benchmark/h/f"repeat_{a.repeat}"/a.arm/safe(tid)
            work.append((h,item,out))
    def one(h,item,out):
        if a.benchmark=="amazon": return p.run_task(item,a.arm,h,a.endpoint,out)
        if a.benchmark.startswith("hotpot_"): return p.run_task(item,a.arm,view,h,a.endpoint,out)
        if a.benchmark=="simpleqa": return p.run_task(item,a.arm,h,a.endpoint,a.endpoint,out)
        return p.run_task(item,a.arm,h,a.endpoint,out)
    results=[]
    with ThreadPoolExecutor(max_workers=min(a.workers,len(work))) as pool:
        futures=[pool.submit(one,*x) for x in work]
        for i,f in enumerate(as_completed(futures),1):
            results.append(f.result())
            if i%50==0 or i==len(work): print(f"{a.benchmark}/{a.arm}/r{a.repeat}: {i}/{len(work)}",flush=True)
    errors=sum(bool(x.get("error")) for x in results); cells={}
    for h in HARNESSES:
        xs=[x for x in results if x["harness"]==h]
        if a.benchmark in {"squad","hotpot_context","hotpot_fullwiki"}: cells[h]={"count":len(xs),"exact_match_mean":sum(x["exact_match"] for x in xs)/len(xs),"f1_mean":sum(x["f1"] for x in xs)/len(xs)}
        elif a.benchmark=="simpleqa": cells[h]={"count":len(xs),"accuracy":sum(float(x["hard"]) for x in xs)/len(xs)}
        elif a.benchmark=="amazon": cells[h]={"count":len(xs),"success_mean":sum(x["hard"] for x in xs)/len(xs),"field_accuracy_mean":sum(x["soft"] for x in xs)/len(xs)}
        else: cells[h]={"count":len(xs),"pass_at_1":sum(x["hard"] for x in xs)/len(xs)}
    summary={"status":"complete" if not errors else "complete_with_errors","phase":a.phase,"data_role":role,"benchmark":a.benchmark,"arm":a.arm,"repeat":a.repeat,"evaluation_seed":42,"task_executions":len(results),"infrastructure_errors":errors,"performance_used_for_tuning":False,"test_access":a.phase=="S4","cells":cells}
    summary_path.parent.mkdir(parents=True,exist_ok=True); summary_path.write_text(json.dumps(summary,indent=2)+"\n"); print(json.dumps(summary,indent=2))
    if errors: raise SystemExit(2)


if __name__=="__main__": main()
