#!/usr/bin/env python3
"""Non-preemptive five-endpoint scheduler for the approved S4 extension matrix."""
from __future__ import annotations

import json, os, subprocess, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ENDPOINTS=["http://127.0.0.1:8100/v1","http://127.0.0.1:8101/v1"]
BLOCKERS={}
OUT=ROOT/"outputs/paper1_final/s4_extension_eval42_repeat3_v1"
STATUS=OUT/"scheduler_status.json"


def jobs():
    rows=[]
    def add(priority,bench,arms,repeats):
        for arm in arms:
            for repeat in repeats: rows.append({"priority":priority,"benchmark":bench,"arm":arm,"repeat":repeat})
    add(1,"amazon",["no_skill","direct_synthesis"],[2,3]); add(1,"amazon",["skillopt","trace2skill"],[1,2,3])
    add(1,"hotpot_fullwiki",["no_skill","direct_synthesis"],[2,3]); add(1,"hotpot_fullwiki",["skillopt","trace2skill"],[1,2,3])
    add(2,"bigcode",["no_skill","direct_synthesis"],[2,3]); add(2,"bigcode",["skillopt","trace2skill"],[1,2,3])
    add(2,"simpleqa",["no_skill","direct_synthesis"],[2,3])
    add(3,"squad",["no_skill","direct_synthesis"],[2,3]); add(3,"hotpot_context",["no_skill","direct_synthesis"],[2,3])
    return rows


def key(j): return f"{j['benchmark']}__{j['arm']}__r{j['repeat']}"
def root(j): return OUT/j["benchmark"]/"S4"
def summary(j): return root(j)/"summaries"/f"{j['benchmark']}_{j['arm']}_repeat{j['repeat']}.json"
def dependency_ready(j):
    from run_paper1_s4_extension_cell import QUALIFICATION, SKILLS
    p=SKILLS.get((j["benchmark"],j["arm"]))
    if p is not None and not p.is_file(): return False
    freeze=QUALIFICATION[j["benchmark"]]
    if not freeze.is_file(): return False
    value=json.loads(freeze.read_text())
    return value.get("status")=="qualified_code_and_interface_only" and j["arm"] in value.get("arms",[])


def endpoint_blocked(endpoint):
    return any(subprocess.run(["tmux","has-session","-t",name],stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode==0
               for name in BLOCKERS.get(endpoint,()))


def write(state,running,pending,failed):
    OUT.mkdir(parents=True,exist_ok=True)
    value={"status":state,"updated_at":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
           "running":{ep:{"job":key(x[0]),"pid":x[1].pid} for ep,x in running.items()},
           "completed":[key(j) for j in jobs() if summary(j).is_file() and json.loads(summary(j).read_text()).get("status")=="complete"],
           "pending":[key(j) for j in pending],"failed":failed,"endpoints":ENDPOINTS}
    tmp=STATUS.with_suffix(".tmp"); tmp.write_text(json.dumps(value,indent=2)+"\n"); os.replace(tmp,STATUS)


def main():
    pending=[j for j in jobs() if not summary(j).is_file()]; running={}; failed={}
    logs=OUT/"logs"; logs.mkdir(parents=True,exist_ok=True)
    while pending or running:
        for ep,(job,proc,handle) in list(running.items()):
            rc=proc.poll()
            if rc is None: continue
            handle.close(); del running[ep]
            if rc: failed[key(job)]=rc
        free=[ep for ep in ENDPOINTS if ep not in running and not endpoint_blocked(ep)]
        ready=sorted([j for j in pending if dependency_ready(j)],key=lambda j:(j["priority"],jobs().index(j)))
        while free and ready:
            ep=free.pop(0); job=ready.pop(0); pending.remove(job); log=logs/f"{key(job)}.log"; handle=log.open("a")
            cmd=[str(ROOT/".venv/bin/python"),str(ROOT/"scripts/run_paper1_s4_extension_cell.py"),"--benchmark",job["benchmark"],"--arm",job["arm"],"--repeat",str(job["repeat"]),"--endpoint",ep,"--root",str(root(job)),"--workers","24"]
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,env={**os.environ,"PYTHONUNBUFFERED":"1"})
            running[ep]=(job,proc,handle)
        if failed:
            for _,(_,proc,handle) in running.items():
                proc.terminate(); handle.close()
            write("failed",{},pending,failed); raise SystemExit(2)
        write("running" if running else "waiting_for_frozen_skill",running,pending,failed)
        time.sleep(30)
    write("complete",{},[],{}); print(STATUS)


if __name__=="__main__": main()
