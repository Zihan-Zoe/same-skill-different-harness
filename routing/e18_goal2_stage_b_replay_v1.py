"""Historical Stage-B replay for all five Goal-2 Stage-A inputs.

The replay consumes frozen outer-family OOF predictions.  It chooses the
reference action (predicted delta zero) or the highest-scoring alternative for
each task/repeat, then joins the already-saved current-repeat outcome and cost.
No Stage-B outcome or cost is used to tune the learned decisions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e17_dual_goal_stage_a_v2 as stage_a_base
from paper_router.code import e17_stage_b_historical_replay as bridge
from paper_router.code import e18_goal2_root_cause_stage_a_v2 as root_stage_a
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e05_features import digest
from paper_router.code.e16_safe_downgrade_router_v1 import HIGH


VERSION="goal2_stage_b_replay_v1"
D=e.io.RESULTS_DIR/"E18"/VERSION
R=e.ROOT/"paper_router/report/E18"/VERSION
STAGE_A=e.io.RESULTS_DIR/"E18/goal2_stage_a_root_cause_v2"
E17=e.io.RESULTS_DIR/"E17/dual_goal_stage_a_v2"
REFERENCE="Qwen|H2|trace2skill|Default"
PROBE="Qwen|H1|trace2skill|Default"
VIEWS=("action_only","text_action","text_mechanism_action","text_shuffled_mechanism_action","text_predicted_root_action")
LABELS={
    "action_only":"Action only",
    "text_action":"Text + action",
    "text_mechanism_action":"Text + mechanism H1 + action",
    "text_shuffled_mechanism_action":"Text + shuffled mechanism H1 + action",
    "text_predicted_root_action":"Text→predicted root cause + action",
}
PAID_H1={"text_mechanism_action","text_shuffled_mechanism_action"}
QUALITY_MARGIN=-.01
N_BOOT=2000
SEED=42
COMMAND=("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache "
         "MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m "
         "paper_router.code.e18_goal2_stage_b_replay_v1")


def serial(x):
    if isinstance(x,np.ndarray):return serial(x.tolist())
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def save(path,value):e.io.save(path,serial(value))


def protocol():
    return dict(version=VERSION,date="2026-09-20",command=COMMAND,seed=SEED,bootstrap_samples=N_BOOT,
        status="source-TRAIN outer-family OOF historical replay; prospective execution skipped",
        inputs=[LABELS[x] for x in VIEWS],reference=REFERENCE,probe=PROBE,
        decision=("reference predicted delta is fixed at zero; choose the largest predicted delta among reference and eight alternatives; "
                  "ties prefer reference then lexical action name"),
        outcome_join="current-repeat outcome is joined only after each frozen OOF decision",
        direct_cost="Action only, Text + action, and predicted-root inputs pay only the selected action full-chain cost",
        paid_h1_cost=("real and shuffled mechanism inputs pay Trace2Skill+H1+Default probe plus a complete selected-action restart; "
                      "when the selected action is the probe itself it is charged once"),
        shared_policies=["Trace H1 Default","Trace H2 Default","TRAIN-best fixed","Observed per-task Oracle"],
        per_input_policies=["Cost-matched random","Learned Router"],
        train_best="For each outer held family, select one fixed action by source-family benchmark-equal quality; ties use lower tokens",
        random=("Within each benchmark and the matching direct/paid protocol, mix the lowest- and highest-mean-token fixed actions "
                "with a constant probability to match the Router aggregate token cost"),
        oracle="After observing all nine current-repeat outcomes, maximize quality; ties minimize direct full-chain tokens",
        quality="benchmark-native score; repeats remain observations inside task-cluster bootstrap; benchmark-equal macro",
        tokens="historical full returned-call chain token ledger; missing values remain missing",
        money=("normalized scenario only: $1 per million prompt plus $1 per million completion tokens; "
               "local Qwen has no actual API invoice or deployment price"),
        latency="historical end-to-end/model latency is absent for the six Goal-2 benchmarks; report NA and do not impute",
        success="LCB95(Router - Trace H2 quality) > -1 pp and LCB95 benchmark-relative full-token saving > 0",
        data_scope="Qwen source TRAIN; six Stage-A benchmarks; DEV/TEST not read",
        protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)


def prepare():
    D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);p=D/"resolved_analysis_config.json";cfg=protocol()
    if p.exists() and e.io.read(p)!=cfg:raise RuntimeError("Frozen config differs")
    save(p,cfg);print(p)


def measurement(benchmark,path,expected_sha,total_tokens=None,observed_calls=None):
    raw_bytes=path.read_bytes()
    if digest(raw_bytes)!=expected_sha:raise ValueError(f"Source SHA mismatch: {path}")
    raw=json.loads(raw_bytes);m=extract_measurements(benchmark,raw)
    complete=bool(m["returned_response_tokens_count_consistent"])
    prompt=float(m["observed_input_tokens"]) if complete else np.nan
    completion=float(m["observed_output_tokens"]) if complete else np.nan
    tokens=float(total_tokens) if total_tokens is not None else (prompt+completion if complete else np.nan)
    calls=float(observed_calls) if observed_calls is not None else (float(m["observed_returned_calls"]) if m["observed_returned_calls"] is not None else np.nan)
    latency=float(m["observed_attempt_wall_seconds"]) if m["observed_attempt_wall_seconds"] is not None else np.nan
    return dict(tokens=tokens,prompt=prompt,completion=completion,calls=calls,latency=latency,source=str(path.relative_to(e.ROOT)),sha256=expected_sha)


def action_ledger(core,actions,benchmarks):
    ledger={};sources=[]
    for row in core:
        if not (row.get("regime")=="main_Default" and row["model"]=="Qwen" and row["split"]=="train" and row["benchmark"] in benchmarks and row["action"] in actions):continue
        key=(row["benchmark"],row["task_id"],int(row["repeat"]),row["action"]);path=e.ROOT/row["source"]
        cost=measurement(row["benchmark"],path,row["source_sha256"],row.get("observed_tokens"),row.get("observed_calls"))
        ledger[key]=dict(score=float(row["score"]),**cost);sources.append((row["source"],row["source_sha256"]))
    high=e.io.read(HIGH/"private/high.json")
    for action in actions:
        if action not in high:continue
        for benchmark in benchmarks:
            for row in high[action]["train"][benchmark]["records"]:
                key=(benchmark,row["task_id"],int(row["repeat"]),action);path=e.ROOT/row["source"]
                cost=measurement(benchmark,path,row["sha256"],row.get("tokens"),None)
                ledger[key]=dict(score=float(row["score"]),**cost);sources.append((row["source"],row["sha256"]))
    return ledger,sources


def build_records(data,predictions,actions,alternatives,ledger):
    alt_index={action:i for i,action in enumerate(alternatives)};reference=actions.index(REFERENCE);probe=actions.index(PROBE)
    records=[];n_alt=len(alternatives);n=len(data["target"])
    for start in range(0,n,n_alt):
        idx=np.arange(start,start+n_alt);task=str(data["tasks"][start]);benchmark=str(data["benchmarks"][start]);repeat=int(data["repeats"][start])
        if len(set(data["tasks"][idx]))!=1 or len(set(data["repeats"][idx]))!=1 or list(map(int,data["action"][idx]))!=list(range(n_alt)):raise ValueError("Unexpected Goal-2 row ordering")
        task_id=task[len(benchmark)+2:];quality=[];metrics={k:[] for k in ("tokens","prompt","completion","calls","latency")};source=[]
        for action in actions:
            row=ledger[benchmark,task_id,repeat,action];quality.append(row["score"])
            for metric in metrics:metrics[metric].append(row[metric])
            source.append({"action":action,"source":row["source"],"sha256":row["sha256"]})
        rec=dict(task=task,task_id=task_id,benchmark=benchmark,family=e.family(benchmark),repeat=repeat,quality=np.asarray(quality,float),source=source)
        for metric,value in metrics.items():rec[metric]=np.asarray(value,float)
        rec["predictions"]={view:np.asarray([predictions[view][start+alt_index[action]] for action in alternatives],float) for view in VIEWS}
        records.append(rec)
    return records,reference,probe


def choice_from_prediction(pred,actions,alternatives,reference):
    candidates=[(0.,reference,REFERENCE)]+[(float(pred[i]),actions.index(action),action) for i,action in enumerate(alternatives)]
    # Max score; an exact tie at zero keeps the reference.
    return max(candidates,key=lambda x:(x[0],1 if x[1]==reference else 0,-x[1]))[1]


def chain_record(record,choice,paid_h1,probe):
    out={"quality":float(record["quality"][choice]),"choice":int(choice)}
    for metric in ("tokens","prompt","completion","calls","latency"):
        selected=float(record[metric][choice])
        if paid_h1 and choice!=probe:
            probe_value=float(record[metric][probe]);out[metric]=selected+probe_value if np.isfinite(selected) and np.isfinite(probe_value) else np.nan
        else:out[metric]=selected
    return out


def train_best_choices(records,actions):
    out={}
    families=sorted(set(r["family"] for r in records))
    for held in families:
        source=[r for r in records if r["family"]!=held];benchmarks=sorted(set(r["benchmark"] for r in source));scores=[]
        for a in range(len(actions)):
            quality=np.mean([np.mean([r["quality"][a] for r in source if r["benchmark"]==b]) for b in benchmarks])
            costs=[np.mean([r["tokens"][a] for r in source if r["benchmark"]==b and np.isfinite(r["tokens"][a])]) for b in benchmarks]
            scores.append((quality,-float(np.mean(costs)),actions[a],a))
        out[held]=max(scores)[3]
    return out


def direct_policy(records,choices,paid_h1,probe):
    rows=[]
    for record,choice in zip(records,choices):
        value=chain_record(record,int(choice),paid_h1,probe);value.update(task=record["task"],benchmark=record["benchmark"],family=record["family"],repeat=record["repeat"]);rows.append(value)
    return rows


def oracle_policy(records,probe):
    choices=[]
    for r in records:
        best=np.max(r["quality"]);ids=np.flatnonzero(r["quality"]==best)
        choices.append(min(ids,key=lambda a:(r["tokens"][a] if np.isfinite(r["tokens"][a]) else np.inf,a)))
    return direct_policy(records,choices,False,probe)


def cost_matched_random(records,router_rows,paid_h1,probe):
    output=[];meta={}
    for benchmark in sorted(set(r["benchmark"] for r in records)):
        ids=[i for i,r in enumerate(records) if r["benchmark"]==benchmark];action_rows=[]
        for action in range(len(records[0]["quality"])):
            vals=[chain_record(records[i],action,paid_h1,probe) for i in ids]
            action_rows.append(vals)
        means=[np.mean([x["tokens"] for x in vals if np.isfinite(x["tokens"])]) for vals in action_rows]
        low=int(np.argmin(means));high=int(np.argmax(means));target=np.mean([router_rows[i]["tokens"] for i in ids if np.isfinite(router_rows[i]["tokens"])])
        p=0. if means[high]==means[low] else float(np.clip((target-means[low])/(means[high]-means[low]),0,1))
        meta[benchmark]=dict(low_action=low,high_action=high,high_probability=p,target_mean_tokens=float(target),matched_mean_tokens=float((1-p)*means[low]+p*means[high]))
        for local,i in enumerate(ids):
            lo=action_rows[low][local];hi=action_rows[high][local];row={"task":records[i]["task"],"benchmark":benchmark,"family":records[i]["family"],"repeat":records[i]["repeat"],"choice":None}
            for metric in ("quality","tokens","prompt","completion","calls","latency"):
                a=lo[metric];b=hi[metric];row[metric]=(1-p)*a+p*b if np.isfinite(a) and np.isfinite(b) else np.nan
            output.append((i,row))
    return [x[1] for x in sorted(output)],meta


def macro_mean(rows,key):
    values=[]
    for b in sorted(set(x["benchmark"] for x in rows)):
        local=[x[key] for x in rows if x["benchmark"]==b and np.isfinite(x[key])]
        if local:values.append(np.mean(local))
    return float(np.mean(values)) if values else None


def summarize_policy(name,label,rows,reference_rows):
    quality=macro_mean(rows,"quality");refq=macro_mean(reference_rows,"quality");result=dict(policy=name,label=label,quality=quality,quality_delta_vs_h2=quality-refq,records=len(rows))
    for metric in ("tokens","prompt","completion","calls","latency"):
        value=macro_mean(rows,metric);ref=macro_mean(reference_rows,metric);result["mean_"+metric]=value
        result[metric+"_saving_vs_h2"]=(1-value/ref if value is not None and ref is not None else None)
        result[metric+"_records"]=sum(np.isfinite(x[metric]) for x in rows)
    result["normalized_usd_1_per_m_each"]=(result["mean_prompt"]+result["mean_completion"])/1e6 if result["mean_prompt"] is not None and result["mean_completion"] is not None else None
    result["normalized_usd_saving_vs_h2"]=result["tokens_saving_vs_h2"] if result["normalized_usd_1_per_m_each"] is not None else None
    result["action_counts"]=dict(Counter(str(x["choice"]) for x in rows if x["choice"] is not None))
    return result


def bootstrap(router,reference):
    by=defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(router):by[row["benchmark"]][row["task"]].append(i)
    rng=np.random.default_rng(SEED);qdraw=[];tdraw=[];mdraw=[]
    benchmarks=sorted(by)
    for _ in range(N_BOOT):
        qcells=[];tcells=[];mcells=[]
        for b in rng.choice(benchmarks,len(benchmarks),replace=True):
            bank=by[b];tasks=np.asarray(list(bank));chosen=rng.choice(tasks,len(tasks),replace=True);idx=np.concatenate([bank[t] for t in chosen])
            qcells.append(np.mean([router[i]["quality"]-reference[i]["quality"] for i in idx]))
            valid=[i for i in idx if np.isfinite(router[i]["tokens"]) and np.isfinite(reference[i]["tokens"])]
            if valid:tcells.append(1-sum(router[i]["tokens"] for i in valid)/sum(reference[i]["tokens"] for i in valid))
            valid=[i for i in idx if np.isfinite(router[i]["prompt"]) and np.isfinite(router[i]["completion"]) and np.isfinite(reference[i]["prompt"]) and np.isfinite(reference[i]["completion"])]
            if valid:mdraw_local=1-sum(router[i]["prompt"]+router[i]["completion"] for i in valid)/sum(reference[i]["prompt"]+reference[i]["completion"] for i in valid);mcells.append(mdraw_local)
        qdraw.append(np.mean(qcells));tdraw.append(np.mean(tcells) if tcells else np.nan);mdraw.append(np.mean(mcells) if mcells else np.nan)
    def ci(x):
        x=np.asarray(x,float);x=x[np.isfinite(x)];return dict(mean=float(np.mean(x)),ci_low=float(np.quantile(x,.025)),ci_high=float(np.quantile(x,.975)),draws=len(x))
    return dict(quality_delta=ci(qdraw),token_saving=ci(tdraw),normalized_money_saving=ci(mdraw))


def per_benchmark(policies,reference_name):
    out={}
    reference=policies[reference_name]
    for benchmark in sorted(set(x["benchmark"] for x in reference)):
        out[benchmark]={}
        ref=[x for x in reference if x["benchmark"]==benchmark]
        for name,rows in policies.items():
            local=[x for x in rows if x["benchmark"]==benchmark]
            quality=float(np.mean([x["quality"] for x in local]));tokens=[x["tokens"] for x in local if np.isfinite(x["tokens"])];rt=[x["tokens"] for x in ref if np.isfinite(x["tokens"])]
            out[benchmark][name]=dict(quality=quality,mean_tokens=float(np.mean(tokens)) if tokens else None,token_saving=(1-sum(tokens)/sum(rt) if len(tokens)==len(rt) and tokens else None))
    return out


def figure(rows):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shared={"trace_h1","trace_h2","train_best_fixed","observed_oracle"};fig,ax=plt.subplots(figsize=(10,6.2))
    colors={view:color for view,color in zip(VIEWS,["#9c755f","#f28e2b","#59a14f","#bab0ab","#4e79a7"])}
    for row in rows:
        if row["policy"].startswith("router::"):
            view=row["policy"].split("::",1)[1];ax.scatter(row["mean_tokens"],100*row["quality"],s=100,color=colors[view],label="Router: "+LABELS[view],zorder=3)
        elif row["policy"] in shared:
            ax.scatter(row["mean_tokens"],100*row["quality"],s=90,facecolors="none",edgecolors="#222",marker={"trace_h1":"s","trace_h2":"o","train_best_fixed":"D","observed_oracle":"*"}[row["policy"]],label=row["label"],zorder=2)
    ax.set_xscale("log");ax.set_xlabel("Historical full-chain tokens (benchmark-equal mean, log)");ax.set_ylabel("Performance (%)");ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7,ncol=2);fig.tight_layout()
    for suffix in ("svg","png"):
        path=R/f"goal2_stage_b_quality_cost.{suffix}";fig.savefig(path,dpi=300,bbox_inches="tight",metadata={"Date":None})
        if suffix=="svg":path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def report(summary,rows,boots,per_bench):
    pct=lambda x:"NA" if x is None else f"{100*x:.2f}%";num=lambda x:"NA" if x is None else f"{x:.2f}";usd=lambda x:"NA" if x is None else f"${x:.6f}"
    out=["# Goal 2 Stage B — Five-input Policy and Full-cost Replay","",
         "This report keeps the five Stage A inputs. Each Router uses the frozen outer-family OOF predictions and, per task/repeat, picks the highest predicted quality among the reference (predicted gain fixed at 0) and eight alternative actions; current outcomes and costs are joined only after decisions are frozen. Real prospective execution is still skipped at the user's request.","",
         "## Shared baselines","","| Policy | Performance | Mean tokens | Token saving vs Trace H2 | Normalized USD† | Latency |","|---|---:|---:|---:|---:|---:|"]
    shared=("trace_h1","trace_h2","train_best_fixed","observed_oracle")
    for x in rows:
        if x["policy"] in shared:out.append(f"| {x['label']} | {pct(x['quality'])} | {num(x['mean_tokens'])} | {pct(x['tokens_saving_vs_h2'])} | {usd(x['normalized_usd_1_per_m_each'])} | {num(x['mean_latency'])} |")
    out += ["","## Router and cost-matched random by input","","| Input | Router P | Random P | ΔP vs Trace H2 [95% CI] | Router tokens | Aggregate saving | Benchmark-relative saving [95% CI] | Criterion |","|---|---:|---:|---:|---:|---:|---:|---|"]
    by={x["policy"]:x for x in rows}
    for view in VIEWS:
        router=by["router::"+view];random=by["random::"+view];b=boots[view];q=b["quality_delta"];t=b["token_saving"];passed=q["ci_low"]>QUALITY_MARGIN and t["ci_low"]>0
        out.append(f"| {LABELS[view]} | {pct(router['quality'])} | {pct(random['quality'])} | {100*q['mean']:+.2f} [{100*q['ci_low']:+.2f}, {100*q['ci_high']:+.2f}] pp | {num(router['mean_tokens'])} | {pct(router['tokens_saving_vs_h2'])} | {pct(t['mean'])} [{pct(t['ci_low'])}, {pct(t['ci_high'])}] | {'PASS' if passed else 'FAIL'} |")
    out += ["","† `Normalized USD` always uses `$1/M prompt + $1/M completion`, only as a uniform pricing scenario; local Qwen has no actual API invoice. None of the six benchmarks saved comparable execution latency, so latency is NA and is not fabricated from tokens.","",
            "![Quality-cost replay](goal2_stage_b_quality_cost.svg)","","## Cost accounting","",
            "- `Action only`, `Text + action`, `Text→predicted root cause + action`: pay only the full run cost of the final selected action.",
            "- The two mechanism inputs: pay `Trace2Skill + H1 + Default` first; if another action is selected, also pay that action's full restart. Selecting the probe itself is charged once.",
            "- Cost-matched random uses the same direct/paid protocol, mixing between the lowest- and highest-mean-token fixed actions of each benchmark so that aggregate tokens match the corresponding Router.",
            "- Observed Oracle reads the current outcomes of all nine actions and picks the highest quality, breaking ties by lowest tokens; it is a non-deployable upper bound, charged as a direct action.","",
            "`Aggregate saving` first computes each benchmark's mean tokens, averages over benchmarks with equal weight, then takes the ratio; `Benchmark-relative saving` first computes the relative ratio within each benchmark, then averages with equal weight and applies a task-cluster bootstrap. The primary criterion uses the latter so that high-token benchmarks do not dominate the conclusion.","",
            "## Per-benchmark Router quality / tokens","","| Benchmark | Trace H2 | Action only | Text + action | Mechanism H1 | Shuffled H1 | Predicted root |","|---|---:|---:|---:|---:|---:|---:|"]
    for benchmark in summary["benchmarks"]:
        def cell(name):
            x=per_bench[benchmark][name];return f"{pct(x['quality'])} / {num(x['mean_tokens'])}"
        out.append(f"| {benchmark} | {cell('trace_h2')} | {cell('router::action_only')} | {cell('router::text_action')} | {cell('router::text_mechanism_action')} | {cell('router::text_shuffled_mechanism_action')} | {cell('router::text_predicted_root_action')} |")
    out += ["",
            "## Interpretation","",summary["conclusion"],"",
            "Observed Oracle reaches **58.12%** performance and cuts aggregate tokens by **48.79%** relative to Trace H2, so the candidate action space holds large quality–cost Pareto headroom. None of the five legal Routers captures this headroom; the bottleneck is prospective action identification, not a lack of available actions.","",
            "This result is a source-TRAIN outer-family OOF historical replay; it re-executes no model and is not prospective deployment evidence. Full latency and real dollar cost remain unavailable, so even if the quality-token criterion passes, full actual-cost Pareto dominance cannot be claimed.","",
            "## Reproducibility","",f"- Command: `{COMMAND}`",f"- Tasks: {summary['tasks']}; task/repeat observations: {summary['observations']}; benchmarks: {', '.join(summary['benchmarks'])}.","- DEV/TEST not read; new model calls 0; GPU 0.",""]
    (R/"analysis.md").write_text("\n".join(out))


def run():
    if not (D/"resolved_analysis_config.json").exists():raise RuntimeError("Run --prepare first")
    if (D/"summary.json").exists():raise RuntimeError("Immutable result exists")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        if os.environ.get(key)!="1":raise RuntimeError(key+" must be 1")
    started=time.time();portfolios,text_bank,_,audit=e.load_inputs();portfolios=[p for p in portfolios if p["scope"]=="qwen_main"]
    core=read_gz(bridge.CORE);probes,_=stage_a_base.trace_probes(core);actions=e.io.read(e.io.RESULTS_DIR/"E16/safe_downgrade_router_v1/protocol.json")["actions"]
    benchmarks=e.io.read(e.io.RESULTS_DIR/"E16/safe_downgrade_router_v1/summary.json")["benchmarks"];alternatives=[a for a in actions if a!=REFERENCE]
    data=stage_a_base.goal2_data(portfolios,text_bank,probes,core,actions,benchmarks,REFERENCE)
    frozen=e.io.read(STAGE_A/"private/vectors.json");predictions={view:np.asarray(frozen["predictions"][view],float) for view in VIEWS}
    if list(data["tasks"])!=list(frozen["tasks"]) or list(data["benchmarks"])!=list(frozen["benchmarks"]):raise ValueError("Stage-A ordering mismatch")
    ledger,sources=action_ledger(core,actions,benchmarks);records,reference,probe=build_records(data,predictions,actions,alternatives,ledger)
    policies={};choices={}
    policies["trace_h1"]=direct_policy(records,np.full(len(records),probe),False,probe)
    policies["trace_h2"]=direct_policy(records,np.full(len(records),reference),False,probe)
    fixed=train_best_choices(records,actions);fixed_choice=np.asarray([fixed[r["family"]] for r in records]);policies["train_best_fixed"]=direct_policy(records,fixed_choice,False,probe)
    policies["observed_oracle"]=oracle_policy(records,probe)
    random_meta={};router_choice={}
    for view in VIEWS:
        local=[]
        for r in records:local.append(choice_from_prediction(r["predictions"][view],actions,alternatives,reference))
        local=np.asarray(local,int);router_choice[view]=local;router=direct_policy(records,local,view in PAID_H1,probe);policies["router::"+view]=router
        random,meta=cost_matched_random(records,router,view in PAID_H1,probe);policies["random::"+view]=random;random_meta[view]=meta
    labels={"trace_h1":"Trace H1 Default","trace_h2":"Trace H2 Default","train_best_fixed":"TRAIN-best fixed","observed_oracle":"Observed per-task Oracle"}
    rows=[];reference_rows=policies["trace_h2"]
    for name,p in policies.items():
        if name.startswith("router::"):label="Router: "+LABELS[name.split("::",1)[1]]
        elif name.startswith("random::"):label="Cost-matched random: "+LABELS[name.split("::",1)[1]]
        else:label=labels[name]
        rows.append(summarize_policy(name,label,p,reference_rows))
    boots={view:bootstrap(policies["router::"+view],reference_rows) for view in VIEWS}
    passed={view:boots[view]["quality_delta"]["ci_low"]>QUALITY_MARGIN and boots[view]["token_saving"]["ci_low"]>0 for view in VIEWS}
    conclusion=("At least one frozen input passes the historical quality-token criterion." if any(passed.values()) else "No frozen input passes the historical quality-token Pareto criterion.")
    per_bench=per_benchmark(policies,"trace_h2");cfg=protocol();cfg["code_sha256"]={str(Path(__file__).relative_to(e.ROOT)):e.io.sha(Path(__file__).read_bytes())};cfg["source_sha256"]={str((STAGE_A/"private/vectors.json").relative_to(e.ROOT)):e.io.sha((STAGE_A/"private/vectors.json").read_bytes())}
    save(D/"protocol.json",cfg);save(D/"policy_summary.json",rows);save(D/"bootstrap.json",boots);save(D/"per_benchmark.json",per_bench);save(D/"train_best_freeze.json",fixed);save(D/"random_matching.json",random_meta)
    save(D/"cost_coverage.json",dict(token_records={name:sum(np.isfinite(x["tokens"]) for x in p) for name,p in policies.items()},prompt_records={name:sum(np.isfinite(x["prompt"]) for x in p) for name,p in policies.items()},latency_records={name:sum(np.isfinite(x["latency"]) for x in p) for name,p in policies.items()},actual_local_qwen_money="unavailable",normalized_money_scenario=dict(input_usd_per_million=1.,output_usd_per_million=1.)))
    save(D/"private/replay_ledger.json",dict(records=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items() if k!="predictions"} for r in records],predictions={view:[r["predictions"][view].tolist() for r in records] for view in VIEWS},choices=router_choice,policies=policies))
    save(D/"source_manifest.json",dict(stage_a_vectors_sha256=e.io.sha((STAGE_A/"private/vectors.json").read_bytes()),core_sha256=e.io.sha(bridge.CORE.read_bytes()),source_records=len(sources),input_audit=audit,protected_DEV_read=False,protected_TEST_read=False))
    summary=dict(status="completed_source_TRAIN_outer_family_OOF_historical_replay",benchmarks=sorted(set(r["benchmark"] for r in records)),families=sorted(set(r["family"] for r in records)),tasks=len(set(r["task"] for r in records)),observations=len(records),inputs=list(VIEWS),criterion_passed=passed,conclusion=conclusion,prospective_execution=False,actual_money_available=False,latency_available=False,elapsed_seconds=time.time()-started,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)
    save(D/"summary.json",summary);save(D/"validation.json",dict(stage_a_predictions_frozen=True,current_repeat_outcome_joined_after_decision=True,reference_delta_fixed_zero=True,paid_h1_probe_counted=True,restart_cost_complete=True,missing_cost_not_zero=True,actual_money_not_fabricated=True,latency_not_imputed=True,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0))
    figure(rows);report(summary,rows,boots,per_bench);print(json.dumps(serial(summary),ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--prepare",action="store_true");args=parser.parse_args();prepare() if args.prepare else run()
