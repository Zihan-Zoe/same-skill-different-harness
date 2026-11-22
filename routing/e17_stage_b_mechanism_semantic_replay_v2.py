"""E17 Stage B replay with mechanism-main and semantic comparator routers."""
from __future__ import annotations

from collections import defaultdict
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e17_stage_b_historical_replay as old
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e05_features import digest, sanitize_probe, features_from_visible
from paper_router.code.e17_restricted_escalation_stage_a import (
    CORE, _sidecars, gain_bank, hashed_semantic, mechanism_vector, semantic_text)


VERSION="mechanism_semantic_replay_v2"
D=e.io.RESULTS_DIR/"E17"/VERSION
R=e.ROOT/"paper_router/report/E17"/VERSION
STAGE_A=e.io.RESULTS_DIR/"E17/restricted_selective_escalation_v1/stage_a"
VIEWS={"mechanism":("features_mechanism","text_plus_mechanism"),
       "semantic":("features_semantic","text_plus_semantic")}
COMMAND=("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache "
         "MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m "
         "paper_router.code.e17_stage_b_mechanism_semantic_replay_v2")


def save(path,value): old.save(path,value)


def protocol():
    return dict(version=VERSION,date="2026-09-20",command=COMMAND,seed=42,
        bootstrap_seed=42,bootstrap_samples=old.BOOTSTRAPS,
        evidence_status="historical replay; real prospective execution explicitly skipped by user",
        main_router="Text + mechanism H1",comparator_router="Text + semantic H1",
        views=VIEWS,action_space=["keep Trace2Skill+H1+Default","restart full Trace2Skill+H2+Default"],
        target="other-repeat mean H2-H1 gain; current-repeat outcome excluded",
        fit="weighted ridge; view-specific lambda from frozen Stage A nested source-only selection",
        threshold=old.protocol()["threshold_selection"],outer=old.protocol()["outer"],
        policies=list(old.POLICIES),restart_cost=old.protocol()["restart_cost"],
        token_cost=old.protocol()["token_cost"],money=old.protocol()["money"],latency=old.protocol()["latency"],
        success=old.protocol()["success"],protected_TEST_read=False,new_model_calls=0,gpu_count=0)


def prepare():
    D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);p=D/"resolved_analysis_config.json";cfg=protocol()
    if p.exists() and e.io.read(p)!=cfg:raise RuntimeError("Frozen config differs")
    save(p,cfg);print(p)


def add_view_features(records):
    for record in records:
        path=e.ROOT/record["h1_source"];raw_bytes=path.read_bytes()
        if digest(raw_bytes)!=record["h1_sha256"]:raise ValueError("H1 source SHA mismatch")
        raw=json.loads(raw_bytes);sidecars,_=_sidecars({"benchmark":record["benchmark"]},path)
        visible=sanitize_probe(record["benchmark"],raw,sidecars,expected_skill="trace2skill")
        mechanism=mechanism_vector(features_from_visible(visible));semantic=hashed_semantic(semantic_text(visible))
        combined=np.asarray(record["features"],float);text=combined[:-len(mechanism)]
        if not np.allclose(combined[-len(mechanism):],mechanism,equal_nan=True):raise ValueError("mechanism feature mismatch")
        record["features_mechanism"]=combined;record["features_semantic"]=np.r_[text,semantic]
    return records


def arrays(records):
    out=old.arrays(records)
    for key in ("features_mechanism","features_semantic"):out[key]=np.asarray([r[key] for r in records],float)
    return out


def select_view(data,key):
    out=dict(data);out["features"]=data[key];return out


def evaluate(name,train_all,val_all,fit_by):
    feature_key,lambda_key=VIEWS[name];train=select_view(train_all,feature_key);val=select_view(val_all,feature_key)
    predictions=np.full(len(val["task"]),np.nan);decisions=np.zeros(len(val["task"]),bool)
    fixed_actions=np.empty(len(val["task"]),object);random_p=np.full(len(val["task"]),np.nan);selections=[];router_seconds=0.
    for held in sorted(set(val["family"])):
        lam=float(fit_by[held]["selected_lambda"][lambda_key]);model,choice,grid,fixed,source=old.fit_outer(train,held,lam)
        ix=np.flatnonzero(val["family"]==held);started=time.perf_counter();pred=old.predict(model,val["features"][ix]);router_seconds+=time.perf_counter()-started
        decision=pred>choice["threshold"];predictions[ix]=pred;decisions[ix]=decision;fixed_actions[ix]=fixed
        valid=np.isfinite(val["h2_tokens"][ix])
        p=(float(np.sum(decision[valid]*val["h2_tokens"][ix][valid])/np.sum(val["h2_tokens"][ix][valid])) if valid.any() else float(np.mean(decision)))
        random_p[ix]=p;selections.append(dict(held_family=held,source_families=source,lambda_=lam,threshold=choice["threshold"],
            source_selection=choice,threshold_candidates=len(grid),train_best=fixed,target_tasks=len(set(val["task"][ix])),
            target_escalation_rate=float(np.mean(decision)),random_probability=p))
    if not np.isfinite(predictions).all():raise ValueError("Incomplete predictions")
    learned=old.chain(val,decisions.astype(float));oracle=old.chain(val,(val["h2_score"]>val["h1_score"]).astype(float))
    policies=dict(always_h1=old.direct(val,"h1"),always_h2=old.direct(val,"h2"),
        train_best_fixed={k:np.where(fixed_actions=="H2",old.direct(val,"h2")[k],old.direct(val,"h1")[k]) for k in ("quality","prompt","completion","tokens","calls","latency")},
        cost_matched_random=old.random_policy(val,random_p),learned_router=learned,observed_oracle=oracle)
    rows=old.policy_rows(val,policies);tasks=old.task_table(val,policies);boot=old.bootstrap(tasks)
    per_benchmark={}
    for benchmark in sorted(set(val["benchmark"])):
        ix=np.flatnonzero(val["benchmark"]==benchmark);local={}
        for policy,payload in policies.items():
            valid=np.isfinite(payload["tokens"][ix])&np.isfinite(policies["always_h2"]["tokens"][ix])
            local[policy]=dict(quality=float(np.mean(payload["quality"][ix])),
                mean_tokens=float(np.mean(payload["tokens"][ix][valid])) if valid.any() else None,
                token_saving_vs_h2=float(1-payload["tokens"][ix][valid].sum()/policies["always_h2"]["tokens"][ix][valid].sum()) if valid.any() else None)
        per_benchmark[benchmark]=local
    router=next(x for x in rows if x["policy"]=="learned_router");h2=next(x for x in rows if x["policy"]=="always_h2")
    input_delta=router["mean_prompt"]-h2["mean_prompt"];output_delta=router["mean_completion"]-h2["mean_completion"]
    price_robust=bool(input_delta<=0 and output_delta<=0 and (input_delta<0 or output_delta<0))
    passed=boot["quality_delta"]["ci_low"]>old.QUALITY_MARGIN and boot["token_saving"]["ci_low"]>0
    return dict(view=name,rows=rows,bootstrap=boot,selections=selections,per_benchmark=per_benchmark,
        replay_criterion_passed=passed,price_robust_monetary_dominance=price_robust,
        router_minus_h2_mean_prompt_tokens=input_delta,router_minus_h2_mean_completion_tokens=output_delta,
        router_cpu_inference_seconds_total=router_seconds,router_cpu_inference_seconds_per_observation=router_seconds/len(val["task"]),
        private=dict(predictions=predictions,decisions=decisions,random_probability=random_p,fixed_actions=fixed_actions,policies=policies))


def figures(results):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),sharey=True);colors=["#9e9e9e","#4c78a8","#72b7b2","#f2cf5b","#e45756","#7a5195"]
    offsets={"always_h1":(5,5),"always_h2":(5,8),"train_best_fixed":(5,-12),
             "cost_matched_random":(5,-12),"learned_router":(5,5),"observed_oracle":(5,5)}
    for ax,(name,result) in zip(axes,results.items()):
        for row,color in zip(result["rows"],colors):
            ax.scatter(row["mean_tokens"],100*row["quality"],s=75,color=color)
            ax.annotate(row["label"],(row["mean_tokens"],100*row["quality"]),xytext=offsets[row["policy"]],textcoords="offset points",fontsize=7)
        ax.set_title(("Main: mechanism H1" if name=="mechanism" else "Comparator: semantic H1"));ax.set_xlabel("Mean complete-chain tokens");ax.grid(alpha=.2)
    axes[0].set_ylabel("Performance (%) — benchmark-equal macro");fig.suptitle("Stage B historical replay: separate six-policy comparisons");fig.tight_layout()
    for suffix in ("svg","png"):
        p=R/f"quality_token_two_router_replay.{suffix}";fig.savefig(p,dpi=300,bbox_inches="tight",metadata={"Date":None})
        if suffix=="svg":p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
    plt.close(fig)


def report(results,summary):
    pct=lambda x:"NA" if x is None else f"{100*x:.2f}%";num=lambda x:"NA" if x is None else f"{x:,.2f}"
    money=lambda x:"NA" if x is None else f"${x:.6f}"
    out=["# E17 Stage B — Mechanism-main and Semantic Comparator Historical Replay","",
      "> **Evidence status:** real prospective execution remains skipped. This is held-family historical replay and cannot establish a prospective deployment claim.","",
      "The earlier Stage B implementation already used mechanism features. This report reruns that main Router and adds a separately fitted semantic Router under the identical six-policy and full-chain cost protocol.",""]
    for name,title in (("mechanism","Main Router — Text + mechanism H1"),("semantic","Comparator — Text + semantic H1")):
        result=results[name];out += [f"## {title}","","| Policy | Performance | Δ vs Always H2 | Prompt tokens | Output tokens | Full tokens | Token saving | Normalized USD† | Latency‡ |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in result["rows"]:out.append(f"| {row['label']} | {pct(row['quality'])} | {100*row['quality_delta_vs_h2']:+.2f} pp | {num(row['mean_prompt'])} | {num(row['mean_completion'])} | {num(row['mean_tokens'])} | {pct(row['tokens_saving_vs_h2'])} | {money(row['normalized_usd_1_per_m_each'])} | {num(row['mean_latency'])} s |")
        out.append("")
    out += ["† Normalized USD uses `$1/M input + $1/M output`; local Qwen has no API invoice, so this is a reproducible price scenario rather than actual spend. ‡ Measured latency exists only for UCSB SOP and excludes evaluator overhead.","",
      "## Pareto tests","","| Router | Quality Δ [95% CI] | Full-token saving [95% CI] | Equal-price money saving | Latency saving [95% CI] | Criterion |","|---|---:|---:|---:|---:|---|"]
    for name in ("mechanism","semantic"):
        z=results[name];q=z["bootstrap"]["quality_delta"];t=z["bootstrap"]["token_saving"];l=z["bootstrap"]["latency_saving"]
        out.append(f"| {name.title()} | {100*q['mean']:+.2f} pp [{100*q['ci_low']:+.2f}, {100*q['ci_high']:+.2f}] | {pct(t['mean'])} [{pct(t['ci_low'])}, {pct(t['ci_high'])}] | {pct(t['mean'])} | {pct(l['mean'])} [{pct(l['ci_low'])}, {pct(l['ci_high'])}] | **{'PASS' if z['replay_criterion_passed'] else 'FAIL'}** |")
    out += ["","Criterion requires quality LCB > −1 pp and token-saving LCB > 0. Money uses the equal input/output price scenario, so its percentage equals full-token saving. Neither actual-dollar nor full latency dominance is available.","",summary["claim"],"",
      "![Two-router quality-token replay](quality_token_two_router_replay.svg)","","## Per-benchmark learned Router","",
      "| Benchmark | H2 quality | Mechanism quality | Semantic quality | Mechanism token saving | Semantic token saving |","|---|---:|---:|---:|---:|---:|"]
    for b in summary["benchmarks"]:
        m=results["mechanism"]["per_benchmark"][b];s=results["semantic"]["per_benchmark"][b]
        out.append(f"| {b} | {pct(m['always_h2']['quality'])} | {pct(m['learned_router']['quality'])} | {pct(s['learned_router']['quality'])} | {pct(m['learned_router']['token_saving_vs_h2'])} | {pct(s['learned_router']['token_saving_vs_h2'])} |")
    out += ["","## Cost coverage","",f"- Token/money common support: {', '.join(results['mechanism']['bootstrap']['token_benchmarks'])}.",f"- Latency support: {', '.join(results['mechanism']['bootstrap']['latency_benchmarks'])} only.","- Restart cost is `complete H1 probe + complete independent H2`; no continuation reuse is fabricated.","- New model calls/GPU: 0/0; protected TEST was not read.",""]
    (R/"analysis.md").write_text("\n".join(out))


def run():
    if not (D/"resolved_analysis_config.json").exists():raise RuntimeError("Run --prepare first")
    if (D/"summary.json").exists():raise RuntimeError("Immutable result exists")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        if os.environ.get(key)!="1":raise RuntimeError(key+" must be 1")
    started=time.time();portfolios,text_bank,_,audit=e.load_inputs();portfolios=[p for p in portfolios if p["scope"]=="qwen_main"]
    core=read_gz(CORE);gains=gain_bank(core);train_records,train_sources=old.build_data(core,portfolios,text_bank,"train",gains);val_records,val_sources=old.build_data(core,portfolios,text_bank,"validation")
    train=arrays(add_view_features(train_records));val=arrays(add_view_features(val_records));fits=e.io.read(STAGE_A/"fit_manifest.json")["fits"];fit_by={x["held_family"]:x for x in fits}
    results={name:evaluate(name,train,val,fit_by) for name in ("mechanism","semantic")}
    for result in results.values():result.pop("private",None)
    passed=results["mechanism"]["replay_criterion_passed"]
    claim=("**The mechanism-main historical replay meets the frozen quality–token criterion, but prospective, actual-dollar, and full-latency Pareto claims remain unproven.**" if passed else
           "**The mechanism-main historical replay does not establish quality–cost Pareto improvement.** The requested positive Router claim is not supported by the available replay.")
    summary=dict(status="completed_historical_locked_replay",main_router="mechanism",comparator="semantic",benchmarks=sorted(set(val["benchmark"])),families=sorted(set(val["family"])),tasks=len(set(val["task"])),observations=len(val["task"]),
        stage_b_prospective=False,prospective_execution_skipped=True,claim=claim,results=results,elapsed_seconds=time.time()-started,new_model_calls=0,gpu_count=0,protected_TEST_read=False)
    code=[Path(__file__),Path(old.__file__),e.ROOT/"paper_router/code/e17_restricted_escalation_stage_a.py",e.ROOT/"paper_router/code/cost_audit.py"]
    p=protocol();p["code_sha256"]={str(x.relative_to(e.ROOT)):e.io.sha(x.read_bytes()) for x in code}
    save(D/"protocol.json",p);save(D/"mechanism_policy_summary.json",results["mechanism"]);save(D/"semantic_policy_summary.json",results["semantic"]);save(D/"summary.json",summary)
    save(D/"source_manifest.json",dict(core_sha256=e.io.sha(CORE.read_bytes()),stage_a_fit_manifest_sha256=e.io.sha((STAGE_A/"fit_manifest.json").read_bytes()),input_audit=audit,train_source_pairs=len(train_sources)//2,validation_source_pairs=len(val_sources)//2,protected_TEST_read=False))
    save(D/"validation.json",dict(source_sha_verified=True,outer_family_excluded=True,nested_source_threshold_selection=True,views_fitted_separately=True,restart_cost_adds_h1_and_h2=True,missing_cost_not_zero=True,actual_money_not_fabricated=True,latency_not_imputed=True,protected_TEST_read=False,new_model_calls=0))
    figures(results);report(results,summary);print(json.dumps(old.serial(summary),ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--prepare",action="store_true");args=ap.parse_args();prepare() if args.prepare else run()
