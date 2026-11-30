"""Standalone Goal 2 Stage A signal gate from frozen nested-LOFO predictions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e17_dual_goal_stage_a_v2 import ranked_metrics


VERSION="goal2_stage_a_v1"
D=e.io.RESULTS_DIR/"E18"/VERSION
R=e.ROOT/"paper_router/report/E18"/VERSION
SOURCE=e.io.RESULTS_DIR/"E17/dual_goal_stage_a_v2"
ORDER=("action_only","text_action","text_mechanism_action","text_shuffled_mechanism_action")
LABELS={"action_only":"Action only","text_action":"Text + action",
        "text_mechanism_action":"Text + mechanism H1 + action",
        "text_shuffled_mechanism_action":"Text + shuffled mechanism H1 + action"}
N_BOOT=2000
SEED=42
COMMAND=("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache "
         "MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e18_goal2_stage_a_v1")


def save(path,value):e.io.save(path,value)


def protocol():
    return dict(version=VERSION,date="2026-09-20",command=COMMAND,seed=SEED,bootstrap_samples=N_BOOT,
        question="Can task text rank actions that strictly outperform Trace2Skill+H2+Default?",
        primary="Text + action",reference="Qwen|H2|trace2skill|Default",
        target="For current repeat r, mean action-reference quality delta over the other two repeats; positive iff delta > 0",
        inputs=[LABELS[x] for x in ORDER],quality_model="per-action weighted ridge on continuous cross-fitted delta",
        outer="leave one benchmark family out",inner="leave one source family out for lambda selection",
        primary_gate=("paired hierarchical-bootstrap AUPRC(Text+action - Action-only) LCB95 > 0 and "
                      "marginal AUROC(Text+action) LCB95 > 0.5"),
        stage_a_cost="not used; complete token/money/latency comparison is retained for Stage B",
        source=str(SOURCE.relative_to(e.ROOT)),protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)


def prepare():
    D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);p=D/"resolved_analysis_config.json";cfg=protocol()
    if p.exists() and e.io.read(p)!=cfg:raise RuntimeError("Frozen config differs")
    save(p,cfg);print(p)


def bootstrap(vectors):
    tasks=np.asarray(vectors["tasks"]);bench=np.asarray(vectors["benchmarks"]);label=np.asarray(vectors["label"],bool)
    pred={k:np.asarray(vectors["predictions"][k],float) for k in ORDER};rng=np.random.default_rng(SEED)
    groups={b:{t:np.flatnonzero(tasks==t) for t in np.unique(tasks[bench==b])} for b in sorted(set(bench))}
    draws={k:np.full((N_BOOT,2),np.nan) for k in ORDER}
    for draw in range(N_BOOT):
        selected_b=rng.choice(list(groups),len(groups),replace=True);by={k:[] for k in ORDER}
        for b in selected_b:
            bank=groups[b];names=np.asarray(list(bank));chosen=rng.choice(names,len(names),replace=True);idx=np.concatenate([bank[t] for t in chosen])
            for k in ORDER:by[k].append(ranked_metrics(label[idx],pred[k][idx]))
        for k in ORDER:draws[k][draw]=np.nanmean(by[k],axis=0)
    contrast=draws["text_action"]-draws["action_only"]
    def ci(values):
        values=np.asarray(values,float);values=values[np.isfinite(values)]
        return dict(mean=float(np.mean(values)),ci_low=float(np.quantile(values,.025)),ci_high=float(np.quantile(values,.975)),draws=len(values))
    return draws,dict(auprc=ci(contrast[:,0]),auroc=ci(contrast[:,1]))


def figures(rows):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y=np.arange(len(rows));labels=[x["input"] for x in rows]
    for key,title in (("auprc","Goal 2 Stage A — AUPRC"),("auroc","Goal 2 Stage A — AUROC")):
        fig,ax=plt.subplots(figsize=(9.5,4.6));point=np.asarray([100*x[key] for x in rows]);lo=np.asarray([100*x[key+"_ci_low"] for x in rows]);hi=np.asarray([100*x[key+"_ci_high"] for x in rows])
        for p,l,h,yy in zip(point,lo,hi,y):ax.errorbar(p,yy,xerr=[[p-l],[h-p]],fmt="o",color="#f28e2b",ecolor="#f28e2b",capsize=4,elinewidth=2,markersize=7);ax.text(p+.35,yy,f"{p:.1f}",va="center",fontsize=8)
        baseline=50 if key=="auroc" else 100*rows[0]["positive_prevalence"];ax.axvline(baseline,color="#666",ls="--",lw=1,label="Random / prevalence baseline")
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel(key.upper()+" (%)");ax.set_title(title);ax.grid(axis="x",alpha=.2);ax.legend(frameon=False,fontsize=8);fig.tight_layout()
        for suffix in ("svg","png"):
            p=R/f"goal2_stage_a_{key}.{suffix}";fig.savefig(p,dpi=300,bbox_inches="tight",metadata={"Date":None})
            if suffix=="svg":p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
        plt.close(fig)


def report(rows,contrast,summary):
    pct=lambda x:f"{100*x:.2f}%"
    out=["# Goal 2 Stage A — Text-conditioned Action Signal Gate","",
      "Goal 2 is a k=0 Router: at deployment it reads only the task text and action description and runs no H1 probe first. Stage A tests only the performance signal; token, money, and latency are left to Stage B.","",
      "| Input | AUPRC [95% CI] | AUROC [95% CI] |","|---|---:|---:|"]
    for x in rows:out.append(f"| {x['input']} | {pct(x['auprc'])} [{pct(x['auprc_ci_low'])}, {pct(x['auprc_ci_high'])}] | {pct(x['auroc'])} [{pct(x['auroc_ci_low'])}, {pct(x['auroc_ci_high'])}] |")
    out += ["","![Goal 2 AUPRC](goal2_stage_a_auprc.svg)","","![Goal 2 AUROC](goal2_stage_a_auroc.svg)","",
      "## Frozen gate","",f"- `Text + action − Action only` AUPRC: **{100*contrast['auprc']['mean']:+.2f} pp**, 95% CI **[{100*contrast['auprc']['ci_low']:+.2f}, {100*contrast['auprc']['ci_high']:+.2f}] pp**.",
      f"- `Text + action` AUROC: **{pct(summary['primary']['auroc'])}**, 95% CI **[{pct(summary['primary']['auroc_ci_low'])}, {pct(summary['primary']['auroc_ci_high'])}]**.",
      f"- Stage A gate: **{'PASS' if summary['gate_passed'] else 'FAIL'}**.","",summary["conclusion"],"",
      "## Target","","$$\\Delta_{i,a}^{(-r)}=\\frac12\\sum_{r'\\ne r}[Y_{i,a,r'}-Y_{i,\\mathrm{Trace\ H2\ Default},r'}],\\qquad y_{i,a}^{(r)}=\\mathbf 1[\\Delta_{i,a}^{(-r)}>0].$$","",
      "The current repeat's outcome, grader, gold, and future trajectory never enter the input. Strict positive-gain prevalence is **5.05%**. This label is stricter than Stage B's −1 pp non-inferiority constraint.","",
      "## Stage B boundary","","Stage B still retains the full token/money/latency cost comparison, but under the frozen gate it is currently not unlocked. If the user asks to continue, it must be labeled an exploratory replay and must not be written up as a deployment result supported by Stage A.","",
      "- Source TRAIN nested leave-one-family-out; DEV/TEST not re-read.","- New model calls/GPU: 0/0.",""]
    (R/"analysis.md").write_text("\n".join(out))


def run():
    if not (D/"resolved_analysis_config.json").exists():raise RuntimeError("Run --prepare first")
    if (D/"summary.json").exists():raise RuntimeError("Immutable result exists")
    source=e.io.read(SOURCE/"goal2_performance_ci.json");vectors=e.io.read(SOURCE/"private/vectors.json")["goal2"]
    by={x["view"]:x for x in source["rows"]};rows=[by[k] for k in ORDER];_,contrast=bootstrap(vectors)
    primary=by["text_action"];gate=contrast["auprc"]["ci_low"]>0 and primary["auroc_ci_low"]>.5
    conclusion=("Stage A supports proceeding to a locked Stage B policy/cost evaluation." if gate else
      "`Text + action` does not outperform Action-only and its AUROC interval does not clear 0.5; Goal 2 lacks a validated cross-family performance signal.")
    summary=dict(status="completed_frozen_prediction_audit",inputs=[LABELS[k] for k in ORDER],primary=primary,paired_contrast=contrast,gate_passed=gate,conclusion=conclusion,
        positive_prevalence=primary["positive_prevalence"],tasks=primary["tasks"],observations=primary["observations"],protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)
    p=protocol();p["code_sha256"]={str(Path(__file__).relative_to(e.ROOT)):e.io.sha(Path(__file__).read_bytes())};p["source_sha256"]={str((SOURCE/name).relative_to(e.ROOT)):e.io.sha((SOURCE/name).read_bytes()) for name in ("goal2_performance_ci.json","private/vectors.json")}
    save(D/"protocol.json",p);save(D/"performance_ci.json",dict(rows=rows,bootstrap_samples=N_BOOT,seed=SEED));save(D/"paired_contrasts.json",contrast);save(D/"summary.json",summary)
    save(D/"validation.json",dict(frozen_predictions_reused=True,paired_task_cluster_bootstrap=True,benchmark_resampling=True,fixed_input_order=True,stage_a_cost_not_used=True,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0))
    figures(rows);report(rows,contrast,summary);print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--prepare",action="store_true");args=ap.parse_args();prepare() if args.prepare else run()
