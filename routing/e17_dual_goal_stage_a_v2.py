"""Eight-input Stage-A comparison for Goal 1 and Goal 2.

Goal 1 predicts cross-fitted H1->H2 gain. Goal 2 predicts whether a
non-reference action strictly outperforms Trace2Skill H2
Default. Both use source TRAIN only and nested leave-one-family-out fitting.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e17_stage_b_historical_replay as _stage_b_bridge
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e16_safe_downgrade_router_v1 import HIGH
from paper_router.code.e05_features import sanitize_probe, features_from_visible


VERSION = "dual_goal_stage_a_v2"
D = e.io.RESULTS_DIR / "E17" / VERSION
R = e.ROOT / "paper_router/report/E17" / VERSION
FROZEN_GOAL1 = e.io.RESULTS_DIR / "E17/restricted_selective_escalation_v1/stage_a"
LAMBDAS = (.1, 10., 1000.)
EPSILON = 0.0
SEED = 42
N_BOOT = 2000
GOAL1 = ("text_only", "h1_trajectory", "text_mechanism_h1", "text_shuffled_h1")
GOAL2 = ("action_only", "text_action", "text_mechanism_action", "text_shuffled_mechanism_action")
LABELS = {
    "text_only": "Text only",
    "h1_trajectory": "H1 trajectory",
    "text_mechanism_h1": "Text + mechanism H1",
    "text_shuffled_h1": "Text + shuffled H1",
    "action_only": "Action only",
    "text_action": "Text + action",
    "text_mechanism_action": "Text + mechanism H1 + action",
    "text_shuffled_mechanism_action": "Text + shuffled mechanism H1 + action",
}
COMMAND = ("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache "
           "MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m "
           "paper_router.code.e17_dual_goal_stage_a_v2")


def serial(value):
    if isinstance(value, np.ndarray): return serial(value.tolist())
    if isinstance(value, dict): return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serial(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)): return value.item()
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def save(path, value): e.io.save(path, serial(value))


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+(?:\.\d+)?|[^\s]", re.UNICODE)


def semantic_text(visible):
    parts=[]
    for value in visible.get("assistant_texts") or []:
        if isinstance(value,str):parts.append(value)
    for key in ("final_output","code"):
        value=visible.get(key)
        if isinstance(value,str):parts.append(value)
    for call in visible.get("tool_calls") or []:
        if isinstance(call,dict):
            parts.append("TOOL_"+str(call.get("name","unknown")))
            if call.get("error"):parts.append("TOOL_ERROR")
    if visible.get("protocol_rejection_count"):parts.append("PROTOCOL_REJECTION")
    if visible.get("explicit_length_finish_count"):parts.append("LENGTH_FINISH")
    return "\n".join(parts)


def hashed_semantic(text,dim=64):
    tokens=[x.lower() for x in TOKEN_RE.findall(text)];grams=tokens+[tokens[i]+"::"+tokens[i+1] for i in range(len(tokens)-1)]
    out=np.zeros(dim,float)
    for token in grams:
        raw=hashlib.sha256(token.encode("utf-8",errors="replace")).digest();j=int.from_bytes(raw[:4],"big")%dim
        out[j]+=1. if raw[4]&1 else -1.
    out=np.sign(out)*np.log1p(np.abs(out));norm=np.linalg.norm(out)
    return out/norm if norm else out


def trace_probes(rows):
    selected=[r for r in rows if r.get("regime")=="main_Default" and r["model"]=="Qwen" and r["harness"]=="H1"
              and r["skill"]=="trace2skill" and r["split"]=="train"]
    bank={};coverage=defaultdict(int);sources=[]
    for row in selected:
        key=row["benchmark"],row["task_id"],int(row["repeat"]);path=e.ROOT/row["source"];raw_bytes=path.read_bytes()
        if _stage_b_bridge.digest(raw_bytes)!=row["source_sha256"]:raise ValueError("H1 source SHA mismatch")
        raw=json.loads(raw_bytes);sidecars,provenance=_stage_b_bridge._sidecars(row,path)
        visible=sanitize_probe(row["benchmark"],raw,sidecars,expected_skill="trace2skill");feat=features_from_visible(visible)
        bank[key]=dict(semantic=hashed_semantic(semantic_text(visible)),mechanism=_stage_b_bridge.mechanism_vector(feat),
                       source=row["source"],source_sha256=row["source_sha256"],sidecars=provenance,canonical_group=row["canonical_group"])
        coverage[row["benchmark"]]+=1;sources.append((row["source"],row["source_sha256"],provenance))
    return bank,dict(records=len(bank),tasks=len({(b,t) for b,t,_ in bank}),coverage=dict(coverage))


def make_goal1_raw(portfolios,text_bank,probes,gains):
    parts=[]
    for portfolio in sorted(portfolios,key=lambda p:p["manifest"]["benchmark"]):
        b=portfolio["manifest"]["benchmark"];base=e.partition(portfolio,text_bank,"train");text=vectorize(base["texts"])
        local={k:[] for k in ("text","semantic","mechanism","target","tasks","groups","families","benchmarks","repeats")}
        for i,task in enumerate(base["tasks"]):
            for repeat in (1,2,3):
                p=probes[b,task,repeat];local["text"].append(text[i]);local["semantic"].append(p["semantic"]);local["mechanism"].append(p["mechanism"])
                local["target"].append(gains[b,task,repeat]);local["tasks"].append(b+"::"+task);local["groups"].append(base["groups"][i])
                local["families"].append(e.family(b));local["benchmarks"].append(b);local["repeats"].append(repeat)
        for k in ("text","semantic","mechanism","target","repeats"):local[k]=np.asarray(local[k])
        parts.append(local)
    out={}
    for k in parts[0]:out[k]=np.concatenate([p[k] for p in parts]) if isinstance(parts[0][k],np.ndarray) else sum((p[k] for p in parts),[])
    return out


def protocol():
    return dict(version=VERSION, date="2026-09-20", command=COMMAND, seed=SEED,
        bootstrap_seed=SEED, bootstrap_samples=N_BOOT, positive_gain_threshold_pp=0.0,
        inputs=[LABELS[x] for x in GOAL1 + GOAL2],
        goal1=dict(primary="Text + mechanism H1", target="other-repeat mean H2-H1 gain",
                   scope="Qwen source TRAIN; nine benchmarks; eight families"),
        goal2=dict(primary="Text + action", target="other-repeat action-reference delta > 0",
                   reference="Qwen|H2|trace2skill|Default",
                   scope="Qwen source TRAIN; E16 nine-action roster; six comparable benchmarks",
                   reference_rows_excluded=True),
        model="ridge regression on continuous cross-fitted performance delta; rank metrics use binary target",
        outer="leave one benchmark family out", inner="leave one remaining source family out for lambda selection",
        goal1_source="frozen E17 restricted_selective_escalation_v1 Stage A outputs",
        shuffle=("Goal 1 reuses its frozen within-benchmark/repeat semantic-trajectory derangement; "
                 "Goal 2 uses within-benchmark/repeat mechanism-feature derangement and reuses the fitted real-mechanism model"),
        metrics=["benchmark-equal AUPRC", "benchmark-equal AUROC"],
        protected_DEV_read=False, protected_TEST_read=False, new_model_calls=0, gpu_count=0)


def prepare():
    D.mkdir(parents=True, exist_ok=True); R.mkdir(parents=True, exist_ok=True)
    p = D / "resolved_analysis_config.json"; cfg = protocol()
    if p.exists() and e.io.read(p) != cfg: raise RuntimeError("Frozen config differs")
    save(p, cfg); print(p)


def subset(data, idx):
    idx = np.asarray(idx, int)
    n = len(data["target"])
    out = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == n:
            out[key] = value[idx]
        elif isinstance(value, list) and len(value) == n:
            out[key] = [value[i] for i in idx]
        else:
            out[key] = value
    return out


def ranked_metrics(label, score):
    label = np.asarray(label, bool); score = np.asarray(score, float)
    if not label.any() or label.all(): return np.nan, np.nan
    order = np.argsort(-score, kind="mergesort"); s = score[order]; y = label[order].astype(float)
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    group_pos = np.add.reduceat(y, starts); group_n = np.diff(np.r_[starts, len(y)])
    tp = np.cumsum(group_pos); fp = np.cumsum(group_n-group_pos)
    ap = float(np.sum((tp/(tp+fp))*group_pos)/group_pos.sum())
    pos = group_pos.sum(); neg = len(y)-pos; neg_group = group_n-group_pos
    lower_neg = np.cumsum(neg_group[::-1])[::-1]-neg_group
    auc = float(np.sum(group_pos*(lower_neg+.5*neg_group))/(pos*neg))
    return ap, auc


def macro_point(data, prediction):
    values=[]
    for benchmark in sorted(set(data["benchmarks"])):
        ix=np.flatnonzero(np.asarray(data["benchmarks"])==benchmark)
        values.append(ranked_metrics(np.asarray(data["label"])[ix], prediction[ix]))
    arr=np.asarray(values,float)
    return np.nanmean(arr,axis=0)


def shuffled_mechanism(data, seed=SEED):
    out=np.empty_like(data["mechanism"]); rng=np.random.default_rng(seed)
    b=np.asarray(data["benchmarks"]); r=np.asarray(data["repeats"]); tasks=np.asarray(data["tasks"])
    for benchmark in sorted(set(b)):
        for repeat in (1,2,3):
            ix=np.flatnonzero((b==benchmark)&(r==repeat)); unique=np.unique(tasks[ix]); order=rng.permutation(unique)
            source=np.roll(order,1) if len(order)>1 else order; mapping=dict(zip(order,source))
            first={task:np.flatnonzero((tasks==task)&(r==repeat))[0] for task in unique}
            for j in ix: out[j]=data["mechanism"][first[mapping[tasks[j]]]]
    return out


def g1_features(data, view, shuffled=None):
    if view=="text_only": return data["text"]
    if view=="h1_trajectory": return data["semantic"]
    mechanism=data["mechanism"] if shuffled is None else shuffled
    return np.column_stack((data["text"],mechanism))


def tune_g1(data, source_families, view):
    fam=np.asarray(data["families"]); scores={lam:[] for lam in LAMBDAS}
    for held in source_families:
        tr=np.flatnonzero(np.isin(fam,source_families)&(fam!=held)); va=np.flatnonzero(fam==held)
        for lam in LAMBDAS:
            model=_stage_b_bridge.fit_ridge(g1_features(data,view)[tr],data["target"][tr],np.ones(len(tr))/3,lam)
            pred=_stage_b_bridge.predict(model,g1_features(data,view)[va])
            for b in sorted(set(np.asarray(data["benchmarks"])[va])):
                z=va[np.asarray(data["benchmarks"])[va]==b]; ap,_=ranked_metrics(data["label"][z],pred[np.isin(va,z)])
                if np.isfinite(ap): scores[lam].append(ap)
    return max(LAMBDAS,key=lambda lam:(np.mean(scores[lam]),lam))


def goal1_data(portfolios, text_bank, probes, gains):
    raw=make_goal1_raw(portfolios,text_bank,probes,gains)
    return dict(text=raw["text"],semantic=raw["semantic"],mechanism=raw["mechanism"],target=raw["target"],
                label=raw["target"]>0,tasks=np.asarray(raw["tasks"]),families=np.asarray(raw["families"]),
                benchmarks=np.asarray(raw["benchmarks"]),repeats=np.asarray(raw["repeats"]))


def goal1_predictions(data):
    predictions={v:np.full(len(data["target"]),np.nan) for v in GOAL1}; fam=data["families"]; fits=[]
    for held in sorted(set(fam)):
        source=sorted(set(fam)-{held}); tr=np.flatnonzero(fam!=held); te=np.flatnonzero(fam==held); selected={}; models={}
        for view in GOAL1[:3]:
            lam=tune_g1(data,source,view);selected[view]=lam
            model=_stage_b_bridge.fit_ridge(g1_features(data,view)[tr],data["target"][tr],np.ones(len(tr))/3,lam);models[view]=model
            predictions[view][te]=_stage_b_bridge.predict(model,g1_features(data,view)[te])
        local=subset(data,te); shuffled=shuffled_mechanism(local)
        predictions["text_shuffled_h1"][te]=_stage_b_bridge.predict(models["text_mechanism_h1"],g1_features(local,"text_mechanism_h1",shuffled))
        fits.append(dict(held_family=held,source_families=source,selected_lambda=selected))
    return predictions,fits


def action_outcomes(core, actions, benchmarks):
    lookup={}
    for row in core:
        if (row.get("regime")=="main_Default" and row["model"]=="Qwen" and row["split"]=="train"
                and row["benchmark"] in benchmarks and row["action"] in actions):
            lookup[row["benchmark"],row["task_id"],row["action"],int(row["repeat"])]=float(row["score"])
    high=e.io.read(HIGH/"private/high.json")
    for action in actions:
        if action not in high: continue
        for benchmark in benchmarks:
            for row in high[action]["train"][benchmark]["records"]:
                lookup[benchmark,row["task_id"],action,int(row["repeat"])]=float(row["score"])
    return lookup


def goal2_data(portfolios, text_bank, probes, core, actions, benchmarks, reference):
    lookup=action_outcomes(core,actions,benchmarks); alternatives=[a for a in actions if a!=reference]
    rows=defaultdict(list)
    for portfolio in sorted(portfolios,key=lambda p:p["manifest"]["benchmark"]):
        b=portfolio["manifest"]["benchmark"]
        if b not in benchmarks: continue
        base=e.partition(portfolio,text_bank,"train"); text=vectorize(base["texts"])
        for i,task in enumerate(base["tasks"]):
            for repeat in (1,2,3):
                probe=probes[b,task,repeat]
                for ai,action in enumerate(alternatives):
                    others=[r for r in (1,2,3) if r!=repeat]
                    delta=float(np.mean([lookup[b,task,action,r]-lookup[b,task,reference,r] for r in others]))
                    rows["text"].append(text[i]);rows["mechanism"].append(probe["mechanism"]);rows["action"].append(ai)
                    rows["target"].append(delta);rows["label"].append(delta>0)
                    rows["tasks"].append(b+"::"+task);rows["families"].append(e.family(b));rows["benchmarks"].append(b);rows["repeats"].append(repeat)
    for key in rows: rows[key]=np.asarray(rows[key])
    rows["actions"]=alternatives
    return dict(rows)


def g2_base(data, view, shuffled=None):
    if view=="text_action": return data["text"]
    mechanism=data["mechanism"] if shuffled is None else shuffled
    return np.column_stack((data["text"],mechanism))


def fit_action_models(data, idx, view, lam):
    models={}
    for action in sorted(set(data["action"])):
        local=idx[data["action"][idx]==action]
        models[int(action)]=_stage_b_bridge.fit_ridge(g2_base(data,view)[local],data["target"][local],np.ones(len(local)),lam)
    return models


def predict_action_models(models, data, idx, view, shuffled=None):
    out=np.full(len(idx),np.nan);base=g2_base(data,view,shuffled)
    for action,model in models.items():
        pos=np.flatnonzero(data["action"][idx]==action);out[pos]=_stage_b_bridge.predict(model,base[idx[pos]])
    return out


def tune_g2(data, source_families, view):
    fam=data["families"];scores={lam:[] for lam in LAMBDAS}
    for held in source_families:
        tr=np.flatnonzero(np.isin(fam,source_families)&(fam!=held));va=np.flatnonzero(fam==held)
        for lam in LAMBDAS:
            pred=predict_action_models(fit_action_models(data,tr,view,lam),data,va,view)
            for b in sorted(set(data["benchmarks"][va])):
                pos=np.flatnonzero(data["benchmarks"][va]==b);ap,_=ranked_metrics(data["label"][va[pos]],pred[pos])
                if np.isfinite(ap):scores[lam].append(ap)
    return max(LAMBDAS,key=lambda lam:(np.mean(scores[lam]),lam))


def goal2_predictions(data):
    predictions={v:np.full(len(data["target"]),np.nan) for v in GOAL2};fam=data["families"];fits=[]
    for held in sorted(set(fam)):
        source=sorted(set(fam)-{held});tr=np.flatnonzero(fam!=held);te=np.flatnonzero(fam==held)
        means={int(a):float(np.mean(data["target"][tr][data["action"][tr]==a])) for a in sorted(set(data["action"]))}
        predictions["action_only"][te]=np.asarray([means[int(a)] for a in data["action"][te]])
        selected={};models={}
        for view in ("text_action","text_mechanism_action"):
            lam=tune_g2(data,source,view);selected[view]=lam;models[view]=fit_action_models(data,tr,view,lam)
            predictions[view][te]=predict_action_models(models[view],data,te,view)
        local=subset(data,te);shuffled=shuffled_mechanism(local)
        predictions["text_shuffled_mechanism_action"][te]=predict_action_models(
            models["text_mechanism_action"],local,np.arange(len(te)),"text_mechanism_action",shuffled)
        fits.append(dict(held_family=held,source_families=source,selected_lambda=selected))
    return predictions,fits


def bootstrap_rows(goal,data,predictions):
    views=list(predictions);tasks=np.asarray(data["tasks"]);bench=np.asarray(data["benchmarks"]);label=np.asarray(data["label"],bool)
    groups={b:{t:np.flatnonzero(tasks==t) for t in np.unique(tasks[bench==b])} for b in sorted(set(bench))};rng=np.random.default_rng(SEED)
    local={v:{b:np.full((N_BOOT,2),np.nan) for b in groups} for v in views}
    for draw in range(N_BOOT):
        for b,bank in groups.items():
            names=np.asarray(list(bank));chosen=rng.choice(names,len(names),replace=True);idx=np.concatenate([bank[t] for t in chosen])
            for v in views: local[v][b][draw]=ranked_metrics(label[idx],predictions[v][idx])
    macro={v:np.full((N_BOOT,2),np.nan) for v in views}
    for draw in range(N_BOOT):
        chosen=rng.choice(list(groups),len(groups),replace=True)
        for v in views: macro[v][draw]=np.nanmean([local[v][b][draw] for b in chosen],axis=0)
    rows=[]
    for v in views:
        point=macro_point(data,predictions[v]);row=dict(goal=goal,view=v,input=LABELS[v],tasks=len(set(tasks)),observations=len(tasks),
            benchmarks=sorted(set(bench)),positive_prevalence=float(np.mean(label)))
        for j,key in enumerate(("auprc","auroc")):
            vals=macro[v][:,j];vals=vals[np.isfinite(vals)];row[key]=float(point[j]);row[key+"_ci_low"]=float(np.quantile(vals,.025));row[key+"_ci_high"]=float(np.quantile(vals,.975))
        rows.append(row)
    return rows


def frozen_goal1_rows_and_vectors():
    performance=e.io.read(FROZEN_GOAL1/"performance_ci.json")
    vectors=e.io.read(FROZEN_GOAL1/"private/vectors.json")
    source={row["view"]:row for row in performance["rows"]}
    mapping={"text_only":"text_only", "h1_trajectory":"trajectory_only",
             "text_mechanism_h1":"text_plus_mechanism", "text_shuffled_h1":"text_plus_shuffled"}
    rows=[]
    for view in GOAL1:
        old=source[mapping[view]]
        rows.append(dict(goal="Goal 1",view=view,input=LABELS[view],tasks=len(set(vectors["tasks"])),
            observations=len(vectors["tasks"]),benchmarks=sorted(set(vectors["benchmarks"])),
            positive_prevalence=float(performance["random_baselines"]["auprc"]),
            **{key:old[key] for key in ("auprc","auprc_ci_low","auprc_ci_high","auroc","auroc_ci_low","auroc_ci_high")}))
    selected={view:vectors["outer_predictions"][mapping[view]] for view in GOAL1}
    packed=dict(tasks=vectors["tasks"],benchmarks=vectors["benchmarks"],label=vectors["positive_gain"],predictions=selected)
    return rows,packed


def frozen_goal1_full_rows():
    performance=e.io.read(FROZEN_GOAL1/"performance_ci.json")
    labels={"text_only":"Text only", "trajectory_only":"H1 trajectory",
            "text_plus_semantic":"Text + semantic H1", "text_plus_mechanism":"Text + mechanism H1",
            "text_plus_shuffled":"Text + shuffled H1"}
    return [dict(input=labels[row["view"]], **{key:row[key] for key in
        ("auprc","auprc_ci_low","auprc_ci_high","auroc","auroc_ci_low","auroc_ci_high")})
        for row in performance["rows"]]


def plot_goal2(rows):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y=np.arange(len(rows));colors=["#f28e2b"]*len(rows)
    labels=[x['input'] for x in rows]
    for key,title in (("auprc","Stage A — AUPRC"),("auroc","Stage A — AUROC")):
        fig,ax=plt.subplots(figsize=(10.5,6.2))
        point=np.asarray([100*x[key] for x in rows]);lo=np.asarray([100*x[key+"_ci_low"] for x in rows]);hi=np.asarray([100*x[key+"_ci_high"] for x in rows])
        for p,l,h,yy,c in zip(point,lo,hi,y,colors):ax.errorbar(p,yy,xerr=[[p-l],[h-p]],fmt="o",color=c,ecolor=c,capsize=4,elinewidth=2,markersize=7,markeredgecolor="white")
        if key=="auroc":
            ax.axvline(50,color="#666666",ls="--",lw=1,alpha=.7,label="Random ranking")
        else:
            ax.axvline(100*rows[0]["positive_prevalence"],color="#f28e2b",ls="--",lw=1,alpha=.7,label="Positive-gain prevalence")
        ax.set_title(title);ax.set_xlabel(key.upper()+" (%)");ax.grid(axis="x",alpha=.2)
        for p,yy in zip(point,y):ax.text(p+.6,yy,f"{p:.1f}",va="center",fontsize=8)
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.legend(loc="best",frameon=False,fontsize=8)
        fig.suptitle("Goal 2 inputs in fixed protocol order; 95% hierarchical cluster CI",fontsize=12);fig.tight_layout()
        for suffix in ("svg","png"):
            p=R/f"goal2_{key}_ci.{suffix}";fig.savefig(p,dpi=300,bbox_inches="tight",metadata={"Date":None})
            if suffix=="svg":p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
        plt.close(fig)


def report(goal1,goal2,summary):
    pct=lambda x:f"{100*x:.2f}%"
    primary=next(x for x in goal2 if x["view"]=="text_action")
    best_auc=max(goal2,key=lambda x:x["auroc"])
    out=["# Goal 1 and Goal 2 — Separate Stage A signal analyses", "",
      "The two Goals use the same cross-fitted `Δ>0` construction, but their references and prediction problems differ, so they are reported separately.", "",
      "## Goal 1 — H1→H2 escalation signal", "",
      "Goal 1 fully reuses the original E17 five-input results and original figure; nothing was refitted.", "",
      "| Input | AUPRC [95% CI] | AUROC [95% CI] |", "|---|---:|---:|"]
    for x in goal1:out.append(f"| {x['input']} | {pct(x['auprc'])} [{pct(x['auprc_ci_low'])}, {pct(x['auprc_ci_high'])}] | {pct(x['auroc'])} [{pct(x['auroc_ci_low'])}, {pct(x['auroc_ci_high'])}] |")
    out += ["", "![Original Goal 1 E17 performance and CI](../restricted_selective_escalation_v1/stage_a/stage_a_performance_ci.svg)", "",
      "Canonical path of the original figure: `paper_router/report/E17/restricted_selective_escalation_v1/stage_a/stage_a_performance_ci.svg` (PNG also provided).", "",
      "## Goal 2 — Action-conditioned positive gain", "",
      "| Input | AUPRC [95% CI] | AUROC [95% CI] |", "|---|---:|---:|"]
    for x in goal2:out.append(f"| {x['input']} | {pct(x['auprc'])} [{pct(x['auprc_ci_low'])}, {pct(x['auprc_ci_high'])}] | {pct(x['auroc'])} [{pct(x['auroc_ci_low'])}, {pct(x['auroc_ci_high'])}] |")
    out += ["", "![Goal 2 AUPRC](goal2_auprc_ci.svg)", "", "![Goal 2 AUROC](goal2_auroc_ci.svg)", "",
      "## Result", "",
      "- Goal 1: `Text + mechanism H1` has AUPRC/AUROC **32.33% / 67.84%**, the only one of the five inputs clearly above random ranking on AUROC; this supports a structured H1 mechanism signal, but it is still a paid probe.",
      f"- Goal 2 strict positive-gain prevalence is **{pct(primary['positive_prevalence'])}**. The primary input `Text + action` has AUPRC/AUROC **{pct(primary['auprc'])} / {pct(primary['auroc'])}**; the highest AUROC comes from `{best_auc['input']}` at **{pct(best_auc['auroc'])}**.",
      "- Goal 2 v2 tests strict improvement, not −1 pp non-inferiority; the policy/cost stage must still check the quality-tolerance constraint separately.", "",
      "## Shared target construction", "",
      "Both Goals hide the outcome of the current repeat `r` and build the target only from the other two repeats of the same task:", "",
      "$$\\Delta_i^{(-r)}=\\frac{1}{2}\\sum_{r'\\ne r}[Y_{i,A,r'}-Y_{i,R,r'}],\\qquad y_i^{(r)}=\\mathbf 1[\\Delta_i^{(-r)}>0].$$", "",
      "Goal 1 uses $A=H2$, $R=H1$; Goal 2 uses $R=\\text{Trace2Skill+H2+Default}$ for each candidate action. Both therefore follow the same cross-fitted strict-positive-gain rule.", "",
      "## Protocol", "",
      "- Goal 1 primary: `Text + mechanism H1`; nine benchmarks, eight families.",
      "- Goal 2 primary: `Text + action`; the eight non-reference actions of the E16 nine actions, six comparable benchmarks.",
      "- Each repeat's target uses only the other two repeats of the same task; the current repeat's score, grader, gold, and future trajectory never enter the input.",
      "- The outer held family is excluded from fitting, preprocessing, and λ selection; λ is selected by leave-one-family-out within the source families.",
      "- Goal 1 reuses the frozen E17 semantic-trajectory shuffled control; Goal 2 shuffles mechanism features within the same benchmark and repeat and reuses the real-mechanism model.",
      "- All results come from source TRAIN; DEV/TEST not read; model calls/GPU: 0/0.", "",
      "## Scope", "", summary["conclusion"], ""]
    (R/"analysis.md").write_text("\n".join(out))


def run():
    if not (D/"resolved_analysis_config.json").exists():raise RuntimeError("Run --prepare first")
    if (D/"summary.json").exists():raise RuntimeError("Immutable result exists")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        if os.environ.get(key)!="1":raise RuntimeError(key+" must be 1")
    started=time.time();portfolios,text_bank,_,audit=e.load_inputs();portfolios=[p for p in portfolios if p["scope"]=="qwen_main"]
    core=read_gz(_stage_b_bridge.CORE);probes,probe_audit=trace_probes(core);gains=_stage_b_bridge.gain_bank(core)
    r1,v1=frozen_goal1_rows_and_vectors();g1_full=frozen_goal1_full_rows()
    actions=e.io.read(e.io.RESULTS_DIR/"E16/safe_downgrade_router_v1/protocol.json")["actions"]
    benches=e.io.read(e.io.RESULTS_DIR/"E16/safe_downgrade_router_v1/summary.json")["benchmarks"];reference="Qwen|H2|trace2skill|Default"
    d2=goal2_data(portfolios,text_bank,probes,core,actions,benches,reference);p2,f2=goal2_predictions(d2);r2=bootstrap_rows("Goal 2",d2,p2)
    rows=r1+r2
    conclusion=("This is a performance-signal diagnostic only. It does not evaluate policy performance, tokens, money, latency, "
                "or quality-cost Pareto improvement. Goal 2 trajectory-conditioned rows are diagnostic paid-H1 inputs; Text + action is the deployable k=0 primary.")
    summary=dict(status="completed_source_TRAIN_nested_LOFO",rows=rows,goal1_tasks=len(set(v1["tasks"])),goal2_tasks=len(set(d2["tasks"])),
        goal1_observations=len(v1["tasks"]),goal2_observations=len(d2["target"]),goal2_actions=d2["actions"],elapsed_seconds=time.time()-started,
        conclusion=conclusion,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)
    code=[Path(__file__),Path(_stage_b_bridge.__file__)];cfg=protocol();cfg["code_sha256"]={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in code}
    save(D/"protocol.json",cfg);save(D/"performance_ci.json",dict(rows=rows,bootstrap_samples=N_BOOT,seed=SEED))
    save(D/"goal1_performance_ci.json",dict(rows=g1_full,source=str(FROZEN_GOAL1.relative_to(e.ROOT)/"performance_ci.json")))
    save(D/"goal2_performance_ci.json",dict(rows=r2,bootstrap_samples=N_BOOT,seed=SEED))
    save(D/"fit_manifest.json",dict(
        goal1_frozen_source=str(FROZEN_GOAL1.relative_to(e.ROOT)/"fit_manifest.json"),goal2=f2))
    save(D/"summary.json",summary);save(D/"source_manifest.json",dict(core_sha256=e.io.sha(_stage_b_bridge.CORE.read_bytes()),
        frozen_goal1_performance_sha256=e.io.sha((FROZEN_GOAL1/"performance_ci.json").read_bytes()),input_audit=audit,probe_audit=probe_audit,DEV_read=False,TEST_read=False))
    save(D/"private/vectors.json",dict(goal1=v1,goal2=dict(tasks=d2["tasks"],benchmarks=d2["benchmarks"],label=d2["label"],actions=d2["action"],predictions=p2)))
    save(D/"validation.json",dict(cross_fitted_other_repeat_targets=True,outer_family_excluded=True,inner_family_lambda_selection=True,shuffle_within_benchmark_repeat=True,
        goal2_reference_rows_excluded=True,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0))
    plot_goal2(r2);report(g1_full,r2,summary);print(json.dumps(serial(summary),ensure_ascii=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--prepare",action="store_true");args=ap.parse_args();prepare() if args.prepare else run()
