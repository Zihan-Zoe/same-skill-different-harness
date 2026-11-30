"""Goal 2 Stage A with a deployable text -> predicted-root -> action router.

The root-cause bottleneck is fitted strictly inside every family fold.  The
held family contributes neither root labels nor action outcomes to fitting or
hyperparameter selection.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e17_dual_goal_stage_a_v2 as base
from paper_router.code import e17_stage_b_historical_replay as bridge
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e16_safe_downgrade_router_v1 import HIGH


VERSION = "goal2_stage_a_root_cause_v2"
D = e.io.RESULTS_DIR / "E18" / VERSION
R = e.ROOT / "paper_router/report/E18" / VERSION
FROZEN = e.io.RESULTS_DIR / "E17/dual_goal_stage_a_v2"
ROOT_LEDGER = e.ROOT / "iclr_paper/eval/20260920/root_cause_standardized_sensitivity/task_level_values.jsonl.gz"
ROOT_CLASSES = (
    "procedural", "reasoning_planning", "execution_tool", "state_grounding",
    "horizon_termination", "factual_knowledge_recall",
    "unjustified_abstention_calibration", "evaluation_answer_contract", "undetermined",
)
ROOT_LAMBDAS = (.1, 10., 1000.)
QUALITY_LAMBDAS = base.LAMBDAS
ORDER = ("action_only", "text_action", "text_mechanism_action",
         "text_shuffled_mechanism_action", "text_predicted_root_action")
LABELS = dict(base.LABELS, text_predicted_root_action="Text→predicted root cause + action")
N_BOOT = 2000
SEED = 42
COMMAND = ("OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache "
           "MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m "
           "paper_router.code.e18_goal2_root_cause_stage_a_v2")


def serial(value):
    if isinstance(value, np.ndarray): return serial(value.tolist())
    if isinstance(value, dict): return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [serial(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)): return value.item()
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def save(path, value): e.io.save(path, serial(value))


def protocol():
    return dict(
        version=VERSION, date="2026-09-20", command=COMMAND, seed=SEED,
        bootstrap_samples=N_BOOT,
        question="Does a text-predicted root-cause bottleneck improve Goal 2 action ranking?",
        primary="Text + action",
        added_input="Text→predicted root cause + action",
        added_input_definition=("text predicts a nine-class root-cause probability vector; "
                                "the downstream per-action quality model sees only that vector"),
        reference="Qwen|H2|trace2skill|Default",
        target="other-repeat action-reference mean quality delta > 0",
        root_classes=list(ROOT_CLASSES), root_label_source=str(ROOT_LEDGER.relative_to(e.ROOT)),
        root_label_policy=("Qwen3.5-9B failed NoSkill+H1+Medium repeat-1 source executions; "
                           "one frozen upper-level label per task"),
        root_model="one-vs-rest ridge followed by softmax",
        quality_model="per-action ridge on continuous cross-fitted quality delta",
        outer="leave one benchmark family out",
        inner="joint root/quality lambda selection by leave-one-source-family-out AUPRC",
        leakage_guard=("each inner/outer root model is fitted only on labeled tasks in its training families; "
                       "held-family root labels and outcomes are never inputs"),
        root_lambdas=list(ROOT_LAMBDAS), quality_lambdas=list(QUALITY_LAMBDAS),
        metrics=["benchmark-equal AUPRC", "benchmark-equal AUROC"],
        stage_a_cost="not used; complete token/money/latency comparison remains Stage B",
        protected_DEV_read=False, protected_TEST_read=False, new_model_calls=0, gpu_count=0,
    )


def prepare():
    D.mkdir(parents=True, exist_ok=True); R.mkdir(parents=True, exist_ok=True)
    p = D / "resolved_analysis_config.json"; cfg = protocol()
    if p.exists() and e.io.read(p) != cfg: raise RuntimeError("Frozen config differs")
    save(p, cfg); print(p)


def load_root_labels():
    labels = {}
    counts = defaultdict(int)
    with gzip.open(ROOT_LEDGER, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["source_model"] != "Qwen3.5-9B": continue
            root = row["root"]
            if root not in ROOT_CLASSES: raise ValueError(f"Unexpected root label: {root}")
            key = row["benchmark"] + "::" + row["task_id"]
            if key in labels and labels[key] != root: raise ValueError(f"Conflicting root label: {key}")
            labels[key] = root; counts[root] += 1
    return labels, dict(counts)


def unique_labeled_indices(data, allowed, root_labels):
    allowed = set(map(int, allowed)); seen = set(); out = []
    for i, task in enumerate(data["tasks"]):
        if i not in allowed or task in seen or task not in root_labels: continue
        seen.add(task); out.append(i)
    return np.asarray(out, int)


def fit_root_model(data, idx, root_labels, lam):
    labeled = unique_labeled_indices(data, idx, root_labels)
    if not len(labeled): raise ValueError("No root labels in training fold")
    x = data["text"][labeled]
    models = []
    for root in ROOT_CLASSES:
        y = np.asarray([root_labels[data["tasks"][i]] == root for i in labeled], float)
        models.append(bridge.fit_ridge(x, y, np.ones(len(y)), lam))
    return models, labeled


def root_probabilities(models, text):
    logits = np.column_stack([bridge.predict(model, text) for model in models])
    logits -= np.max(logits, axis=1, keepdims=True)
    exp = np.exp(np.clip(logits, -50, 50))
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_quality_models(data, idx, root_prob, lam):
    models = {}
    for action in sorted(set(data["action"])):
        local = idx[data["action"][idx] == action]
        models[int(action)] = bridge.fit_ridge(root_prob[local], data["target"][local], np.ones(len(local)), lam)
    return models


def predict_quality(models, data, idx, root_prob):
    out = np.full(len(idx), np.nan)
    for action, model in models.items():
        pos = np.flatnonzero(data["action"][idx] == action)
        out[pos] = bridge.predict(model, root_prob[idx[pos]])
    return out


def tune_pipeline(data, source_families, root_labels):
    fam = data["families"]
    scores = {(rl, ql): [] for rl in ROOT_LAMBDAS for ql in QUALITY_LAMBDAS}
    for held in source_families:
        tr = np.flatnonzero(np.isin(fam, source_families) & (fam != held))
        va = np.flatnonzero(fam == held)
        for rl in ROOT_LAMBDAS:
            root_model, _ = fit_root_model(data, tr, root_labels, rl)
            root_prob = root_probabilities(root_model, data["text"])
            for ql in QUALITY_LAMBDAS:
                pred = predict_quality(fit_quality_models(data, tr, root_prob, ql), data, va, root_prob)
                for benchmark in sorted(set(data["benchmarks"][va])):
                    pos = np.flatnonzero(data["benchmarks"][va] == benchmark)
                    ap, _ = base.ranked_metrics(data["label"][va[pos]], pred[pos])
                    if np.isfinite(ap): scores[rl, ql].append(ap)
    return max(scores, key=lambda key: (np.mean(scores[key]), key[0], key[1])), scores


def predicted_root_router(data, root_labels):
    fam = data["families"]
    pred = np.full(len(data["target"]), np.nan)
    root_oof = []
    fits = []
    for held in sorted(set(fam)):
        source = sorted(set(fam) - {held})
        tr = np.flatnonzero(fam != held); te = np.flatnonzero(fam == held)
        (rl, ql), scores = tune_pipeline(data, source, root_labels)
        root_model, labeled_train = fit_root_model(data, tr, root_labels, rl)
        root_prob = root_probabilities(root_model, data["text"])
        quality_model = fit_quality_models(data, tr, root_prob, ql)
        pred[te] = predict_quality(quality_model, data, te, root_prob)
        labeled_test = unique_labeled_indices(data, te, root_labels)
        for i in labeled_test:
            root_oof.append(dict(task=data["tasks"][i], benchmark=data["benchmarks"][i], family=held,
                                 truth=root_labels[data["tasks"][i]], predicted=ROOT_CLASSES[int(np.argmax(root_prob[i]))],
                                 probabilities={root: float(root_prob[i, j]) for j, root in enumerate(ROOT_CLASSES)}))
        fits.append(dict(held_family=held, source_families=source, root_lambda=rl, quality_lambda=ql,
                         labeled_root_train_tasks=len(labeled_train), labeled_root_test_tasks=len(labeled_test),
                         inner_mean_auprc=float(np.mean(scores[rl, ql]))))
    if not np.all(np.isfinite(pred)): raise ValueError("Missing root-router predictions")
    return pred, root_oof, fits


def root_diagnostics(rows):
    truth = [x["truth"] for x in rows]; predicted = [x["predicted"] for x in rows]
    accuracy = float(np.mean([a == b for a, b in zip(truth, predicted)]))
    f1 = []
    per_class = {}
    for root in ROOT_CLASSES:
        tp = sum(a == root and b == root for a, b in zip(truth, predicted))
        fp = sum(a != root and b == root for a, b in zip(truth, predicted))
        fn = sum(a == root and b != root for a, b in zip(truth, predicted))
        score = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        if score is not None: f1.append(score)
        per_class[root] = dict(support=sum(a == root for a in truth), predicted=sum(b == root for b in predicted), f1=score)
    return dict(labeled_oof_tasks=len(rows), accuracy=accuracy, macro_f1=float(np.mean(f1)), per_class=per_class)


def bootstrap_contrast(data, predictions, left, right):
    tasks=np.asarray(data["tasks"]); bench=np.asarray(data["benchmarks"]); label=np.asarray(data["label"],bool)
    groups={b:{t:np.flatnonzero(tasks==t) for t in np.unique(tasks[bench==b])} for b in sorted(set(bench))}
    rng=np.random.default_rng(SEED); draws=np.full((N_BOOT,2),np.nan)
    for draw in range(N_BOOT):
        values=[]
        for b in rng.choice(list(groups),len(groups),replace=True):
            bank=groups[b]; names=np.asarray(list(bank)); chosen=rng.choice(names,len(names),replace=True)
            idx=np.concatenate([bank[t] for t in chosen])
            values.append(np.asarray(base.ranked_metrics(label[idx],predictions[left][idx]))-
                          np.asarray(base.ranked_metrics(label[idx],predictions[right][idx])))
        draws[draw]=np.nanmean(values,axis=0)
    out={}
    for j,key in enumerate(("auprc","auroc")):
        x=draws[:,j];x=x[np.isfinite(x)]
        out[key]=dict(mean=float(np.mean(x)),ci_low=float(np.quantile(x,.025)),ci_high=float(np.quantile(x,.975)),draws=len(x))
    return out


def bootstrap_rows(data, predictions):
    tasks=np.asarray(data["tasks"]);bench=np.asarray(data["benchmarks"]);label=np.asarray(data["label"],bool)
    groups={b:{t:np.flatnonzero(tasks==t) for t in np.unique(tasks[bench==b])} for b in sorted(set(bench))};rng=np.random.default_rng(SEED)
    local={view:{b:np.full((N_BOOT,2),np.nan) for b in groups} for view in predictions}
    for draw in range(N_BOOT):
        for b,bank in groups.items():
            names=np.asarray(list(bank));chosen=rng.choice(names,len(names),replace=True);idx=np.concatenate([bank[t] for t in chosen])
            for view in predictions:local[view][b][draw]=base.ranked_metrics(label[idx],predictions[view][idx])
    macro={view:np.full((N_BOOT,2),np.nan) for view in predictions}
    for draw in range(N_BOOT):
        chosen=rng.choice(list(groups),len(groups),replace=True)
        for view in predictions:macro[view][draw]=np.nanmean([local[view][b][draw] for b in chosen],axis=0)
    rows=[]
    for view in predictions:
        point=base.macro_point(data,predictions[view]);row=dict(goal="Goal 2",view=view,input=LABELS[view],tasks=len(set(tasks)),observations=len(tasks),benchmarks=sorted(set(bench)),positive_prevalence=float(np.mean(label)))
        for j,key in enumerate(("auprc","auroc")):
            values=macro[view][:,j];values=values[np.isfinite(values)];row[key]=float(point[j]);row[key+"_ci_low"]=float(np.quantile(values,.025));row[key+"_ci_high"]=float(np.quantile(values,.975))
        rows.append(row)
    return rows


def figures(rows):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y=np.arange(len(rows)); labels=[x["input"] for x in rows]
    for key,title in (("auprc","Goal 2 Stage A — AUPRC"),("auroc","Goal 2 Stage A — AUROC")):
        fig,ax=plt.subplots(figsize=(10.5,5.2)); point=np.asarray([100*x[key] for x in rows]);lo=np.asarray([100*x[key+"_ci_low"] for x in rows]);hi=np.asarray([100*x[key+"_ci_high"] for x in rows])
        colors=["#4e79a7" if x["view"]=="text_predicted_root_action" else "#f28e2b" for x in rows]
        for p,l,h,yy,c in zip(point,lo,hi,y,colors):
            ax.errorbar(p,yy,xerr=[[p-l],[h-p]],fmt="o",color=c,ecolor=c,capsize=4,elinewidth=2,markersize=7);ax.text(p+.35,yy,f"{p:.1f}",va="center",fontsize=8)
        baseline=50 if key=="auroc" else 100*rows[0]["positive_prevalence"]
        ax.axvline(baseline,color="#666",ls="--",lw=1,label="Random / prevalence baseline")
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel(key.upper()+" (%)");ax.set_title(title);ax.grid(axis="x",alpha=.2)
        ax.legend(frameon=False,fontsize=8,loc="lower center",bbox_to_anchor=(.5,-.24));fig.tight_layout()
        for suffix in ("svg","png"):
            path=R/f"goal2_stage_a_{key}.{suffix}";fig.savefig(path,dpi=300,bbox_inches="tight",metadata={"Date":None})
            if suffix=="svg":path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
        plt.close(fig)


def report(rows, contrasts, root_diag, summary):
    pct=lambda x:f"{100*x:.2f}%"
    out=["# Goal 2 Stage A v2 — Text-predicted Root-cause Router","",
         "The new entry uses a strict bottleneck: `task text → predicted root-cause distribution → action quality`. The downstream action Router reads neither the text directly nor any H1 trajectory, so it is still a probe-free k=0 Router.","",
         "| Input | Role | AUPRC [95% CI] | AUROC [95% CI] |","|---|---|---:|---:|"]
    roles={"action_only":"Baseline","text_action":"Goal 2 primary","text_mechanism_action":"Paid-H1 diagnostic","text_shuffled_mechanism_action":"Negative control","text_predicted_root_action":"Root-cause bottleneck candidate"}
    for x in rows:out.append(f"| {x['input']} | {roles[x['view']]} | {pct(x['auprc'])} [{pct(x['auprc_ci_low'])}, {pct(x['auprc_ci_high'])}] | {pct(x['auroc'])} [{pct(x['auroc_ci_low'])}, {pct(x['auroc_ci_high'])}] |")
    cr=contrasts["root_minus_text_action"]
    out += ["","![AUPRC](goal2_stage_a_auprc.svg)","","![AUROC](goal2_stage_a_auroc.svg)","",
            "## Root-cause candidate decision","",
            f"- Root bottleneck − `Text + action` AUPRC: **{100*cr['auprc']['mean']:+.2f} pp**, 95% CI **[{100*cr['auprc']['ci_low']:+.2f}, {100*cr['auprc']['ci_high']:+.2f}] pp**.",
            f"- Root bottleneck − `Text + action` AUROC: **{100*cr['auroc']['mean']:+.2f} pp**, 95% CI **[{100*cr['auroc']['ci_low']:+.2f}, {100*cr['auroc']['ci_high']:+.2f}] pp**.",
            f"- Root bottleneck gate: **{'PASS' if summary['root_candidate_gate_passed'] else 'FAIL'}**; requires the 95% CI lower bounds of both differences to be above 0.","",
            "## Root predictor diagnostic","",
            f"The root predictor is diagnosed only on frozen root labels of the outer-held family: **{root_diag['labeled_oof_tasks']}** tasks, accuracy **{pct(root_diag['accuracy'])}**, macro-F1 **{pct(root_diag['macro_f1'])}**. This diagnostic does not feed held-family root labels back to the Router.","",
            "Root labels come from failed Qwen `NoSkill + H1 + Medium + repeat 1` trajectories, using the frozen nine top-level classes (eight root causes plus `undetermined`). Tasks without a root label can still get a distribution from the text predictor at deployment but do not enter root-classifier supervision.","",
            "## Protocol boundary","",
            "- The outer held family is excluded from the root predictor, the action-quality predictor, and hyperparameter selection.",
            "- Inner folds jointly select the regularization strengths of the root ridge and the quality ridge.",
            "- The current repeat's outcome, grader, gold, and any H1 trajectory never enter the root-cause candidate.",
            "- Stage A computes no cost; full token/money/latency belongs to Stage B.",
            "- Source TRAIN only; DEV/TEST not read; new model calls/GPU: 0/0.","",summary["conclusion"],""]
    (R/"analysis.md").write_text("\n".join(out))


def run():
    if not (D/"resolved_analysis_config.json").exists(): raise RuntimeError("Run --prepare first")
    if (D/"summary.json").exists(): raise RuntimeError("Immutable result exists")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        if os.environ.get(key)!="1": raise RuntimeError(key+" must be 1")
    started=time.time(); portfolios,text_bank,_,audit=e.load_inputs();portfolios=[p for p in portfolios if p["scope"]=="qwen_main"]
    core=read_gz(bridge.CORE);probes,_=base.trace_probes(core)
    actions=e.io.read(e.io.RESULTS_DIR/"E16/safe_downgrade_router_v1/protocol.json")["actions"]
    benches=e.io.read(e.io.RESULTS_DIR/"E16/safe_downgrade_router_v1/summary.json")["benchmarks"]
    data=base.goal2_data(portfolios,text_bank,probes,core,actions,benches,"Qwen|H2|trace2skill|Default")
    frozen=e.io.read(FROZEN/"private/vectors.json")["goal2"]
    for key in ("tasks","benchmarks","label"):
        if list(data[key]) != list(frozen[key]): raise ValueError(f"Frozen ordering mismatch: {key}")
    root_labels,root_source_counts=load_root_labels()
    root_pred,root_oof,fits=predicted_root_router(data,root_labels)
    predictions={key:np.asarray(frozen["predictions"][key],float) for key in ORDER[:-1]}
    predictions["text_predicted_root_action"]=root_pred
    rows=bootstrap_rows(data,predictions)
    frozen_rows={x["view"]:x for x in e.io.read(FROZEN/"goal2_performance_ci.json")["rows"]}
    for row in rows[:-1]:
        old=frozen_rows[row["view"]]
        for metric in ("auprc","auprc_ci_low","auprc_ci_high","auroc","auroc_ci_low","auroc_ci_high"):
            if abs(row[metric]-old[metric])>1e-15: raise ValueError(f"Frozen metric mismatch: {row['view']} {metric}")
    contrasts={
        "root_minus_action_only":bootstrap_contrast(data,predictions,"text_predicted_root_action","action_only"),
        "root_minus_text_action":bootstrap_contrast(data,predictions,"text_predicted_root_action","text_action"),
    }
    root_diag=root_diagnostics(root_oof);cr=contrasts["root_minus_text_action"]
    gate=cr["auprc"]["ci_low"]>0 and cr["auroc"]["ci_low"]>0
    conclusion=("The text-predicted root-cause bottleneck improves both rank metrics over Text + action." if gate else
                "The text-predicted root-cause bottleneck does not show a statistically reliable improvement over Text + action.")
    summary=dict(status="completed_source_TRAIN_nested_LOFO",added_input=LABELS[ORDER[-1]],rows=rows,
                 root_candidate_gate_passed=gate,root_diagnostic=root_diag,contrasts=contrasts,
                 tasks=len(set(data["tasks"])),observations=len(data["target"]),positive_prevalence=float(np.mean(data["label"])),
                 root_source_counts=root_source_counts,elapsed_seconds=time.time()-started,conclusion=conclusion,
                 protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0)
    cfg=protocol();cfg["code_sha256"]={str(Path(__file__).relative_to(e.ROOT)):e.io.sha(Path(__file__).read_bytes())};cfg["source_sha256"]={str(ROOT_LEDGER.relative_to(e.ROOT)):e.io.sha(ROOT_LEDGER.read_bytes()),str((FROZEN/"private/vectors.json").relative_to(e.ROOT)):e.io.sha((FROZEN/"private/vectors.json").read_bytes())}
    save(D/"protocol.json",cfg);save(D/"performance_ci.json",dict(rows=rows,bootstrap_samples=N_BOOT,seed=SEED));save(D/"paired_contrasts.json",contrasts)
    save(D/"root_predictor_diagnostic.json",root_diag);save(D/"fit_manifest.json",fits);save(D/"summary.json",summary)
    save(D/"validation.json",dict(frozen_four_rows_exact=True,root_labels_outer_excluded=True,inner_pipeline_selection=True,root_bottleneck_excludes_direct_text=True,protected_DEV_read=False,protected_TEST_read=False,new_model_calls=0,gpu_count=0))
    save(D/"private/root_oof.json",root_oof);save(D/"private/vectors.json",dict(tasks=data["tasks"],benchmarks=data["benchmarks"],label=data["label"],predictions=predictions))
    figures(rows);report(rows,contrasts,root_diag,summary);print(json.dumps(serial(summary),ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--prepare",action="store_true");args=parser.parse_args();prepare() if args.prepare else run()
