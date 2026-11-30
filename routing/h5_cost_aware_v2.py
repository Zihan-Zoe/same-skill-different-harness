"""Cost-aware H5 replay with an explicit paid-probe cost ledger.

This is a development-only historical replay.  For each model, benchmark and
fixed skill, the reference is the source-TRAIN-best fixed H0--H3 harness.  A
sequential policy must pay for H1 before keeping that result or independently
restarting H0/H2/H3.  Source grouped OOF predictions select a cost-aware
LinUCB configuration; if no configuration passes both source gates, evaluation
falls back to the direct fixed reference without paying for a probe.

The observed safe Oracle reads DEV outcomes and is only an action-space upper
bound.  It is never used to fit or select the deployable policy.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import h5_online_bandit as bandit
from paper_router.code import routing_study_inputs as io
from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.run_h5_and_skill_retrieval_v1 import dataset, serial


VERSION = "cost_aware_v2"
OUT = RESULTS_DIR / "H5" / VERSION
REPORT = REPORT_DIR / "H5" / VERSION
SOURCE_H5 = RESULTS_DIR / "H5" / "online_bandit_v1"
ACTION_HARNESS = ("H1", "H0", "H2", "H3")
BETAS = (0.0, 0.25, 1.0, 4.0)
FIXED_BANDIT = dict(alpha=0.1, ridge=10.0, passes=1)
EPSILON_PP = 1.0
BOOTSTRAP = 2000
COMMAND = (
    "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/uv-cache "
    "MPLCONFIGDIR=/tmp/router-mpl uv run --no-sync python -m "
    "paper_router.code.h5_cost_aware_v2"
)


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serial(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n")


def write_jsonl_gz(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        for row in rows:
            stream.write(json.dumps(serial(row), ensure_ascii=False,
                                    allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_matrices(data):
    quality = np.asarray([[row[h]["score"] for h in ACTION_HARNESS]
                          for row in data["baseline"]], float)
    tokens = np.asarray([[row[h]["tokens"] for h in ACTION_HARNESS]
                         for row in data["baseline"]], float)
    calls = np.asarray([[row[h]["calls"] for h in ACTION_HARNESS]
                        for row in data["baseline"]], float)
    return quality, tokens, calls


def sequential_cost(direct):
    """H1 is paid once; restarts pay H1 plus the independent full action."""
    direct = np.asarray(direct, float)
    result = direct.copy()
    result[:, 1:] += direct[:, :1]
    return result


def train_best_reference(quality):
    means = np.mean(np.asarray(quality, float), axis=0)
    # ACTION_HARNESS is also the frozen tie order H1, H0, H2, H3.
    return int(np.flatnonzero(means >= means.max() - 1e-12)[0])


def grouped_interval(values, groups, seed=42, samples=BOOTSTRAP):
    grouped = defaultdict(list)
    for value, group in zip(values, groups):
        grouped[str(group)].append(float(value))
    parts = [float(np.mean(v)) for _, v in sorted(grouped.items())]
    if not parts:
        raise ValueError("No groups for interval")
    rng = np.random.default_rng(seed)
    draws = np.empty(samples)
    for i in range(samples):
        draws[i] = np.mean(np.asarray(parts)[rng.integers(0, len(parts), len(parts))])
    return dict(mean=float(np.mean(parts)), ci_low=float(np.quantile(draws, .025)),
                ci_high=float(np.quantile(draws, .975)), groups=len(parts))


def make_reward(quality, sequential_tokens, beta, scale=None):
    quality = np.asarray(quality, float)
    sequential_tokens = np.asarray(sequential_tokens, float)
    if scale is None:
        scale = float(np.max(sequential_tokens))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid source cost scale")
    cost_score = 1.0 - np.clip(sequential_tokens / scale, 0.0, 1.0)
    reward = (quality + float(beta) * cost_score) / (1.0 + float(beta))
    if not np.isfinite(reward).all() or (reward < 0).any() or (reward > 1).any():
        raise ValueError("Utility reward outside [0,1]")
    return reward, scale


def metrics(choice, quality, sequential_tokens, direct_tokens, references, groups):
    choice = np.asarray(choice, int)
    references = np.asarray(references, int)
    rows = np.arange(len(choice))
    q = quality[rows, choice]
    c = sequential_tokens[rows, choice]
    rq = quality[rows, references]
    rc = direct_tokens[rows, references]
    qdelta = 100.0 * (q - rq)
    saving = 100.0 * (rc - c) / rc
    return dict(
        performance=100.0 * float(np.mean(q)),
        reference_performance=100.0 * float(np.mean(rq)),
        mean_tokens=float(np.mean(c)),
        reference_mean_tokens=float(np.mean(rc)),
        quality_delta=grouped_interval(qdelta, groups),
        relative_saving=grouped_interval(saving, groups),
        aggregate_saving=100.0 * float(1.0 - np.sum(c) / np.sum(rc)),
        action_counts=dict(Counter(ACTION_HARNESS[x] for x in choice)),
    )


def candidate_grid():
    for beta in BETAS:
        # Predeclared conservative LinUCB capacity.  Only the quality/cost
        # tradeoff is selected here, which keeps the source OOF study small and
        # avoids turning this diagnostic into another large predictor search.
        yield dict(beta=beta, **FIXED_BANDIT)


def source_oof(data):
    quality, direct_tokens, _ = direct_matrices(data)
    seq_tokens = sequential_cost(direct_tokens)
    folds = bandit._group_folds(data["groups"], seed=42)
    if not folds:
        return [], None
    candidates = []
    for ci, config in enumerate(candidate_grid()):
        choices = np.full(len(quality), -1, int)
        refs = np.full(len(quality), -1, int)
        fold_rows = []
        for fi, (train, valid) in enumerate(folds):
            ref = train_best_reference(quality[train])
            reward, scale = make_reward(quality[train], seq_tokens[train],
                                        config["beta"])
            local = bandit._replay_fit(
                data["x"][train], reward,
                {k: config[k] for k in ("alpha", "ridge", "passes")},
                seed=42 + 1009 * (fi + 1) + 7919 * ci,
            )
            choices[valid] = bandit.predict(local, data["x"][valid])
            refs[valid] = ref
            fold_rows.append(dict(fold=fi, train_rows=len(train),
                                  validation_rows=len(valid),
                                  reference=ACTION_HARNESS[ref], cost_scale=scale,
                                  validation_updates=0))
        if (choices < 0).any() or (refs < 0).any():
            raise AssertionError("Incomplete source OOF decisions")
        stats = metrics(choices, quality, seq_tokens, direct_tokens, refs,
                        data["groups"])
        passed = (stats["quality_delta"]["ci_low"] > -EPSILON_PP and
                  stats["relative_saving"]["ci_low"] > 0.0)
        candidates.append(dict(**config, source_oof=stats,
                               passes_source_gate=passed, folds=fold_rows))
    passed = [row for row in candidates if row["passes_source_gate"]]
    selected = None if not passed else max(
        passed,
        key=lambda row: (row["source_oof"]["relative_saving"]["mean"],
                         row["source_oof"]["quality_delta"]["mean"],
                         -row["beta"], -row["passes"], row["ridge"],
                         -row["alpha"]),
    )
    return candidates, selected


def fit_final(data, selected):
    quality, direct_tokens, _ = direct_matrices(data)
    seq_tokens = sequential_cost(direct_tokens)
    reward, scale = make_reward(quality, seq_tokens, selected["beta"])
    fit = bandit._replay_fit(
        data["x"], reward,
        {k: selected[k] for k in ("alpha", "ridge", "passes")}, seed=42,
    )
    return fit, train_best_reference(quality), scale


def safe_observed_oracle(quality, sequential_tokens, direct_tokens, reference,
                         epsilon_pp=EPSILON_PP):
    """Cheapest paid-probe action within epsilon of reference on each row."""
    result = []
    for i in range(len(quality)):
        threshold = quality[i, reference] - epsilon_pp / 100.0
        eligible = np.flatnonzero(quality[i] >= threshold - 1e-12)
        result.append(min(eligible, key=lambda a: (sequential_tokens[i, a], a)))
    return np.asarray(result, int)


def load_h5_choices():
    path = SOURCE_H5 / "evaluated_decisions.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(path, "rt")]
    return {(r["model"], r["benchmark"], r["skill"], r["task_id"],
             int(r["repeat"])): ACTION_HARNESS.index(r["selected_harness"])
            for r in rows}


def cell_summary(rows, policy):
    q = np.asarray([r[policy + "_quality"] for r in rows], float)
    c = np.asarray([r[policy + "_tokens"] for r in rows], float)
    rq = np.asarray([r["reference_quality"] for r in rows], float)
    rc = np.asarray([r["reference_tokens"] for r in rows], float)
    return dict(performance=100 * float(q.mean()), mean_tokens=float(c.mean()),
                quality_delta_pp=100 * float((q-rq).mean()),
                relative_saving_pct=100 * float(np.mean((rc-c)/rc)),
                aggregate_saving_pct=100 * float(1-c.sum()/rc.sum()))


def macro_interval(cells, field, seed=42):
    vals = np.asarray([c[field] for c in cells], float)
    rng = np.random.default_rng(seed)
    draws = np.asarray([np.mean(vals[rng.integers(0, len(vals), len(vals))])
                        for _ in range(BOOTSTRAP)])
    return dict(mean=float(vals.mean()), ci_low=float(np.quantile(draws, .025)),
                ci_high=float(np.quantile(draws, .975)), cells=len(vals))


def plot(cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    REPORT.mkdir(parents=True, exist_ok=True)
    policies = ("reference", "h5", "router", "oracle")
    labels = ("TRAIN-best fixed", "H5 quality-only", "Cost-aware H5",
              "Observed paid-H1 oracle")
    colors = ("#111111", "#7f7f7f", "#d62728", "#2ca02c")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for policy, label, color in zip(policies, labels, colors):
        q = np.mean([c[policy]["performance"] for c in cells])
        t = np.mean([c[policy]["mean_tokens"] for c in cells])
        face = color if policy in ("router", "oracle") else "none"
        axes[0].scatter(t, q, s=100, edgecolors=color, facecolors=face,
                        linewidths=2, label=label)
    axes[0].set_xlabel("Mean complete-chain tokens (cell equal)")
    axes[0].set_ylabel("Native performance (%)")
    axes[0].grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    models = [m for m in io.MODELS if any(c["model"] == m for c in cells)]
    x = np.arange(len(models)); width = .35
    router = [np.mean([c["router"]["relative_saving_pct"] for c in cells
                       if c["model"] == m]) for m in models]
    oracle = [np.mean([c["oracle"]["relative_saving_pct"] for c in cells
                       if c["model"] == m]) for m in models]
    axes[1].bar(x-width/2, router, width, label="Cost-aware H5")
    axes[1].bar(x+width/2, oracle, width, label="Observed oracle")
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(x, models, rotation=15)
    axes[1].set_ylabel("Mean per-row token saving vs fixed (%)")
    axes[1].grid(axis="y", alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = REPORT / "quality_cost_frontier.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def write_report(summary, cells, availability):
    m = summary["macro"]
    lines = [
        "# H5 Cost-aware v2: paid-probe quality–cost Router",
        "",
        "This experiment fixes a single primary goal: **keep quality close to a strong fixed baseline within a pre-registered quality tolerance while reducing full run cost.** It uses existing historical TRAIN/DEV outputs, makes no new model calls, and does not read the locked TEST.",
        "",
        "The reference is the best fixed H0–H3 selected on TRAIN for each model × benchmark × fixed skill. When Cost-aware H5 is enabled, it first runs H1 fully; keep counts only H1, and restart counts `H1 + the selected full H0/H2/H3`. Other independent H0/H1 experiments are not added again.",
        "",
        "## Main Results",
        "",
        "| Policy | Performance | Δ quality | Mean tokens | Mean relative saving | Aggregate saving |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy, name in (("reference", "TRAIN-best fixed"),
                         ("h5", "H5 quality-only"),
                         ("router", "Cost-aware H5"),
                         ("oracle", "Observed paid-H1 safe Oracle")):
        row = m[policy]
        lines.append(f"| {name} | {row['performance']:.2f}% | {row['quality_delta_pp']:+.2f} pp | {row['mean_tokens']:.2f} | {row['relative_saving_pct']:+.2f}% | {row['aggregate_saving_pct']:+.2f}% |")
    qci, sci = m["router_quality_ci"], m["router_saving_ci"]
    lines += [
        "",
        f"**Primary result: {'PASS' if summary['primary_success'] else 'FAIL'}.** Success requires the cell-equal quality-delta 95% CI lower bound of the cost-aware Router to be strictly above −{EPSILON_PP:.0f} pp and the relative-saving 95% CI lower bound to be strictly above 0. Current lower bounds are **{qci['ci_low']:+.2f} pp** and **{sci['ci_low']:+.2f}%**.",
        "",
        f"{summary['active_skill_cells']}/{summary['eligible_skill_cells']} full-cost skill cells pass the source-only gate and enable the sequential policy; the remaining cells are frozen to the direct TRAIN-best reference before any DEV outcome is read.",
        "",
        "Observed Oracle reads the DEV results of all actions in each row and picks the cheapest paid-probe action whose quality is no lower than that row's fixed reference minus 1 pp. It only answers whether such an action space exists after paying for H1; it is neither a deployable method nor a globally optimal knapsack frontier.",
        "",
        "![Quality–cost comparison](quality_cost_frontier.svg)",
        "",
        "## Per-Model Summary",
        "",
        "| Model | Eligible benchmarks | Reference P / tokens | Cost-aware P / tokens | Δ quality | Saving | Oracle P / tokens | Oracle saving |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["models"]:
        lines.append(f"| {row['model']} | {row['benchmarks']} | {row['reference']['performance']:.2f}% / {row['reference']['mean_tokens']:.2f} | {row['router']['performance']:.2f}% / {row['router']['mean_tokens']:.2f} | {row['router']['quality_delta_pp']:+.2f} pp | {row['router']['relative_saving_pct']:+.2f}% | {row['oracle']['performance']:.2f}% / {row['oracle']['mean_tokens']:.2f} | {row['oracle']['relative_saving_pct']:+.2f}% |")
    lines += ["", "## Per Model × Benchmark", "",
              "| Model | Benchmark | Active skills | Reference P / tokens | Cost-aware P / tokens | Δ quality | Saving | Oracle P / tokens | Oracle saving |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cell in cells:
        r, p, o = cell["reference"], cell["router"], cell["oracle"]
        lines.append(f"| {cell['model']} | {cell['benchmark']} | {cell['active_skills']}/4 | {r['performance']:.2f}% / {r['mean_tokens']:.2f} | {p['performance']:.2f}% / {p['mean_tokens']:.2f} | {p['quality_delta_pp']:+.2f} pp | {p['relative_saving_pct']:+.2f}% | {o['performance']:.2f}% / {o['mean_tokens']:.2f} | {o['relative_saving_pct']:+.2f}% |")
    lines += [
        "", "## Cost Coverage", "",
        "| Model | Complete model–benchmark cells | Excluded |", "|---|---:|---|",
    ]
    for row in availability:
        lines.append(f"| {row['model']} | {row['complete_count']} | {', '.join(row['excluded']) if row['excluded'] else '—'} |")
    lines += [
        "",
        "GPT-5.6 historical usage contains an invalid input-token sentinel, so it is excluded from strict token conclusions. Cells lacking full tokens, such as Spreadsheet/UCSB, are excluded entirely; no missing value is filled with 0. Tokens here are the saved returned-call chain proxy, not dollars, and exclude unrecorded transport retries, grader, and tool bills. Calls are saved in per-task results; historical wall-clock coverage is insufficient, so no time saving can be claimed.",
        "",
        "## Source-only Selection and Limitations",
        "",
        f"Each full-cost model × benchmark × skill is trained separately. LinUCB capacity is pre-fixed at alpha={FIXED_BANDIT['alpha']}, ridge={FIXED_BANDIT['ridge']}, passes={FIXED_BANDIT['passes']}; three-fold canonical-group CV within TRAIN selects only the quality–cost beta. The policy may be enabled on DEV only if source OOF `quality LCB > -{EPSILON_PP:.0f} pp` and saving LCB > 0. Outcomes are joined only after DEV decisions are frozen.",
        "",
        "This result is still a replay on the repeatedly viewed DEV. Each LinUCB TRAIN update reads only the utility of the selected action, but the full historical matrix is still used for grouped-CV evaluation of candidates. Real deployment also needs obtainable terminal feedback. The Oracle reads DEV outcomes and can serve only as a diagnostic upper bound.",
        "",
        f"Command: `{COMMAND}`. New model calls 0, GPU 0.",
        "",
        "Machine results: `paper_router/resuslts/H5/cost_aware_v2/`.",
    ]
    (REPORT / "analysis.md").write_text("\n".join(lines).rstrip() + "\n")


def run():
    if (OUT / "summary.json").exists():
        raise RuntimeError("immutable completed result exists")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise RuntimeError(f"{key} must be 1")
    started = time.time()
    text_rows = json.loads((io.CACHE / "texts.json").read_text())
    text_bank = {(r["benchmark"], r["task_id"]): r["text"] for r in text_rows}
    h5_choices = load_h5_choices()
    decisions, selections, availability = [], [], []
    for model, stem in io.MODELS.items():
        all_rows = io.read_gz(io.CACHE / (stem + ".jsonl.gz"))
        excluded, complete = [], 0
        for benchmark in io.BENCHMARKS:
            rows = [r for r in all_rows if r["benchmark"] == benchmark]
            texts = {t: text for (b, t), text in text_bank.items() if b == benchmark}
            prepared = {}
            cell_complete = True
            for skill in io.SKILLS:
                train = dataset(rows, texts, skill, "train")
                dev = dataset(rows, texts, skill, "validation")
                for local in (train, dev):
                    _, tok, calls = direct_matrices(local)
                    if not np.isfinite(tok).all() or not np.isfinite(calls).all():
                        cell_complete = False
                prepared[skill] = train, dev
            if not cell_complete:
                excluded.append(benchmark)
                continue
            complete += 1
            for skill, (train, dev) in prepared.items():
                candidates, selected = source_oof(train)
                train_q, _, _ = direct_matrices(train)
                dev_q, dev_tok, dev_calls = direct_matrices(dev)
                ref = train_best_reference(train_q)
                seq_tok, seq_calls = sequential_cost(dev_tok), sequential_cost(dev_calls)
                if selected is None:
                    choices = np.full(len(dev_q), ref, int)
                    mode = "direct_reference_fallback"
                    fit_summary = None
                else:
                    fit, final_ref, scale = fit_final(train, selected)
                    if final_ref != ref:
                        raise AssertionError("Reference mismatch")
                    choices = bandit.predict(fit, dev["x"])
                    mode = "paid_h1_sequential"
                    fit_summary = dict(cost_scale=scale,
                                       selected_config={k: selected[k] for k in ("beta", "alpha", "ridge", "passes")},
                                       model_state=fit["model_state"],
                                       preprocessing=fit["preprocessing"])
                oracle = safe_observed_oracle(dev_q, seq_tok, dev_tok, ref)
                for i, state in enumerate(dev["states"]):
                    key = (model, benchmark, skill, state["task_id"], int(state["repeat"]))
                    old = h5_choices[key]
                    router_q = dev_q[i, ref] if selected is None else dev_q[i, choices[i]]
                    router_t = dev_tok[i, ref] if selected is None else seq_tok[i, choices[i]]
                    router_c = dev_calls[i, ref] if selected is None else seq_calls[i, choices[i]]
                    decisions.append(dict(model=model, benchmark=benchmark, skill=skill,
                        task_id=state["task_id"], canonical_group=state["canonical_group"],
                        repeat=int(state["repeat"]), reference_harness=ACTION_HARNESS[ref],
                        mode=mode, selected_harness=ACTION_HARNESS[choices[i]],
                        reference_quality=dev_q[i, ref], reference_tokens=dev_tok[i, ref],
                        reference_calls=dev_calls[i, ref], router_quality=router_q,
                        router_tokens=router_t, router_calls=router_c,
                        h5_quality=dev_q[i, old], h5_tokens=seq_tok[i, old],
                        h5_calls=seq_calls[i, old], oracle_harness=ACTION_HARNESS[oracle[i]],
                        oracle_quality=dev_q[i, oracle[i]], oracle_tokens=seq_tok[i, oracle[i]],
                        oracle_calls=seq_calls[i, oracle[i]]))
                selections.append(dict(model=model, benchmark=benchmark, skill=skill,
                    reference=ACTION_HARNESS[ref], mode=mode,
                    selected=None if selected is None else {k: selected[k] for k in
                        ("beta", "alpha", "ridge", "passes", "source_oof")},
                    candidates=candidates, fit=fit_summary,
                    dev_outcomes_used_for_selection=False))
        availability.append(dict(model=model, complete_count=complete, excluded=excluded))
    if not decisions:
        raise RuntimeError("No complete-cost cells")
    write_jsonl_gz(OUT / "decisions.jsonl.gz", decisions)
    save(OUT / "source_selection.json", selections)
    grouped = defaultdict(list)
    for row in decisions:
        grouped[row["model"], row["benchmark"]].append(row)
    cells = []
    for (model, benchmark), rows in grouped.items():
        cells.append(dict(model=model, benchmark=benchmark,
                          active_skills=len({r["skill"] for r in rows
                                             if r["mode"] == "paid_h1_sequential"}),
                          **{p: cell_summary(rows, p) for p in
                             ("reference", "h5", "router", "oracle")}))
    cells.sort(key=lambda row: (list(io.MODELS).index(row["model"]),
                                list(io.BENCHMARKS).index(row["benchmark"])))
    def combine(local, policy):
        return dict(performance=float(np.mean([c[policy]["performance"] for c in local])),
                    mean_tokens=float(np.mean([c[policy]["mean_tokens"] for c in local])),
                    quality_delta_pp=float(np.mean([c[policy]["quality_delta_pp"] for c in local])),
                    relative_saving_pct=float(np.mean([c[policy]["relative_saving_pct"] for c in local])),
                    aggregate_saving_pct=100*float(1-np.mean([c[policy]["mean_tokens"] for c in local])/
                                                       np.mean([c["reference"]["mean_tokens"] for c in local])))
    models = []
    for model in io.MODELS:
        local = [c for c in cells if c["model"] == model]
        if local:
            models.append(dict(model=model, benchmarks=len(local),
                               **{p: combine(local, p) for p in
                                  ("reference", "h5", "router", "oracle")}))
    macro = {p: combine(cells, p) for p in ("reference", "h5", "router", "oracle")}
    macro["router_quality_ci"] = macro_interval(
        [dict(v=c["router"]["quality_delta_pp"]) for c in cells], "v")
    macro["router_saving_ci"] = macro_interval(
        [dict(v=c["router"]["relative_saving_pct"]) for c in cells], "v")
    primary = (macro["router_quality_ci"]["ci_low"] > -EPSILON_PP and
               macro["router_saving_ci"]["ci_low"] > 0)
    summary = dict(status="completed_DEV_replay", goal="near-reference quality at lower complete cost",
                   primary_success=primary, epsilon_pp=EPSILON_PP,
                   eligible_model_benchmark_cells=len(cells),
                   eligible_skill_cells=len(selections),
                   active_skill_cells=sum(s["mode"] == "paid_h1_sequential" for s in selections),
                   macro=macro, models=models, elapsed_seconds=time.time()-started,
                   final_TEST_read=False, new_model_calls=0, gpu_count=0)
    save(OUT / "cells.json", cells)
    save(OUT / "summary.json", summary)
    protocol = dict(version=VERSION, date="2026-09-14", command=COMMAND,
        primary_goal="near-reference quality at lower complete execution cost",
        reference="TRAIN-average best fixed H0/H1/H2/H3 per model/benchmark/skill",
        sequential_cost="keep=H1; restart=H1 probe + full independent H0/H2/H3",
        source_gate=f"grouped TRAIN OOF quality LCB > -{EPSILON_PP} pp and relative-token-saving LCB > 0",
        selection="maximize source OOF relative saving among passing candidates; otherwise direct reference before probe",
        actions=list(ACTION_HARNESS), betas=list(BETAS),
        fixed_bandit_hyperparameters=FIXED_BANDIT,
        bootstrap_samples=BOOTSTRAP, seed=42, split_seed=42,
        cost_scope="complete returned-call tokens and calls; wall time unavailable",
        data_scope="E01 TRAIN/DEV historical replay; locked TEST excluded",
        oracle="DEV-observed cheapest paid-probe action within per-row 1pp of fixed reference",
        source_files={str((SOURCE_H5/"evaluated_decisions.jsonl.gz").relative_to(ROOT)):
                      sha256(SOURCE_H5/"evaluated_decisions.jsonl.gz")},
        new_model_calls=0, gpu_count=0)
    save(OUT / "protocol.json", protocol)
    save(OUT / "availability.json", availability)
    save(OUT / "audit.json", dict(status="pass", decisions=len(decisions),
        model_benchmark_cells=len(cells), skill_cells=len(selections),
        all_costs_finite=all(np.isfinite(r[k]) for r in decisions for k in
            ("reference_tokens", "router_tokens", "h5_tokens", "oracle_tokens")),
        fallback_charged_no_probe=all(r["router_tokens"] == r["reference_tokens"]
            for r in decisions if r["mode"] == "direct_reference_fallback"),
        restart_cost_includes_probe=True, dev_outcomes_used_for_selection=False,
        final_TEST_read=False, new_model_calls=0))
    plot(cells)
    write_report(summary, cells, availability)
    print(json.dumps(serial(summary), ensure_ascii=False))


if __name__ == "__main__":
    run()
