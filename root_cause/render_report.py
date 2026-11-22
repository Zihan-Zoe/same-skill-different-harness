"""Render the full root-cause batch summary without rereading raw trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "paper1-root-cause-evidence-v1"
import matplotlib.pyplot as plt

from pipeline import REPO, ROOTS


SUMMARY = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_summary.json"
REPORT = REPO / "iclr_paper/eval/20260919/agentrx_full/analysis.md"
FIGURES = REPORT.parent / "figures"
ORDER = (
    "Hotpot FullWiki", "LiveMath", "UCSB SOP", "SQuAD", "Hotpot Context",
    "Amazon", "Spreadsheet", "SimpleQA", "BigCode",
)
DISPLAY = {
    "procedural": "Procedural", "reasoning_planning": "Reasoning",
    "execution_tool": "Execution/tool", "state_grounding": "State/grounding",
    "horizon_termination": "Horizon/termination",
    "factual_knowledge_recall": "Factual knowledge/recall",
    "unjustified_abstention_calibration": "Abstention/calibration",
    "evaluation_answer_contract": "Evaluation/answer contract",
}


def percentage(count: int, denominator: int) -> str:
    value = 100 * count / denominator
    return "<0.01%" if count and value < 0.005 else f"{value:.2f}%"


def render(summary: dict) -> None:
    if not summary["complete"]:
        raise ValueError("refuse to render a partial run as the final report")
    totals = summary["totals"]
    bench = summary["by_benchmark"]
    roots = summary["root_by_benchmark"]
    root_totals = {r: sum(roots[b].get(r, 0) for b in ORDER) for r in ROOTS}
    FIGURES.mkdir(parents=True, exist_ok=True)
    groups = (
        ("Localized direct", "localized_direct", "#237a57"),
        ("Prior evidence", "v3_evidence_unlocalized", "#5a93bc"),
        ("Provisional answer", "provisional_answer", "#e0ad45"),
        ("Candidate only", "candidate_only", "#a687c9"),
        ("Undetermined", "undetermined", "#b5bac0"),
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.5), constrained_layout=True)
    left = [0.0] * len(ORDER)
    for label, key, color in groups:
        values = [100 * bench[b].get(key, 0) / bench[b]["failures"] for b in ORDER]
        ax.barh(ORDER, values, left=left, label=label, color=color)
        left = [a + v for a, v in zip(left, values)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of failed executions (%)")
    ax.set_title("Automated root-cause evidence coverage across nine benchmarks")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    for ext in ("svg", "png"):
        options = {"metadata": {"Date": None}} if ext == "svg" else {}
        fig.savefig(FIGURES / f"evidence_coverage.{ext}", dpi=180, **options)
    svg = FIGURES / "evidence_coverage.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)

    lines = [
        "# Full nine-benchmark root-cause triage",
        "",
        "The frozen ledger contains **{:,} executions** and **{:,} observed failures**. Every source file was readable after expanding the GPT-5.6 and Sonnet 5 archives. This run uses deterministic trajectory adapters and guarded checks; it makes **zero model calls and zero human adjudications**. These are automated evidence tiers, not verified causal labels or localization-accuracy estimates.".format(
            totals["executions"], totals["failures"]),
        "",
        "![Evidence coverage by benchmark](figures/evidence_coverage.svg)",
        "",
        "## Coverage",
        "",
        "| Benchmark | Executions | Failures | Localized direct | Prior evidence | Answer provisional | Candidate only | Undetermined |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in ORDER:
        c = bench[b]
        lines.append("| {} | {:,} | {:,} | {:,} | {:,} | {:,} | {:,} | {:,} |".format(
            b, c["executions"], c["failures"], c.get("localized_direct", 0),
            c.get("v3_evidence_unlocalized", 0), c.get("provisional_answer", 0),
            c.get("candidate_only", 0), c.get("undetermined", 0)))
    lines += [
        "",
        "**Localized direct + prior evidence** is the evidence-linked automated-label count, not human-verified causal prevalence. `Answer provisional` does not become a confirmed root. `Candidate only` means a violation was logged but its causal role could not be established. `Undetermined` means the saved trajectory has no decisive root evidence.",
        "",
        "Across all failures, **{:,} ({:.1f}%)** have an evidence-linked top-level label; **{:,} ({:.1f}%)** retain a provisional answer-based hypothesis; **{:,} ({:.1f}%)** remain candidate-only or undetermined. No new semantic label is invented for an answer-only failure.".format(
            totals.get("localized_direct", 0) + totals.get("v3_evidence_unlocalized", 0),
            100 * (totals.get("localized_direct", 0) + totals.get("v3_evidence_unlocalized", 0)) / totals["failures"],
            totals.get("provisional_answer", 0), 100 * totals.get("provisional_answer", 0) / totals["failures"],
            totals.get("candidate_only", 0) + totals.get("undetermined", 0),
            100 * (totals.get("candidate_only", 0) + totals.get("undetermined", 0)) / totals["failures"]),
        "",
        "## Eight-root distribution among evidence-linked failures",
        "",
        "Counts below use only `Localized direct` and `Prior evidence`. They are not normalized causal prevalence across tasks, because source traces differ in observability, H4 and correlated repeats are present, and no manual gold adjudication was performed.",
        "",
        "| Benchmark | " + " | ".join(DISPLAY[r] for r in ROOTS) + " | Unknown/provisional |",
        "|---|" + "---:|" * (len(ROOTS) + 1),
    ]
    model_lines = [
        "## Model coverage", "",
        "| Model | Failures | Evidence-linked | Answer provisional | Candidate/undetermined |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, c in sorted(summary["by_model"].items()):
        model_lines.append("| {} | {:,} | {:,} | {:,} | {:,} |".format(
            model, c["failures"], c.get("localized_direct", 0) +
            c.get("v3_evidence_unlocalized", 0), c.get("provisional_answer", 0),
            c.get("candidate_only", 0) + c.get("undetermined", 0)))
    model_lines += [""]
    root_header = lines.index("## Eight-root distribution among evidence-linked failures")
    lines[root_header:root_header] = model_lines
    for b in ORDER:
        c = roots[b]
        lines.append("| {} | {} | {:,} |".format(
            b, " | ".join(f"{c.get(r, 0):,}" for r in ROOTS), c.get("undetermined", 0)))
    provisional = summary.get("provisional_by_benchmark", {})
    lines += [
        "",
        "## Per-benchmark root-cause percentage matrix",
        "",
        "The denominator is the number of **failed executions within each benchmark**, including all models, configurations, budgets, and repeats in the frozen ledger. An asterisk marks a **provisional answer-based hypothesis**, not an evidence-linked root. `Undetermined` includes candidate-only cases but excludes the starred SimpleQA hypotheses. Rounded entries may not sum to exactly 100%.",
        "",
        "| Benchmark | Failed n | " + " | ".join(DISPLAY[r] for r in ROOTS) + " | Undetermined |",
        "|---|---:|" + "---:|" * (len(ROOTS) + 1),
    ]
    for b in ORDER:
        n = bench[b]["failures"]
        confirmed = roots[b]
        tentative = provisional.get(b, {})
        unresolved = confirmed.get("undetermined", 0) - sum(tentative.values())
        if unresolved < 0 or sum(confirmed.values()) != n:
            raise AssertionError(f"root partition mismatch for {b}")
        values = []
        for root in ROOTS:
            value = percentage(confirmed.get(root, 0) + tentative.get(root, 0), n)
            values.append(value + ("*" if tentative.get(root, 0) else ""))
        label = "BigCode†" if b == "BigCode" else b
        lines.append("| {} | {:,} | {} | {} |".format(
            label, n, " | ".join(values), percentage(unresolved, n)))
    lines += [
        "",
        "`0.00%` means no execution was assigned that category at the stated evidence tier; it does **not** show that the mechanism never occurred. †BigCode is retained for coverage but excluded from the main mechanism claims.",
    ]
    lines += [
        "",
        "| Root | Evidence-linked failures | Share of all failures |",
        "|---|---:|---:|",
    ]
    for r in ROOTS:
        lines.append("| {} | {:,} | {:.2f}% |".format(
            DISPLAY[r], root_totals[r], 100 * root_totals[r] / totals["failures"]))
    if any(provisional.values()):
        lines += ["", "### Provisional answer-based hypotheses", "",
                  "These are explicitly excluded from the confirmed distribution above.", "",
                  "| Benchmark | Factual knowledge/recall | Abstention/calibration |",
                  "|---|---:|---:|"]
        for b in ORDER:
            p = provisional.get(b, {})
            if p:
                lines.append("| {} | {:,} | {:,} |".format(
                    b, p.get("factual_knowledge_recall", 0),
                    p.get("unjustified_abstention_calibration", 0)))
    lines += [
        "",
        "## Interpretation and limits",
        "",
        f"- Direct terminal/artifact evidence localized **{totals.get('localized_direct', 0):,}** failures; all already had a v3 label, so this improves localization rather than resolving new unknowns. The previous v3 audit supplies **{totals.get('v3_evidence_unlocalized', 0):,}** further evidence-linked labels without new decisive-step localization. The newly localized root differs from v3 on **{totals.get('direct_vs_v3_disagreement', 0):,}** rows; both labels remain in the local row ledger for review.",
        "- SimpleQA answer-based `Factual knowledge/recall` and `Abstention/calibration` hypotheses remain provisional. A wrong answer alone cannot establish a latent knowledge deficit; an explicit abstention alone cannot establish unjustified calibration failure.",
        "- Hotpot FullWiki search/open errors are logged as candidates unless the trace proves they were decisive. A failed final answer without a visible grounding or reasoning step remains undetermined. Hidden-test failure in BigCode is not automatically a reasoning root.",
        "- UCSB evaluator flags can establish a prior evidence label, but they do not localize the earliest decisive trajectory step. H4 uses privileged feedback and BigCode is excluded from the main mechanism claims.",
        "",
        "## Reproduction and outputs",
        "",
        "```bash",
        "UV_CACHE_DIR=/tmp/uv_cache_paper1 uv run --no-project python paper1_final_implenment/root_cause/batch.py",
        "UV_CACHE_DIR=/tmp/uv_cache_paper1 uv run --no-project python paper1_final_implenment/root_cause/render_report.py",
        "```",
        "",
        "- Full row ledger (local-only): `iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz`.",
        "- Aggregate JSON: `iclr_paper/eval/20260919/agentrx_full/results/root_cause_summary.json`.",
        "- Source ledger: `iclr_paper/eval/20260919/root_cause_audit_v3/results/row_annotations.jsonl.gz`.",
        "- Normalization and guards: `paper1_final_implenment/root_cause/pipeline.py`.",
        "- Expanded raw-output directories at repository root: `paper1_cross_model_openai_gpt56_sol_outputs_20260906/` and `paper1_cross_model_claude_sonnet5_outputs_20260903/`. The original archives remain under `outputs/cross_model/` and the expanded raw outputs are Git-ignored.",
        "",
    ]
    REPORT.write_text("\n".join(lines))


if __name__ == "__main__":
    render(json.loads(SUMMARY.read_text()))
