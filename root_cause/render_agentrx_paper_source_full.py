"""Render the complete paper-source AgentRx sensitivity ledger and report."""
from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from agentrx_paper_source_full import OUT, SOURCE, LIVEMATH, ROOTS, stream_gzip

LABELS = [
    ("procedural", "Procedural"),
    ("reasoning_planning", "Reasoning/planning"),
    ("execution_tool", "Execution/tool"),
    ("state_grounding", "State/grounding"),
    ("horizon_termination", "Horizon/termination"),
    ("factual_knowledge_recall", "Factual knowledge/recall"),
    ("unjustified_abstention_calibration", "Abstention/calibration"),
    ("evaluation_answer_contract", "Evaluation/answer contract"),
    ("undetermined", "Undetermined"),
]
BENCHMARKS = ["Hotpot FullWiki", "Hotpot Context", "SQuAD", "Spreadsheet", "SimpleQA", "LiveMath", "UCSB SOP", "Amazon"]
COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#76B7B2", "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"]


def main() -> None:
    summary_path = OUT / "results/summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Run the full-cohort summarize command first")
    summary = json.loads(summary_path.read_text())
    judged = {}
    with (OUT / "results/judgments.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            judged[row["execution_id"]] = row
    if len(judged) != 1714 or summary["inference_errors"]:
        raise ValueError("All 1,714 judgments must be present without inference errors")
    livemath = {}
    for row in stream_gzip(LIVEMATH):
        root = "execution_tool" if row["evidence_status"] == "runtime_excluded" else row["best_root"]
        livemath[row["execution_id"]] = {"ambiguous": "undetermined", "reasoning": "reasoning_planning"}.get(root, root)
    merged = []
    before = Counter()
    after = Counter()
    per_benchmark = defaultdict(Counter)
    merged_path = OUT / "results/merged_source_roots.jsonl.gz"
    with gzip.open(merged_path, "wt", compresslevel=6) as target:
        for row in stream_gzip(SOURCE):
            if (row["benchmark"] == "BigCode" or row["skill"] != "NoSkill"
                    or row["harness"] != "H1" or row["budget"] != "Medium"
                    or int(row["repeat"]) != 1 or float(row["score"]) >= 1):
                continue
            root = row.get("primary_root") or row.get("provisional_root")
            if row["benchmark"] == "LiveMath":
                root = livemath.get(row["execution_id"], "undetermined")
            old = root if root in ROOTS else "undetermined"
            before[old] += 1
            if old == "undetermined":
                judgment = judged[row["execution_id"]]
                new = judgment.get("paper1_root") or "undetermined"
                origin = "AgentRx model-assisted judge, no human audit"
            else:
                new = old
                origin = f"frozen source label: {row.get('root_tier', 'LiveMath override')}"
            after[new] += 1
            per_benchmark[row["benchmark"]][new] += 1
            record = {
                "execution_id": row["execution_id"], "benchmark": row["benchmark"],
                "task_id": row["task_id"], "model": row["model"],
                "source_score": row["score"], "frozen_root": old,
                "candidate_root": new, "candidate_root_origin": origin,
            }
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            merged.append(record)
    if len(merged) != 3939 or before["undetermined"] != 1714:
        raise ValueError("Merged ledger does not match the frozen paper source cohort")
    merged_summary = {
        "n": len(merged), "frozen_root_counts": dict(before),
        "candidate_root_counts": dict(after), "by_benchmark": {
            bench: {"n": sum(per_benchmark[bench].values()), "candidate_root_counts": dict(per_benchmark[bench])}
            for bench in BENCHMARKS
        },
        "warning": "Candidate AgentRx labels are post-hoc model-assisted hypotheses, not human-gold or deployment-valid diagnoses.",
    }
    (OUT / "results/merged_source_summary.json").write_text(json.dumps(merged_summary, ensure_ascii=False, indent=2) + "\n")
    # Plot only the previously unassigned cohort; frozen roots are not model-judged.
    order = [bench for bench in BENCHMARKS if bench in summary["by_benchmark"]]
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    left = np.zeros(len(order), dtype=float)
    for (key, label), color in zip(LABELS, COLORS):
        values = np.array([100 * summary["by_benchmark"][bench]["label_counts"].get(key, 0)
                           / summary["by_benchmark"][bench]["n"] for bench in order])
        if not values.any():
            continue
        ax.barh(order, values, left=left, label=label, color=color, edgecolor="white", linewidth=.4)
        left += values
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Share of previously unassigned source failures (%)")
    ax.set_title("AgentRx judge hypotheses for all 1,714 previously unassigned paper sources")
    ax.grid(axis="x", color="#dddddd", alpha=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "root_distribution.svg", bbox_inches="tight")
    fig.savefig(OUT / "root_distribution.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    lines = [
        "# Complete AgentRx judge pass on the paper source failures", "",
        "## Scope and status", "",
        "The frozen repeat-1 `NoSkill + H1 + Medium` source has **3,939 failed executions**. "
        "Its **2,225 pre-existing root labels remain unchanged**. All **1,714 previously unassigned** "
        "source failures were passed through the pinned local AgentRx judge stage: "
        f"**{summary['judge_origins'].get('reused_stratified_20260920', 0)}** exact-ID judgments "
        f"were reused from 2026-09-20 and **{summary['judge_origins'].get('new_20260923', 0)}** were newly run. "
        f"The final ledger has **{summary['inference_errors']} inference errors**.", "",
        f"The judge proposed an eight-class root for **{summary['new_judge_assigned']:,}/1,714** "
        f"formerly unassigned sources; **{summary['still_undetermined']:,}** remain `Undetermined`. "
        "These are **model-assisted causal hypotheses, not human-audited labels**. "
        "The paper's original evidence-backed main table has not been overwritten.", "",
        "![AgentRx candidate root distribution](root_distribution.svg)", "",
        "## Previously unassigned cohort: judge outputs", "",
        "| Benchmark | n | Eight-class candidate | Still undetermined | Most frequent candidate |", "|---|---:|---:|---:|---|",
    ]
    for bench in order:
        entry = summary["by_benchmark"][bench]
        counts = Counter(entry["label_counts"])
        top = counts.copy()
        top.pop("undetermined", None)
        label, n = top.most_common(1)[0] if top else ("—", 0)
        undetermined = counts["undetermined"]
        lines.append(f"| {bench} | {entry['n']:,} | {entry['n']-undetermined:,} "
                     f"({entry['assigned_percent']:.1f}%) | {undetermined:,} | {label} ({n:,}) |")
    lines.extend(["", "## Combined source-cohort sensitivity", "",
                  "The following counts combine frozen pre-existing roots with newly judged candidate roots. "
                  "They are a **sensitivity view**, because the provenance and validation of the two label tiers differ.", "",
                  "| Root | Frozen labels | With AgentRx candidates |", "|---|---:|---:|"])
    for key, label in LABELS:
        lines.append(f"| {label} | {before[key]:,} | {after[key]:,} |")
    lines.extend(["", "## Configuration and evidence boundary", "",
                  "- Source tasks: repeat 1, `NoSkill + H1 + Medium`; BigCode excluded. The judge reads only the source trajectory and source reference/evaluator evidence, not matched intervention outcomes.",
                  "- Judge: local `Qwen/Qwen3.5-9B` pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, temperature 0, thinking disabled, 1,024 completion tokens, strict JSON schema; 128-token compact fallback for errors.",
                  "- Runtime: four single-GPU vLLM services on GPUs 4–7, ports 8104–8107, 16 concurrent requests, model length 65,536. The new benchmark adapters cover Spreadsheet and SimpleQA; all 1,640 pending cases passed offline adapter validation before inference.",
                  "- Existing 2,225 roots include multiple evidence tiers and the separate LiveMath audit; they are not all human-gold either. The candidate merge does not remove the need for double-blind human adjudication.",
                  "- The judge receives post-hoc reference/evaluator evidence unavailable to a deployed agent. Therefore its labels cannot be used as a prospective router input without a new deployment-valid prediction stage.",
                  "- Local raw judgments and minimal merged source ledger are saved under `results/`; `resolved_config.json` and `qwen_runtime_config.json` freeze the effective settings. Do not treat judge agreement with prior automated labels as human accuracy.",
                  "", "## Files", "",
                  "- `results/judgments.jsonl`: all 1,714 per-execution judge outputs, each retaining exact execution ID and reuse provenance.",
                  "- `results/merged_source_roots.jsonl.gz`: 3,939-row minimal source ledger with frozen and candidate roots kept separate.",
                  "- `results/summary.json` and `results/merged_source_summary.json`: aggregate machine-readable counts.",
                  "- `sample_manifest.jsonl.gz`: frozen full-cohort manifest (inclusion probability 1).",
                  "- `root_distribution.svg` / `.png`: candidate labels within the previously unassigned cohort.",
                  ""])
    lines.extend([
        "## Qwen Runtime Configuration", "",
        "| Field | Effective value |", "|---|---|",
        "| Judge model / revision | Qwen/Qwen3.5-9B / `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |",
        "| Backend / endpoint | Local vLLM 0.23.0, `127.0.0.1:8104–8107/v1` |",
        "| GPU / parallelism | GPUs 4–7; 4 single-GPU servers; 16 concurrent requests |",
        "| Temperature / thinking | 0.0 / `chat_template_kwargs.enable_thinking=false` |",
        "| Max completion tokens / timeout | 1,024; 128 compact retry / 180 s |",
        "| vLLM serve options | bfloat16, tensor parallel 1, max model length 65,536, memory utilization .90, max sequences 12, seed 42, auto tool choice with `qwen3_xml`, FlashInfer sampler disabled |",
        "| Data / split | Frozen benchmark TEST source executions only; no train/validation examples were used to select labels or adapt the judge. No new agent rollout occurred. |",
        "| Intentional override from 2026-09-20 judge run | Four idle endpoints instead of eight; Spreadsheet and SimpleQA source-evidence adapters added. Judge model, prompt, taxonomy, temperature, and admissibility rules remain as documented. |",
        "", "## Run accounting and interpretation", "",
        f"The main new-row judge stage took about 561 s for 1,640 rows; 10 JSON-parse failures were resolved by compact fallback. The final results contain {summary['usage_lower_bound']['total_tokens']:,} retained request tokens across all 1,714 rows (including the 74 reused judgments). Discarded parse-retry attempts are not fully recorded, so this is a token lower bound. No API model or new evaluated-agent call was made.",
        "",
        "The 790 FullWiki `Factual knowledge/recall` candidates are particularly fragile. A spot-check found judge rationales that describe missing search (`65df9316324e8f21be05cf1d`) or a correct answer with evaluation disagreement (`2e31449ee3c41aecc0b1ebd9`) while assigning the factual class. This is an error-detection signal, not a quantified judge accuracy estimate. The FullWiki root split must be human-audited before being promoted to a paper mechanism claim.",
        "",
        "Because this is a complete judge pass over the previously missing source rows, no sampling weights are needed for the candidate distribution. The main uncertainty is label validity and localization, which these counts and a task bootstrap cannot resolve.",
        "",
    ])
    (OUT / "analysis.md").write_text("\n".join(lines))
    print(f"Rendered {OUT / 'analysis.md'}")


if __name__ == "__main__":
    main()
