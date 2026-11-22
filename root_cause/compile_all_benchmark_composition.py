#!/usr/bin/env python3
"""Combine weighted AgentRx estimates with the frozen V3 failure ledger.

The four sampled benchmarks use the 2026-09-20 stratified AgentRx estimates.
The remaining benchmarks retain their existing V3 evidence labels. SimpleQA's
answer-level factual-recall and abstention hypotheses remain explicitly
provisional. H4 is emitted separately so the paper-facing H0--H3 inventory does
not silently mix privileged outcome feedback into deployable configurations.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
from collections import Counter, defaultdict
from pathlib import Path


CATEGORIES = [
    "procedural",
    "reasoning_planning",
    "execution_tool",
    "state_grounding",
    "horizon_termination",
    "factual_knowledge_recall",
    "unjustified_abstention_calibration",
    "evaluation_answer_contract",
    "undetermined",
]

LABELS = {
    "procedural": "Procedural",
    "reasoning_planning": "Reasoning",
    "execution_tool": "Execution/tool",
    "state_grounding": "State/grounding",
    "horizon_termination": "Horizon/termination",
    "factual_knowledge_recall": "Factual knowledge/recall",
    "unjustified_abstention_calibration": "Abstention/calibration",
    "evaluation_answer_contract": "Evaluation/answer contract",
    "undetermined": "Undetermined",
}

COLORS = {
    "procedural": "#4C78A8",
    "reasoning_planning": "#F58518",
    "execution_tool": "#E45756",
    "state_grounding": "#72B7B2",
    "horizon_termination": "#54A24B",
    "factual_knowledge_recall": "#B279A2",
    "unjustified_abstention_calibration": "#FF9DA6",
    "evaluation_answer_contract": "#9D755D",
    "undetermined": "#D9D9D9",
}

ORDER = [
    "Hotpot FullWiki",
    "LiveMath",
    "UCSB SOP",
    "SQuAD",
    "Hotpot Context",
    "Amazon",
    "Spreadsheet",
    "SimpleQA",
    "BigCode",
]

SAMPLED = {"Hotpot FullWiki", "Hotpot Context", "LiveMath", "SQuAD"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighted-summary", type=Path, required=True)
    parser.add_argument("--legacy-ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def blank_counts() -> Counter:
    return Counter({category: 0.0 for category in CATEGORIES})


def legacy_root(row: dict) -> tuple[str, bool]:
    root = row.get("primary_root")
    provisional = False
    if not root and row.get("benchmark") == "SimpleQA":
        candidate = row.get("provisional_root")
        if candidate in CATEGORIES:
            root = candidate
            provisional = True
    if root not in CATEGORIES:
        root = "undetermined"
    return root, provisional


def load_legacy(path: Path) -> tuple[dict, dict]:
    counts = defaultdict(blank_counts)
    provisional_counts = defaultdict(blank_counts)
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("observed_outcome") != "failure":
                continue
            benchmark = row["benchmark"]
            root, provisional = legacy_root(row)
            scopes = ["H0-H4", "H4" if row.get("harness") == "H4" else "H0-H3"]
            for scope in scopes:
                counts[(scope, benchmark)][root] += 1
                if provisional:
                    provisional_counts[(scope, benchmark)][root] += 1
    return counts, provisional_counts


def weighted_counts(summary: dict) -> dict:
    out = defaultdict(blank_counts)
    for key, scope in (("primary", "H0-H3"), ("privileged_h4", "H4")):
        for benchmark, data in summary[key]["benchmarks"].items():
            for root, value in data["roots"].items():
                out[(scope, benchmark)][root] = value["estimated_count"]
    for benchmark in SAMPLED:
        for root in CATEGORIES:
            out[("H0-H4", benchmark)][root] = (
                out[("H0-H3", benchmark)][root] + out[("H4", benchmark)][root]
            )
    return out


def compile_rows(weighted: dict, legacy: dict, provisional: dict) -> list[dict]:
    rows = []
    for scope in ("H0-H3", "H4", "H0-H4"):
        for benchmark in ORDER:
            source = weighted if benchmark in SAMPLED else legacy
            counts = source[(scope, benchmark)]
            failures = sum(counts.values())
            if failures == 0:
                continue
            method = "AgentRx weighted estimate" if benchmark in SAMPLED else "V3 evidence labels"
            if benchmark == "SimpleQA":
                method = "V3 evidence + provisional answer audit"
            row = {
                "scope": scope,
                "benchmark": benchmark,
                "failures": failures,
                "method": method,
                "categories": {},
            }
            for root in CATEGORIES:
                count = counts[root]
                row["categories"][root] = {
                    "count": count,
                    "percent": 100 * count / failures,
                    "provisional_count": provisional[(scope, benchmark)][root]
                    if benchmark not in SAMPLED
                    else 0,
                }
            rows.append(row)
    return rows


def fmt_percent(value: float, provisional: bool = False) -> str:
    if value == 0:
        text = "0.00%"
    elif value < 0.01:
        text = "<0.01%"
    else:
        text = f"{value:.2f}%"
    return text + ("*" if provisional else "")


def write_json(rows: list[dict], path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "status": "combined inventory; four weighted AgentRx benchmarks plus five frozen V3 benchmarks",
        "category_order": CATEGORIES,
        "benchmark_order": ORDER,
        "rows": rows,
        "limitations": [
            "AgentRx values are model-assisted, design-weighted estimates rather than human gold labels.",
            "SimpleQA factual-recall and abstention labels are answer-level provisional hypotheses.",
            "H4 uses privileged outcome feedback and is excluded from the main H0-H3 view.",
            "BigCode is retained for inventory completeness but excluded from the main paper analysis.",
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["scope", "benchmark", "failures", "method", "root", "count", "percent", "provisional_count"])
        for row in rows:
            for root in CATEGORIES:
                value = row["categories"][root]
                writer.writerow([
                    row["scope"], row["benchmark"], row["failures"], row["method"], root,
                    value["count"], value["percent"], value["provisional_count"],
                ])


def rows_for_scope(rows: list[dict], scope: str) -> list[dict]:
    lookup = {(row["scope"], row["benchmark"]): row for row in rows}
    return [lookup[(scope, benchmark)] for benchmark in ORDER if (scope, benchmark) in lookup]


def markdown_table(rows: list[dict], scope: str) -> list[str]:
    scoped = rows_for_scope(rows, scope)
    headers = ["Benchmark", "Failures"] + [LABELS[root] for root in CATEGORIES] + ["Evidence"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in scoped:
        cells = [row["benchmark"], f"{round(row['failures']):,}"]
        for root in CATEGORIES:
            value = row["categories"][root]
            cells.append(fmt_percent(value["percent"], value["provisional_count"] > 0))
        cells.append(row["method"])
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_markdown(rows: list[dict], path: Path) -> None:
    lines = [
        "# Complete nine-benchmark root-cause composition",
        "",
        "> Status: four benchmarks use stratified, design-weighted AgentRx judge-stage estimates; five retain the frozen V3 evidence inventory. These are not human gold labels.",
        "",
        "## Paper-facing inventory: H0–H3",
        "",
        "H4 is excluded because it uses privileged outcome feedback.",
        "",
        "![H0–H3 composition](figures/all_benchmark_failure_composition_h0_h3.svg)",
        "",
        *markdown_table(rows, "H0-H3"),
        "",
        "## Legacy-compatible inventory: H0–H4",
        "",
        "This table matches the denominator convention of the earlier full-ledger table. It is retained for audit continuity and should not be used as the main deployable-method result.",
        "",
        "![H0–H4 composition](figures/all_benchmark_failure_composition_h0_h4.svg)",
        "",
        *markdown_table(rows, "H0-H4"),
        "",
        "## Reading the table",
        "",
        "- `AgentRx weighted estimate`: Hotpot FullWiki, LiveMath, SQuAD, and Hotpot Context. Existing V3 evidence labels are retained exactly; unresolved rows are estimated from the 8,000-row stratified judge study.",
        "- `V3 evidence labels`: UCSB SOP, Amazon, Spreadsheet, and BigCode. These rows remain deterministic evidence inventories.",
        "- `V3 evidence + provisional answer audit`: SimpleQA. Values marked `*` are answer-level hypotheses, not trajectory-verified causes.",
        "- `Undetermined` remains a valid result when saved evidence cannot distinguish candidate causes. The low LiveMath identifiability must not be rewritten as evidence that reasoning failures are absent.",
        "- BigCode is displayed for completeness and remains excluded from the main paper analysis because its feedback/detail protocol is not comparable.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg(rows: list[dict], scope: str, path: Path) -> None:
    scoped = rows_for_scope(rows, scope)
    width, height = 1500, 760
    left, right, top = 230, 35, 105
    plot_width = width - left - right
    bar_h, gap = 42, 18
    title_scope = "H0–H3 deployable inventory" if scope == "H0-H3" else "H0–H4 legacy-compatible inventory"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#222}.title{font-size:24px;font-weight:700}.sub{font-size:14px;fill:#555}.lab{font-size:15px}.pct{font-size:12px;font-weight:700}.tick{font-size:12px;fill:#666}.legend{font-size:12px}</style>',
        f'<text x="{left}" y="35" class="title">Complete failure composition — {html.escape(title_scope)}</text>',
        f'<text x="{left}" y="60" class="sub">◆ weighted AgentRx estimate · * SimpleQA provisional answer labels · † BigCode inventory only</text>',
    ]
    for tick in range(0, 101, 20):
        x = left + plot_width * tick / 100
        parts.append(f'<line x1="{x:.1f}" y1="{top-8}" x2="{x:.1f}" y2="{top + len(scoped)*(bar_h+gap)-gap}" stroke="#ececec"/>')
        parts.append(f'<text x="{x:.1f}" y="{top-18}" text-anchor="middle" class="tick">{tick}%</text>')
    for i, row in enumerate(scoped):
        y = top + i * (bar_h + gap)
        suffix = " ◆" if row["benchmark"] in SAMPLED else (" *" if row["benchmark"] == "SimpleQA" else (" †" if row["benchmark"] == "BigCode" else ""))
        parts.append(f'<text x="{left-12}" y="{y+27}" text-anchor="end" class="lab">{html.escape(row["benchmark"] + suffix)}</text>')
        cursor = left
        for root in CATEGORIES:
            pct = row["categories"][root]["percent"]
            w = plot_width * pct / 100
            if w <= 0:
                continue
            parts.append(f'<rect x="{cursor:.2f}" y="{y}" width="{w:.2f}" height="{bar_h}" fill="{COLORS[root]}" stroke="white" stroke-width="0.6"/>')
            if pct >= 6:
                fill = "#333" if root == "undetermined" else "white"
                parts.append(f'<text x="{cursor+w/2:.2f}" y="{y+26}" text-anchor="middle" class="pct" fill="{fill}" style="fill:{fill}">{pct:.1f}</text>')
            cursor += w
    legend_y = top + len(scoped) * (bar_h + gap) + 18
    x = left
    for root in CATEGORIES:
        label = LABELS[root]
        item_w = 24 + max(92, len(label) * 7.3)
        if x + item_w > width - right:
            x = left
            legend_y += 28
        parts.append(f'<rect x="{x}" y="{legend_y}" width="15" height="15" fill="{COLORS[root]}"/>')
        parts.append(f'<text x="{x+21}" y="{legend_y+13}" class="legend">{html.escape(label)}</text>')
        x += item_w
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figures").mkdir(exist_ok=True)
    (args.output_dir / "results").mkdir(exist_ok=True)
    summary = json.loads(args.weighted_summary.read_text(encoding="utf-8"))
    legacy, provisional = load_legacy(args.legacy_ledger)
    rows = compile_rows(weighted_counts(summary), legacy, provisional)
    write_json(rows, args.output_dir / "results" / "all_benchmark_composition.json")
    write_csv(rows, args.output_dir / "results" / "all_benchmark_composition.csv")
    write_markdown(rows, args.output_dir / "all_benchmarks.md")
    write_svg(rows, "H0-H3", args.output_dir / "figures" / "all_benchmark_failure_composition_h0_h3.svg")
    write_svg(rows, "H0-H4", args.output_dir / "figures" / "all_benchmark_failure_composition_h0_h4.svg")


if __name__ == "__main__":
    main()
