"""Normalize and audit the collaborator API budget-sweep token report.

This script does not infer per-task cost. It preserves the uploaded benchmark
attribution, verifies its arithmetic, and independently reconciles model-level
totals against the provider audit ledgers when those ledgers are available.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "paper_router/resuslts/API_cost_audit_v1"
DEFAULT_REPORT = ROOT / "paper_router/report/API_cost_audit_v1"
RAW_SOURCE = ROOT / "outputs/cross_model/token_cost_metadata/incoming/TOKEN_USAGE_BY_BENCHMARK.md"
SNAPSHOT_SOURCE = DEFAULT_RESULTS / "source_report.md"
DEFAULT_SOURCE = RAW_SOURCE if RAW_SOURCE.exists() else SNAPSHOT_SOURCE
DEFAULT_RUNS = ROOT / "outputs/cross_model/paper1_api_budget_repeat1_outputs_20260911/runs"

MODEL_IDS = {
    "Claude Sonnet 4.6": "sonnet46",
    "Claude Sonnet 5": "sonnet5",
    "OpenAI GPT-5.6 sol": "gpt56",
}
COMPONENTS = ("input", "output", "cache_read", "cache_write")

# Standard-tier, US Geo / us.* inference-profile prices in USD per 1M tokens.
# The sweep ran in us-east-1 through bedrock-runtime using us.* model IDs.
PRICING = {
    "sonnet46": {
        "input": 3.30,
        "output": 16.50,
        "cache_read": 0.33,
        "cache_write": 4.125,
        "price_scope": "AWS Bedrock Standard, US Geo CRIS",
        "source_url": "https://www-cdn.anthropic.com/files/4zrzovbb/website/3684c2faafb97418665782cea0001f439f74b1d2.pdf",
    },
    "sonnet5": {
        "input": 2.20,
        "output": 11.00,
        "cache_read": 0.22,
        "cache_write": None,
        "price_scope": "Claude Sonnet 5 permanent price with 1.1x US-only multiplier",
        "source_url": "https://www.anthropic.com/news/claude-sonnet-5",
    },
    "gpt56": {
        "input": 4.40,
        "output": 22.00,
        "cache_read": 0.44,
        "cache_write": 5.50,
        "price_scope": "AWS Bedrock Standard, US Geo CRIS, short context (<=272K)",
        "source_url": "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-sol.html",
    },
}


def clean_cell(value: str) -> str:
    value = re.sub(r"[`*]", "", value)
    return value.strip()


def parse_int(value: str) -> int:
    value = clean_cell(value).replace(",", "")
    return int(value)


def table_rows(lines: list[str], start_heading: str, end_heading: str) -> list[list[str]]:
    start = next(i for i, line in enumerate(lines) if line.strip() == start_heading)
    end = next(i for i, line in enumerate(lines[start + 1 :], start + 1) if line.strip() == end_heading)
    rows: list[list[str]] = []
    for line in lines[start + 1 : end]:
        if not line.startswith("|") or re.match(r"^\|[-:| ]+\|?$", line):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


# The uploaded collaborator report is written in Chinese; its headings and table
# labels are matched verbatim, so they are kept here as Unicode escapes.
H_TOTALS = "## \u603b\u8ba1"  # "## Totals"
H_BENCHMARK_MODEL = "## \u6bcf\u4e2a benchmark \u00d7 \u6bcf\u4e2a\u6a21\u578b"  # "## Each benchmark x each model"
H_THREE_NOTES = "## \u4e09\u6761\u5fc5\u987b\u4e00\u8d77\u8bfb\u7684\u8bf4\u660e"  # "## Three notes that must be read together"
H_UNMATCHED = "### 3. spreadsheet \u4e0e ucsb \u7684\u62c6\u5206\u65b9\u6cd5"  # "### 3. How spreadsheet and ucsb are split"
H_COST = "## \u6210\u672c\u8ba1\u7b97"  # "## Cost calculation"
LABEL_MODEL = "\u6a21\u578b"  # "Model" (table header cell)
LABEL_THREE_MODEL_TOTAL = "\u4e09\u6a21\u578b\u5408\u8ba1"  # "Three-model total" (table row)


def parse_report(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    total_rows = table_rows(lines, H_TOTALS, H_BENCHMARK_MODEL)
    totals = []
    for row in total_rows:
        if len(row) != 7 or clean_cell(row[0]) in {LABEL_MODEL, LABEL_THREE_MODEL_TOTAL}:
            continue
        model = clean_cell(row[0])
        if model not in MODEL_IDS:
            continue
        totals.append(
            {
                "model_id": MODEL_IDS[model],
                "model_display": model,
                "calls": parse_int(row[1]),
                "input": parse_int(row[2]),
                "output": parse_int(row[3]),
                "cache_read": parse_int(row[4]),
                "cache_write": parse_int(row[5]),
                "total_tokens": parse_int(row[6]),
            }
        )

    benchmark_rows = table_rows(lines, H_BENCHMARK_MODEL, H_THREE_NOTES)
    benchmark_records = []
    current_benchmark = None
    timestamp_only = False
    for row in benchmark_rows:
        if len(row) != 8 or clean_cell(row[0]) == "benchmark":
            continue
        if clean_cell(row[0]):
            timestamp_only = "`*`" in row[0]
            current_benchmark = clean_cell(row[0]).replace(" ", "")
        model = clean_cell(row[1])
        if current_benchmark is None or model not in MODEL_IDS:
            continue
        benchmark_records.append(
            {
                "benchmark": current_benchmark,
                "model_id": MODEL_IDS[model],
                "model_display": model,
                "calls": parse_int(row[2]),
                "input": parse_int(row[3]),
                "output": parse_int(row[4]),
                "cache_read": parse_int(row[5]),
                "cache_write": parse_int(row[6]),
                "total_tokens": parse_int(row[7]),
                "attribution": "timestamp_only" if timestamp_only else "report_attributed",
            }
        )

    unmatched_rows = table_rows(lines, H_UNMATCHED, H_COST)
    unmatched = []
    for row in unmatched_rows:
        if len(row) != 3 or clean_cell(row[0]) == LABEL_MODEL:
            continue
        model = clean_cell(row[0])
        if model not in MODEL_IDS:
            continue
        unmatched.append(
            {
                "model_id": MODEL_IDS[model],
                "model_display": model,
                "calls": parse_int(row[1]),
                "total_tokens": parse_int(row[2]),
            }
        )

    return {
        "schema_version": 1,
        "scope": {
            "models": 3,
            "benchmarks": 9,
            "harnesses": ["H1", "H2"],
            "budgets": ["Low", "Medium", "High"],
            "arms": 4,
            "repeats": 1,
            "expected_cells": 648,
            "expected_test_executions": 134_784,
        },
        "source": {
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "provenance": "collaborator-uploaded Markdown derived from provider_audit.jsonl",
        },
        "model_totals_attributed": totals,
        "benchmark_model_attribution": benchmark_records,
        "unattributed": unmatched,
    }


def audit_provider_ledger(path: Path) -> dict:
    aggregate = defaultdict(int)
    all_lines = 0
    failed_lines = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            all_lines += 1
            record = json.loads(line)
            if not record.get("ok"):
                failed_lines += 1
                continue
            aggregate["calls"] += 1
            usage = record.get("usage") or {}
            aggregate["input"] += int(usage.get("inputTokens") or 0)
            aggregate["output"] += int(usage.get("outputTokens") or 0)
            aggregate["cache_read"] += int(usage.get("cacheReadInputTokens") or 0)
            aggregate["cache_write"] += int(usage.get("cacheWriteInputTokens") or 0)
            aggregate["total_tokens"] += int(usage.get("totalTokens") or 0)
    return {"all_lines": all_lines, "failed_lines": failed_lines, **dict(aggregate)}


def usd_cost(row: dict, model_id: str) -> tuple[float, dict[str, float]]:
    rates = PRICING[model_id]
    components = {}
    for key in COMPONENTS:
        tokens = int(row.get(key) or 0)
        rate = rates[key]
        if tokens and rate is None:
            raise ValueError(f"nonzero {key} tokens have no verified price for {model_id}")
        components[key] = tokens * float(rate or 0) / 1_000_000
    return sum(components.values()), components


def attach_attributed_costs(data: dict) -> None:
    data["pricing"] = {
        "currency": "USD",
        "unit": "per_1m_tokens",
        "effective_for_experiment_date": "2026-09-11",
        "retrieved_on": "2026-09-20",
        "models": PRICING,
    }
    for collection in (data["model_totals_attributed"], data["benchmark_model_attribution"]):
        for row in collection:
            total, components = usd_cost(row, row["model_id"])
            row["estimated_usd"] = round(total, 9)
            row["usd_components"] = {key: round(value, 9) for key, value in components.items()}


def validate(data: dict, runs_dir: Path) -> dict:
    errors = []
    checks = []
    totals = {row["model_id"]: row for row in data["model_totals_attributed"]}
    unmatched = {row["model_id"]: row for row in data["unattributed"]}
    by_model = defaultdict(lambda: defaultdict(int))

    for row in data["benchmark_model_attribution"]:
        expected_total = sum(row[key] for key in COMPONENTS)
        if expected_total != row["total_tokens"]:
            errors.append(f"component sum mismatch: {row['model_id']} {row['benchmark']}")
        for key in ("calls", "input", "output", "cache_read", "cache_write", "total_tokens"):
            by_model[row["model_id"]][key] += row[key]
        by_model[row["model_id"]]["estimated_usd"] += row["estimated_usd"]

    ledgers = {}
    for model_id, reported in totals.items():
        for key in ("calls", "input", "output", "cache_read", "cache_write", "total_tokens"):
            passed = by_model[model_id][key] == reported[key]
            checks.append({"check": f"benchmark_rows_sum_to_attributed_{key}", "model_id": model_id, "passed": passed})
            if not passed:
                errors.append(f"benchmark {key} sum mismatch: {model_id}")
        usd_passed = abs(by_model[model_id]["estimated_usd"] - reported["estimated_usd"]) < 1e-6
        checks.append({"check": "benchmark_rows_sum_to_attributed_estimated_usd", "model_id": model_id, "passed": usd_passed})
        if not usd_passed:
            errors.append(f"benchmark estimated_usd sum mismatch: {model_id}")

        ledger_path = runs_dir / model_id / "provider_audit.jsonl"
        if ledger_path.exists():
            ledger = audit_provider_ledger(ledger_path)
            ledger_cost, ledger_components = usd_cost(ledger, model_id)
            ledger["estimated_usd"] = round(ledger_cost, 9)
            ledger["usd_components"] = {key: round(value, 9) for key, value in ledger_components.items()}
            ledgers[model_id] = {"path": str(ledger_path.relative_to(ROOT)), **ledger}
            expected_calls = reported["calls"] + unmatched[model_id]["calls"]
            expected_tokens = reported["total_tokens"] + unmatched[model_id]["total_tokens"]
            for key, expected, actual in (
                ("successful_calls", expected_calls, ledger["calls"]),
                ("total_tokens", expected_tokens, ledger["total_tokens"]),
            ):
                passed = expected == actual
                checks.append({"check": f"report_plus_unattributed_equals_provider_{key}", "model_id": model_id, "passed": passed})
                if not passed:
                    errors.append(f"provider {key} mismatch: {model_id}")
        else:
            ledgers[model_id] = {"path": str(ledger_path), "available": False}
            errors.append(f"provider ledger unavailable: {model_id}")

    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "checks": checks,
        "provider_ledgers": ledgers,
        "important_limit": (
            "Model-level provider totals are independently reconciled. Benchmark attribution is preserved "
            "from the collaborator report; it is not a per-task billing ledger."
        ),
    }


def write_csv(data: dict, path: Path) -> None:
    fields = ["benchmark", "model_id", "model_display", "calls", *COMPONENTS, "total_tokens", "estimated_usd", "attribution"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in data["benchmark_model_attribution"]:
            writer.writerow({key: row[key] for key in fields})


def svg_figure(data: dict, path: Path) -> None:
    totals = data["model_totals_attributed"]
    colors = {"input": "#4C78A8", "output": "#F58518", "cache_read": "#54A24B", "cache_write": "#E45756"}
    width, height = 900, 450
    left, top, plot_w, plot_h = 105, 55, 735, 285
    maximum = max(row["total_tokens"] for row in totals)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#222}.t{font-size:20px;font-weight:600}.a{font-size:12px}.l{font-size:13px}</style>',
        '<text class="t" x="450" y="28" text-anchor="middle">API budget sweep: attributed provider tokens</text>',
    ]
    for tick in range(0, 501, 100):
        x = left + plot_w * (tick * 1_000_000 / maximum)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#ddd"/>')
        parts.append(f'<text class="a" x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle">{tick}M</text>')
    bar_h = 54
    for idx, row in enumerate(totals):
        y = top + 25 + idx * 88
        parts.append(f'<text class="l" x="{left-10}" y="{y+bar_h/2+4}" text-anchor="end">{html.escape(row["model_display"])}</text>')
        x = left
        for key in COMPONENTS:
            w = plot_w * row[key] / maximum
            parts.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{colors[key]}"/>')
            x += w
        parts.append(f'<text class="l" x="{x+7:.1f}" y="{y+bar_h/2+4}">{row["total_tokens"]/1e6:.1f}M</text>')
    legend_y = 395
    legend_labels = {"input": "input", "output": "output", "cache_read": "cache read", "cache_write": "cache write"}
    x = 145
    for key in COMPONENTS:
        parts.append(f'<rect x="{x}" y="{legend_y}" width="16" height="12" fill="{colors[key]}"/>')
        parts.append(f'<text class="a" x="{x+22}" y="{legend_y+11}">{legend_labels[key]}</text>')
        x += 165
    parts.append('<text class="a" x="450" y="435" text-anchor="middle">Token classes have different prices; bar length is not dollar cost.</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def report_markdown(data: dict, validation: dict) -> str:
    totals = data["model_totals_attributed"]
    unmatched = {row["model_id"]: row for row in data["unattributed"]}
    ledgers = validation["provider_ledgers"]
    lines = [
        "# API Budget Sweep Token Cost Audit v1",
        "",
        "This report normalizes the three-model budget sweep token table uploaded by a collaborator and reconciles it against the raw provider audit ledgers. It fills in **sweep-level and benchmark-level resource statistics**; it is still not a complete action-level per-task cost ledger for the Router.",
        "",
        "![Provider token components](token_components.svg)",
        "",
        "## Ledger Results",
        "",
        "| Model | Attributed calls | Attributed tokens | Attributed USD | Provider total tokens | Provider total USD | Token attribution coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in totals:
        ledger = ledgers[row["model_id"]]
        missing = unmatched[row["model_id"]]["total_tokens"]
        coverage = row["total_tokens"] / ledger["total_tokens"]
        lines.append(
            f"| {row['model_display']} | {row['calls']:,} | {row['total_tokens']:,} | ${row['estimated_usd']:,.2f} | "
            f"{ledger['total_tokens']:,} | ${ledger['estimated_usd']:,.2f} | {coverage:.2%} |"
        )
    attributed_total = sum(row["total_tokens"] for row in totals)
    provider_total = sum(row["total_tokens"] for row in ledgers.values())
    lines.extend(
        [
            f"| **Total** | **{sum(row['calls'] for row in totals):,}** | **{attributed_total:,}** | "
            f"**${sum(row['estimated_usd'] for row in totals):,.2f}** | **{provider_total:,}** | "
            f"**${sum(row['estimated_usd'] for row in ledgers.values()):,.2f}** | **{attributed_total/provider_total:.2%}** |",
            "",
            f"Audit status: **{validation['status'].upper()}**. Summing the benchmark rows matches the report's attributed totals; attributed plus unattributed matches the successful-call totals of the three `provider_audit.jsonl` ledgers.",
            "",
            "## Benchmark × Model",
            "",
            "Full normalized rows are in [`token_usage_by_benchmark.csv`](../../resuslts/API_cost_audit_v1/token_usage_by_benchmark.csv). Spreadsheet and UCSB are labeled `timestamp_only`; other rows are labeled `report_attributed`. These labels preserve the attribution level of the collaborator report and do not disguise benchmark aggregates as per-task bills.",
            "",
            "| Benchmark | Sonnet 4.6 | Sonnet 5 | GPT-5.6 sol | Three-model total | Estimated USD |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    rows = defaultdict(dict)
    usd_rows = defaultdict(dict)
    for row in data["benchmark_model_attribution"]:
        rows[row["benchmark"]][row["model_id"]] = row["total_tokens"]
        usd_rows[row["benchmark"]][row["model_id"]] = row["estimated_usd"]
    for benchmark, values in rows.items():
        lines.append(
            f"| {benchmark} | {values['sonnet46']:,} | {values['sonnet5']:,} | "
            f"{values['gpt56']:,} | {sum(values.values()):,} | ${sum(usd_rows[benchmark].values()):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Cost Interpretation",
            "",
            "All calls in this run were issued from `us-east-1` through the `us.*` Geo CRIS profile of `bedrock-runtime`, using the Standard tier. Prices per million tokens:",
            "",
            "| Model | Input | Output | Cache read | Cache write | Scope |",
            "|---|---:|---:|---:|---:|---|",
            "| Claude Sonnet 4.6 | $3.30 | $16.50 | $0.33 | $4.125 | US Geo CRIS |",
            "| Claude Sonnet 5 | $2.20 | $11.00 | $0.22 | N/A (0 in this run) | US-only 1.1× |",
            "| GPT-5.6 sol | $4.40 | $22.00 | $0.44 | $5.50 | US Geo CRIS, short context |",
            "",
            "Price sources: official Anthropic [Sonnet 4.6 AWS price list](https://www-cdn.anthropic.com/files/4zrzovbb/website/3684c2faafb97418665782cea0001f439f74b1d2.pdf); official Anthropic [Sonnet 5 pricing and US-only multiplier](https://www.anthropic.com/news/claude-sonnet-5); official AWS [GPT-5.6 Sol model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-sol.html).",
            "",
            "The formula is `USD = Σ(token_class × class_price / 1,000,000)`. For GPT-5.6, cache read/write must not be priced as ordinary input.",
            "- Cache read/write in GPT-5.6 attributed tokens totals "
            f"{next(r for r in totals if r['model_id']=='gpt56')['cache_read'] + next(r for r in totals if r['model_id']=='gpt56')['cache_write']:,}; per-task `prompt_tokens` would severely underestimate its provider usage.",
            "- Cache tokens in this run's Sonnet 4.6/5 provider audit are all 0, so cache prices do not affect their total cost. The Sonnet 5 cache-write price was not used in the calculation.",
            "- Amounts are estimates recomputed from public unit prices; the final AWS invoice/CUR remains the accounting source of truth.",
            "- The SimpleQA `grade=PENDING` at the end of the uploaded file reflects the state at token-export time; the project later graded it with the common Qwen grader. This does not affect the provider token ledger.",
            "",
            "## Implications for the Router",
            "",
            "If the paper defines cost as token cost, no dollar prices are needed: the cost of one full execution is the sum of `total_tokens` over all actual calls in that execution chain. Direct actions count only the selected action; for paid-probe policies, keep counts only the probe and restart counts `probe + selected final action`, without adding H0/H1 from other independent experiments.",
            "",
            "The raw per-task `result.json` files for LiveMath, Amazon, Hotpot Context, Hotpot FullWiki, BigCode, SimpleQA, and SQuAD already store `total_tokens` for every call, and the file paths give model, benchmark, harness, budget, skill, and task ID. These seven can therefore be extended into a per-task action-cost ledger. GPT-5.6 should use per-call `total_tokens`, not only `prompt_tokens`, which misses the cached portion.",
            "",
            "Spreadsheet and UCSB have no per-task usage; for now only cell/provider totals or cell-average tokens can be used, and a strict per-task Router would also require recovering the mapping from provider requests to tasks. The uploaded sweep covers only H1/H2 × Low/Medium/High, so H0/H3/H4 costs cannot be fabricated from it. This report is therefore sufficient to support the token-cost definition and per-task cost reconstruction for seven benchmarks, but the normalized file itself is still a benchmark-level summary, not the final Router ledger.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "UV_CACHE_DIR=/tmp/paper1-api-cost-uv-cache uv run --no-sync python -m paper_router.code.ingest_api_token_usage",
            "```",
            "",
            f"Source SHA-256: `{data['source']['sha256']}`. The script does not call models or re-grade.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-md", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    data = parse_report(args.source_md)
    attach_attributed_costs(data)
    validation = validate(data, args.runs_dir)
    if validation["status"] != "pass":
        raise RuntimeError("token report validation failed: " + "; ".join(validation["errors"]))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    snapshot = args.results_dir / "source_report.md"
    if args.source_md.resolve() != snapshot.resolve():
        shutil.copyfile(args.source_md, snapshot)
    (args.results_dir / "token_usage.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.results_dir / "validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(data, args.results_dir / "token_usage_by_benchmark.csv")
    svg_figure(data, args.report_dir / "token_components.svg")
    (args.report_dir / "analysis.md").write_text(report_markdown(data, validation), encoding="utf-8")
    print(json.dumps({"status": "pass", "rows": len(data["benchmark_model_attribution"]), "results": str(args.results_dir), "report": str(args.report_dir)}))


if __name__ == "__main__":
    main()
