#!/usr/bin/env python3
"""Recompute the two Paper 1 root-cause tables after the LiveMath audit."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
COMPOSITION = REPO / "iclr_paper/eval/20260920/agentrx_stratified/results/all_benchmark_composition.json"
LEDGER = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
LIVEMATH = REPO / "iclr_paper/eval/20260920/livemath_three_root_audit/results/execution_judgments.jsonl.gz"
STRATIFIED_JUDGMENTS = REPO / "iclr_paper/eval/20260920/agentrx_stratified/results/judgments.jsonl"
OUT = REPO / "iclr_paper/eval/20260920/root_cause_tables_v2"

BENCHMARKS = (
    "Hotpot FullWiki", "LiveMath", "UCSB SOP", "SQuAD", "Hotpot Context",
    "Amazon", "Spreadsheet", "SimpleQA", "BigCode",
)
MODELS = ("Qwen3.5-9B", "Sonnet 4.6", "Sonnet 5", "GPT-5.6")
SOURCE_BUDGET = "Medium"
SOURCE_REPEATS = (1, 2, 3)
HIGHER_BUDGETS = {"Low": ("Medium", "High"), "Medium": ("High",)}
ALT_SKILLS = ("Direct", "SkillOpt", "Trace2Skill")
CATEGORIES = (
    "procedural", "reasoning_planning", "execution_tool", "state_grounding",
    "horizon_termination", "factual_knowledge_recall",
    "unjustified_abstention_calibration", "evaluation_answer_contract", "undetermined",
)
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
OLD_TO_NEW = {
    "procedural": "procedural",
    "reasoning": "reasoning_planning",
    "reasoning_planning": "reasoning_planning",
    "execution_tool": "execution_tool",
    "state_grounding": "state_grounding",
    "horizon_termination": "horizon_termination",
    "factual_knowledge_recall": "factual_knowledge_recall",
    "unjustified_abstention_calibration": "unjustified_abstention_calibration",
    "evaluation_answer_contract": "evaluation_answer_contract",
    "undetermined": "undetermined",
    "ambiguous": "undetermined",
    None: "undetermined",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def livemath_roots() -> tuple[dict[str, str], dict[str, Counter]]:
    roots: dict[str, str] = {}
    counts = {"root": Counter(), "status": Counter(), "provisional": Counter()}
    for row in jsonl_gz(LIVEMATH):
        if row["evidence_status"] == "runtime_excluded":
            root = "execution_tool"
        else:
            root = OLD_TO_NEW[row["best_root"]]
        roots[row["execution_id"]] = root
        counts["root"][root] += 1
        counts["status"][row["evidence_status"]] += 1
        if row["evidence_status"] == "answer_only_hypothesis":
            counts["provisional"][root] += 1
    return roots, counts


def composition_table(live_counts: dict[str, Counter]) -> list[dict]:
    source = json.loads(COMPOSITION.read_text(encoding="utf-8"))
    rows = {
        row["benchmark"]: row
        for row in source["rows"]
        if row["scope"] == "H0-H4"
    }
    live_n = sum(live_counts["root"].values())
    if live_n != 27_113:
        raise RuntimeError(f"unexpected LiveMath failures: {live_n}")
    rows["LiveMath"] = {
        "scope": "H0-H4",
        "benchmark": "LiveMath",
        "failures": live_n,
        "method": "exhaustive LiveMath three-root audit; runtime exclusions mapped to execution_tool only for the cross-benchmark partition",
        "categories": {
            root: {
                "count": live_counts["root"][root],
                "percent": 100 * live_counts["root"][root] / live_n,
                "provisional_count": live_counts["provisional"][root],
            }
            for root in CATEGORIES
        },
    }
    result = [rows[benchmark] for benchmark in BENCHMARKS]
    if round(sum(row["failures"] for row in result)) != 391_670:
        raise RuntimeError("composition failure total changed")
    for row in result:
        total = sum(value["count"] for value in row["categories"].values())
        if abs(total - row["failures"]) > 1e-5:
            raise RuntimeError(f"composition does not close for {row['benchmark']}: {total} != {row['failures']}")
    return result


def intervention_table(live_roots: dict[str, str]) -> tuple[list[dict], list[dict], dict]:
    scores: dict[tuple, float] = {}
    sources: list[dict] = []
    for row in jsonl_gz(LEDGER):
        if row["benchmark"] == "BigCode" or int(row["repeat"]) not in SOURCE_REPEATS:
            continue
        key = (
            row["benchmark"], str(row["task_id"]), row["model"], row["skill"],
            row["harness"], row["budget"], int(row["repeat"]),
        )
        scores[key] = float(row["score"])
        if (
            row["skill"] == "NoSkill" and row["harness"] == "H1"
            and row["budget"] == SOURCE_BUDGET and float(row["score"]) < 1.0
        ):
            sources.append(row)

    results = {root: Counter() for root in CATEGORIES}
    repeat1_results = {root: Counter() for root in CATEGORIES}
    missing = Counter()
    old_live = Counter()
    new_live = Counter()
    root_by_benchmark: dict[str, Counter] = {}
    provisional_roots = Counter()
    source_by_repeat = Counter()
    source_by_model = Counter()
    missing_rows = Counter()
    for row in sources:
        root = OLD_TO_NEW[row.get("primary_root") or row.get("provisional_root") or "undetermined"]
        if row.get("primary_root") is None and row.get("provisional_root"):
            provisional_roots[root] += 1
        if row["benchmark"] == "LiveMath":
            old_live[root] += 1
            root = live_roots[row["execution_id"]]
            new_live[root] += 1
        root_by_benchmark.setdefault(row["benchmark"], Counter())[root] += 1
        source_by_repeat[int(row["repeat"])] += 1
        source_by_model[row["model"]] += 1
        benchmark, task_id, model, repeat = (
            row["benchmark"], str(row["task_id"]), row["model"], int(row["repeat"])
        )
        source_score = float(row["score"])
        counter = results[root]
        counter["failures"] += 1
        repeat1_counter = repeat1_results[root] if repeat == 1 else None
        if repeat1_counter is not None:
            repeat1_counter["failures"] += 1

        skill_keys = [
            (benchmark, task_id, model, skill, "H1", SOURCE_BUDGET, repeat)
            for skill in ALT_SKILLS
        ]
        harness_key = (benchmark, task_id, model, "NoSkill", "H2", SOURCE_BUDGET, repeat)
        budget_keys = [
            (benchmark, task_id, model, "NoSkill", "H1", budget, repeat)
            for budget in HIGHER_BUDGETS[SOURCE_BUDGET]
        ]
        model_keys = [
            (benchmark, task_id, target, "NoSkill", "H1", SOURCE_BUDGET, repeat)
            for target in MODELS if target != model
        ]
        for axis, keys in (
            ("skill", skill_keys), ("harness", [harness_key]),
            ("budget", budget_keys), ("model", model_keys),
        ):
            absent = [key for key in keys if key not in scores]
            missing[axis] += len(absent)
            if absent:
                missing_rows[axis] += 1
                continue
            counter[f"{axis}_available"] += 1
            improved = any(scores[key] > source_score + 1e-9 for key in keys)
            counter[f"{axis}_improved"] += improved
            if repeat1_counter is not None:
                repeat1_counter[f"{axis}_available"] += 1
                repeat1_counter[f"{axis}_improved"] += improved

    if any(missing[axis] for axis in ("skill", "harness", "budget")):
        raise RuntimeError(f"missing within-model matched targets: {dict(missing)}")
    if len(sources) != 6_488:
        raise RuntimeError(f"unexpected source failures: {len(sources)}")
    source_ids = {row["execution_id"] for row in sources}
    stratified_overlap = 0
    with STRATIFIED_JUDGMENTS.open("r", encoding="utf-8") as stream:
        for line in stream:
            if json.loads(line)["execution_id"] in source_ids:
                stratified_overlap += 1
    def summarize(counters: dict[str, Counter]) -> list[dict]:
        output = []
        for root in CATEGORIES:
            counter = counters[root]
            n = counter["failures"]
            row = {"root": root, "failures": n}
            for axis in ("skill", "harness", "budget", "model"):
                available = counter[f"{axis}_available"]
                improved = counter[f"{axis}_improved"]
                row[axis] = {
                    "available": available,
                    "improved": improved,
                    "percent": 100 * improved / available if available else None,
                }
            output.append(row)
        return output

    output = summarize(results)
    repeat1_output = summarize(repeat1_results)
    if sum(row["failures"] for row in repeat1_output) != 3_939:
        raise RuntimeError("unexpected repeat-1 common-support source failures")
    audit = {
        "source_protocol": f"all four models; NoSkill; H1; {SOURCE_BUDGET}; repeats {list(SOURCE_REPEATS)}; source score < 1; BigCode excluded",
        "source_failures": len(sources),
        "source_failures_by_repeat": dict(sorted(source_by_repeat.items())),
        "source_failures_by_model": dict(sorted(source_by_model.items())),
        "matching_key": ["benchmark", "task_id", "model", "skill", "harness", "budget", "repeat"],
        "skill_target": f"any of Direct, SkillOpt, Trace2Skill at H1 {SOURCE_BUDGET} improves native score",
        "harness_target": f"H2 {SOURCE_BUDGET} improves native score",
        "budget_target": f"any higher H1 budget in {list(HIGHER_BUDGETS[SOURCE_BUDGET])} improves native score over H1 {SOURCE_BUDGET}",
        "model_target": f"any other named model at NoSkill H1 {SOURCE_BUDGET} and the same repeat improves native score; unordered family switch",
        "root_label_policy": "AgentRx-full exact per-execution primary root, falling back to its V3 provisional root, with exhaustive LiveMath three-root labels overriding LiveMath rows",
        "stratified_judge_overlap": stratified_overlap,
        "stratified_judge_policy": f"not merged row-wise: only {stratified_overlap}/{len(sources)} source executions were sampled, so unweighted replacement would bias the matched table",
        "missing_target_appearances": dict(missing),
        "source_rows_missing_target": dict(missing_rows),
        "livemath_source_relabel": {"old": dict(old_live), "new": dict(new_live)},
        "root_by_benchmark": {
            benchmark: dict(counts) for benchmark, counts in sorted(root_by_benchmark.items())
        },
        "provisional_answer_roots": dict(provisional_roots),
        "amazon": "native fractional field accuracy; improvement means any positive score delta",
        "repeat1_common_support": {
            "source_protocol": f"all four models; NoSkill; H1; {SOURCE_BUDGET}; repeat 1; source score < 1; BigCode excluded",
            "source_failures": 3_939,
            "paper_rows": "eight established root causes; Undetermined excluded from the displayed paper table",
            "estimand": "observed any-action improvement opportunity within each intervention axis",
        },
    }
    return output, repeat1_output, audit


def percent(value: float, provisional: bool = False) -> str:
    if value < 0.005:
        rendered = "0%"
    elif value < 0.01:
        rendered = "<0.01%"
    else:
        rendered = f"{value:.2f}%"
    return rendered + ("*" if provisional else "")


def response_cell(item: dict, *, source_n: int, one_as_fraction: bool = False) -> str:
    if item["available"] == 0:
        return "—"
    if one_as_fraction and item["available"] == 1:
        return f"{item['improved']}/1"
    if item["available"] != source_n:
        return f"{item['percent']:.1f}% ({item['improved']:,}; matched n={item['available']:,})"
    return f"{item['percent']:.1f}% ({item['improved']:,})"


def _intervention_evidence_summary(intervention: list[dict], audit: dict) -> str:
    root_counts = {row["root"]: row["failures"] for row in intervention}
    undetermined = {
        benchmark: counts.get("undetermined", 0)
        for benchmark, counts in audit["root_by_benchmark"].items()
        if counts.get("undetermined", 0)
    }
    undetermined_text = ", ".join(
        f"{benchmark} ({count:,})"
        for benchmark, count in sorted(undetermined.items(), key=lambda item: (-item[1], item[0]))
    )
    provisional = audit["provisional_answer_roots"]
    return (
        f"The remaining {root_counts['undetermined']:,} Undetermined rows are concentrated in "
        f"{undetermined_text}. Their saved evidence establishes failure but does not uniquely identify "
        "the earliest decisive cause. "
        f"Factual knowledge/recall ({root_counts['factual_knowledge_recall']:,}) and "
        f"Abstention/calibration ({root_counts['unjustified_abstention_calibration']:,}) include "
        f"{sum(provisional.values()):,} V3 provisional answer-level labels; "
        f"Evaluation/answer contract has {root_counts['evaluation_answer_contract']:,} rows. "
        f"Horizon/termination has {root_counts['horizon_termination']:,} rows because this label requires "
        "explicit termination, loop, or resource-exhaustion evidence in the source trajectory; later "
        "improvement at a higher budget alone does not establish a horizon root cause."
    )


def write_report(
    composition: list[dict],
    intervention: list[dict],
    repeat1_intervention: list[dict],
    audit: dict,
    payload: dict,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "root_cause_tables_v2.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    higher_budget_names = "/".join(HIGHER_BUDGETS[SOURCE_BUDGET])
    budget_column = (
        f"Budget: {higher_budget_names} improves"
        if len(HIGHER_BUDGETS[SOURCE_BUDGET]) == 1
        else f"Budget: any of {higher_budget_names} improves"
    )
    budget_definition = (
        f"matched H1 {HIGHER_BUDGETS[SOURCE_BUDGET][0]} improves over {SOURCE_BUDGET}"
        if len(HIGHER_BUDGETS[SOURCE_BUDGET]) == 1
        else f"any matched higher H1 budget in {list(HIGHER_BUDGETS[SOURCE_BUDGET])} improves"
    )
    lines = [
        "# Updated complete root-cause tables",
        "",
        "## Table 1 — All failed executions by benchmark (H0–H4)",
        "",
        "| Benchmark | Failures | Procedural | Reasoning | Execution/tool | State/grounding | Horizon/termination | Factual knowledge/recall | Abstention/calibration | Evaluation/answer contract | Undetermined |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in composition:
        values = []
        max_value = max(row["categories"][root]["percent"] for root in CATEGORIES)
        for root in CATEGORIES:
            item = row["categories"][root]
            cell = percent(item["percent"], item.get("provisional_count", 0) > 0)
            if item["percent"] == max_value and max_value > 0:
                cell = f"**{cell}**"
            values.append(cell)
        benchmark = "BigCode†" if row["benchmark"] == "BigCode" else row["benchmark"]
        lines.append(f"| {benchmark} | {round(row['failures']):,} | " + " | ".join(values) + " |")
    lines += [
        "",
        "`*` marks a category containing provisional answer-level labels. LiveMath now uses the exhaustive three-root audit: its 146 saved runtime/request failures are placed in Execution/tool only to make this cross-benchmark partition exhaustive; they remain excluded from the mathematical three-root denominator. BigCode remains appendix-only.",
        "",
        f"## Table 2 — H1-{SOURCE_BUDGET} root cause × matched intervention improvement",
        "",
        f"| H1 root cause | Failures | Skill: any other skill improves | Harness: H2 improves | {budget_column} | Model: any other model in the same repeat improves |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in intervention:
        n = row["failures"]
        cells = [
            response_cell(row[axis], source_n=n, one_as_fraction=True)
            for axis in ("skill", "harness", "budget", "model")
        ]
        if n:
            candidates = [row[axis]["percent"] for axis in ("skill", "harness", "budget")]
            best = max(value for value in candidates if value is not None)
            for index, axis in enumerate(("skill", "harness", "budget")):
                if row[axis]["percent"] == best:
                    cells[index] = f"**{cells[index]}**"
        lines.append(f"| {LABELS[row['root']]} | {n:,} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Table 2 uses all available source executions from the four models at `NoSkill + H1 + {SOURCE_BUDGET}`, repeats 1/2/3, with BigCode excluded. Skill means any of Direct/SkillOpt/Trace2Skill improves the matched native task score at {SOURCE_BUDGET}; Harness is the matched H2 {SOURCE_BUDGET} execution; Budget means {budget_definition}; Model means any other named model at the same repeat improves the score. Columns are overlapping opportunities and do not sum to 100%.",
        "",
        f"Repeat coverage is not fully crossed: source failures by repeat are {audit['source_failures_by_repeat']}, and by model are {audit['source_failures_by_model']}. Skill, Harness, and Budget have complete same-repeat targets. Model comparison is available for {audit['source_failures'] - audit['source_rows_missing_target'].get('model', 0):,}/{audit['source_failures']:,} source failures; the remaining repeat-2/3 rows cannot use missing API-model Medium repeats.",
        "",
        f"LiveMath relabels {sum(audit['livemath_source_relabel']['old'].values())} source failures from the old generic taxonomy: `{audit['livemath_source_relabel']['old']}` becomes `{audit['livemath_source_relabel']['new']}`. This creates an identifiable Reasoning row and increases State/grounding support while reducing Undetermined.",
        "",
        _intervention_evidence_summary(intervention, audit),
        "",
        "## Table 3 — Repeat-1 common-support matched intervention opportunity (paper table)",
        "",
        f"| H1 root cause | Failures | Skill: any other skill improves | Harness: H2 improves | {budget_column} | Model: any other model improves |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in repeat1_intervention:
        if row["root"] == "undetermined":
            continue
        n = row["failures"]
        cells = [
            response_cell(row[axis], source_n=n, one_as_fraction=True)
            for axis in ("skill", "harness", "budget", "model")
        ]
        label = LABELS[row["root"]] + ("†" if row["root"] == "horizon_termination" else "")
        lines.append(f"| {label} | {n:,} | " + " | ".join(cells) + " |")
    repeat1_undetermined = next(
        row for row in repeat1_intervention if row["root"] == "undetermined"
    )
    lines += [
        "",
        f"Table 3 restricts every axis to the same 3,939 repeat-1 source failures, where all four models and all within-model targets are observed. The displayed paper table contains 2,225 failures assigned to one of the eight established root causes; {repeat1_undetermined['failures']:,} Undetermined failures remain in the machine-readable result but are omitted from the root-mechanism comparison. Each percentage is the fraction of failures for which at least one action on that axis improves the matched native task score. The four columns overlap and do not sum to 100%. Because Skill and Model each test three alternatives whereas Harness and Budget test one fixed alternative, the table measures observed opportunity within each declared action set, not equal-cardinality policy value.",
        "",
        "`†` Horizon/termination has only one repeat-1 common-support failure and is retained for completeness; its response is descriptive and does not support a population-level claim.",
        "",
        "## Source and evidence boundary",
        "",
        "- Table 1 mixes exact evidence inventories with weighted AgentRx estimates exactly as the prior complete table did; LiveMath is now exact at execution level.",
        "- Table 2 freezes the source root before reading matched target outcomes. It is retrospective association, not a deployable predictor or causal intervention estimate.",
        f"- Table 2 uses the exhaustive AgentRx-full/V3 per-execution layer plus the exhaustive LiveMath audit. The later stratified AgentRx judge covers only {audit['stratified_judge_overlap']:,} of these {audit['source_failures']:,} source rows and is not mixed in without design weights.",
        "- Model switches compare different model families and are not an ordered capability scale.",
        "- `Reasoning` and `State/grounding` LiveMath labels retain `trace_supported` versus `answer_only_hypothesis` in the source ledger; this table reports their forced best-root partition.",
        "",
        "Machine-readable result: `root_cause_tables_v2.json`.",
        "",
    ]
    (OUT / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    live_roots, live_counts = livemath_roots()
    composition = composition_table(live_counts)
    intervention, repeat1_intervention, audit = intervention_table(live_roots)
    payload = {
        "schema_version": "2.0",
        "status": "recomputed after exhaustive LiveMath three-root audit",
        "sources": {
            str(COMPOSITION.relative_to(REPO)): sha256(COMPOSITION),
            str(LEDGER.relative_to(REPO)): sha256(LEDGER),
            str(LIVEMATH.relative_to(REPO)): sha256(LIVEMATH),
            str(STRATIFIED_JUDGMENTS.relative_to(REPO)): sha256(STRATIFIED_JUDGMENTS),
        },
        "table_1_h0_h4_composition": composition,
        "table_2_h1_intervention_sensitivity": intervention,
        "table_3_repeat1_common_support_intervention_opportunity": repeat1_intervention,
        "table_2_audit": audit,
    }
    write_report(composition, intervention, repeat1_intervention, audit, payload)
    print(json.dumps({
        "output": str(OUT),
        "table_1_failures": round(sum(row["failures"] for row in composition)),
        "table_2_source_failures": audit["source_failures"],
        "livemath_relabel": audit["livemath_source_relabel"],
    }, indent=2))


if __name__ == "__main__":
    main()
