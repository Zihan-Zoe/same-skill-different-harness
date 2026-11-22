"""Independent arithmetic/protocol audit for H5 cost-aware v2 artifacts."""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from paper_router.code.paths import RESULTS_DIR


ROOT = RESULTS_DIR / "H5" / "cost_aware_v2"


def close(a, b, tolerance=1e-9):
    if not np.isclose(float(a), float(b), rtol=0, atol=tolerance):
        raise AssertionError((a, b))


def summarize(rows, prefix):
    q = np.asarray([r[prefix + "_quality"] for r in rows], float)
    c = np.asarray([r[prefix + "_tokens"] for r in rows], float)
    rq = np.asarray([r["reference_quality"] for r in rows], float)
    rc = np.asarray([r["reference_tokens"] for r in rows], float)
    return dict(performance=100*q.mean(), mean_tokens=c.mean(),
                quality_delta_pp=100*(q-rq).mean(),
                relative_saving_pct=100*np.mean((rc-c)/rc),
                aggregate_saving_pct=100*(1-c.sum()/rc.sum()))


def run():
    protocol = json.load(open(ROOT / "protocol.json"))
    summary = json.load(open(ROOT / "summary.json"))
    cells = json.load(open(ROOT / "cells.json"))
    selection = json.load(open(ROOT / "source_selection.json"))
    decisions = [json.loads(line) for line in gzip.open(ROOT / "decisions.jsonl.gz", "rt")]
    if protocol["primary_goal"] != "near-reference quality at lower complete execution cost":
        raise AssertionError("Goal changed")
    if protocol["data_scope"].find("locked TEST excluded") < 0:
        raise AssertionError("TEST exclusion missing")
    grouped = defaultdict(list)
    for row in decisions:
        grouped[row["model"], row["benchmark"]].append(row)
        if row["mode"] == "direct_reference_fallback":
            close(row["router_quality"], row["reference_quality"])
            close(row["router_tokens"], row["reference_tokens"])
            close(row["router_calls"], row["reference_calls"])
        elif row["mode"] != "paid_h1_sequential":
            raise AssertionError(row["mode"])
        if row["oracle_quality"] + .010000000001 < row["reference_quality"]:
            raise AssertionError("Oracle violates per-row quality tolerance")
        for key in ("reference_tokens", "router_tokens", "h5_tokens", "oracle_tokens"):
            if not np.isfinite(row[key]) or row[key] <= 0:
                raise AssertionError((key, row[key]))
    by_cell = {(c["model"], c["benchmark"]): c for c in cells}
    if set(grouped) != set(by_cell):
        raise AssertionError("Cell roster changed")
    for key, rows in grouped.items():
        cell = by_cell[key]
        for policy in ("reference", "h5", "router", "oracle"):
            actual = summarize(rows, policy)
            for metric, value in actual.items():
                close(value, cell[policy][metric])
    passing = [s for s in selection if s["mode"] == "paid_h1_sequential"]
    if len(passing) != summary["active_skill_cells"]:
        raise AssertionError("Active count mismatch")
    for row in selection:
        if row["dev_outcomes_used_for_selection"]:
            raise AssertionError("DEV leakage flag")
        if row["mode"] == "paid_h1_sequential":
            if not row["selected"] or not row["selected"]["source_oof"]:
                raise AssertionError("Missing selected source result")
            q = row["selected"]["source_oof"]["quality_delta"]
            c = row["selected"]["source_oof"]["relative_saving"]
            if not (q["ci_low"] > -summary["epsilon_pp"] and c["ci_low"] > 0):
                raise AssertionError("Activated source cell failed gate")
        elif row["selected"] is not None:
            raise AssertionError("Fallback contains selected candidate")
    result = dict(status="pass", decisions=len(decisions), cells=len(cells),
                  source_skill_cells=len(selection), active_skill_cells=len(passing),
                  recomputed_metrics=len(cells)*4*5,
                  fallback_rows=sum(r["mode"] == "direct_reference_fallback" for r in decisions),
                  oracle_quality_tolerance_checked=True,
                  source_gate_checked=True, final_TEST_read=False,
                  new_model_calls=0)
    (ROOT / "independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    run()
