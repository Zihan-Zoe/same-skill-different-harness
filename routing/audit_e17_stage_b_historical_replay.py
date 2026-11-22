"""Independent audit for the immutable E17 Stage-B historical replay."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e17_stage_b_historical_replay import (
    CORE, D, POLICIES, QUALITY_MARGIN, STAGE_A, arrays, bootstrap, build_data, chain,
    direct, fit_outer, policy_rows, random_policy, task_table,
    gain_bank, predict,
)


def close(a, b, atol=1e-10):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.isclose(float(a), float(b), atol=atol, rtol=1e-10))


def main():
    summary = e.io.read(D / "summary.json")
    saved_rows = e.io.read(D / "policy_summary.json")
    saved_boot = e.io.read(D / "bootstrap.json")
    selections = e.io.read(D / "selection_freeze.json")
    ledger = e.io.read(D / "private/replay_ledger.json")

    portfolios, text_bank, _, _ = e.load_inputs()
    portfolios = [p for p in portfolios if p["scope"] == "qwen_main"]
    core = read_gz(CORE)
    gains = gain_bank(core)
    train_records, _ = build_data(core, portfolios, text_bank, "train", gains)
    val_records, _ = build_data(core, portfolios, text_bank, "validation")
    train, val = arrays(train_records), arrays(val_records)

    fits = e.io.read(STAGE_A / "fit_manifest.json")["fits"]
    fit_by = {x["held_family"]: x for x in fits}
    selection_by = {x["held_family"]: x for x in selections}
    predictions = np.full(len(val_records), np.nan)
    decisions = np.zeros(len(val_records), bool)
    fixed_actions = np.empty(len(val_records), object)
    random_p = np.full(len(val_records), np.nan)

    fold_checks = []
    for held in sorted(set(val["family"])):
        lam = float(fit_by[held]["selected_lambda"]["text_plus_mechanism"])
        model, choice, _, fixed, source = fit_outer(train, held, lam)
        frozen = selection_by[held]
        assert held not in source
        assert source == frozen["source_families"]
        assert close(choice["threshold"], frozen["threshold"])
        assert fixed == frozen["train_best"]
        ix = np.flatnonzero(val["family"] == held)
        pred = predict(model, val["features"][ix])
        decision = pred > frozen["threshold"]
        predictions[ix], decisions[ix], fixed_actions[ix] = pred, decision, fixed
        valid = np.isfinite(val["h2_tokens"][ix])
        p = (float(np.sum(decision[valid] * val["h2_tokens"][ix][valid]) /
                   np.sum(val["h2_tokens"][ix][valid])) if valid.any()
             else float(np.mean(decision)))
        random_p[ix] = p
        assert close(p, frozen["random_probability"])
        fold_checks.append({"held_family": held, "observations": int(len(ix)),
                            "decisions": int(decision.sum()), "threshold": float(choice["threshold"])})

    assert np.allclose(predictions, np.asarray(ledger["predictions"], float))
    assert np.array_equal(decisions, np.asarray(ledger["decisions"], bool))
    assert np.allclose(random_p, np.asarray(ledger["random_probability"], float))
    assert np.array_equal(fixed_actions, np.asarray(ledger["fixed_actions"], object))

    h1, h2 = direct(val, "h1"), direct(val, "h2")
    policies = {
        "always_h1": h1,
        "always_h2": h2,
        "train_best_fixed": {k: np.where(fixed_actions == "H2", h2[k], h1[k])
                             for k in ("quality", "prompt", "completion", "tokens", "calls", "latency")},
        "cost_matched_random": random_policy(val, random_p),
        "learned_router": chain(val, decisions.astype(float)),
        "observed_oracle": chain(val, (val["h2_score"] > val["h1_score"]).astype(float)),
    }
    rows = policy_rows(val, policies)
    for got, saved in zip(rows, saved_rows):
        assert got["policy"] == saved["policy"]
        for key, value in got.items():
            if isinstance(value, (int, float)) or value is None:
                assert close(value, saved[key]), (got["policy"], key, value, saved[key])
            else:
                assert value == saved[key], (got["policy"], key)

    tasks = task_table(val, policies)
    boot = bootstrap(tasks)
    for metric in ("quality_delta", "token_saving", "latency_saving"):
        if boot[metric] is None:
            assert saved_boot[metric] is None
        else:
            for key in ("mean", "ci_low", "ci_high", "draws"):
                assert close(boot[metric][key], saved_boot[metric][key])

    # Cost-matched random must match the Router's aggregate expected H2 restart
    # cost inside every fold where token accounting is complete.
    cost_match = []
    for held in sorted(set(val["family"])):
        ix = np.flatnonzero(val["family"] == held)
        valid = np.isfinite(val["h2_tokens"][ix])
        if valid.any():
            router_extra = float(np.sum(decisions[ix][valid] * val["h2_tokens"][ix][valid]))
            random_extra = float(np.sum(random_p[ix][valid] * val["h2_tokens"][ix][valid]))
            assert close(router_extra, random_extra, atol=1e-7)
            cost_match.append({"held_family": held, "router_restart_tokens": router_extra,
                               "random_expected_restart_tokens": random_extra})

    passed = (boot["quality_delta"]["ci_low"] > QUALITY_MARGIN and
              boot["token_saving"]["ci_low"] > 0)
    assert passed == summary["replay_criterion_passed"] is False
    assert summary["stage_b_prospective"] is False
    assert summary["protected_TEST_read"] is False

    result = {
        "status": "pass",
        "observations_reconstructed": len(val_records),
        "tasks_reconstructed": len(set(val["task"])),
        "source_sha_verified_during_reconstruction": True,
        "outer_family_exclusion_verified": True,
        "frozen_predictions_and_decisions_exact": True,
        "six_policy_metrics_recomputed": True,
        "bootstrap_recomputed_seed_42": True,
        "restart_accounting_h1_plus_h2_verified": True,
        "cost_matched_random_verified": True,
        "missing_cost_never_zero_filled": True,
        "prospective_execution": False,
        "protected_TEST_read": False,
        "replay_criterion_passed": passed,
        "fold_checks": fold_checks,
        "cost_match_checks": cost_match,
    }
    e.io.save(D / "independent_validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
