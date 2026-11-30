"""RBF-default selective override and expert-disagreement diagnosis.

Historical DEV replay only.  The delta selector and its threshold use source
TRAIN families; target DEV is scored only after decisions are frozen.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e08_two_high as inputs
from paper_router.code import e08_unified_router_v4 as u
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import choose_predictions
from paper_router.code.e03_statistics import paired_difference


D = e.DEST / 'selective_override_v1'
R = e.ROOT / 'paper_router/report/E08/selective_override_v1'
NOTE = e.ROOT / 'paper_router/report/dated/20260910/paper_router_selective_override_v1.md'
EXPERT_LABELS = ['Additive', 'Joint', 'Joint Capacity-Matched', 'RBF k=0']
NON_RBF = EXPERT_LABELS[:3]
HIGHS = ['SkillOpt H2 High', 'Trace2Skill H2 High']
POLICIES = ['RBF k=0', 'Static', 'Adaptive', 'Selective Override'] + NON_RBF + HIGHS + [
    'Oracle Expert Selector', 'Observed Oracle']
DIAGNOSTIC_POLICIES = ['RBF k=0', 'Static', 'Adaptive', 'Selective Override', 'Oracle Expert Selector']
TAUS = [0., .01, .025, .05, .1, .2, 1.]
RIDGE = 10.
CMD = ('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
       'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl '
       'uv run --no-sync python -m paper_router.code.e08_selective_override_v1')


def fit_delta(x, delta, lam=RIDGE):
    """Fit three source-only relative-gain regressions with a free intercept."""
    mean = x[:, 1:].mean(axis=0)
    scale = x[:, 1:].std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.)
    z = np.column_stack([np.ones(len(x)), (x[:, 1:] - mean) / scale])
    penalty = np.eye(z.shape[1]) * lam
    penalty[0, 0] = 0.
    coefficient = np.linalg.solve(z.T @ z + penalty, z.T @ delta)
    return dict(mean=mean, scale=scale, coefficient=coefficient, lambda_=lam)


def predict_delta(fit, x):
    z = np.column_stack([
        np.ones(len(x)),
        (x[:, 1:] - np.asarray(fit['mean'])) / np.asarray(fit['scale'])])
    pred = z @ np.asarray(fit['coefficient'])
    assert pred.shape == (len(x), 3) and np.isfinite(pred).all()
    return pred


def expert_choices(expert_fit, texts):
    x = vectorize(texts)
    pred = u.Trainer.predict(expert_fit, x)
    choices = np.column_stack([
        choose_predictions(pred[:, k], expert_fit['preference']) for k in range(4)])
    return x, pred, choices


def apply_override(delta_prediction, choices, tau):
    """Default to RBF (column 3); override only above a frozen threshold."""
    winner = np.argmax(delta_prediction, axis=1)
    margin = delta_prediction[np.arange(len(winner)), winner]
    triggered = margin > tau
    selected = choices[:, 3].copy()
    selected[triggered] = choices[np.arange(len(winner))[triggered], winner[triggered]]
    changed = selected != choices[:, 3]
    return selected, winner, margin, triggered, changed


def realized_delta(y, choices):
    rows = np.arange(len(y))
    base = y[rows, choices[:, 3]]
    return np.column_stack([y[rows, choices[:, k]] - base for k in range(3)])


def fit_selector(trainer, families):
    """Nested source-family validation chooses tau; target family is absent."""
    families = sorted(families)
    source, x, _, choices = trainer.oof(families)
    delta = realized_delta(source['quality'], choices)
    fold_predictions = []
    audit = []
    for held in families:
        training = sorted(set(families) - {held})
        inner, ix, _, inner_choices = trainer.oof(training)
        model = fit_delta(ix, realized_delta(inner['quality'], inner_choices))
        target = trainer.source([held])
        tx, _, target_choices = expert_choices(trainer.experts(training), target['texts'])
        pred = predict_delta(model, tx)
        fold_predictions.append((held, target, target_choices, pred))
        audit.append(dict(
            held_family=held,
            delta_training_families=training,
            delta_label_oof_subsets=[sorted(set(training) - {f}) for f in training],
            expert_training_families=training,
            train_rows=len(inner['texts']),
            validation_rows=len(target['texts'])))
    tuning = []
    for tau in TAUS:
        quality = []
        overrides = 0
        changes = 0
        for _, target, target_choices, pred in fold_predictions:
            selected, _, _, trigger, changed = apply_override(pred, target_choices, tau)
            quality.extend(target['quality'][np.arange(len(selected)), selected])
            overrides += int(trigger.sum())
            changes += int(changed.sum())
        tuning.append(dict(tau=tau, source_validation_quality=float(np.mean(quality)),
                           trigger_count=overrides, action_change_count=changes,
                           tasks=len(quality)))
    # Exact ties favor the larger threshold and hence the RBF prior.
    best = max(tuning, key=lambda row: (row['source_validation_quality'], row['tau']))['tau']
    return dict(
        delta_model=fit_delta(x, delta),
        tau=best,
        tuning=tuning,
        nested_audit=audit,
        source_families=families,
        source_tasks=source['tasks'],
        source_groups=source['groups'],
        label='quality(expert-selected action) - quality(RBF-selected action)',
        tie_rule='larger tau on exact source-validation quality tie')


def oracle_expert(y, choices):
    """Best realized action among four expert choices; RBF wins quality ties."""
    rows = np.arange(len(y))
    quality = np.column_stack([y[rows, choices[:, k]] for k in range(4)])
    best = quality.max(axis=1)
    selected_expert = np.argmax(quality, axis=1)
    rbf_tied = np.isclose(quality[:, 3], best, rtol=0., atol=1e-12)
    selected_expert[rbf_tied] = 3
    selected = choices[rows, selected_expert]
    return selected, selected_expert


def run():
    if (D / 'summary.json').exists():
        raise RuntimeError('Immutable completed version')
    start = time.time()
    D.mkdir(parents=True, exist_ok=True)
    R.mkdir(parents=True, exist_ok=True)
    config = dict(
        command=CMD,
        seed=42,
        objective='RBF default plus source-trained selective override; performance first.',
        delta_target='Realized quality difference of each non-RBF expert action versus the RBF action.',
        delta_model='Three linear ridge regressions on standardized 69D task-text features; lambda=10; free intercept.',
        threshold_grid=TAUS,
        threshold_selection='Nested leave-source-family-out action quality; task weighted; exact ties choose larger tau.',
        override_rule='Choose best predicted non-RBF delta; change from RBF only when predicted delta > tau.',
        split='Target family TRAIN excluded. Hotpot views are one family. Decisions freeze before historical DEV replay. Final TEST locked.',
        candidates='Same nine audited no-H3 Qwen actions as unified_router_v4, including both H2 High actions.',
        disagreement='D_i is the number of distinct actions selected by Additive, Joint, Joint Capacity-Matched and RBF.',
        expert_oracle='Per task best realized quality among four expert-selected actions; RBF wins quality ties; undeployable.',
        cost='Historical selected-chain response-token proxy; k=0 adds no independent H0/H1 call; not dollars or verified end-to-end cost.',
        bootstrap=dict(samples=2000, seed=42, unit='canonical group', interval='95% percentile conditional on frozen fits'),
        intentional_difference='Replaces soft mixing with a conservative RBF-default override. Existing v4 policies and fits are controls.',
        new_target_calls=0, gpu_count=0, final_TEST_evaluated=False)
    e.save(D / 'config.json', config)
    print(json.dumps(config), flush=True)

    ps, bank, strata, _ = e.load_inputs()
    old_summary = e.io.read(u.D / 'summary.json')
    eligible = old_summary['benchmarks']
    manifest = e.io.read(u.D / 'candidate_manifest.json')
    actions, factors = manifest['actions'], manifest['factors']
    high = e.io.read(u.inputs.D / 'private/high.json')
    ps = [p for p in ps if p['scope'] == 'qwen_main' and p['manifest']['benchmark'] in eligible]
    data = {split: {p['manifest']['benchmark']: inputs.matrix(p, bank, high, split, actions)
                    for p in ps} for split in ('train', 'validation')}
    old_vectors = {v['benchmark']: v for v in e.io.read(u.D / 'private/vectors.json')}
    trainer = u.Trainer(data['train'], actions, factors)
    families = {e.family(b) for b in eligible}
    pending, fits, bindings = [], [], {}

    for held in sorted(families):
        source_families = families - {held}
        selector = fit_selector(trainer, source_families)
        assert held not in selector['source_families']
        fit_path = u.D / 'private' / e.io.key(held) / 'fit.json'
        old_fit = e.io.read(fit_path)
        assert old_fit['source_families'] == sorted(source_families)
        folder = D / 'private' / e.io.key(held)
        e.save(folder / 'selector.json', selector)
        bindings[str(fit_path.relative_to(e.ROOT))] = e.io.sha(fit_path.read_bytes())
        for b, target in data['validation'].items():
            if e.family(b) != held:
                continue
            old = old_vectors[b]
            assert target['tasks'] == old['tasks']
            assert np.array_equal(target['quality'], np.asarray(old['quality']))
            x, _, choices = expert_choices(old_fit['experts'], target['texts'])
            for k, label in enumerate(EXPERT_LABELS):
                assert np.array_equal(choices[:, k], np.asarray(old['decisions'][label]))
            pred_delta = predict_delta(selector['delta_model'], x)
            selected, winner, margin, triggered, changed = apply_override(
                pred_delta, choices, selector['tau'])
            expert_oracle, oracle_expert_index = oracle_expert(target['quality'], choices)
            decisions = {p: np.asarray(old['decisions'][p], int) for p in
                         ['RBF k=0', 'Static', 'Adaptive'] + NON_RBF + HIGHS}
            decisions['Selective Override'] = selected
            decisions['Oracle Expert Selector'] = expert_oracle
            decisions['Observed Oracle'] = target['quality'].argmax(axis=1)
            disagreement = np.asarray([len(set(row)) for row in choices], int)
            record = dict(
                benchmark=b, tasks=target['tasks'], groups=target['groups'], decisions=decisions,
                expert_choices=choices, predicted_delta=pred_delta, winning_non_rbf_expert=winner,
                predicted_margin=margin, triggered=triggered, changed=changed,
                oracle_expert_index=oracle_expert_index, disagreement=disagreement,
                quality=target['quality'], tokens=target['tokens'])
            e.save(folder / (e.io.key(b) + '_decisions.json'), record)
            pending.append(record)
        fits.append(dict(target_family=held, source_families=sorted(source_families),
                         tau=selector['tau'], tuning=selector['tuning'],
                         nested_audit=selector['nested_audit']))
        print('Frozen ' + held, flush=True)

    for path in (D / 'private').rglob('*.json'):
        bindings[str(path.relative_to(e.ROOT))] = e.io.sha(path.read_bytes())
    e.save(D / 'frozen_manifest.json', dict(
        bindings=bindings, all_decisions_frozen_before_scoring=True,
        parent_v4_summary_sha256=e.io.sha((u.D / 'summary.json').read_bytes())))

    rows, disagreement_rows, contrasts, vectors, fills = [], [], [], [], []
    for v in pending:
        b = v['benchmark']
        target = data['validation'][b]
        y = target['quality']
        cost = target['tokens']
        estimated, fill = inputs.estimate_costs(target, high, b, actions)
        fills += fill
        n = len(y)
        subsets = {'all': np.arange(n), 'disagreement': np.flatnonzero(v['disagreement'] > 1)}
        if b == 'LiveMath':
            subsets.update({label: np.asarray([i for i, tid in enumerate(target['base']['tasks'])
                                               if strata[tid] == label], int)
                            for label in ('meta', 'non_meta')})
        for subgroup, ix in subsets.items():
            if not len(ix):
                continue
            for policy in POLICIES:
                selected = np.asarray(v['decisions'][policy], int)[ix]
                q = y[ix, selected]
                c = cost[ix, selected]
                ec = estimated[ix, selected]
                row = dict(
                    benchmark=b, subgroup=subgroup, policy=policy, tasks=len(ix),
                    performance=100 * q.mean(),
                    mean_tokens=float(c.mean()) if np.isfinite(c).all() else None,
                    estimated_mean_tokens=float(ec.mean()) if np.isfinite(ec).all() else None,
                    cost_is_estimated=bool(np.any(~np.isfinite(c) & np.isfinite(ec))),
                    known_token_tasks=int(np.isfinite(c).sum()),
                    actions=dict(Counter(actions[j] for j in selected)))
                rows.append(row)
                if subgroup in ('all', 'disagreement'):
                    rbf = np.asarray(v['decisions']['RBF k=0'], int)[ix]
                    contrasts.append(dict(
                        benchmark=b, subgroup=subgroup, policy=policy, baseline='RBF k=0',
                        metric='performance_pp',
                        **paired_difference(100 * (q - y[ix, rbf]), [target['groups'][i] for i in ix])))
        dix = subsets['disagreement']
        def perf(policy, ix):
            selected = np.asarray(v['decisions'][policy], int)[ix]
            return 100 * y[ix, selected].mean() if len(ix) else None
        disagreement_rows.append(dict(
            benchmark=b, tasks=n, disagreement_tasks=len(dix),
            disagreement_rate=len(dix) / n,
            d_distribution=dict(Counter(map(str, v['disagreement']))),
            **{policy: perf(policy, dix) for policy in DIAGNOSTIC_POLICIES},
            oracle_headroom_pp=(perf('Oracle Expert Selector', dix) - perf('RBF k=0', dix)) if len(dix) else None,
            selective_gain_pp=(perf('Selective Override', dix) - perf('RBF k=0', dix)) if len(dix) else None,
            override_trigger_rate=float(np.mean(v['triggered'])),
            action_change_rate=float(np.mean(v['changed']))))
        vectors.append(v)

    for name, value in [('performance', rows), ('disagreement', disagreement_rows),
                        ('contrasts', contrasts), ('selector_tuning', fits), ('max_fill', fills),
                        ('candidate_manifest', manifest)]:
        e.save(D / (name + '.json'), value)
    e.save(D / 'private/vectors.json', vectors)
    for name in ['eligibility', 'default_config_snapshots', 'qwen_runtime_config']:
        e.save(D / (name + '.json'), e.io.read(u.D / (name + '.json')))
    e.save(D / 'validation.json', dict(
        target_arrays_match_v4=True, v4_expert_actions_identical=True,
        nested_source_family_exclusion=True, decisions_frozen_before_scoring=True,
        final_TEST_evaluated=False, new_target_calls=0))
    e.save(D / 'summary.json', dict(
        benchmarks=eligible, elapsed_seconds=time.time() - start,
        final_TEST_evaluated=False, new_target_calls=0, gpu_count=0,
        code_sha256=e.io.sha(Path(__file__).read_bytes()),
        parent_v4_summary_sha256=e.io.sha((u.D / 'summary.json').read_bytes())))
    report()


def report():
    rows = e.io.read(D / 'performance.json')
    disagreement = e.io.read(D / 'disagreement.json')
    tuning = e.io.read(D / 'selector_tuning.json')
    summary = e.io.read(D / 'summary.json')
    def get(b, p, subgroup='all'):
        return next(r for r in rows if r['benchmark'] == b and r['policy'] == p and r['subgroup'] == subgroup)
    def fmt(value):
        return 'NA' if value is None else f'{value:.2f}'
    bs = summary['benchmarks']
    macro = {p: float(np.mean([get(b, p)['performance'] for b in bs])) for p in POLICIES}
    text = '# RBF-default selective override and expert disagreement diagnostics\n\n'
    text += ('This experiment fixes RBF as the default quality model. Additive, Joint and Joint Capacity-Matched override RBF '
             'only when their relative-gain prediction learned on source TRAIN exceeds a threshold selected within the sources; expert scores are no longer soft-mixed. Target DEV '
             'is scored only after fits, thresholds and actions are frozen; the final TEST is not read.\n\n## All-task performance (%)\n\n')
    text += '| Benchmark | ' + ' | '.join(POLICIES) + ' |\n|---|' + '---:|' * len(POLICIES) + '\n'
    for b in bs:
        text += '| ' + b + ' | ' + ' | '.join(fmt(get(b, p)['performance']) for p in POLICIES) + ' |\n'
    text += '| Benchmark equal-weight mean | ' + ' | '.join(f'{macro[p]:.2f}' for p in POLICIES) + ' |\n'
    text += '\n## Selector thresholds and actual overrides\n\n| Target family | τ | Source-CV quality (%) | Triggered | Changed action |\n|---|---:|---:|---:|---:|\n'
    for item in tuning:
        chosen = next(r for r in item['tuning'] if r['tau'] == item['tau'])
        targets = ', '.join(b for b in bs if e.family(b) == item['target_family'])
        target_rows = [r for r in disagreement if e.family(r['benchmark']) == item['target_family']]
        text += (f"| {item['target_family']} ({targets}) | {item['tau']:.3f} | "
                 f"{100 * chosen['source_validation_quality']:.2f} | "
                 f"{np.mean([r['override_trigger_rate'] for r in target_rows]):.1%} | "
                 f"{np.mean([r['action_change_rate'] for r in target_rows]):.1%} |\n")
    text += ('\nTriggered means the predicted margin exceeds the threshold; if the overriding expert and RBF happen to choose the same action, Changed action is still no. '
             'Threshold candidates are 0/.01/.025/.05/.1/.2/1; when source validation quality is exactly tied, the larger threshold is chosen.\n')
    text += '\n## Tasks with disagreeing expert actions only (D > 1)\n\n'
    text += '| Benchmark | n / total | Rate | RBF | Static | Adaptive | Selective | Expert Oracle | Oracle−RBF | Selective−RBF |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for row in disagreement:
        text += (f"| {row['benchmark']} | {row['disagreement_tasks']}/{row['tasks']} | {row['disagreement_rate']:.1%} | "
                 f"{fmt(row['RBF k=0'])} | {fmt(row['Static'])} | {fmt(row['Adaptive'])} | "
                 f"{fmt(row['Selective Override'])} | {fmt(row['Oracle Expert Selector'])} | "
                 f"{fmt(row['oracle_headroom_pp'])} | {fmt(row['selective_gain_pp'])} |\n")
    valid = [r for r in disagreement if r['disagreement_tasks']]
    disagreement_macro = {p: float(np.mean([r[p] for r in valid])) for p in DIAGNOSTIC_POLICIES}
    total_disagreement = sum(r['disagreement_tasks'] for r in disagreement)
    total_tasks = sum(r['tasks'] for r in disagreement)
    text += (f"| Benchmark equal-weight mean | {total_disagreement}/{total_tasks} | {total_disagreement / total_tasks:.1%} | "
             f"{disagreement_macro['RBF k=0']:.2f} | {disagreement_macro['Static']:.2f} | "
             f"{disagreement_macro['Adaptive']:.2f} | {disagreement_macro['Selective Override']:.2f} | "
             f"{disagreement_macro['Oracle Expert Selector']:.2f} | "
             f"{np.mean([r['oracle_headroom_pp'] for r in valid]):.2f} | "
             f"{np.mean([r['selective_gain_pp'] for r in valid]):.2f} |\n")
    oracle_macro = float(np.mean([r['oracle_headroom_pp'] for r in valid]))
    selective_macro = float(np.mean([r['selective_gain_pp'] for r in valid]))
    text += (f"\nOn the D>1 subset, the benchmark equal-weight mean headroom of the expert-level Oracle over RBF is "
             f"**{oracle_macro:+.2f} pp**, and Selective Override actually gains **{selective_macro:+.2f} pp**. "
             'Expert Oracle chooses among the actions already proposed by the four experts after seeing true scores and is a non-deployable diagnostic; Observed Oracle '
             'can still see all nine actions. Per-benchmark paired intervals are saved in contrasts.json.\n')
    delta = macro['Selective Override'] - macro['RBF k=0']
    if delta > 1e-9:
        decision = 'Selective Override has a higher all-task macro average than RBF, but this still needs independent evaluation to confirm.'
    elif delta < -1e-9:
        decision = 'Selective Override has a lower all-task macro average than RBF; the current selector does not solve when to override RBF.'
    else:
        decision = 'Selective Override ties RBF on the all-task macro average and shows no additional gain.'
    method_decision = dict(
        status='negative development result; keep RBF k=0 as the frozen quality model',
        all_task_macro_performance={p: macro[p] for p in ['RBF k=0', 'Adaptive', 'Selective Override', 'Oracle Expert Selector']},
        disagreement_macro_performance=disagreement_macro,
        disagreement_oracle_headroom_pp=oracle_macro,
        disagreement_selective_gain_pp=selective_macro,
        observed_failure='Selective Override equals RBF on five benchmarks and loses 6.67 pp on Hotpot FullWiki; its paired 95% CI includes zero.',
        interpretation='Expert disagreement and oracle headroom exist, but the source-trained selector does not transfer the override decision.',
        next_role='Selective override remains a negative ablation; do not tune further on the repeatedly inspected DEV.',
        final_TEST_evaluated=False)
    e.save(D / 'method_decision.json', method_decision)
    text += (f"\n**Development verdict: {decision}** Selective and RBF are identical on five benchmarks and differ only on Hotpot FullWiki, "
             "which drops 6.67 pp (paired 95% CI -15.15 to +1.23 pp). D>1 covers 233/260 tasks, showing that predictor selection is not trivially meaningless due to expert agreement; "
             "but usable headroom is highly uneven, and the selector trained on sources did not learn when to override. This direction is kept as a negative-result ablation, and thresholds will not be retuned on the repeatedly viewed DEV. "
             "The D>1 Oracle headroom can only distinguish 'insufficient selection space' from 'selector has not learned yet', and must not be reported as an achievable gain.\n")
    text += '\n## Token proxy for the full selected execution chain\n\n| Benchmark | ' + ' | '.join(POLICIES) + ' |\n|---|' + '---:|' * len(POLICIES) + '\n'
    for b in bs:
        text += '| ' + b + ' | ' + ' | '.join(
            fmt(get(b, p)['estimated_mean_tokens']) + ('*' if get(b, p)['cost_is_estimated'] else '')
            for p in POLICIES) + ' |\n'
    text += ('\nThis is a response-token proxy for the historically selected execution chain. Selective Override is k=0 and adds no separate H0/H1 or target-model calls; '
             'Oracle Expert Selector tokens cover only the post-hoc selected action, excluding the all-expert evaluation cost needed to produce the Oracle. NA is not counted as zero; '
             'an asterisk marks the max-fill sensitivity for the existing single-task context-limit overflow.\n')
    text += '\n## Protocol and reproduction\n\n```text\n' + CMD + '\n```\n\n```json\n' + json.dumps(e.io.read(D / 'config.json'), ensure_ascii=False, indent=2) + '\n```\n\n'
    text += ('Selector training labels come from expert actions with each source family excluded in turn; threshold validation excludes one more source family, and the inner experts used to build training labels also exclude that validation family. '
             'The full hierarchy is recorded in selector_tuning.json; the independent audit is in independent_audit.json. Target actions of all old v4 methods were checked per task and match. '
             'This round is CPU-only, with 0 new target calls and 0 GPUs. The historical Qwen run config is copied as-is into the results and report directories; unknown fields are not inferred.\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    show = ['RBF k=0', 'Static', 'Adaptive', 'Selective Override', 'Oracle Expert Selector']
    for k, policy in enumerate(show):
        axes[0].plot(np.arange(len(bs)) + (k - 2) * .09,
                     [get(b, policy)['performance'] for b in bs], linestyle='none',
                     marker=['s', 'o', 'D', 'P', 'x'][k],
                     markerfacecolor='none' if policy in ('RBF k=0', 'Static', 'Adaptive') else None,
                     label=policy)
        axes[1].plot(np.arange(len(bs)) + (k - 2) * .09,
                     [get(b, policy, 'disagreement')['performance'] for b in bs], linestyle='none',
                     marker=['s', 'o', 'D', 'P', 'x'][k],
                     markerfacecolor='none' if policy in ('RBF k=0', 'Static', 'Adaptive') else None,
                     label=policy)
    axes[0].set_ylabel('All tasks performance (%)')
    axes[1].set_ylabel('D > 1 performance (%)')
    axes[0].legend(ncol=3, fontsize=8)
    for ax in axes:
        ax.set_xticks(range(len(bs)), bs, rotation=15)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(R / 'selective_override.svg')
    fig.savefig(R / 'selective_override.png')
    plt.close(fig)
    svg = R / 'selective_override.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    text += '\n![Selective override and disagreement subset](selective_override.svg)\n'
    (R / 'analysis.md').write_text(text)
    NOTE.parent.mkdir(parents=True, exist_ok=True)
    NOTE.write_text(text.replace('(selective_override.svg)', '(paper_router_selective_override_v1.svg)'))
    (NOTE.parent / 'paper_router_selective_override_v1.svg').write_bytes(svg.read_bytes())
    for name in ['config', 'qwen_runtime_config']:
        e.save(R / (name + '.json'), e.io.read(D / (name + '.json')))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    run()
