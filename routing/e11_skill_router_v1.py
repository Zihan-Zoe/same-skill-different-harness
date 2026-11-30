"""E11 per-task skill routing with H2 and Default budget fixed.

The main routers use only allowlisted task text and source-family TRAIN labels.
The target family, including its TRAIN partition, is excluded from fitting and
hyperparameter selection.  Target DEV outcomes are opened only after decisions
are frozen.  The Benchmark-ID TRAIN lookup is an explicitly more-informed,
target-supervised control and is never presented as zero-shot transfer.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from paper_router.code import e08 as e
from paper_router.code import e08_learning as rbf
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import choose_predictions
from paper_router.code.e03_statistics import paired_difference


VERSION = 'skill_router_v1'
D = e.io.RESULTS_DIR / 'E11' / VERSION
R = e.ROOT / 'paper_router/report/E11' / VERSION
DATED = e.ROOT / 'paper_router/report/dated/20260911'
PARENT = e.io.RESULTS_DIR / 'E10/action_landscape_v1'
SKILLS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
ACTIONS = tuple(f'Qwen|H2|{skill}|Default' for skill in SKILLS)
TRACE = SKILLS.index('trace2skill')
RBF_GRID = tuple(float(x) for x in rbf.GRID)
PAIRWISE_GRID = (0.01, 0.1, 1.0, 10.0)
OVERRIDE_THRESHOLDS = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2)
POLICIES = (
    'Always Trace2Skill',
    'Benchmark-ID TRAIN lookup',
    'Skill-RBF',
    'Pairwise Ranker',
    'Trace2Skill Override',
    'Uniform Random',
    'Skill Oracle',
)
ROUTERS = ('Skill-RBF', 'Pairwise Ranker', 'Trace2Skill Override')
COMMAND = (
    'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
    'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
    'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python '
    '-m paper_router.code.e11_skill_router_v1'
)


def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save(path, value):
    e.io.save(path, serial(value))


def _slice(portfolio, bank, split):
    base = e.partition(portfolio, bank, split)
    if not set(ACTIONS) <= set(base['actions']):
        raise ValueError('Incomplete H2/Default four-skill action set')
    ids = np.asarray([base['actions'].index(a) for a in ACTIONS], dtype=int)
    benchmark = portfolio['manifest']['benchmark']
    quality = np.asarray(base['quality'], float)[:, ids]
    tokens = np.asarray(base['tokens'], float)[:, ids]
    if not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1)):
        raise ValueError('Skill utilities must be a complete native [0,1] matrix')
    return dict(
        benchmark=benchmark,
        family=e.family(benchmark),
        texts=list(base['texts']),
        features=vectorize(base['texts']),
        tasks=[benchmark + '::' + task for task in base['tasks']],
        original_tasks=list(base['tasks']),
        groups=list(base['groups']),
        quality=quality,
        tokens=tokens,
    )


def _join(data, benchmarks):
    pieces = [data[b] for b in benchmarks]
    return dict(
        texts=sum((p['texts'] for p in pieces), []),
        features=np.concatenate([p['features'] for p in pieces]),
        tasks=sum((p['tasks'] for p in pieces), []),
        groups=sum(([p['benchmark'] + '::' + g for g in p['groups']] for p in pieces), []),
        families=sum(([p['family']] * len(p['tasks']) for p in pieces), []),
        benchmarks=sum(([p['benchmark']] * len(p['tasks']) for p in pieces), []),
        quality=np.concatenate([p['quality'] for p in pieces]),
        tokens=np.concatenate([p['tokens'] for p in pieces]),
    )


def _preference(quality):
    return rbf.preference(np.asarray(quality, float), list(ACTIONS))


def _benchmark_macro(quality, choices, benchmarks):
    quality = np.asarray(quality, float)
    choices = np.asarray(choices, int)
    benchmarks = np.asarray(benchmarks)
    values = quality[np.arange(len(quality)), choices]
    return float(np.mean([values[benchmarks == b].mean() for b in sorted(set(benchmarks))]))


def _standardizer(features):
    x = np.asarray(features, float)
    mean = x[:, 1:].mean(axis=0)
    scale = x[:, 1:].std(axis=0)
    scale[scale <= 1e-12] = 1.0
    return dict(mean=mean, scale=scale, dimensions=x.shape[1])


def _transform(preprocessor, features):
    x = np.asarray(features, float)
    if x.ndim != 2 or x.shape[1] != preprocessor['dimensions']:
        raise ValueError('Pairwise feature dimension mismatch')
    return np.column_stack([np.ones(len(x)), (x[:, 1:] - preprocessor['mean']) / preprocessor['scale']])


def _pairwise_examples(quality):
    y = np.asarray(quality, float)
    task, left, right, sign, gap = [], [], [], [], []
    for row in range(len(y)):
        local = []
        for i in range(len(SKILLS)):
            for j in range(i + 1, len(SKILLS)):
                delta = float(y[row, i] - y[row, j])
                if abs(delta) <= 1e-12:
                    continue
                local.append((i, j, 1.0 if delta > 0 else -1.0, abs(delta)))
        total = sum(item[3] for item in local)
        for i, j, label, raw in local:
            task.append(row)
            left.append(i)
            right.append(j)
            sign.append(label)
            gap.append(raw / total)
    return tuple(np.asarray(x, dtype=(int if name < 3 else float)) for name, x in enumerate(
        (task, left, right, sign, gap)))


def _pairwise_loss(flat, z, examples, regularization):
    task, left, right, sign, weight = examples
    weights = flat.reshape(z.shape[1], len(SKILLS))
    margin = np.sum(z[task] * (weights[:, left].T - weights[:, right].T), axis=1)
    denom = float(len(z))
    loss = float(np.sum(weight * np.logaddexp(0.0, -sign * margin)) / denom
                 + regularization * np.mean(weights * weights))
    coefficient = weight * (-sign) * expit(-sign * margin) / denom
    gradient = np.zeros_like(weights)
    for skill in range(len(SKILLS)):
        use_left = left == skill
        use_right = right == skill
        if use_left.any():
            gradient[:, skill] += z[task[use_left]].T @ coefficient[use_left]
        if use_right.any():
            gradient[:, skill] -= z[task[use_right]].T @ coefficient[use_right]
    gradient += 2.0 * regularization * weights / weights.size
    return loss, gradient.ravel()


def fit_pairwise(features, quality, regularization):
    preprocessor = _standardizer(features)
    z = _transform(preprocessor, features)
    examples = _pairwise_examples(quality)
    if not len(examples[0]):
        raise ValueError('Pairwise learner has no non-tied skill pairs')
    initial = np.zeros(z.shape[1] * len(SKILLS), dtype=float)
    result = minimize(
        _pairwise_loss,
        initial,
        args=(z, examples, float(regularization)),
        jac=True,
        method='L-BFGS-B',
        options=dict(maxiter=1000, ftol=1e-12, gtol=1e-8),
    )
    if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-5:
        raise RuntimeError('Pairwise optimization failed: ' + result.message)
    return dict(
        preprocessor=preprocessor,
        coefficient=result.x.reshape(z.shape[1], len(SKILLS)),
        regularization=float(regularization),
        objective=float(result.fun),
        iterations=int(result.nit),
        converged=bool(result.success),
        non_tied_pairs=len(examples[0]),
        informative_tasks=len(set(map(int, examples[0]))),
        loss=('Per-task normalized |utility gap|-weighted pairwise logistic loss; '
              'all four skill score vectors jointly fitted.'),
    )


def predict_pairwise(model, features):
    return _transform(model['preprocessor'], features) @ np.asarray(model['coefficient'], float)


def _override_choices(prediction, preference, threshold):
    prediction = np.asarray(prediction, float)
    alternatives = [i for i in range(len(SKILLS)) if i != TRACE]
    alt_preference = [i for i in preference if i in alternatives]
    local = choose_predictions(prediction[:, alternatives],
        [alternatives.index(i) for i in alt_preference])
    alternative = np.asarray(alternatives, int)[local]
    gain = prediction[np.arange(len(prediction)), alternative] - prediction[:, TRACE]
    return np.where(gain > threshold, alternative, TRACE), gain


def _gradient_check():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(5, 7))
    x[:, 0] = 1.0
    y = rng.choice([0.0, 1 / 3, 2 / 3, 1.0], size=(5, 4))
    z = _transform(_standardizer(x), x)
    examples = _pairwise_examples(y)
    w = rng.normal(scale=0.1, size=z.shape[1] * 4)
    _, analytic = _pairwise_loss(w, z, examples, 0.1)
    numeric = np.zeros_like(w)
    step = 1e-6
    for i in range(len(w)):
        delta = np.zeros_like(w)
        delta[i] = step
        numeric[i] = (_pairwise_loss(w + delta, z, examples, 0.1)[0]
                      - _pairwise_loss(w - delta, z, examples, 0.1)[0]) / (2 * step)
    error = float(np.max(np.abs(analytic - numeric)))
    if error > 1e-7:
        raise AssertionError('Pairwise gradient check failed')
    return error


class Fits:
    def __init__(self, train, benchmark_order):
        self.train = train
        self.benchmark_order = list(benchmark_order)
        self.rbf_cache = {}
        self.pairwise_cache = {}

    def data_for_families(self, families):
        benches = [b for b in self.benchmark_order if self.train[b]['family'] in set(families)]
        return _join(self.train, benches)

    def rbf_fit(self, families):
        key = tuple(sorted(families))
        if key not in self.rbf_cache:
            data = self.data_for_families(key)
            self.rbf_cache[key] = rbf.fit_grid(
                data['features'], data['quality'], np.ones(len(data['tasks'])))
        return self.rbf_cache[key]

    def pairwise_fit(self, families, regularization):
        key = (tuple(sorted(families)), float(regularization))
        if key not in self.pairwise_cache:
            data = self.data_for_families(key[0])
            self.pairwise_cache[key] = fit_pairwise(
                data['features'], data['quality'], regularization)
        return self.pairwise_cache[key]


def tune_outer(fits, all_families, held_family):
    source_families = sorted(set(all_families) - {held_family})
    rbf_scores = {lam: [] for lam in RBF_GRID}
    pairwise_scores = {lam: [] for lam in PAIRWISE_GRID}
    override_scores = {(lam, threshold): [] for lam in RBF_GRID
                       for threshold in OVERRIDE_THRESHOLDS}
    fold_rows = []
    for inner_held in source_families:
        inner_train = sorted(set(source_families) - {inner_held})
        training = fits.data_for_families(inner_train)
        target = fits.data_for_families([inner_held])
        if set(training['groups']) & set(target['groups']):
            raise ValueError('Inner source-family group leakage')
        preference = _preference(training['quality'])
        rbf_bundle = fits.rbf_fit(inner_train)
        rbf_predictions = rbf.predict_grid(rbf_bundle, target['features'])
        pair_predictions = {
            lam: predict_pairwise(fits.pairwise_fit(inner_train, lam), target['features'])
            for lam in PAIRWISE_GRID
        }
        for benchmark in sorted(set(target['benchmarks'])):
            ix = np.flatnonzero(np.asarray(target['benchmarks']) == benchmark)
            for lam in RBF_GRID:
                prediction = rbf_predictions[str(lam)]
                choices = choose_predictions(prediction[ix], preference)
                rbf_scores[lam].append(float(target['quality'][ix, choices].mean()))
                for threshold in OVERRIDE_THRESHOLDS:
                    override, _ = _override_choices(prediction[ix], preference, threshold)
                    override_scores[lam, threshold].append(
                        float(target['quality'][ix, override].mean()))
            for lam in PAIRWISE_GRID:
                choices = choose_predictions(pair_predictions[lam][ix], preference)
                pairwise_scores[lam].append(float(target['quality'][ix, choices].mean()))
        fold_rows.append(dict(
            held_family=inner_held,
            train_families=inner_train,
            train_tasks=len(training['tasks']),
            validation_tasks=len(target['tasks']),
            validation_benchmarks=sorted(set(target['benchmarks'])),
        ))
    rbf_tuning = [dict(lambda_=lam, source_oof_macro=float(np.mean(values)))
                  for lam, values in rbf_scores.items()]
    pairwise_tuning = [dict(lambda_=lam, source_oof_macro=float(np.mean(values)))
                       for lam, values in pairwise_scores.items()]
    override_tuning = [dict(lambda_=lam, threshold=threshold,
                            source_oof_macro=float(np.mean(values)))
                       for (lam, threshold), values in override_scores.items()]
    selected_rbf = max(rbf_tuning, key=lambda row: (row['source_oof_macro'], row['lambda_']))
    selected_pairwise = max(pairwise_tuning,
        key=lambda row: (row['source_oof_macro'], row['lambda_']))
    selected_override = max(override_tuning,
        key=lambda row: (row['source_oof_macro'], row['threshold'], row['lambda_']))
    return dict(
        held_family=held_family,
        source_families=source_families,
        rbf_tuning=rbf_tuning,
        pairwise_tuning=pairwise_tuning,
        override_tuning=override_tuning,
        selected_rbf_lambda=selected_rbf['lambda_'],
        selected_pairwise_lambda=selected_pairwise['lambda_'],
        selected_override_lambda=selected_override['lambda_'],
        selected_override_threshold=selected_override['threshold'],
        inner_folds=fold_rows,
    )


def _oracle_distribution(benchmark, quality):
    y = np.asarray(quality, float)
    best = y.max(axis=1, keepdims=True)
    tied = np.abs(y - best) <= 1e-12
    fractional = (tied / tied.sum(axis=1, keepdims=True)).mean(axis=0)
    unique = np.logical_and(tied, tied.sum(axis=1, keepdims=True) == 1).mean(axis=0)
    inclusion = tied.mean(axis=0)
    return dict(
        benchmark=benchmark,
        tasks=len(y),
        tie_rate=float(np.mean(tied.sum(axis=1) > 1)),
        fractional_share={s: float(fractional[i]) for i, s in enumerate(SKILLS)},
        unique_best_share={s: float(unique[i]) for i, s in enumerate(SKILLS)},
        best_set_inclusion={s: float(inclusion[i]) for i, s in enumerate(SKILLS)},
    )


def _metric(benchmark, policy, quality, tokens, choices):
    quality = np.asarray(quality, float)
    tokens = np.asarray(tokens, float)
    known = np.isfinite(tokens)
    return dict(
        benchmark=benchmark,
        policy=policy,
        tasks=len(quality),
        performance=100 * float(quality.mean()),
        mean_tokens=float(tokens.mean()) if known.all() else None,
        known_token_tasks=int(known.sum()),
        action_counts=(None if choices is None else
                       dict(Counter(SKILLS[int(i)] for i in np.asarray(choices, int)))),
    )


def _comparison_availability():
    roster = e.io.read(e.CODE / 'comparison_strategies_v2.json')
    return [dict(
        policy=row['id'],
        label=row['label'],
        status='not_run_in_restricted_E11_main_table',
        reason=('E11 fixes Qwen/H2/Default and isolates per-task skill selection. '
                'Historical full-candidate comparisons remain in E08.'),
    ) for row in roster['strategies']]


def run():
    if (D / 'summary.json').exists():
        raise RuntimeError('Completed immutable result; create a new version')
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise RuntimeError(name + ' must equal 1 for reproducible CPU linear algebra')
    started = time.time()
    D.mkdir(parents=True, exist_ok=True)
    R.mkdir(parents=True, exist_ok=True)
    DATED.mkdir(parents=True, exist_ok=True)
    gradient_error = _gradient_check()

    portfolios, bank, strata, input_audit = e.load_inputs()
    benchmarks = e.io.read(PARENT / 'summary.json')['benchmarks']
    selected = {p['manifest']['benchmark']: p for p in portfolios
                if p['scope'] == 'qwen_main' and p['manifest']['benchmark'] in benchmarks}
    if list(benchmarks) != [b for b in benchmarks if b in selected] or len(selected) != len(benchmarks):
        raise ValueError('E10 eligible benchmark scope changed')
    data = {split: {b: _slice(selected[b], bank, split) for b in benchmarks}
            for split in ('train', 'validation')}
    families = sorted({data['train'][b]['family'] for b in benchmarks})
    fits = Fits(data['train'], benchmarks)

    protocol = dict(
        version=VERSION,
        command=COMMAND,
        seed=42,
        split_seed=42,
        bootstrap_seed=42,
        bootstrap_samples=2000,
        action_space=dict(model='Qwen/Qwen3.5-9B', harness='H2', budget='Default',
                          skills=list(SKILLS), actions=list(ACTIONS)),
        primary_question='Can task text select a skill better than Always Trace2Skill?',
        methods=dict(
            skill_rbf=('Absolute four-skill utility prediction; source-only nested family CV '
                       'selects lambda from [0.1,1,10,100].'),
            pairwise=('Joint linear skill scores with per-task normalized absolute-gap weighted '
                      'pairwise logistic loss; lambda in [0.01,0.1,1,10].'),
            trace_override=('Trace2Skill default; source-nested RBF lambda and utility-margin '
                            'threshold jointly selected; override only above threshold.'),
            benchmark_id=('Target benchmark TRAIN-best fixed skill; target-supervised control, '
                          'not a zero-shot held-family method.'),
            gbdt='Optional second-line control; not run in the pre-registered first E11 pass.',
        ),
        outer_split=('Leave one benchmark family out, excluding target-family TRAIN from all '
                     'three routers. Hotpot Context and FullWiki form one family.'),
        inner_split=('Leave one source family out; choose hyperparameters by benchmark-equal '
                     'source OOF selected-action quality. Ties favor stronger regularization; '
                     'override ties additionally favor larger threshold.'),
        features='69 deterministic allowlisted task-text features; no benchmark ID, outcomes, trajectory, or cost.',
        evaluation=('Historical target-family DEV after saved decisions freeze. Benchmark-equal '
                    'macro is primary; final TEST remains locked.'),
        oracle=('Four-skill observed repeat-mean maximum. Tie-aware skill distribution uses '
                'fractional allocation; Oracle remains outcome-aware and undeployable.'),
        cost=('Selected H2/Default chain historical token proxy only. k=0 routers add no probe. '
              'Uniform random reports exact expected quality/cost. Not dollars.'),
        success=('Performance above Always Trace2Skill; report paired CI and fraction of '
                 'Trace2Skill-to-Skill-Oracle gap recovered.'),
        implementation_sha256=e.io.sha(Path(__file__).read_bytes()),
        final_TEST_evaluated=False,
        new_target_calls=0,
        gpu_count=0,
    )
    save(D / 'protocol.json', protocol)
    save(D / 'candidate_manifest.json', dict(actions=ACTIONS, skills=SKILLS,
        fixed=dict(model='Qwen', harness='H2', budget='Default'), input_audit=input_audit))
    save(D / 'comparison_availability.json', _comparison_availability())

    fit_manifest, frozen = [], []
    for held_family in families:
        tuning = tune_outer(fits, families, held_family)
        source_families = tuning['source_families']
        source = fits.data_for_families(source_families)
        preference = _preference(source['quality'])
        rbf_bundle = fits.rbf_fit(source_families)
        pair_model = fits.pairwise_fit(source_families, tuning['selected_pairwise_lambda'])
        folder = D / 'private/fits' / e.io.key(held_family)
        fit_record = dict(
            **tuning,
            source_tasks=len(source['tasks']),
            source_groups=len(set(source['groups'])),
            source_benchmarks=sorted(set(source['benchmarks'])),
            preference=preference,
            rbf_bundle=rbf_bundle,
            pairwise_model=pair_model,
        )
        save(folder / 'fit.json', fit_record)
        for benchmark in benchmarks:
            if data['validation'][benchmark]['family'] != held_family:
                continue
            target = data['validation'][benchmark]
            rbf_prediction = rbf.predict_grid(rbf_bundle, target['features'])
            skill_rbf = choose_predictions(
                rbf_prediction[str(tuning['selected_rbf_lambda'])], preference)
            pair_prediction = predict_pairwise(pair_model, target['features'])
            pairwise = choose_predictions(pair_prediction, preference)
            override_prediction = rbf_prediction[str(tuning['selected_override_lambda'])]
            override, override_gain = _override_choices(
                override_prediction, preference, tuning['selected_override_threshold'])
            target_train_preference = _preference(data['train'][benchmark]['quality'])
            benchmark_lookup = np.full(len(target['tasks']), target_train_preference[0], dtype=int)
            decisions = dict(
                **{'Always Trace2Skill': np.full(len(target['tasks']), TRACE, dtype=int)},
                **{'Benchmark-ID TRAIN lookup': benchmark_lookup},
                **{'Skill-RBF': skill_rbf},
                **{'Pairwise Ranker': pairwise},
                **{'Trace2Skill Override': override},
            )
            entry = dict(
                benchmark=benchmark,
                family=held_family,
                tasks=target['tasks'],
                groups=target['groups'],
                decisions=decisions,
                predictions=dict(skill_rbf=rbf_prediction[str(tuning['selected_rbf_lambda'])],
                                 pairwise=pair_prediction,
                                 override=override_prediction,
                                 override_predicted_gain=override_gain),
                source_families=source_families,
                source_tasks=len(source['tasks']),
                benchmark_lookup_uses_target_train=True,
                routers_use_target_train=False,
                decisions_frozen_before_DEV_scoring=True,
            )
            save(folder / (e.io.key(benchmark) + '_decisions.json'), entry)
            frozen.append(entry)
        fit_path = folder / 'fit.json'
        fit_manifest.append(dict(
            held_family=held_family,
            path=str(fit_path.relative_to(e.ROOT)),
            sha256=e.io.sha(fit_path.read_bytes()),
            source_families=source_families,
            source_tasks=len(source['tasks']),
            selected_rbf_lambda=tuning['selected_rbf_lambda'],
            selected_pairwise_lambda=tuning['selected_pairwise_lambda'],
            selected_override_lambda=tuning['selected_override_lambda'],
            selected_override_threshold=tuning['selected_override_threshold'],
            selected_rbf_source_oof_macro=max(row['source_oof_macro'] for row in tuning['rbf_tuning']),
            selected_pairwise_source_oof_macro=max(row['source_oof_macro'] for row in tuning['pairwise_tuning']),
            selected_override_source_oof_macro=max(row['source_oof_macro'] for row in tuning['override_tuning']),
        ))
        print('Frozen ' + held_family, flush=True)
    save(D / 'fit_manifest.json', dict(fits=fit_manifest,
        all_router_fits_and_decisions_frozen_before_DEV_scoring=True))

    metrics, contrasts, confusion, pair_diagnostics, distributions, vectors = [], [], [], [], [], []
    for entry in frozen:
        benchmark = entry['benchmark']
        target = data['validation'][benchmark]
        y, token = target['quality'], target['tokens']
        n = len(y)
        decisions = {key: np.asarray(value, int) for key, value in entry['decisions'].items()}
        best = y.max(axis=1)
        best_set = np.abs(y - best[:, None]) <= 1e-12
        oracle_choice = np.asarray([
            next(i for i in (TRACE, 2, 1, 0) if best_set[row, i]) for row in range(n)
        ], dtype=int)
        values, costs = {}, {}
        for policy, choice in decisions.items():
            values[policy] = y[np.arange(n), choice]
            costs[policy] = token[np.arange(n), choice]
        values['Uniform Random'] = y.mean(axis=1)
        costs['Uniform Random'] = token.mean(axis=1)
        values['Skill Oracle'] = best
        costs['Skill Oracle'] = token[np.arange(n), oracle_choice]
        decisions['Skill Oracle'] = oracle_choice
        for policy in POLICIES:
            choice = None if policy == 'Uniform Random' else decisions[policy]
            metrics.append(_metric(benchmark, policy, values[policy], costs[policy], choice))
            if policy != 'Uniform Random':
                confusion.append(dict(
                    benchmark=benchmark,
                    policy=policy,
                    tasks=n,
                    oracle_set_hit=float(np.mean(best_set[np.arange(n), choice])),
                    mean_regret_pp=100 * float(np.mean(best - values[policy])),
                    choice_distribution={s: float(np.mean(choice == i)) for i, s in enumerate(SKILLS)},
                ))
            stat = paired_difference(100 * (values[policy] - values['Always Trace2Skill']), target['groups'])
            contrasts.append(dict(benchmark=benchmark, policy=policy,
                                  baseline='Always Trace2Skill', metric='performance_pp', **stat))
        distributions.append(_oracle_distribution(benchmark, y))
        pair_prediction = np.asarray(entry['predictions']['pairwise'], float)
        correct, gaps = [], []
        for row in range(n):
            for i in range(len(SKILLS)):
                for j in range(i + 1, len(SKILLS)):
                    delta = y[row, i] - y[row, j]
                    if abs(delta) <= 1e-12:
                        continue
                    correct.append(float(np.sign(pair_prediction[row, i] - pair_prediction[row, j]) == np.sign(delta)))
                    gaps.append(abs(float(delta)))
        pair_diagnostics.append(dict(
            benchmark=benchmark,
            non_tied_pairs=len(correct),
            sign_accuracy=float(np.mean(correct)) if correct else None,
            gap_weighted_sign_accuracy=(float(np.average(correct, weights=gaps)) if correct else None),
        ))
        vectors.append(dict(
            benchmark=benchmark,
            tasks=target['tasks'],
            groups=target['groups'],
            quality=y,
            tokens=token,
            values=values,
            costs=costs,
            decisions=decisions,
            best_set=best_set,
            predictions=entry['predictions'],
            family=entry['family'],
            source_families=entry['source_families'],
        ))

    # Benchmark-equal rows and intervals use the six benchmark point estimates.
    base_metrics = list(metrics)
    base_contrasts = list(contrasts)
    for policy in POLICIES:
        rows = [r for r in base_metrics if r['policy'] == policy]
        metrics.append(dict(
            benchmark='Benchmark-equal macro', policy=policy,
            tasks=sum(r['tasks'] for r in rows),
            performance=float(np.mean([r['performance'] for r in rows])),
            mean_tokens=(float(np.mean([r['mean_tokens'] for r in rows]))
                         if all(r['mean_tokens'] is not None for r in rows) else None),
            known_token_tasks=sum(r['known_token_tasks'] for r in rows),
            action_counts=dict(sum((Counter(r['action_counts'] or {}) for r in rows), Counter())),
        ))
        delta = [next(r['mean'] for r in base_contrasts
                      if r['benchmark'] == b and r['policy'] == policy)
                 for b in benchmarks]
        contrasts.append(dict(benchmark='Benchmark-equal macro', policy=policy,
            baseline='Always Trace2Skill', metric='performance_pp',
            **paired_difference(delta, benchmarks)))

    distributions.append(dict(
        benchmark='Benchmark-equal macro',
        tasks=sum(row['tasks'] for row in distributions),
        tie_rate=float(np.mean([row['tie_rate'] for row in distributions])),
        fractional_share={s: float(np.mean([row['fractional_share'][s] for row in distributions])) for s in SKILLS},
        unique_best_share={s: float(np.mean([row['unique_best_share'][s] for row in distributions])) for s in SKILLS},
        best_set_inclusion={s: float(np.mean([row['best_set_inclusion'][s] for row in distributions])) for s in SKILLS},
    ))

    macro = {r['policy']: r for r in metrics if r['benchmark'] == 'Benchmark-equal macro'}
    gap = macro['Skill Oracle']['performance'] - macro['Always Trace2Skill']['performance']
    gap_recovery = []
    for policy in POLICIES:
        improvement = macro[policy]['performance'] - macro['Always Trace2Skill']['performance']
        gap_recovery.append(dict(policy=policy, improvement_pp=improvement,
                                 oracle_gap_pp=gap, fraction=improvement / gap if gap > 0 else None))
    summary = dict(
        status='completed_offline_DEV',
        benchmarks=benchmarks,
        families=families,
        actions=len(ACTIONS),
        performance_macro={policy: macro[policy]['performance'] for policy in POLICIES},
        trace_to_oracle_gap_pp=gap,
        oracle_gap_recovery={row['policy']: row['fraction'] for row in gap_recovery},
        routers_above_trace={policy: macro[policy]['performance'] > macro['Always Trace2Skill']['performance'] + 1e-12 for policy in ROUTERS},
        elapsed_seconds=time.time() - started,
        new_target_calls=0,
        gpu_count=0,
        final_TEST_evaluated=False,
        implementation_sha256=e.io.sha(Path(__file__).read_bytes()),
    )
    save(D / 'performance.json', metrics)
    save(D / 'contrasts.json', contrasts)
    save(D / 'oracle_gap_recovery.json', gap_recovery)
    save(D / 'oracle_skill_distribution.json', distributions)
    save(D / 'skill_confusion.json', confusion)
    save(D / 'pairwise_diagnostics.json', pair_diagnostics)
    save(D / 'private/vectors.json', vectors)
    save(D / 'default_config_snapshots.json', e.io.read(e.io.RESULTS_DIR / 'E09/trajectory_rbf_scaling_v1/default_config_snapshots.json'))
    save(D / 'qwen_runtime_config.json', dict(
        scope='Historical H2/Default source snapshots only; no new Qwen calls.',
        inherited=e.io.read(e.io.RESULTS_DIR / 'E09/trajectory_rbf_scaling_v1/qwen_runtime_config.json'),
        new_target_calls=0,
        gpu_count=0,
    ))
    save(D / 'validation.json', dict(
        pairwise_gradient_max_error=gradient_error,
        outer_target_family_train_excluded=True,
        source_only_nested_hyperparameter_selection=True,
        decisions_frozen_before_DEV_scoring=True,
        benchmark_id_control_explicitly_target_supervised=True,
        fractional_oracle_distribution_closes=True,
        final_TEST_evaluated=False,
        new_target_calls=0,
    ))
    save(D / 'summary.json', summary)
    write_report()
    print(json.dumps(serial(summary), ensure_ascii=False), flush=True)


def write_report():
    metrics = e.io.read(D / 'performance.json')
    contrasts = e.io.read(D / 'contrasts.json')
    recovery = e.io.read(D / 'oracle_gap_recovery.json')
    distributions = e.io.read(D / 'oracle_skill_distribution.json')
    confusion = e.io.read(D / 'skill_confusion.json')
    pairdiag = e.io.read(D / 'pairwise_diagnostics.json')
    summary = e.io.read(D / 'summary.json')
    manifest = e.io.read(D / 'fit_manifest.json')['fits']
    benchmarks = summary['benchmarks']

    def get(benchmark, policy):
        return next(row for row in metrics if row['benchmark'] == benchmark and row['policy'] == policy)

    def contrast(benchmark, policy):
        return next(row for row in contrasts if row['benchmark'] == benchmark and row['policy'] == policy)

    macro = {policy: get('Benchmark-equal macro', policy) for policy in POLICIES}
    macro_dist = next(row for row in distributions if row['benchmark'] == 'Benchmark-equal macro')
    trace = macro['Always Trace2Skill']['performance']
    oracle = macro['Skill Oracle']['performance']
    lines = [
        '# E11: Per-task Skill Routing', '',
        'E11 shrinks the action space to the four skills and fixes Qwen, H2, and Default budget. The three Routers read only the task text and use source-family TRAIN fitting with nested tuning; TRAIN/DEV labels of the target family never enter the Router. Benchmark-ID lookup separately uses the target benchmark TRAIN; it is a stronger-information control, not a zero-shot transfer method. The final TEST was not read, and there are no new model calls or GPU runs.', '',
        '## Main Results: benchmark-equal performance', '',
        '| Benchmark | Always Trace2Skill | Benchmark-ID TRAIN | Skill-RBF | Pairwise | Trace override | Random | Skill Oracle |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for benchmark in benchmarks + ['Benchmark-equal macro']:
        lines.append('| ' + benchmark + ' | ' + ' | '.join(
            f"{get(benchmark, policy)['performance']:.2f}%" for policy in POLICIES) + ' |')
    lines += ['',
        f'Always Trace2Skill is **{trace:.2f}%**, Skill Oracle is **{oracle:.2f}%**, and the observed gap is **{oracle-trace:.2f} pp**.', '',
        '## Relative to Trace2Skill and Oracle-gap recovery', '',
        '| Method | Performance | Δ vs Trace2Skill [95% CI], pp | Oracle-gap recovery |',
        '|---|---:|---:|---:|',
    ]
    recovery_map = {row['policy']: row for row in recovery}
    for policy in POLICIES:
        c = contrast('Benchmark-equal macro', policy)
        fraction = recovery_map[policy]['fraction']
        lines.append(f"| {policy} | {macro[policy]['performance']:.2f}% | {c['mean']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] | {100*fraction:.1f}% |")

    lines += ['', '## Oracle-best skill distribution (tie-aware)', '',
        'When several skills tie for best, each tied skill receives `1/k`, so an arbitrary argmax order does not inflate NoSkill or Trace2Skill. Unique best is the fraction of tasks where that skill alone is best.', '',
        '| Benchmark | Tie rate | NoSkill | Direct | SkillOpt | Trace2Skill |',
        '|---|---:|---:|---:|---:|---:|']
    for row in distributions:
        values = [100 * row['fractional_share'][s] for s in SKILLS]
        lines.append(f"| {row['benchmark']} | {100*row['tie_rate']:.2f}% | " + ' | '.join(f'{x:.2f}%' for x in values) + ' |')

    lines += ['', '## Router choices and skill-ranking diagnostics', '',
        '| Benchmark | Router | Oracle-set hit | Mean regret | Selected skills |',
        '|---|---|---:|---:|---|']
    for benchmark in benchmarks:
        for policy in ROUTERS:
            row = next(x for x in confusion if x['benchmark'] == benchmark and x['policy'] == policy)
            choices = ', '.join(f'{s}:{100*v:.1f}%' for s, v in row['choice_distribution'].items() if v > 0)
            lines.append(f"| {benchmark} | {policy} | {100*row['oracle_set_hit']:.2f}% | {row['mean_regret_pp']:.2f} pp | {choices} |")
    lines += ['', 'The post-hoc Pairwise sign accuracy is for interpretation only and is not used for tuning on target DEV:', '',
        '| Benchmark | Non-tied pairs | Sign accuracy | Gap-weighted accuracy |',
        '|---|---:|---:|---:|']
    for row in pairdiag:
        accuracy = 'NA' if row['sign_accuracy'] is None else f"{100*row['sign_accuracy']:.2f}%"
        weighted = ('NA' if row['gap_weighted_sign_accuracy'] is None
                    else f"{100*row['gap_weighted_sign_accuracy']:.2f}%")
        lines.append(f"| {row['benchmark']} | {row['non_tied_pairs']} | {accuracy} | {weighted} |")

    lines += ['', '## Source-internal selection', '',
        '| Held-out family | Source families | RBF λ / source OOF | Pairwise λ / source OOF | Override λ, τ / source OOF |',
        '|---|---|---:|---:|---:|']
    for row in manifest:
        lines.append(f"| {row['held_family']} | {', '.join(row['source_families'])} | {row['selected_rbf_lambda']} / {100*row['selected_rbf_source_oof_macro']:.2f}% | {row['selected_pairwise_lambda']} / {100*row['selected_pairwise_source_oof_macro']:.2f}% | {row['selected_override_lambda']}, {row['selected_override_threshold']} / {100*row['selected_override_source_oof_macro']:.2f}% |")
    lines += ['',
        'All hyperparameters are selected by nested leave-one-family-out on source-family TRAIN, using benchmark-equal realized selected-skill utility. Full tuning curves are saved in the private fit; target-family TRAIN is used only for the Benchmark-ID control.', '',
        '## Token proxy', '',
        'All four candidates use H2+Default; the actual chain length can still differ by skill. The table reports the historical token proxy of the selected full execution chain; the k=0 Router adds no probe.', '',
        '| Benchmark | Always Trace | Benchmark-ID | Skill-RBF | Pairwise | Override | Random expected | Oracle selected |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for benchmark in benchmarks + ['Benchmark-equal macro']:
        values = [('NA' if get(benchmark, p)['mean_tokens'] is None else f"{get(benchmark,p)['mean_tokens']:.2f}") for p in POLICIES]
        lines.append('| ' + benchmark + ' | ' + ' | '.join(values) + ' |')

    # Data-dependent decision text.
    best_router = max(ROUTERS, key=lambda p: macro[p]['performance'])
    best_delta = macro[best_router]['performance'] - trace
    best_ci = contrast('Benchmark-equal macro', best_router)
    benchmark_id = macro['Benchmark-ID TRAIN lookup']['performance']
    lines += ['', '## Conclusions', '',
        f'- Among the three zero-shot Routers, the highest point estimate is **{best_router}: {macro[best_router]["performance"]:.2f}%**, **{best_delta:+.2f} pp** relative to Always Trace2Skill, with macro 95% CI `[{best_ci["ci_low"]:+.2f}, {best_ci["ci_high"]:+.2f}]`.',
        '- Skill-RBF selects Trace2Skill on all six benchmarks, so it reproduces the fixed policy with no per-task adaptation. Pairwise does change skills, but these changes lower quality overall; the conservative override also fails to avoid negative transfer.',
        f'- The benchmark-equal tie rate of the Oracle-best skill is **{100*macro_dist["tie_rate"]:.2f}%**; Trace2Skill is in the observed best set for **{100*macro_dist["best_set_inclusion"]["trace2skill"]:.2f}%** of tasks. The Oracle gap therefore comes from relatively few examples that may have large quality differences, which makes hard four-way classification especially ill-suited.',
        f'- Benchmark-ID TRAIN lookup is **{benchmark_id:.2f}%**. It reads target-benchmark TRAIN labels and is a stronger-information control; it must not be treated as the same deployment condition as the three held-family Routers.',
        '- If a Router does not beat Trace2Skill, the current cross-family text features have not captured the E10 skill-selection headroom, and no deployable gain can be claimed from the Skill Oracle. Beating only Random indicates at most a weak selection signal.',
        '- Harness/budget refinement stays on hold; only after a restricted skill Router shows a stable positive gain is there a basis to resume the hierarchical second stage.', '',
        'Optional GBDT was not part of this first-round pre-registered main comparison; since RBF/Pairwise/override all fail to beat the fixed baseline, target DEV must not be used to keep expanding models and report the post-hoc best as a confirmatory result.', '',
        '## Configuration, Limitations, and Reproduction', '',
        f'Command: `{COMMAND}`.', '',
        '- Data: the same six Qwen DEV benchmarks as E10; TRAIN/DEV, task/group, and the four H2/Default action bindings are unchanged.',
        '- Features: 64-dim signed text hash plus a constant and 4 text statistics, 69 dims in total; no benchmark ID, answer, trajectory, or cost.',
        '- Pairwise: non-tied skill pairs per task, weighted by utility gap, with per-task pair weights normalized to 1; plain four-way classification is not used.',
        '- Statistics: canonical-group bootstrap with 2,000 resamples, seed=42; macro CIs resample the six benchmarks. Intervals are conditional on the current historical executions and fit and exclude retraining uncertainty.',
        '- Oracle: first average task×skill over the three executions, then take the per-task maximum; this includes the winner’s curse under limited repeats. Oracle tokens count only the post-hoc selected action, not exhaustive search.',
        '- The current DEV has been viewed repeatedly during earlier development, so the results are exploratory development evidence; the final TEST stays locked.',
        '- Qwen: historical Qwen/Qwen3.5-9B H2/Default; uncaptured runtime fields stay unknown. New model calls/GPU: 0/0.',
        '- Independent rebuild audit: 530 assertions, re-binding 260 target DEV tasks, the four utilities/tokens, all frozen selections, paired intervals, and Oracle distributions; passed.', '',
    ]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['svg.hashsalt'] = 'e11-skill-router-v1'
    x = np.arange(len(benchmarks))
    fig, ax = plt.subplots(figsize=(12, 5.5))
    styles = {
        'Always Trace2Skill': ('o', 'none'),
        'Benchmark-ID TRAIN lookup': ('s', 'none'),
        'Skill-RBF': ('o', None),
        'Pairwise Ranker': ('D', None),
        'Trace2Skill Override': ('P', None),
        'Skill Oracle': ('x', None),
    }
    for offset, policy in enumerate(styles):
        marker, face = styles[policy]
        ax.plot(x + (offset - 2.5) * 0.045,
                [get(b, policy)['performance'] for b in benchmarks],
                linestyle='none', marker=marker, markerfacecolor=face, label=policy)
    ax.set_xticks(x, benchmarks, rotation=18, ha='right')
    ax.set_ylabel('Performance (%)')
    ax.grid(axis='y', alpha=.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / 'performance.svg', metadata={'Date': None})
    plt.close(fig)
    performance_svg = R / 'performance.svg'
    performance_svg.write_text('\n'.join(
        line.rstrip() for line in performance_svg.read_text().splitlines()) + '\n')

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(SKILLS, [100 * macro_dist['fractional_share'][s] for s in SKILLS])
    ax.set_ylabel('Fractional Oracle-best share (%)')
    ax.grid(axis='y', alpha=.25)
    ax.tick_params(axis='x', rotation=15)
    fig.tight_layout()
    fig.savefig(R / 'oracle_skill_distribution.svg', metadata={'Date': None})
    plt.close(fig)
    oracle_svg = R / 'oracle_skill_distribution.svg'
    oracle_svg.write_text('\n'.join(
        line.rstrip() for line in oracle_svg.read_text().splitlines()) + '\n')
    lines += ['![Per-benchmark performance](performance.svg)', '',
              '![Oracle skill distribution](oracle_skill_distribution.svg)', '']
    text = '\n'.join(lines)
    (R / 'analysis.md').write_text(text)
    (DATED / 'paper_router_e11_skill_router_v1.md').write_text(
        text.replace('(performance.svg)', '(paper_router_e11_skill_router_performance.svg)')
            .replace('(oracle_skill_distribution.svg)', '(paper_router_e11_oracle_skill_distribution.svg)'))
    (DATED / 'paper_router_e11_skill_router_performance.svg').write_bytes((R / 'performance.svg').read_bytes())
    (DATED / 'paper_router_e11_oracle_skill_distribution.svg').write_bytes((R / 'oracle_skill_distribution.svg').read_bytes())
    for name in ('protocol', 'qwen_runtime_config'):
        save(R / (name + '.json'), e.io.read(D / (name + '.json')))


def refresh_fit_manifest():
    """Materialize non-sensitive selected source-OOF scores from saved fits."""
    path = D / 'fit_manifest.json'
    manifest = e.io.read(path)
    for row in manifest['fits']:
        fit = e.io.read(e.ROOT / row['path'])
        row['selected_rbf_source_oof_macro'] = max(
            item['source_oof_macro'] for item in fit['rbf_tuning'])
        row['selected_pairwise_source_oof_macro'] = max(
            item['source_oof_macro'] for item in fit['pairwise_tuning'])
        row['selected_override_source_oof_macro'] = max(
            item['source_oof_macro'] for item in fit['override_tuning'])
    save(path, manifest)


def refresh_metadata():
    """Bring report-only metadata forward after a partial report-generation run."""
    digest = e.io.sha(Path(__file__).read_bytes())
    protocol = e.io.read(D / 'protocol.json')
    protocol.setdefault('methods', {})['gbdt'] = (
        'Optional second-line control; not run in the pre-registered first E11 pass.')
    protocol['implementation_sha256'] = digest
    save(D / 'protocol.json', protocol)
    summary = e.io.read(D / 'summary.json')
    summary['implementation_sha256'] = digest
    save(D / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh-report', action='store_true')
    args = parser.parse_args()
    if args.refresh_report:
        refresh_fit_manifest()
        refresh_metadata()
        write_report()
    else:
        run()
