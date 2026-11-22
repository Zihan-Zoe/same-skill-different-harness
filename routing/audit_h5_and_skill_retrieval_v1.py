"""Independently reconcile frozen models, replay rows, summaries and intervals.

Only the extracted E01 TRAIN/DEV caches are consumed; no raw TEST is opened.
This audit never refits or changes policies and never makes model calls.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import json

import numpy as np

from paper_router.code import routing_study_inputs as io
from paper_router.code import h5_online_bandit as bandit
from paper_router.code import h2_high_skill_retrieval as retrieval
from paper_router.code.e03_features import vectorize
from paper_router.code.paths import ROOT, RESULTS_DIR

H5 = RESULTS_DIR / 'H5/online_bandit_v1'
HIGH = RESULTS_DIR / 'SkillRetrievalHigh/content_v1'
ORDER = ('H1', 'H0', 'H2', 'H3')


def read(path):
    return json.loads(path.read_text())


def compressed(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name(text):
    return text.lower().replace(' ', '_').replace('.', '_').replace('-', '_')


def mean(values):
    return None if any(v is None for v in values) else float(np.mean(values))


def equal(actual, expected):
    if expected is None:
        assert actual is None, (actual, expected)
    else:
        assert actual is not None and np.isclose(actual, expected, rtol=0., atol=1e-8), (actual, expected)


def ci(rows, a, b):
    tasks = defaultdict(list)
    groups = {}
    for row in rows:
        tasks[row['task_id']].append(row['quality'][a] - row['quality'][b])
        groups[row['task_id']] = row['canonical_group']
    clusters = defaultdict(list)
    for task, values in tasks.items():
        clusters[groups[task]].append(np.mean(values))
    sums = np.asarray([sum(values) for values in clusters.values()])
    sizes = np.asarray([len(values) for values in clusters.values()])
    draw = np.random.default_rng(42).integers(0, len(sums), size=(2000, len(sums)))
    ratio = 100 * sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    return np.quantile(ratio, [.025, .975])


def check_summary(rows, summaries):
    for policy, saved in summaries.items():
        tokens = [r['costs'][policy]['tokens'] for r in rows]
        known = [v for v in tokens if v is not None]
        equal(saved['performance'], 100 * np.mean([r['quality'][policy] for r in rows]))
        equal(saved['mean_tokens'], mean(tokens))
        equal(saved['mean_calls'], mean([r['costs'][policy]['calls'] for r in rows]))
        equal(saved['token_coverage'], len(known) / len(tokens))
        equal(saved['known_subtotal_mean'], float(np.mean(known)) if known else None)
        assert saved['tasks'] == len({r['task_id'] for r in rows})
        assert saved['executions'] == len(rows)


def check_folds(folds, source_rows, row_unit):
    source = set(r['canonical_group'] for r in source_rows)
    held_counts = Counter()
    for fold in folds:
        train, valid = set(fold['train_groups']), set(fold['validation_groups'])
        assert not train & valid and train | valid == source
        held_counts.update(valid)
        expected_train = sum(r['canonical_group'] in train for r in source_rows) * row_unit
        expected_valid = sum(r['canonical_group'] in valid for r in source_rows) * row_unit
        if 'train_rows' in fold:
            assert fold['train_rows'] == expected_train and fold['validation_rows'] == expected_valid
        else:
            assert fold['train_tasks'] == expected_train and fold['validation_tasks'] == expected_valid
            assert fold['index_training_text_count'] == expected_train
    if folds:
        assert held_counts == Counter({g: 1 for g in source})


def audit_h5(texts, locations, input_audit):
    summaries, training = read(H5 / 'summary.json'), read(H5 / 'training_audit.json')
    decisions = io.read_gz(H5 / 'evaluated_decisions.jsonl.gz')
    grouped = defaultdict(list)
    for decision in decisions:
        grouped[decision['model'], decision['benchmark'], decision['skill']].append(decision)
    files = {}; n_decisions = 0; n_folds = 0
    for model, stem in io.MODELS.items():
        cache_path = io.CACHE / (stem + '.jsonl.gz')
        assert digest(cache_path) == input_audit['models'][model]['records_sha256']
        rows = io.read_gz(cache_path)
        for r in rows:
            assert locations[r['benchmark'], r['task_id']] == {'split': r['split'], 'canonical_group': r['canonical_group']}
        lookup = {(r['benchmark'], r['task_id'], r['skill'], r['harness'], r['repeat']): r for r in rows}
        for audit in (a for a in training if a['model'] == model):
            bench, skill = audit['benchmark'], audit['skill']
            path = ROOT / audit['model_file']; fit = compressed(path)
            files[str(path.relative_to(ROOT))] = digest(path)
            assert fit['model'] == model and fit['benchmark'] == bench and fit['skill'] == skill
            source = [r for r in rows if r['benchmark'] == bench and r['skill'] == skill
                      and r['split'] == 'train' and r['harness'] == 'H1' and r['repeat'] == 1]
            check_folds(audit['tuning']['folds'], source, 3)
            n_folds += len(audit['tuning']['folds'])
            if audit['tuning']['folds']:
                best = max(audit['tuning']['candidates'], key=lambda c: (c['source_oof_quality'], -c['passes'], c['ridge'], -c['alpha']))
                assert fit['selected_config'] == {k: best[k] for k in ('alpha', 'ridge', 'passes')}
            assert sum(fit['model_state']['pulls']) == len(source) * 3 * fit['selected_config']['passes']
            assert audit['dev_update_count'] == 0
            dev = grouped[model, bench, skill]
            frozen = compressed(H5 / 'decisions' / f'{name(model)}_{name(bench)}_{skill}.json.gz')
            assert [(r['task_id'], r['repeat']) for r in dev] == [(r['task_id'], r['repeat']) for r in frozen]
            contexts = []
            for r in dev:
                p = lookup[bench, r['task_id'], skill, 'H1', r['repeat']]
                assert p['split'] == 'validation' and p['source'] == r['probe_source']
                assert p['source_sha256'] == r['probe_sha256']
                tx = vectorize([texts[bench, r['task_id']]], dimensions=16)[0].tolist()
                contexts.append(tx + [np.nan if v is None else v for v in p['trajectory']])
                held = [rep for rep in (1, 2, 3) if rep != r['repeat']]
                assert r['restart_repeats'] == held
                for h in io.HARNESSES:
                    actions = [p] if h == 'H1' else [lookup[bench, r['task_id'], skill, h, rep] for rep in held]
                    equal(r['quality'][h], np.mean([a['score'] for a in actions]))
                    for k in ('tokens', 'calls'):
                        equal(r['costs'][h][k], mean([a[k] for a in actions]))
                chosen = r['selected_harness']
                equal(r['quality']['H5'], r['quality'][chosen])
                for k in ('tokens', 'calls'):
                    terminal = r['costs'][chosen][k]
                    expected = terminal if chosen == 'H1' else None if p[k] is None or terminal is None else p[k] + terminal
                    equal(r['costs']['H5'][k], expected)
            predicted = bandit.predict(fit, contexts)
            assert predicted.tolist() == [r['choice'] for r in frozen]
            assert [ORDER[a] for a in predicted] == [r['selected_harness'] for r in dev]
            n_decisions += len(dev)
    for saved in summaries:
        rr = [r for r in decisions if r['model'] == saved['model'] and r['benchmark'] == saved['benchmark']]
        check_summary(rr, saved['policies'])
        np.testing.assert_allclose(saved['h5_minus_h2_ci'], ci(rr, 'H5', 'H2'), rtol=0, atol=1e-8)
        np.testing.assert_allclose(saved['h5_minus_h3_ci'], ci(rr, 'H5', 'H3'), rtol=0, atol=1e-8)
        assert saved['selection_counts'] == dict(Counter(r['selected_harness'] for r in rr))
    assert len(summaries) == 36 and len(files) == 144 and n_decisions == len(decisions)
    variable = sum(len({r['selected_harness'] for r in rr}) > 1 for rr in grouped.values())
    task_variable = sum(any(len({r['selected_harness'] for r in rr if r['repeat'] == rep}) > 1
                            for rep in (1, 2, 3)) for rr in grouped.values())
    result = dict(status='pass', model_benchmark_cells=36, frozen_models=144, source_folds=n_folds,
        reconstructed_decisions=n_decisions, paired_intervals=72,
        skill_specific_fits_with_multiple_dev_actions=variable,
        skill_specific_fits_with_between_task_variation_within_a_repeat=task_variable,
        variation_limit='Variation does not isolate gains over source-selected per-skill constant harness policies.',
        h5_above_h2=sum(r['policies']['H5']['performance'] > r['policies']['H2']['performance'] + 1e-9 for r in summaries),
        h5_above_best_h0_h3=sum(r['policies']['H5']['performance'] > max(r['policies'][p]['performance'] for p in io.HARNESSES[:4]) + 1e-9 for r in summaries),
        checks=['source cache digests', 'E01 TRAIN/DEV identities', 'selected source hyperparameters',
            'source fold groups/counts', 'selected-action update count', 'saved-model frozen DEV predictions',
            'own-repeat H1 keep', 'disjoint-repeat restart', 'complete probe+restart recorded costs',
            'all summary metrics and paired group bootstrap intervals'], model_file_sha256=files,
        raw_test_opened=False, new_model_calls=0, retraining_performed=False)
    io.save(H5 / 'independent_audit.json', result)
    return result


def audit_retrieval(texts, locations, input_audit):
    path = io.CACHE / 'qwen_high.jsonl.gz'
    assert digest(path) == input_audit['high_records_sha256']
    rows = io.read_gz(path)
    for r in rows:
        assert locations[r['benchmark'], r['task_id']] == {'split': r['split'], 'canonical_group': r['canonical_group']}
    lookup = {(r['benchmark'], r['task_id'], r['skill'], r['repeat']): r for r in rows}
    summaries, training = read(HIGH / 'summary.json'), read(HIGH / 'training_audit.json')
    decisions = io.read_gz(HIGH / 'evaluated_decisions.jsonl.gz')
    files = {}; n_folds = 0; n_decisions = 0
    for audit in training:
        bench = audit['benchmark']
        path = HIGH / 'models' / f'qwen_{name(bench)}.json.gz'; model = compressed(path)
        files[str(path.relative_to(ROOT))] = digest(path)
        index = model['fit']['index']
        assert [hashlib.sha256(d.encode()).hexdigest() for d in index['documents']] == index['document_sha256']
        assert index['document_sha256'] == [r['sha256'] for r in audit['document_audit']]
        source = [r for r in rows if r['benchmark'] == bench and r['split'] == 'train'
                  and r['skill'] == 'trace2skill' and r['repeat'] == 1]
        check_folds(audit['source_cv']['folds'], source, 1); n_folds += len(audit['source_cv']['folds'])
        assert index['training_text_count'] == len(source)
        candidates = audit['source_cv']['candidates']
        best = max(candidates, key=lambda c: (c['net_gain'], -c['override_rate'], c['threshold'], c['alpha'])) if candidates else None
        assert model['force_trace'] == (best is None or best['net_gain'] <= 1e-12)
        if not model['force_trace']:
            assert model['threshold'] == best['threshold'] and model['fit']['alpha'] == best['alpha']
        rr = [r for r in decisions if r['benchmark'] == bench]
        qtext = [texts[bench, r['task_id']] for r in rr]
        predicted = retrieval.predict(model, qtext)
        lexical = retrieval.plain_retrieve(index['documents'], qtext)
        frozen = compressed(HIGH / 'decisions' / f'qwen_{name(bench)}.json.gz')
        assert predicted.tolist() == [r['choice'] for r in frozen]
        assert lexical.tolist() == [r['lexical_choice'] for r in frozen]
        for row, a, l in zip(rr, predicted, lexical):
            assert row['selected_skill'] == io.SKILLS[a] and row['lexical_skill'] == io.SKILLS[l]
            actions = {'SkillOpt H2 High': 2, 'Trace2Skill H2 High': 3, 'Skill Retrieval': a, 'Content Retrieval': l}
            for policy, choice in actions.items():
                records = [lookup[bench, row['task_id'], io.SKILLS[choice], rep] for rep in (1, 2, 3)]
                assert all(r['split'] == 'validation' for r in records)
                equal(row['quality'][policy], np.mean([r['score'] for r in records]))
                for key in ('tokens', 'calls'):
                    equal(row['costs'][policy][key], mean([r[key] for r in records]))
            equal(row['quality']['Observed Oracle'], max(np.mean([lookup[bench, row['task_id'], skill, rep]['score'] for rep in (1, 2, 3)]) for skill in io.SKILLS))
        saved = next(r for r in summaries if r['model'] == 'Qwen' and r['benchmark'] == bench)
        check_summary(rr, saved['policies'])
        np.testing.assert_allclose(saved['delta_vs_trace_ci'], ci(rr, 'Skill Retrieval', 'Trace2Skill H2 High'), rtol=0, atol=1e-8)
        np.testing.assert_allclose(saved['delta_vs_skillopt_ci'], ci(rr, 'Skill Retrieval', 'SkillOpt H2 High'), rtol=0, atol=1e-8)
        n_decisions += len(rr)
    missing = [r for r in summaries if r['policies'] is None]
    assert len(missing) == 27 and len(files) == 9 and n_decisions == len(decisions)
    result = dict(status='pass', qwen_benchmarks=9, unavailable_api_cells=27,
        frozen_models=len(files), reconstructed_decisions=n_decisions, source_folds=n_folds, paired_intervals=18,
        exceeds_both_high_baselines=sum(r.get('beats_both_high_point', False) for r in summaries),
        checks=['source High cache digest', 'E01 TRAIN/DEV identities', 'serialized document hashes',
            'source fold groups/counts', 'source-selected regularization and override threshold',
            'saved-model predictions', 'document-only lexical predictions', 'selected H2 High quality and recorded-chain cost',
            'all summary metrics and paired group bootstrap intervals', '27 API cells remain unavailable'],
        historical_binding_limit='Amazon/Spreadsheet/UCSB remain exploratory; no new historical provenance assertion',
        model_file_sha256=files, raw_test_opened=False, new_model_calls=0, retraining_performed=False)
    io.save(HIGH / 'independent_audit.json', result)
    return result


def audit_fixed_skill_control():
    """Auxiliary source-only constant harness per skill; no H1 probe cost.

    This control isolates part of the gain from allowing separate average
    harness preferences for the four skills. It is selected without DEV labels.
    """
    original = io.read_gz(H5 / 'evaluated_decisions.jsonl.gz')
    selection = {}; controls = []; frozen_sources = {}
    input_audit = read(io.CACHE / 'audit.json')
    for model, stem in io.MODELS.items():
        path = io.CACHE / (stem + '.jsonl.gz')
        assert digest(path) == input_audit['models'][model]['records_sha256']
        frozen_sources[model] = digest(path)
        rows = io.read_gz(path)
        for bench in io.BENCHMARKS:
            for skill in io.SKILLS:
                source = [r for r in rows if r['benchmark'] == bench and r['skill'] == skill
                          and r['split'] == 'train' and r['harness'] in ORDER]
                values = {h: float(np.mean([r['score'] for r in source if r['harness'] == h])) for h in ORDER}
                # Python max preserves insertion order for exact equal keys.
                chosen = max(ORDER, key=lambda h: values[h])
                selection[model, bench, skill] = dict(selected_harness=chosen,
                    train_quality=values, train_tasks=len({r['task_id'] for r in source}))
    # All source selections exist before examining corresponding DEV results.
    for r in original:
        chosen = selection[r['model'], r['benchmark'], r['skill']]['selected_harness']
        controls.append(dict(model=r['model'], benchmark=r['benchmark'], skill=r['skill'],
            task_id=r['task_id'], canonical_group=r['canonical_group'], repeat=r['repeat'],
            selected_fixed_harness=chosen,
            quality={'H5': r['quality']['H5'], 'Per-skill TRAIN-best': r['quality'][chosen]},
            costs={'H5': r['costs']['H5'], 'Per-skill TRAIN-best': r['costs'][chosen]}))

    def stats(records, policy):
        costs = [r['costs'][policy]['tokens'] for r in records]
        known = [v for v in costs if v is not None]
        return dict(performance=float(100 * np.mean([r['quality'][policy] for r in records])),
            mean_tokens=mean(costs), token_coverage=len(known) / len(costs),
            known_subtotal_mean=float(np.mean(known)) if known else None,
            mean_calls=mean([r['costs'][policy]['calls'] for r in records]),
            tasks=len({r['task_id'] for r in records}), executions=len(records))

    table = []
    for model in io.MODELS:
        for bench in io.BENCHMARKS:
            rr = [r for r in controls if r['model'] == model and r['benchmark'] == bench]
            policies = {p: stats(rr, p) for p in ('H5', 'Per-skill TRAIN-best')}
            choices = {s: selection[model, bench, s] for s in io.SKILLS}
            h5_strata = [[r for r in original if r['model'] == model and r['benchmark'] == bench
                         and r['skill'] == skill] for skill in io.SKILLS]
            table.append(dict(model=model, benchmark=bench, policies=policies,
                h5_minus_fixed=policies['H5']['performance'] - policies['Per-skill TRAIN-best']['performance'],
                h5_minus_fixed_ci=ci(rr, 'H5', 'Per-skill TRAIN-best').tolist(),
                fixed_harness_per_skill=choices,
                h5_variable_skill_strata=sum(len({r['selected_harness'] for r in stratum}) > 1 for stratum in h5_strata)))
    wins = sum(r['h5_minus_fixed'] > 1e-9 for r in table)
    losses = sum(r['h5_minus_fixed'] < -1e-9 for r in table)
    positive_ci = sum(r['h5_minus_fixed_ci'][0] > 1e-9 for r in table)
    negative_ci = sum(r['h5_minus_fixed_ci'][1] < -1e-9 for r in table)
    result = dict(status='pass', definition='TRAIN-average best fixed H0/H1/H2/H3, independently per model/benchmark/skill',
        tie_order=list(ORDER), cost='Standalone chosen fixed harness only; no H1 diagnostic charge',
        protocol='Same DEV task/repeat rotation and equal four-skill weighting as H5; 2000 paired canonical-group bootstrap draws, seed42',
        source_cache_sha256=frozen_sources, model_benchmark_cells=36,
        h5_better_point=wins, h5_worse_point=losses, h5_tie_point=36-wins-losses,
        h5_positive_ci=positive_ci, h5_negative_ci=negative_ci,
        h5_skill_strata_with_multiple_dev_actions=sum(r['h5_variable_skill_strata'] for r in table),
        rows=table, model_refit=False, new_model_calls=0, raw_test_opened=False)
    io.save(H5 / 'fixed_skill_control.json', result)
    io.write_gz(H5 / 'fixed_skill_control_decisions.jsonl.gz', controls)
    return {k: v for k, v in result.items() if k not in ('rows', 'source_cache_sha256')}


def main():
    locations, freeze = io.locations()
    inputs = read(io.CACHE / 'audit.json')
    assert inputs['freeze_sha256'] == freeze
    texts = {(r['benchmark'], r['task_id']): r['text'] for r in read(io.CACHE / 'texts.json')}
    for result in (audit_h5(texts, locations, inputs), audit_retrieval(texts, locations, inputs)):
        print(json.dumps({k: v for k, v in result.items() if k != 'model_file_sha256'}, indent=2))
    print(json.dumps(audit_fixed_skill_control(), indent=2))


if __name__ == '__main__':
    main()
