"""Independent arithmetic audit; invokes no router fit or outcome evaluator."""
from pathlib import Path
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from paper_router.code.e03_features import build_feature_bank

PARENT = ROOT / 'paper_router/resuslts/E03'
DEST = PARENT / 'h3_extension'
RESULTS = PARENT.parent
checked = Counter()
max_error = defaultdict(float)


def read(path):
    return json.loads(path.read_text())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def gz(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def csvrows(name):
    with (DEST / (name + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label, atol=2e-9):
    aa = np.asarray(actual, dtype=float)
    bb = np.asarray(expected, dtype=float)
    assert aa.shape == bb.shape, (label, aa.shape, bb.shape)
    error = float(np.max(np.abs(aa - bb))) if aa.size else 0.
    max_error[label] = max(max_error[label], error)
    assert np.allclose(aa, bb, rtol=0., atol=atol), (label, error)
    checked[label] += 1


def encoded(texts):
    x = np.zeros((len(texts), 69))
    x[:, 0] = 1.
    for index, text in enumerate(texts):
        tokens = re.findall(r'\w+|[^\w\s]', text.lower(), flags=re.UNICODE)
        words = Counter('u\0' + token for token in tokens)
        words.update('b\0' + left + '\0' + right for left, right in zip(tokens, tokens[1:]))
        for word, count in words.items():
            raw = hashlib.sha256(word.encode()).digest()
            x[index, 1 + int.from_bytes(raw[:8], 'little') % 64] += count * (1 if raw[8] & 1 else -1)
        norm = np.sqrt(np.sum(x[index, 1:65] ** 2))
        if norm:
            x[index, 1:65] /= norm
        counts = (len(text), len(tokens), sum(c.isdigit() for c in text),
            sum(not c.isalnum() and not c.isspace() and c != '_' for c in text))
        x[index, 65:] = np.log1p(counts) / 10
    return x


def preference(means, actions):
    ordered, remaining = [], sorted(range(len(actions)), key=lambda i: (-means[i], actions[i]))
    while remaining:
        top = means[remaining[0]]
        band = [i for i in remaining if top - means[i] <= 1e-12]
        ordered.extend(sorted(band, key=lambda i: actions[i]))
        remove = set(band)
        remaining = [i for i in remaining if i not in remove]
    return ordered


bootstrap_cache = {}


def stats(values, groups):
    unique = sorted(set(groups))
    key = tuple(groups)
    if key not in bootstrap_cache:
        members = [[i for i, group in enumerate(groups) if group == label] for label in unique]
        counts = np.array([len(indices) for indices in members])
        draws = np.random.default_rng(42).multinomial(len(unique), np.ones(len(unique)) / len(unique), 2000)
        bootstrap_cache[key] = members, draws, draws @ counts
    members, draws, denominator = bootstrap_cache[key]
    sums = np.array([math.fsum(sorted(float(values[i]) for i in indices)) for indices in members])
    lower, upper = np.quantile((draws @ sums) / denominator, [.025, .975])
    return np.array([math.fsum(sorted(map(float, values))) / len(values), lower, upper])


def check_ci(row, values, groups, columns, label):
    close([float(row[column]) for column in columns], stats(values, groups), label)


def main():
    initial = read(DEST / 'parent_results_freeze.json')
    manifest = read(DEST / 'action_manifest.json')['portfolios']
    protocol = read(ROOT / 'paper_router/code/e03_h3_protocol.json')
    assert len(manifest) == 17
    core = gz(PARENT / 'core_records.jsonl.gz')
    cross = gz(PARENT / 'cross_skills/records.jsonl.gz')
    h3 = gz(DEST / 'inputs/records.jsonl.gz')
    assert len(h3) == 21630
    assert all(row['split'] in ('train', 'validation') for row in core + cross + h3)
    for row in cross:
        row['action'] = '|'.join(row[key] for key in ('model', 'harness', 'skill', 'budget'))
    main_rows = [row for row in core if row['budget'] == 'Default']
    bank, feature_audit = build_feature_bank(main_rows)
    subgroups = {row['task_id']: row['live_math_subgroup'] for row in feature_audit if row['benchmark'] == 'LiveMath'}
    pools = {}
    all_unique = set()
    views = 0
    for p in manifest:
        name, scope, benchmark = p['name'], p['scope'], p['benchmark']
        pool = (cross if scope == 'cross_model_shared_skills' else
            [row for row in core if (row['budget'] != 'Default') == (scope == 'qwen_budget')])
        rows = [row for row in pool if row['benchmark'] == benchmark]
        if scope != 'qwen_budget':
            rows += [row for row in h3 if row['benchmark'] == benchmark and
                (scope == 'cross_model_shared_skills' or row['model'] == 'Qwen')]
        assert len(rows) == p['records']
        assert len(p['actions']) == {'qwen_main': 10, 'cross_model_shared_skills': 40, 'qwen_budget': 24}[scope]
        assert sorted({row['action'] for row in rows}) == p['actions']
        lookup = {(row['task_id'], row['action'], row['repeat']): row for row in rows}
        assert len(lookup) == len(rows)
        tasks = {split: sorted({row['task_id'] for row in rows if row['split'] == split}) for split in ('train', 'validation')}
        assert len(tasks['train']) == p['train_tasks'] and len(tasks['validation']) == p['validation_tasks']
        locations = {row['task_id']: (row['split'], row['canonical_group']) for row in rows}
        assert set(locations[t][1] for t in tasks['train']).isdisjoint(locations[t][1] for t in tasks['validation'])
        for task in tasks['train'] + tasks['validation']:
            for action in p['actions']:
                for repeat in (1, 2, 3):
                    assert (task, action, repeat) in lookup
        q = {split: np.array([[[lookup[task, action, repeat]['score'] for repeat in (1, 2, 3)]
            for action in p['actions']] for task in ids]) for split, ids in tasks.items()}
        pools[name] = dict(rows=rows, lookup=lookup, tasks=tasks, locations=locations, q=q,
            groups=[locations[task][1] for task in tasks['validation']], actions=p['actions'], scope=scope, benchmark=benchmark)
        views += len(rows)
        all_unique.update((row['source'], row['source_sha256']) for row in rows)
    assert views == 169146 and len(all_unique) == 147606
    checked['complete_portfolios'] = len(pools)
    quality = {}
    summaries = {(row['portfolio'], row['policy']): row for row in csvrows('learning_summary')}
    for name, pool in pools.items():
        tag = digest(name.encode())[:16]
        paired = read(DEST / 'learning' / (tag + '_paired.json'))
        model = read(DEST / 'learning' / (tag + '_model.json'))
        actions, tq, vq = pool['actions'], pool['q']['train'], pool['q']['validation']
        train_y, val_y = tq.mean(axis=2), vq.mean(axis=2)
        means = train_y.mean(axis=0)
        order = preference(means, actions)
        assert model['training_preference'] == [actions[i] for i in order]
        assert paired['actions'] == actions and paired['validation_tasks'] == pool['tasks']['validation']
        assert paired['canonical_groups'] == pool['groups']
        fixed = order[0]
        expected = {'best_fixed': val_y[:, fixed], 'uniform_random': val_y.mean(axis=1)}
        assert paired['selected_actions']['best_fixed'] == [actions[fixed]] * len(val_y)
        x = encoded([bank[pool['benchmark'], task] for task in pool['tasks']['train']])
        xv = encoded([bank[pool['benchmark'], task] for task in pool['tasks']['validation']])
        spectrum = np.linalg.svd(x, compute_uv=False) ** 2
        for method in ('additive', 'joint', 'joint_df_matched'):
            info = model['fitted'][method]
            basis = np.array(info['action_basis'])
            coefficient = np.array(info['coefficient'])
            penalty = info['ridge_lambda']
            close(basis.T @ basis, len(actions) * np.eye(basis.shape[1]), 'action_basis_orthogonality')
            expected_rank = {'qwen_main': (6, 10), 'cross_model_shared_skills': (9, 28), 'qwen_budget': (7, 18)}[pool['scope']]
            assert basis.shape[1] == expected_rank[0 if method == 'additive' else 1]
            alternative = np.linalg.solve(x.T @ x + penalty * np.eye(69), x.T @ (train_y @ basis / len(actions)))
            close(coefficient, alternative, 'independent_normal_equation_fit')
            prediction = xv @ coefficient @ basis.T
            close(paired['predicted_quality'][method], prediction, 'saved_prediction_reconstruction')
            chosen = [next(index for index in order if abs(row[index] - row.max()) <= 1e-12) for row in prediction]
            assert paired['selected_actions'][method] == [actions[index] for index in chosen]
            expected[method] = val_y[np.arange(len(val_y)), chosen]
            df = basis.shape[1] * sum(spectrum / (spectrum + penalty))
            close(info['effective_df'], df, 'effective_df')
            if method == 'joint_df_matched':
                close(df, model['fitted']['additive']['effective_df'], 'matched_df')
            checked['refitted_models'] += 1
        for method, values in expected.items():
            close(paired['observed_quality_per_task'][method], values, 'policy_quality_vector')
            check_ci(summaries[name, method], values, pool['groups'],
                ('quality', 'quality_ci_low', 'quality_ci_high'), 'learning_quality_ci')
            quality[name, method] = values
        original = read(PARENT / 'learning' / (tag + '_paired.json'))
        assert set(original['actions']).issubset(actions)
        if pool['scope'] == 'qwen_budget':
            assert original['actions'] == actions
            for method, values in expected.items():
                close(original['observed_quality_per_task'][method], values, 'unchanged_budget_policy_quality')
        parent_model = read(PARENT / 'learning' / (tag + '_model.json'))
        assert means.max() >= max(parent_model['train_mean_quality']) - 1e-12
    for row in csvrows('learning_contrasts'):
        name = row['portfolio']
        values = 100 * (quality[name, row['policy']] - quality[name, row['baseline']])
        check_ci(row, values, pools[name]['groups'],
            ('quality_delta_pp', 'quality_ci_low_pp', 'quality_ci_high_pp'), 'learning_contrast_ci')
    baselines = csvrows('baselines')
    baseline_vectors = {}
    for name in pools:
        saved = read(DEST / 'baselines_paired' / (digest(name.encode())[:16] + '.json'))
        baseline_vectors[name] = {(row['policy'], row['model']): row for row in saved['fixed_baselines']}
    for row in baselines:
        name, pool = row['portfolio'], pools[row['portfolio']]
        policy = row['policy']
        if policy == 'max_train_observed_tokens_fixed':
            train_resources = [r['observed_tokens'] for r in pool['rows'] if r['split'] == 'train']
            complete = all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in train_resources)
            assert (row['status'] == 'available') == complete
            if complete:
                means = {action: math.fsum(pool['lookup'][task, action, repeat]['observed_tokens']
                    for task in pool['tasks']['train'] for repeat in (1, 2, 3)) / (3 * len(pool['tasks']['train']))
                    for action in pool['actions']}
                maximum = max(means.values())
                selected = min(action for action, mean in means.items() if maximum - mean <= 1e-12)
                assert row['action'] == selected
        else:
            recipe = protocol['policies'][policy]
            budget = recipe.get('budget', recipe.get('sweep_budget' if pool['scope'] == 'qwen_budget' else 'main_budget'))
            action = '|'.join((row['model'], recipe['harness'], recipe['skill'], budget))
            available = (recipe.get('available_scope', pool['scope']) == pool['scope']) and action in pool['actions']
            assert (row['status'] == 'available') == available
            if available:
                assert row['action'] == action
        checked['fixed_action_selection'] += 1
        if row['status'] != 'available':
            continue
        action = row['action']
        assert action in pool['actions']
        action_index = pool['actions'].index(action)
        values = pool['q']['validation'][:, action_index].mean(axis=1)
        train_values = pool['q']['train'][:, action_index].mean(axis=1)
        close(float(row['train_quality']), train_values.mean(), 'fixed_train_quality')
        check_ci(row, values, pool['groups'], ('quality', 'quality_ci_low', 'quality_ci_high'), 'fixed_quality_ci')
        vectors = baseline_vectors[name][row['policy'], row['model']]['quality_per_task']
        close(vectors['validation'], values, 'fixed_validation_quality_vector')
        close(vectors['train'], train_values, 'fixed_train_quality_vector')
        quality[name, row['policy'], row['model']] = values
    for row in csvrows('baseline_comparisons'):
        name = row['portfolio']
        values = 100 * (quality[name, row['policy']] - quality[name, row['baseline'], row['baseline_model']])
        check_ci(row, values, pools[name]['groups'],
            ('quality_delta_pp', 'quality_ci_low_pp', 'quality_ci_high_pp'), 'baseline_comparison_ci')
    interaction_rows = {row['contrast_id']: row for row in csvrows('interactions')}
    specs = read(DEST / 'contrast_manifest.json')['contrasts']
    assert len(specs) == len(interaction_rows) == 273
    for spec in specs:
        pool = pools[spec['portfolio']]
        tasks = [task for task in pool['tasks']['validation'] if spec['subgroup'] == 'all' or subgroups[task] == spec['subgroup']]
        groups = [pool['locations'][task][1] for task in tasks]
        cell_quality = np.array([[math.fsum(pool['lookup'][task, action, repeat]['score']
            for repeat in (1, 2, 3)) / 3 for action in spec['cells']] for task in tasks])
        values = 100 * (cell_quality[:, 3] - cell_quality[:, 2] - cell_quality[:, 1] + cell_quality[:, 0])
        row = interaction_rows[spec['contrast_id']]
        check_ci(row, values, groups, ('interaction_pp', 'ci_low_pp', 'ci_high_pp'), 'interaction_ci')
        close([float(row['quality_' + key]) for key in ('00', '10', '01', '11')],
            cell_quality.mean(axis=0), 'interaction_cell_quality')
    h3_fixed = csvrows('h3_fixed_contrasts')
    assert len(h3_fixed) == 58
    for row in h3_fixed:
        pool = pools[row['portfolio']]
        indices = [pool['actions'].index(row[key]) for key in ('h2_action', 'h3_action')]
        values = [pool['q']['validation'][:, index].mean(axis=1) for index in indices]
        close([float(row['h2_quality']), float(row['h3_quality'])], [q.mean() for q in values], 'h3_h2_fixed_quality')
        check_ci(row, 100 * (values[1] - values[0]), pool['groups'],
            ('quality_delta_pp', 'quality_ci_low_pp', 'quality_ci_high_pp'), 'h3_h2_fixed_ci')
    ref_quality = {}
    for name, pool in pools.items():
        reference = read(DEST / 'learning' / ('reference_' + digest(name.encode())[:16] + '.json'))
        choices = np.asarray(reference['reference_choices'])
        tq, vq = pool['q']['train'], pool['q']['validation']
        prior = tq.mean(axis=(0, 2))
        result = []
        for held in range(3):
            chosen = choices[:, held]
            prediction = (vq.sum(axis=2) - vq[:, :, held] + 2 * prior) / 4
            assert np.all(prediction.max(axis=1) - prediction[np.arange(len(vq)), chosen] <= 1e-12)
            result.append(vq[np.arange(len(vq)), chosen, held])
        values = np.stack(result, axis=1).mean(axis=1)
        close(reference['reference_quality_per_task'], values, 'reference_quality_vector')
        ref_quality[name] = values
    for row in csvrows('reference_gaps'):
        name = row['portfolio']
        values = 100 * (ref_quality[name] - quality[name, row['policy']])
        check_ci(row, values, pools[name]['groups'], ('reference_gap_pp', 'ci_low_pp', 'ci_high_pp'), 'reference_gap_ci')
    for row in csvrows('candidate_expansion'):
        name, method = row['portfolio'], row['policy']
        original = read(PARENT / 'learning' / (digest(name.encode())[:16] + '_paired.json'))
        values = 100 * (quality[name, method] - np.asarray(original['observed_quality_per_task'][method]))
        check_ci(row, values, pools[name]['groups'],
            ('quality_delta_pp', 'quality_ci_low_pp', 'quality_ci_high_pp'), 'candidate_expansion_ci')
    current = {str(path.relative_to(RESULTS)): digest(path.read_bytes())
        for step in ('E00', 'E01', 'E02', 'E03') for path in sorted((RESULTS / step).rglob('*'))
        if path.is_file() and not path.is_relative_to(DEST)}
    assert current == initial and len(current) == 312
    report = dict(status='passed_independent_numerical_audit', validator_sha256=digest(Path(__file__).read_bytes()),
        protocol_sha256=digest((ROOT / 'paper_router/code/e03_h3_protocol.json').read_bytes()),
        checks=dict(checked), maximum_absolute_errors=dict(max_error),
        portfolios=17, h3_records=21630, portfolio_records=views, unique_records=len(all_unique),
        interactions=273, h3_h2_fixed_contrasts=58, parent_result_files=len(current), parent_results_unchanged=True,
        legal_feature_task_views=len(bank), validation_only=True, protected_test_outcomes_parsed=False,
        task_identifiers_in_report=False, api_calls=0, gpu_count=0,
        methods=['Independent normal-equation solution checks the saved SVD ridge coefficients.',
            'Independent signed text hashing reconstructs each saved validation prediction.',
            'TRAIN-quality ordering and each predicted-action tie are independently verified.',
            'Every learned/fixed quality vector and reported paired quality CI is recomputed.',
            'All interaction quality cells and CIs are independently recomputed.',
            'All preexisting E00–E03 result files are verified by SHA256.'])
    (DEST / 'independent_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
