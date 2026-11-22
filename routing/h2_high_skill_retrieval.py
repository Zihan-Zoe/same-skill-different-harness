"""Retrieve one whole frozen skill document while holding H2/High fixed.

This is a within-benchmark selector: the four documents are the benchmark's
frozen NoSkill, Direct, SkillOpt, and Trace2Skill artifacts. The lexical index
contains their actual bytes, not strategy descriptions. A shared ridge model
reranks alternatives using query/document matches and task text, predicting
quality difference from Trace2Skill. All corpus statistics and scaling are
fitted inside grouped source-training CV. New task outcomes are never inputs.

Selection of an existing whole document permits historical action replay. It
does not evaluate newly composed snippets or cross-benchmark skill transfer.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

SKILLS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
TRACE = 3
ALPHAS = (1., 10., 100.)
THRESHOLDS = (0., .02, .05)
SCHEMA = 'h2_high_content_retrieval_v1'
TOKEN = re.compile(r'\w+', re.UNICODE)
TEXT_DIM = 16
FROZEN_ROOTS = {
    'Amazon': 'amazon_sop_bench/aircraft_strict_actions_v2_qwen_eval42_v1',
    'BigCode': 'bigcodebench_hard/qwen35_9b_seed42_eval42_v1',
    'Hotpot Context': 'hotpotqa/qwen35_9b_seed42_eval42_v1',
    'Hotpot FullWiki': 'hotpotqa/qwen35_9b_seed42_eval42_v1',
    'LiveMath': 'livemathematicianbench/qwen35_9b_seed42_eval42_final_v1',
    'SQuAD': 'squad_v1_1/val15_eval42_v1',
    'SimpleQA': 'simpleqa/val15_eval42_v1',
    'Spreadsheet': 'spreadsheetbench/qwen35_9b_seed42_eval42_repeat3_final_v3',
    'UCSB SOP': 'ucsb_sop_bench/qwen35_9b_seed42_eval42_repeat3_full_v1',
}


def load_frozen_documents(benchmark, expected_hashes=None):
    """Load S1/S3-bound entrypoint bytes; never optimizer logs or task labels.

    Returns (documents, audit). For Spreadsheet the retrieved unit executes the
    full frozen package, while lexical features use its declared SKILL.md only.
    Matching these hashes does not by itself prove historical High provenance.
    """
    from paper_router.code.paths import ROOT
    base = ROOT / 'outputs/paper1_final' / FROZEN_ROOTS[benchmark]
    entries, origins = {}, {}
    for relative, field in [('S1/freeze_manifest.json', 'arms'),
                            ('S3/qualification_freeze.json', 'frozen_arms')]:
        path = base / relative
        if not path.exists():
            continue
        value = json.loads(path.read_bytes()).get(field, {})
        if not isinstance(value, dict):
            continue
        for arm, entry in value.items():
            if arm in entries and entries[arm]['sha256'] != entry['sha256']:
                raise ValueError(f'Conflicting frozen skill hashes: {benchmark}/{arm}')
            entries[arm] = entry; origins[arm] = str(path.relative_to(ROOT))
    docs, audit = [], []
    for arm in SKILLS:
        entry = entries[arm]
        relative = entry.get('path') or entry.get('entrypoint')
        path = (ROOT / relative) if relative else None
        raw = b'' if arm == 'no_skill' else path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry['sha256']:
            raise ValueError(f'Frozen document bytes changed: {benchmark}/{arm}')
        if expected_hashes is not None and digest != expected_hashes[arm]:
            raise ValueError(f'Document does not match result action: {benchmark}/{arm}')
        docs.append(raw.decode('utf-8'))
        audit.append(dict(skill=arm, path=str(path.relative_to(ROOT)) if path else None,
            sha256=digest, freeze_source=origins[arm], byte_length=len(raw),
            package=entry.get('package'), package_sha256=entry.get('package_sha256'),
            feature_scope='frozen entrypoint text', whole_document=True))
    return _documents(docs), audit


def _tokens(text):
    if not isinstance(text, str):
        raise TypeError('Only allowlisted task text strings may enter retrieval')
    return TOKEN.findall(text.lower())


def _documents(documents):
    docs = list(documents)
    if len(docs) != 4 or any(not isinstance(d, str) for d in docs):
        raise ValueError('Expected four frozen skill document strings in SKILLS order')
    if docs[0].strip():
        raise ValueError('The NoSkill document must be empty')
    return docs


def _index(texts, documents):
    docs = _documents(documents)
    counters = [Counter(_tokens(t)) for t in list(texts) + docs]
    df = Counter(t for c in counters for t in c)
    n = len(counters)
    vocab = sorted(df)
    return dict(vocabulary=vocab,
                idf=[float(np.log((n + 1) / (df[t] + 1)) + 1) for t in vocab],
                documents=docs,
                document_sha256=[hashlib.sha256(d.encode()).hexdigest() for d in docs],
                training_text_count=len(texts))


def _text_hash(counter):
    vec = np.zeros(TEXT_DIM)
    for token, n in counter.items():
        h = hashlib.sha256(token.encode()).digest()
        vec[int.from_bytes(h[:4], 'little') % TEXT_DIM] += (1 if h[4] % 2 else -1) * np.log1p(n)
    return vec / max(float(np.linalg.norm(vec)), 1.)


def _matches(index, texts):
    """TF-IDF cosine, BM25, and weighted coverage of actual skill content."""
    idf = dict(zip(index['vocabulary'], index['idf']))
    dc = [Counter(_tokens(d)) for d in index['documents']]
    dn = [sum(c.values()) for c in dc]
    avglen = max(float(np.mean([n for n in dn if n] or [1])), 1.)
    out, hashes = [], []
    for text in texts:
        q = Counter(_tokens(text)); hashes.append(_text_hash(q))
        qw = {t: (1 + np.log(c)) * idf[t] for t, c in q.items() if t in idf}
        qnorm = max(np.sqrt(sum(v*v for v in qw.values())), 1e-12)
        qsum = max(sum(idf.get(t, 0) for t in q), 1e-12)
        matches = []
        for d, length in zip(dc, dn):
            dw = {t: (1 + np.log(c)) * idf[t] for t, c in d.items() if t in idf}
            dnorm = max(np.sqrt(sum(v*v for v in dw.values())), 1e-12)
            cosine = sum(v * dw.get(t, 0) for t, v in qw.items()) / (qnorm * dnorm)
            common = set(q) & set(d)
            overlap = sum(idf.get(t, 0) for t in common)
            bm25 = sum(idf.get(t, 0) * d[t] * 2.2 /
                       (d[t] + 1.2 * (.25 + .75 * length / avglen)) for t in common) / qsum
            matches.append([cosine, bm25, overlap / qsum,
                            overlap / max(sum(idf.get(t, 0) for t in d), 1e-12),
                            np.log1p(length) / 10., float(length == 0)])
        out.append(matches)
    return np.asarray(out, dtype=float).reshape(len(texts), 4, 6), np.asarray(hashes).reshape(len(texts), TEXT_DIM)


def _features(index, texts):
    match, hashed = _matches(index, texts)
    rows = []
    for i in range(len(texts)):
        for a in range(3):
            onehot = np.eye(3)[a]
            # Skill identity permits an average preference calibration; real
            # query/document scores and their contrasts drive content matching.
            rows.append(np.concatenate([onehot, match[i, a], match[i, TRACE],
                match[i, a] - match[i, TRACE],
                (onehot[:, None] * (match[i, a] - match[i, TRACE])).ravel(),
                hashed[i], (onehot[:, None] * hashed[i]).ravel()]))
    return np.asarray(rows, float).reshape(len(texts) * 3, 103)


def _prepare(texts, qualities, documents):
    index = _index(texts, documents)
    x = _features(index, texts)
    center = x.mean(axis=0); scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    target = (qualities[:, :3] - qualities[:, [TRACE]]).reshape(-1)
    return index, center, scale, z, target


def _fit(prepared, alpha):
    index, center, scale, z, target = prepared
    penalty = np.eye(z.shape[1]) * alpha
    penalty[0, 0] = 0.
    weights = np.linalg.solve(z.T @ z + penalty, z.T @ target)
    return dict(index=index, center=center.tolist(), scale=scale.tolist(),
                weights=weights.tolist(), alpha=float(alpha))


def _gaps(fit, texts):
    x = _features(fit['index'], texts)
    z = np.column_stack([np.ones(len(x)), (x - np.asarray(fit['center'])) / np.asarray(fit['scale'])])
    return (z @ np.asarray(fit['weights'])).reshape(len(texts), 3)


def _choices(gaps, threshold):
    choices = gaps.argmax(axis=1)
    return np.where(gaps[np.arange(len(gaps)), choices] > threshold, choices, TRACE)


def plain_retrieve(documents, texts):
    """Unsupervised actual-document cosine retrieval; empty/no-match -> Trace.

    Its index is fitted on frozen documents alone, never evaluation queries.
    Equal best positive matches prefer Trace when present, otherwise SKILLS order.
    """
    docs = _documents(documents); texts = list(texts)
    matches, _ = _matches(_index([], docs), texts)
    score = matches[:, :, 0]
    choices = score.argmax(axis=1)
    tied_trace = np.isclose(score[:, TRACE], score.max(axis=1), atol=1e-12, rtol=0.)
    return np.where(tied_trace | (score.max(axis=1) <= 0), TRACE, choices)


def fit_select(texts, qualities, groups, documents, seed=42):
    """Source-only grouped CV selects ridge penalty and net-quality threshold.

    Pass canonical duplicate groups (or source-family IDs for family CV). Groups
    never straddle folds. A no-override policy competes against every candidate;
    nonpositive OOF gain selects this fallback. DEV/test are not accepted here.
    """
    texts = list(texts); docs = _documents(documents)
    q = np.asarray(qualities, float); groups = [str(g) for g in groups]
    if not texts or q.shape != (len(texts), 4) or len(groups) != len(texts):
        raise ValueError('TRAIN text/quality/group dimensions must agree with four skills')
    if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError('Finite native quality on [0,1] is required')
    for text in texts: _tokens(text)
    unique = sorted(set(groups), key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    folds = []; candidates = []
    predictions = {a: np.full((len(texts), 3), np.nan) for a in ALPHAS}
    if len(unique) >= 2:
        nf = min(5, len(unique))
        assignment = {g: i % nf for i, g in enumerate(unique)}
        for fold in range(nf):
            va = np.asarray([i for i, g in enumerate(groups) if assignment[g] == fold])
            tr = np.asarray([i for i, g in enumerate(groups) if assignment[g] != fold])
            prepared = _prepare([texts[i] for i in tr], q[tr], docs)
            folds.append(dict(fold=fold, train_tasks=len(tr), validation_tasks=len(va),
                train_groups=sorted({groups[i] for i in tr}),
                validation_groups=sorted({groups[i] for i in va}),
                index_training_text_count=prepared[0]['training_text_count']))
            for alpha in ALPHAS:
                predictions[alpha][va] = _gaps(_fit(prepared, alpha), [texts[i] for i in va])
        for alpha in ALPHAS:
            for threshold in THRESHOLDS:
                choices = _choices(predictions[alpha], threshold)
                delta = q[np.arange(len(q)), choices] - q[:, TRACE]
                candidates.append(dict(alpha=alpha, threshold=threshold,
                    net_gain=float(delta.mean()), override_rate=float(np.mean(choices != TRACE))))
    best = max(candidates, key=lambda c: (c['net_gain'], -c['override_rate'], c['threshold'], c['alpha'])) if candidates else None
    fallback = best is None or best['net_gain'] <= 1e-12
    alpha = 100. if fallback else best['alpha']
    fit = _fit(_prepare(texts, q, docs), alpha)
    return dict(schema=SCHEMA, skills=list(SKILLS), fixed_harness='H2', fixed_budget='High',
                scope='within-benchmark frozen whole-document retrieval', seed=seed,
                fit=fit, threshold=None if fallback else best['threshold'],
                force_trace=fallback, source_cv=dict(folds=folds, candidates=candidates,
                    selection='mean held-out net quality; ties fewer overrides, larger threshold, stronger ridge',
                    selected=best if not fallback else dict(policy='Always Trace2Skill', net_gain=0.),
                    fallback_reason=('insufficient_groups' if not candidates else 'no_positive_oof_net_gain') if fallback else None))


def predict(model, texts):
    """Return deployable whole-document indices using task text only."""
    if model.get('schema') != SCHEMA or model.get('skills') != list(SKILLS):
        raise ValueError('Unsupported frozen retrieval model')
    texts = list(texts)
    for text in texts: _tokens(text)
    if not texts or model['force_trace']:
        return np.full(len(texts), TRACE, dtype=int)
    return _choices(_gaps(model['fit'], texts), float(model['threshold']))


def dump(model, path):
    """Safe JSON, including exact frozen document bytes; no pickle execution."""
    Path(path).write_text(json.dumps(model, indent=2, allow_nan=False) + '\n')


def load(path):
    model = json.loads(Path(path).read_text())
    if model.get('schema') != SCHEMA or model.get('skills') != list(SKILLS):
        raise ValueError('Unsupported frozen retrieval model')
    index = model['fit']['index']
    if [hashlib.sha256(d.encode()).hexdigest() for d in _documents(index['documents'])] != index['document_sha256']:
        raise ValueError('Frozen skill document digest mismatch')
    return model
