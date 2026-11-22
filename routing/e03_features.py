"""Deterministic, allowlisted pre-execution task text for the E03 pilot.

Dataset files contain historical benchmark-test *inputs*. E01 assigns their
task groups to router train/validation/test. Only requested train/validation
task inputs are extracted; no outcome/result file is opened here. Dataset
containers can include gold fields, which are never used by visible_text.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from paper_router.code.paths import ROOT


INPUTS = {
    'Amazon': ('amazon_sop_aircraft_train30_methodval10_harnessval10_test50/test/items.json', 'inputs'),
    'BigCode': ('bigcodebench_hard_train70_methodval20_harnessval15_test43/test/items.json', 'instruct_prompt'),
    'Hotpot Context': ('hotpotqa_paper1_train70_methodval20_harnessval15_test300/context/test/items.json', 'question,context.title,context.sentences'),
    'Hotpot FullWiki': ('hotpotqa_paper1_train70_methodval20_harnessval15_test300/fullwiki/test/items.json', 'question'),
    'LiveMath': ('livemathematicianbench_skillopt_val10_ch8_split/test/items.json', 'question,choices.label,choices.text'),
    'SQuAD': ('squad_v1_1_paper1_train70_methodval20_harnessval15_test300/test/items.json', 'question,context'),
    'SimpleQA': ('simpleqa_paper1_train70_methodval20_harnessval15_test300/test/items.json', 'problem'),
    'Spreadsheet': ('outputs/paper1_final/spreadsheetbench/qwen35_9b_seed42_eval42_repeat3_final_v3/S0/locked_test/items.json', 'instruction'),
    'UCSB SOP': ('ucsb_sop280_split/test/items.json', 'user_prompt'),
}
TOKEN_RE = re.compile(r'\w+|[^\w\s]', re.UNICODE)
META_TEXT = 'One of the remaining options is correct, but a stronger result can be proven'
HISTORICAL_INPUTS = {
    'Amazon': ('outputs/paper1_final/amazon_sop_bench/aircraft_strict_actions_v2_qwen_eval42_v1/S0/freeze_manifest.json', ('data', 'test', 'sha256')),
    'BigCode': ('outputs/paper1_final/bigcodebench_hard/qwen35_9b_seed42_eval42_v1/S0/freeze_manifest.json', ('data', 'test', 'public_sha256')),
    'Hotpot Context': ('outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1/S0/freeze_manifest.json', ('data', 'context/test', 'sha256')),
    'Hotpot FullWiki': ('outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1/S0/freeze_manifest.json', ('data', 'fullwiki/test', 'sha256')),
    'LiveMath': ('outputs/paper1_final/livemathematicianbench/qwen35_9b_seed42_eval42_final_v1/S0/freeze_manifest.json', ('data', 'locked_test124', 'sha256')),
    'SQuAD': ('outputs/paper1_final/squad_v1_1/val15_eval42_v1/S0/freeze_manifest.json', ('data', 'test', 'sha256')),
    'SimpleQA': ('outputs/paper1_final/simpleqa/val15_eval42_v1/S0/freeze_manifest.json', ('data', 'test', 'sha256')),
    'Spreadsheet': ('outputs/paper1_final/spreadsheetbench/qwen35_9b_seed42_eval42_repeat3_final_v3/S0/freeze_manifest.json', ('locked_test', 'sha256')),
    'UCSB SOP': ('outputs/paper1_final/ucsb_sop_bench/qwen35_9b_seed42_eval42_repeat3_full_v1/S0/freeze_manifest.json', ('locked_test', 'sha256')),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def historical_input_binding(benchmark, source_sha256, metadata):
    """Require the benchmark-specific S0 hash archived by E00, not any match."""
    manifest, keys = HISTORICAL_INPUTS[benchmark]
    try:
        value = metadata[manifest]
        for key in keys:
            value = value[key]
    except (KeyError, TypeError) as exc:
        raise ValueError('Missing historical input SHA binding for ' + benchmark) from exc
    if not isinstance(value, str) or source_sha256 != value:
        raise ValueError('Historical input SHA mismatch for ' + benchmark)
    return dict(historical_manifest=manifest,
        historical_sha_field='/' + '/'.join(key.replace('~', '~0').replace('/', '~1') for key in keys),
        historical_source_sha256=value, historical_input_verified=True)


def classify_live_math(item):
    """Public choice text only; question/theorem/answer cannot set this label."""
    return 'meta' if any(META_TEXT in str(choice['text']) for choice in item['choices']) else 'non_meta'


def live_math_subgroups(feature_audit):
    """Return requested development task labels already extracted by allowlist."""
    result = {}
    for row in feature_audit:
        if row['benchmark'] != 'LiveMath':
            continue
        if row['split'] not in ('train', 'validation'):
            raise ValueError('Protected task in LiveMath subgroup audit')
        label = row.get('live_math_subgroup')
        if row['status'] != 'available' or label not in ('meta', 'non_meta'):
            raise ValueError('Missing audited LiveMath public-choice subgroup')
        if row['task_id'] in result and result[row['task_id']] != label:
            raise ValueError('Conflicting LiveMath subgroup labels')
        result[row['task_id']] = label
    return result


def _value_end(text, start):
    """Find one JSON value boundary lexically, without interpreting its data."""
    if text[start] == '"':
        i = start + 1
        while i < len(text):
            if text[i] == '\\':
                i += 2
            elif text[i] == '"':
                return i + 1
            else:
                i += 1
        raise ValueError('Unterminated JSON string')
    if text[start] in '[{':
        depth, i = 1, start + 1
        while i < len(text):
            if text[i] == '"':
                i = _value_end(text, i)
                continue
            if text[i] in '[{':
                depth += 1
            elif text[i] in ']}':
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        raise ValueError('Unterminated JSON container')
    i = start
    while i < len(text) and text[i] not in ',]} \t\n\r':
        i += 1
    if i == start:
        raise ValueError('Empty JSON value')
    return i


def _skip_space(text, start):
    while start < len(text) and text[start].isspace():
        start += 1
    return start


def _top_level_identifier(text):
    """Parse only an object's ID fields; skip every other value lexically."""
    i = _skip_space(text, 0)
    if text[i] != '{':
        raise ValueError('Input dataset must contain objects')
    i, identifiers = i + 1, {}
    while True:
        i = _skip_space(text, i)
        if text[i] == '}':
            break
        key_end = _value_end(text, i)
        key = json.loads(text[i:key_end])
        i = _skip_space(text, key_end)
        if text[i] != ':':
            raise ValueError('Malformed input JSON key/value separator')
        start = _skip_space(text, i + 1)
        end = _value_end(text, start)
        if key in ('id', 'task_id'):
            if key in identifiers:
                raise ValueError('Duplicate input identifier field')
            identifiers[key] = str(json.loads(text[start:end]))
        i = _skip_space(text, end)
        if text[i] == ',':
            i += 1
        elif text[i] == '}':
            break
        else:
            raise ValueError('Malformed input JSON object delimiter')
    return identifiers.get('id', identifiers.get('task_id'))


def iter_requested_items(raw, requested_ids):
    """Filter by ID before parsing objects, including any embedded gold.

    Bytes and lexical spans of the entire container are read for its SHA and
    boundaries. Only top-level ID values of nonrequested tasks are decoded;
    their task payloads/gold fields never reach json.loads.
    """
    text = raw.decode('utf-8')
    i = _skip_space(text, 0)
    if text[i] != '[':
        raise ValueError('Input dataset must be a JSON array')
    i += 1
    while True:
        i = _skip_space(text, i)
        if text[i] == ']':
            if text[i + 1:].strip():
                raise ValueError('Trailing input JSON data')
            return
        end = _value_end(text, i)
        item_text = text[i:end]
        identifier = _top_level_identifier(item_text)
        if identifier in requested_ids:
            yield identifier, json.loads(item_text)
        i = _skip_space(text, end)
        if text[i] == ',':
            i += 1
        elif text[i] != ']':
            raise ValueError('Malformed input JSON array delimiter')


def visible_text(benchmark, item):
    """Explicit schema allowlist; no generic recursive serialization of items."""
    if benchmark == 'Amazon':
        # The aircraft v2 runner passes item['inputs'] in its first user turn.
        # Arbitrary instance identifiers are redacted, preserving within-task
        # equalities between original and installed component serial numbers.
        inputs = dict(item['inputs'])
        anonymous = {}
        for key in sorted(inputs):
            if key.endswith('_id') or 'serial_number' in key or key == 'tail_number':
                original = str(inputs[key])
                anonymous.setdefault(original, 'identifier_' + str(len(anonymous)))
                inputs[key] = anonymous[original]
        return 'Inspection input:\n' + json.dumps(inputs, sort_keys=True, ensure_ascii=False)
    if benchmark == 'BigCode':
        return str(item['instruct_prompt'])
    if benchmark == 'Hotpot Context':
        parts = [str(item['question'])]
        for paragraph in item['context']:
            parts.append(str(paragraph['title']))
            parts.extend(str(sentence) for sentence in paragraph['sentences'])
        return '\n'.join(parts)
    if benchmark == 'Hotpot FullWiki':
        return str(item['question'])
    if benchmark == 'LiveMath':
        return '\n'.join([str(item['question'])] + [
            str(choice['label']) + ': ' + str(choice['text']) for choice in item['choices']])
    if benchmark == 'SQuAD':
        return str(item['question']) + '\n' + str(item['context'])
    if benchmark == 'SimpleQA':
        return str(item['problem'])
    if benchmark == 'Spreadsheet':
        return str(item['instruction'])
    if benchmark == 'UCSB SOP':
        return str(item['user_prompt'])
    raise ValueError('No allowlisted input schema for ' + benchmark)


def build_feature_bank(rows, root=ROOT):
    """Return {(benchmark, task_id): text}, plus a source/allowlist audit.

    Metadata IDs only select/join records; they never enter text features.
    Missing text is reported, allowing the caller to block a whole portfolio.
    """
    requested = {}
    for row in rows:
        if row['split'] not in ('train', 'validation'):
            raise ValueError('Protected split reached task feature extraction')
        key = (row['benchmark'], row['task_id'])
        metadata = (row['split'], row['canonical_group'])
        if key in requested and requested[key] != metadata:
            raise ValueError('Inconsistent task feature split/group metadata')
        requested[key] = metadata
    bank, audit = {}, []
    metadata_path = Path(root) / 'paper_router/resuslts/E00/source_metadata.json'
    metadata_raw = metadata_path.read_bytes()
    metadata_sha256 = digest(metadata_raw)
    metadata = json.loads(metadata_raw)
    for benchmark in sorted({b for b, _ in requested}):
        path, fields = INPUTS[benchmark]
        source = Path(root) / path if path.startswith('outputs/') else Path(root) / 'data' / path
        raw = source.read_bytes()
        source_sha256 = digest(raw)
        binding = historical_input_binding(benchmark, source_sha256, metadata)
        by_id = {}
        wanted = {task_id for b, task_id in requested if b == benchmark}
        for task_id, item in iter_requested_items(raw, wanted):
            if task_id in by_id:
                raise ValueError('Duplicate input task ID')
            by_id[task_id] = item
        for key in sorted(k for k in requested if k[0] == benchmark):
            _, task_id = key
            item = by_id.get(task_id)
            text = visible_text(benchmark, item) if item is not None else ''
            if text.strip():
                bank[key] = text
            audit.append(dict(benchmark=benchmark, task_id=task_id,
                split=requested[key][0], canonical_group=requested[key][1],
                source=str(source.relative_to(root)), source_sha256=source_sha256,
                historical_metadata_source=str(metadata_path.relative_to(root)),
                historical_metadata_sha256=metadata_sha256, **binding,
                allowed_fields=fields, text_sha256=digest(text.encode()) if text else None,
                characters=len(text), status='available' if text.strip() else 'missing',
                live_math_subgroup=classify_live_math(item) if benchmark == 'LiveMath' and item else None,
                forbidden_fields_used=False,
                transform='redact arbitrary input identifiers preserving equality' if benchmark == 'Amazon' else 'allowlisted visible text only'))
    return bank, audit


def vectorize(texts, dimensions=64):
    """Fixed hash basis and per-document scaling, with no corpus fitting."""
    if dimensions <= 0:
        raise ValueError('Hash dimension must be positive')
    matrix = np.zeros((len(texts), dimensions + 5), dtype=float)
    matrix[:, 0] = 1.0
    for i, text in enumerate(texts):
        tokens = TOKEN_RE.findall(text.lower())
        counts = Counter('u\0' + token for token in tokens)
        counts.update('b\0' + a + '\0' + b for a, b in zip(tokens, tokens[1:]))
        for token, count in counts.items():
            hashed = hashlib.sha256(token.encode()).digest()
            column = int.from_bytes(hashed[:8], 'little') % dimensions
            sign = 1 if hashed[8] & 1 else -1
            matrix[i, 1 + column] += sign * count
        norm = np.linalg.norm(matrix[i, 1:1 + dimensions])
        if norm:
            matrix[i, 1:1 + dimensions] /= norm
        counts4 = [len(text), len(tokens), sum(c.isdigit() for c in text),
            sum(not c.isalnum() and not c.isspace() and c != '_' for c in text)]
        matrix[i, 1 + dimensions:] = np.log1p(counts4) / 10.0
    return matrix
