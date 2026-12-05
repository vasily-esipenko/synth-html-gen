"""Post-hoc closed-schema metrics. Historical extraction/parser rules stay intact."""
import json
import re
from collections import Counter

from metrics import calculate_metrics, flatten_fields


def group(path):
    return re.sub(r'\[\d+\]', '[]', path)


def schema_fields(template):
    """A one-item array in the prompt declares the schema of every array item."""
    return sorted({group(p) for p in flatten_fields(template)})


def rates(tp, fp, fn):
    return {'tp': tp, 'fp': fp, 'fn': fn,
            'precision': tp / (tp + fp) if tp + fp else 0.0,
            'recall': tp / (tp + fn) if tp + fn else 0.0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def inspect_schema(value, template, path=''):
    """Required keys, closed objects, string/null leaves, arrays of closed objects.

    Report an unknown branch once at its first unknown key. Its scalar leaves
    are counted separately by extraction scoring, including array occurrences.
    """
    errors, unknown = [], []

    def wrong_type(expected):
        def unexpected_keys(item, prefix):
            if isinstance(item, dict):
                return [f'{prefix}.{k}' if prefix else k for k in item]
            if isinstance(item, list):
                return [k for i, child in enumerate(item) for k in unexpected_keys(child, f'{prefix}[{i}]')]
            return []
        keys = sorted(unexpected_keys(value, path))
        return ([{'path': path, 'kind': 'type', 'expected': expected}]
                + [{'path': k, 'kind': 'unknown'} for k in keys], keys)

    if isinstance(template, dict):
        if not isinstance(value, dict):
            return wrong_type('object')
        for key in sorted(template.keys() - value.keys()):
            errors.append({'path': f'{path}.{key}' if path else key, 'kind': 'missing'})
        for key in sorted(value.keys() - template.keys()):
            name = f'{path}.{key}' if path else key
            unknown.append(name)
            errors.append({'path': name, 'kind': 'unknown'})
        for key in template.keys() & value.keys():
            name = f'{path}.{key}' if path else key
            e, u = inspect_schema(value[key], template[key], name)
            errors.extend(e); unknown.extend(u)
    elif isinstance(template, list):
        assert len(template) == 1, 'Schema arrays must declare exactly one item template'
        if not isinstance(value, list):
            return wrong_type('array')
        for i, row in enumerate(value):
            e, u = inspect_schema(row, template[0], f'{path}[{i}]')
            errors.extend(e); unknown.extend(u)
    elif value is not None and not isinstance(value, str):
        return wrong_type('string or null')
    return sorted(errors, key=lambda e: (e['path'], e['kind'])), sorted(unknown)


def inspect_raw_json(text):
    """Raw JSON syntax, object root and duplicate names are separate checks."""
    duplicates = []

    def object_hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                duplicates.append(key)
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f'Non-finite JSON constant: {value}')

    try:
        value = json.loads(text, object_pairs_hook=object_hook, parse_constant=reject_constant)
        return {'syntax_valid': True, 'object_root': isinstance(value, dict),
                'duplicate_names': duplicates, 'value': value}
    except (ValueError, TypeError, RecursionError):
        return {'syntax_valid': False, 'object_root': False, 'duplicate_names': [], 'value': None}


def score_records(records, template):
    fields = schema_fields(template)
    allowed = set(fields)
    counters = {key: Counter() for key in fields}
    extra_fp = 0
    diagnostics = []
    pairs = []
    unknown_types, extra_types = Counter(), Counter()
    for row in records:
        target = row['target']
        prediction = row['prediction']
        # Use the same already decoded/prepare_target'd predictions as historical metrics.
        pairs.append((target, prediction))
        truth = flatten_fields(target)
        guess = flatten_fields(prediction) if prediction is not None else {}
        extra = []
        for key in truth.keys() | guess.keys():
            name = group(key)
            expected, actual = truth.get(key, ''), guess.get(key, '')
            assert not expected or name in allowed, f'Nonempty GT field outside schema: {key}'
            if name not in allowed:
                if actual:
                    extra_fp += 1; extra.append(key); extra_types[name] += 1
                continue
            counter = counters[name]
            if expected and expected == actual:
                counter['tp'] += 1
            else:
                counter['fn'] += bool(expected)
                counter['fp'] += bool(actual)
        errors, unknown = inspect_schema(prediction, template) if prediction is not None else ([{'path': '', 'kind': 'invalid_object'}], [])
        unknown_types.update({group(k) for k in unknown})
        raw = inspect_raw_json(row['text'])
        stripped = row['text'].strip()
        fenced = stripped.startswith('```')
        if fenced:
            stripped = re.sub(r'^```(?:json)?\s*', '', stripped)
            stripped = re.sub(r'\s*```$', '', stripped)
        decoded = inspect_raw_json(stripped)
        raw_errors = inspect_schema(raw['value'], template)[0] if raw['object_root'] else [{'path': '', 'kind': 'invalid_raw_object'}]
        diagnostics.append({
            'file_name': row['file_name'], 'legacy_json_object_valid': prediction is not None,
            'raw_json_syntax_valid': raw['syntax_valid'], 'raw_json_object_valid': raw['object_root'],
            'markdown_fenced': fenced,
            'duplicate_names': decoded['duplicate_names'],
            'schema_valid_after_legacy_parsing': prediction is not None and not errors,
            'strict_schema_valid': raw['object_root'] and not raw['duplicate_names'] and not raw_errors,
            'schema_errors': errors, 'unknown_key_occurrences': unknown,
            'unknown_key_types': sorted({group(k) for k in unknown}),
            'extra_nonempty_leaf_occurrences': sorted(extra),
        })

    per_field = {k: rates(v['tp'], v['fp'], v['fn']) for k, v in counters.items()}
    tp, fp, fn = (sum(v[k] for v in per_field.values()) for k in ('tp', 'fp', 'fn'))
    n = len(records)
    assert n

    valid = sum(d['legacy_json_object_valid'] for d in diagnostics)
    unknown_docs = sum(bool(d['unknown_key_occurrences']) for d in diagnostics)
    occurrences = sum(len(d['unknown_key_occurrences']) for d in diagnostics)
    unique_per_doc = sum(len(d['unknown_key_types']) for d in diagnostics)
    legacy = calculate_metrics(pairs)
    # Wrong values count as both FP and FN. Invalid JSON contributes all GT as FN.

    fixed = rates(tp, fp, fn)
    with_extras = rates(tp, fp + extra_fp, fn)
    return {
        'samples': n, 'fixed_fields': fields, 'fixed_field_count': len(fields),
        'fixed_macro_f1': sum(v['f1'] for v in per_field.values()) / len(fields),
        'fixed_micro': fixed, 'micro_with_extra_nonempty_fp': with_extras,
        'extra_nonempty_fp': extra_fp, 'per_field_fixed': per_field,
        'legacy_macro_f1': legacy['macro_field_f1'], 'legacy_macro_field_count': len(legacy['per_field']),
        'legacy_json_valid_rate': valid / n,
        'raw_json_syntax_valid_rate': sum(d['raw_json_syntax_valid'] for d in diagnostics) / n,
        'raw_json_object_valid_rate': sum(d['raw_json_object_valid'] for d in diagnostics) / n,
        'strict_schema_valid_rate': sum(d['strict_schema_valid'] for d in diagnostics) / n,
        'schema_valid_after_legacy_parsing_rate': sum(d['schema_valid_after_legacy_parsing'] for d in diagnostics) / n,
        'documents_with_duplicate_names': sum(bool(d['duplicate_names']) for d in diagnostics),
        'markdown_fenced_documents': sum(d['markdown_fenced'] for d in diagnostics),
        'unknown_keys': {
            'documents': unknown_docs, 'document_rate_all': unknown_docs / n,
            'document_rate_valid_objects': unknown_docs / valid if valid else 0.0,
            'occurrences': occurrences, 'mean_occurrences_per_document': occurrences / n,
            'mean_occurrences_per_valid_object': occurrences / valid if valid else 0.0,
            'mean_unique_types_per_document': unique_per_doc / n,
            'distinct_types': len(unknown_types), 'types_document_counts': dict(sorted(unknown_types.items())),
        },
        'extra_nonempty_types_occurrence_counts': dict(sorted(extra_types.items())),
        'documents': diagnostics,
    }
