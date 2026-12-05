"""Document sufficient statistics and paired cluster bootstrap of corpus metrics."""
import re
from collections import defaultdict

import numpy as np

from metrics import flatten_fields
from schema_metrics import group

CRITICAL = ('document_number', 'document_date', 'supplier.inn', 'totals.total_to_pay')


def families(names, augmentation, image_hashes):
    """Connected components of recorded ancestry and exact pixel-file duplicates."""
    parent = {name: name for name in names}
    links = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b, reason):
        if a in parent and b in parent:
            parent[find(b)] = find(a)
            links.append({'a': a, 'b': b, 'reason': reason})

    for row in augmentation:
        join(row['src'], row['dst'], 'recorded_augmentation')
    by_hash = defaultdict(list)
    for name in names:
        by_hash[image_hashes[name]].append(name)
    for members in by_hash.values():
        for name in members[1:]:
            join(members[0], name, 'identical_image_sha256')
    result = defaultdict(list)
    for name in names:
        result[find(name)].append(name)
    return sorted((sorted(v, key=natural_key) for v in result.values()), key=lambda v: natural_key(v[0])), links


def natural_key(name):
    return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', name)]


def document_stats(target, prediction, fields, critical=CRITICAL):
    allowed = set(fields)
    index = {field: i for i, field in enumerate(fields)}
    counts = np.zeros((len(fields), 3), dtype=np.int64)  # TP, FP, FN
    presence = np.zeros(len(fields), dtype=np.int64)
    truth = flatten_fields(target)
    guess = flatten_fields(prediction) if prediction is not None else {}
    extra_fp = 0
    events = []
    for path in sorted(truth.keys() | guess.keys()):
        expected, actual = truth.get(path, ''), guess.get(path, '')
        field = group(path)
        assert not expected or field in allowed
        if field not in allowed:
            extra_fp += bool(actual)
            continue
        i = index[field]
        presence[i] |= bool(expected)
        if expected and expected == actual:
            counts[i, 0] += 1
        else:
            counts[i, 1] += bool(actual)
            counts[i, 2] += bool(expected)
            if expected or actual:
                kind = 'missing' if expected and not actual else 'wrong_value' if expected else 'unexpected_target_value'
                events.append({'kind': kind, 'path': path, 'field': field,
                               'expected': expected, 'actual': actual})
    all_exact = prediction is not None and not counts[:, 1:].any()
    critical_exact = prediction is not None and all(truth.get(k, '') == guess.get(k, '') for k in critical)
    critical_eligible = all(truth.get(k, '') for k in critical)
    return {'counts': counts, 'presence': presence, 'extra_fp': extra_fp,
            'all_exact': int(all_exact), 'critical_exact': int(critical_exact),
            'critical_eligible': int(bool(critical_eligible)), 'events': events}


def bootstrap_weights(groups, names, repeats=5000, seed=20261122):
    assert repeats > 0 and groups
    index = {name: i for i, name in enumerate(names)}
    assert len(index) == len(names)
    flattened = [name for cluster in groups for name in cluster]
    assert sorted(flattened) == sorted(names), 'Clusters must partition observations'
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(groups), size=(repeats, len(groups)))
    membership = np.zeros((len(groups), len(names)), dtype=np.int16)
    for i, cluster in enumerate(groups):
        for name in cluster:
            membership[i, index[name]] = 1
    frequencies = np.stack([np.bincount(row, minlength=len(groups)) for row in sampled]).astype(np.int16)
    return frequencies @ membership, sampled


def divide(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(a.shape, b.shape)), where=b != 0)


def f1(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    return divide(2 * tp, 2 * tp + fp + fn)


def aggregate_metrics(weights, counts, extras, exact, critical, eligible, field_groups):
    """Recompute corpus F1 from resampled counts; never average document F1.

    weights: B x N; counts: M x N x F x 3. Paired weights are shared by M models.
    The denominator of fixed macro is always the full predefined F-field set.
    """
    total = np.einsum('bn,mnfk->bmfk', weights, counts, optimize=True)
    sums = total.sum(axis=2)
    tp, fp, fn = np.moveaxis(sums, -1, 0)
    n = weights.sum(axis=1)[:, None]
    extra_counts = weights @ np.asarray(extras).T
    exact_counts = weights @ np.asarray(exact).T
    crit_counts = weights @ np.asarray(critical).T
    eligible_counts = weights @ np.asarray(eligible).T
    eligible_success = weights @ (np.asarray(critical) * np.asarray(eligible)).T
    output = {
        'fixed_macro_f1': f1(total).mean(axis=2),
        'fixed_micro_precision': divide(tp, tp + fp),
        'fixed_micro_recall': divide(tp, tp + fn),
        'fixed_micro_f1': f1(sums),
        'micro_f1_with_extras': divide(2 * tp, 2 * tp + fp + extra_counts + fn),
        'all_target_exact_rate': divide(exact_counts, n),
        'critical_exact_rate': divide(crit_counts, n),
        'critical_exact_rate_eligible': divide(eligible_success, eligible_counts),
    }
    for name, positions in field_groups.items():
        output[f'group:{name}:micro_f1'] = f1(total[:, :, positions].sum(axis=2))
        output[f'group:{name}:macro_f1'] = f1(total[:, :, positions]).mean(axis=2)
    return output
