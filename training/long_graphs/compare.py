import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path


def compare(baseline, candidate, *, seen=None):
    metrics = defaultdict(Counter)
    if seen is None:
        seen = set()
    for old, new in zip(baseline, candidate, strict=True):
        key = old['kind'], old['file_path'], old['SMILES'], old['target']
        if old.get('sha256') != new.get('sha256'):
            raise ValueError(f'Image checksum mismatch: {key[1]}')
        if key[1] in seen or key != (new['kind'], new['file_path'], new['SMILES'], new['target']):
            raise ValueError(f'Unpaired evaluation row {key[:2]}')
        seen.add(key[1])
        group = metrics[old['kind']]
        group['total'] += 1
        group['changed'] += old['prediction'] != new['prediction']
        if old['SMILES'] and not old['target']:
            group['invalid_reference'] += 1
        if not old['target']:
            continue
        group['scored'] += 1
        before = old['prediction'] == old['target']
        after = new['prediction'] == new['target']
        group['baseline'] += before
        group['candidate'] += after
        group['gained'] += after and not before
        group['lost'] += before and not after
    return dict(metrics)


def paired_probability(group):
    changes = group['gained'] + group['lost']
    minority = min(group['gained'], group['lost'])
    tail = sum(comb(changes, i) for i in range(minority + 1))
    return min(1.0, 2 * tail / (1 << changes))


def passes(*cohorts):
    totals = defaultdict(Counter)
    for cohort in cohorts:
        for name, group in cohort.items():
            if name not in ('small', 'markush', 'package', 'macrocycle', 'defined_large',
                            'defined_medium', 'rgroup_large', 'rgroup_medium'):
                continue
            if not group['scored'] or group['scored'] != group['total']:
                return False
            if group['candidate'] < group['baseline']:
                return False
            totals[name].update(group)
    if not {'small', 'markush', 'package'} <= totals.keys():
        return False
    package = totals['package']
    return package['candidate'] > package['baseline'] and paired_probability(package) < 0.05


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--pair', type=Path, nargs=2, action='append', default=[])
    args = parser.parse_args()
    seen = set()
    cohorts = []
    for baseline, candidate in [(args.baseline, args.candidate), *args.pair]:
        with baseline.open() as old, candidate.open() as new:
            cohorts.append(compare(map(json.loads, old), map(json.loads, new), seen=seen))
    print(json.dumps(cohorts if args.pair else cohorts[0], indent=2))
    if not passes(*cohorts):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
