import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def compare(baseline, candidate):
    metrics = defaultdict(Counter)
    seen = set()
    for old, new in zip(baseline, candidate, strict=True):
        key = old['kind'], old['file_path'], old['SMILES'], old['target']
        if key in seen or key != (new['kind'], new['file_path'], new['SMILES'], new['target']):
            raise ValueError(f'Unpaired evaluation row {key[:2]}')
        seen.add(key)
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


def passes(metrics):
    domains = ['package']
    if 'macrocycle' in metrics:
        domains.append('macrocycle')
    for name in ('small', 'markush', *domains):
        group = metrics.get(name)
        if not group or not group['scored'] or group['scored'] + group['invalid_reference'] != group['total']:
            return False
        if group['candidate'] < group['baseline']:
            return False
    return any(metrics[name]['candidate'] > metrics[name]['baseline']
               for name in domains)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    with args.baseline.open() as old, args.candidate.open() as new:
        metrics = compare(map(json.loads, old), map(json.loads, new))
    print(json.dumps(metrics, indent=2))
    if not passes(metrics):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
