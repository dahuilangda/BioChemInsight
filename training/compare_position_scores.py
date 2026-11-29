import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

METRICS = (
    'images_with_detection', 'mapped_graphs', 'correct_anchors',
    'exact_sets', 'images_with_exact_sets',
)


def read_report(path: Path) -> tuple[dict, dict]:
    data = path.read_bytes()
    report = json.loads(data)
    rows = {}
    for row in report['rows']:
        key = row['cohort'], row['source_id']
        if key in rows:
            raise ValueError(f'Duplicate image {key!r} in {path}')
        rows[key] = row
    hashes = sum('image_sha256' in row for row in rows.values())
    if hashes not in (0, len(rows)):
        raise ValueError(f'Incomplete image hashes in {path}')
    for cohort, total in report['totals'].items():
        actual = Counter()
        for (label, _), row in rows.items():
            if label == cohort:
                actual.update({metric: row[metric] for metric in total})
        if dict(actual) != total:
            raise ValueError(f'Position totals differ from image records in {path}')
    return rows, {'checkpoint_sha256': report['checkpoint_sha256'], 'report_sha256': sha256(data).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    baseline, before = read_report(args.baseline)
    candidate, after = read_report(args.candidate)
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError('Position reports cover different images')

    verified_images = 0
    cohorts = {}
    changed = []
    for key, left in baseline.items():
        right = candidate[key]
        label, source_id = key
        if 'image_sha256' in left and 'image_sha256' in right:
            if left['image_sha256'] != right['image_sha256']:
                raise ValueError(f'Image hash changed for {key!r}')
            verified_images += 1
        if left['gold_anchors'] != right['gold_anchors']:
            raise ValueError(f'Reference anchor count changed for {key!r}')
        counts = cohorts.setdefault(label, {
            'images': 0, 'reference_anchors': 0,
            'metrics': {metric: Counter(baseline=0, candidate=0, gained_images=0, lost_images=0)
                        for metric in METRICS},
        })
        counts['images'] += 1
        counts['reference_anchors'] += left['gold_anchors']
        differences = {}
        for metric, values in counts['metrics'].items():
            a, b = left[metric], right[metric]
            values.update(baseline=a, candidate=b, gained_images=b > a, lost_images=b < a)
            if a != b:
                differences[metric] = [a, b]
        if differences:
            changed.append({'cohort': label, 'source_id': source_id, 'baseline_then_candidate': differences})

    print(json.dumps({'inputs': [before, after], 'verified_image_hashes': verified_images,
                      'cohorts': cohorts, 'changed_images': changed}, indent=2))


if __name__ == '__main__':
    main()
