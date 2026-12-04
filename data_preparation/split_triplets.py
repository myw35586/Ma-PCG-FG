import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_csv(path):
    raw = path.read_bytes()
    for encoding in ('utf-8-sig', 'utf-8', 'gb18030'):
        try:
            text = raw.decode(encoding)
            lines = text.splitlines(keepends=True)
            reader = csv.DictReader(lines)
            rows = list(reader)
            if not reader.fieldnames:
                raise ValueError('Missing CSV header')
            return reader.fieldnames, rows, encoding
        except UnicodeDecodeError:
            continue
    raise ValueError('Unsupported CSV encoding')


def main():
    ap = argparse.ArgumentParser(description='Split Core–Molecule–Target triplets by molecule_id')
    ap.add_argument('--csv', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--train', type=float, default=0.8)
    ap.add_argument('--val', type=float, default=0.1)
    args = ap.parse_args()
    if not (0 < args.train < 1 and 0 < args.val < 1 and args.train + args.val < 1):
        ap.error('Require train > 0, val > 0 and train+val < 1')
    fields, rows, encoding = load_csv(args.csv)
    required = {'molecule_id', 'triplet_id'}
    if not required.issubset(fields):
        ap.error('Missing fields: ' + ', '.join(sorted(required-set(fields))))
    if not rows:
        ap.error('Empty data')
    groups = defaultdict(list)
    for row in rows:
        key = row['molecule_id'].strip()
        if not key:
            ap.error('Empty molecule_id found')
        groups[key].append(row)
    ids = sorted(groups)
    if len(ids) < 3:
        ap.error('At least 3 distinct molecule_id groups are required')
    random.Random(args.seed).shuffle(ids)
    n = len(ids)
    n_train = max(1, min(n-2, round(n * args.train)))
    n_val = max(1, min(n-n_train-1, round(n * args.val)))
    by_group = {k: ('train' if i < n_train else 'val' if i < n_train+n_val else 'test') for i,k in enumerate(ids)}
    for row in rows:
        row['split'] = by_group[row['molecule_id'].strip()]
    out = args.out or args.csv.with_name(args.csv.stem + '_split_molecule_id.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    out_fields = list(fields) if 'split' in fields else list(fields) + ['split']
    with out.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)
    group_counts = Counter(by_group.values())
    row_counts = Counter(row['split'] for row in rows)
    report = {'input_encoding': encoding, 'total_triplets': len(rows), 'distinct_molecules':n, 'molecules_per_split':dict(group_counts), 'triplets_per_split':dict(row_counts), 'seed':args.seed, 'note':'Molecule-level splitting avoids identical molecule leakage; does not guarantee protein/scaffold-disjoint splits.'}
    report_path = out.with_name(out.stem + '_stats.json')
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2), encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Saved:',out)
    print('Stats:',report_path)

if __name__ == '__main__':
    main()
