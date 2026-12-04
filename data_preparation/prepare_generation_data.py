import argparse
import csv
import gzip
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

TOKEN_RE = re.compile(r'\[[^\[\]]+\]|Br|Cl|Si|Se|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]')
SPECIAL = ['<PAD>', '<SOS>', '<EOS>', '<UNK>']
ELEMENTS = {s.upper(): Chem.GetPeriodicTable().GetAtomicNumber(s) for s in
            ['C','N','O','S','P','F','Cl','Br','I','B','Si','Se','Mg','Zn','Fe','Ca','Na','K','Mn','Cu','Co','Ni']}
REQUIRED = {'triplet_id', 'core_atom_indices', 'attachment_core_indices',
            'growth_smiles', 'ligand_sdf', 'pocket_pdb', 'split'}


def tokenize(s):
    tokens = TOKEN_RE.findall(s)
    if ''.join(tokens) != s:
        raise ValueError(f'Invalid SMILES tokenization: {s!r}')
    return tokens


def parse_indices(s):
    val = json.loads(s)
    if not isinstance(val, list) or not all(type(i) is int for i in val):
        raise ValueError('atom index field must be a JSON list of integers')
    return val


def resolve(base, s):
    # 兼容 Windows 和 Linux 路径
    s = str(s).strip().replace("\\", "/")

    p = Path(s)

    if not p.is_absolute():
        p = base / p

    return p.resolve()


def load_ligand(path):
    if str(path).lower().endswith('.sdf.gz'):
        with gzip.open(path, 'rb') as fh:
            supplier = Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True)
            mol = next((m for m in supplier if m is not None), None)
    else:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        mol = next((m for m in supplier if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f'Cannot read 3D ligand: {path}')
    return mol


def parse_pocket(path):
    xyzs, zs, seen = [], [], set()
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.startswith(('ATOM  ', 'HETATM')) or len(line) < 54:
                continue
            if line[16:17] not in (' ', 'A'):
                continue
            key = (line[21:22], line[22:27], line[12:16], line[:6])
            if key in seen:
                continue
            element = line[76:78].strip().upper() if len(line) >= 78 else ''
            if not element:
                # Protein PDB atom names often start with an element character.
                atom_name = re.sub(r'^\d+', '', line[12:16].strip())
                element = atom_name[:1].upper()
            z = ELEMENTS.get(element, 0)
            if z <= 1:
                continue
            try:
                xyz = [float(line[i:i+8]) for i in (30, 38, 46)]
            except ValueError:
                continue
            if not np.isfinite(xyz).all():
                continue
            xyzs.append(xyz)
            zs.append(z)
            seen.add(key)
    if not xyzs:
        raise ValueError(f'No usable pocket heavy atoms: {path}')
    return torch.tensor(xyzs, dtype=torch.float32), torch.tensor(zs, dtype=torch.long)


@lru_cache(maxsize=128)
def cached_pocket(path):
    return parse_pocket(Path(path))


def check_connected(mol, atom_indices):
    nodes = set(atom_indices)
    visited = {atom_indices[0]}
    stack = [atom_indices[0]]
    while stack:
        i = stack.pop()
        for a in mol.GetAtomWithIdx(i).GetNeighbors():
            j = a.GetIdx()
            if j in nodes and j not in visited:
                visited.add(j)
                stack.append(j)
    return visited == nodes


def validate_growth(smi):
    growth = Chem.MolFromSmiles(smi)
    if growth is None:
        raise ValueError('Invalid growth SMILES')
    dummy = [a for a in growth.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummy) != 1:
        raise ValueError('Expected exactly one growth attachment dummy')
    if dummy[0].GetAtomMapNum() != 1:
        raise ValueError('Expected growth attachment marker [*:1]')
    if len(dummy[0].GetNeighbors()) != 1:
        raise ValueError('Growth dummy must have exactly one bond')


def row_iter(csv_path):
    with csv_path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError('Missing CSV columns: ' + ', '.join(sorted(missing)))
        yield from reader


def make_sample(row, base, max_length, min_pocket_atoms, require_growth_check=True):
    split = row['split'].strip().lower()
    if split not in {'train', 'val', 'test'}:
        raise ValueError(f'Invalid split: {split}')
    growth_smi = row['growth_smiles']
    tokens = tokenize(growth_smi)
    if not 0 < len(tokens) <= max_length:
        raise ValueError('Growth length out of range')
    if require_growth_check:
        validate_growth(growth_smi)
    ligand = load_ligand(resolve(base, row['ligand_sdf']))
    indices = parse_indices(row['core_atom_indices'])
    attachments = parse_indices(row['attachment_core_indices'])
    if len(indices) < 3 or len(set(indices)) != len(indices):
        raise ValueError('Core too small or duplicate indices')
    if min(indices) < 0 or max(indices) >= ligand.GetNumAtoms():
        raise ValueError('Core indices out of ligand bounds')
    if len(attachments) != 1 or attachments[0] not in indices:
        raise ValueError('Expected one attachment index contained in core')
    if not check_connected(ligand, indices):
        raise ValueError('Disconnected core')
    if any(ligand.GetAtomWithIdx(i).GetAtomicNum() <= 1 for i in indices):
        raise ValueError('Core contains hydrogen or dummy atom')
    coords = ligand.GetConformer().GetPositions()
    core_pos = torch.tensor(np.array(coords[indices], dtype=np.float32), dtype=torch.float32)
    core_z = torch.tensor([ligand.GetAtomWithIdx(i).GetAtomicNum() for i in indices], dtype=torch.long)
    pocket_pos, pocket_z = cached_pocket(str(resolve(base, row['pocket_pdb'])))
    if len(pocket_z) < min_pocket_atoms:
        raise ValueError('Pocket too small')
    if not (torch.isfinite(core_pos).all() and torch.isfinite(pocket_pos).all()):
        raise ValueError('Non-finite coordinate')
    center = core_pos.mean(dim=0, keepdim=True)
    # Same coordinate shift to preserve Core–Pocket geometry.
    pos = core_pos - center
    ppos = pocket_pos - center
    sample = {
        'sample_id': row['triplet_id'], 'split': split,
        'core_pos': pos, 'core_z': core_z,
        'pocket_pos': ppos.clone(), 'pocket_z': pocket_z.clone(),
        'attachment_indices': torch.tensor([indices.index(attachments[0])], dtype=torch.long),
        'core_atom_indices_full': torch.tensor(indices, dtype=torch.long),
        'target_smi': growth_smi,
        'core_smiles': row.get('core_smiles',''),
        'molecule_smiles': row.get('full_smiles', row.get('molecule_smiles', '')),
        'target_id': row.get('target_id',''),
        'ligand_sdf': row['ligand_sdf'], 'pocket_pdb': row['pocket_pdb']
    }
    return sample, tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=None, help='Base for relative ligand/pocket paths, defaults to CSV parent')
    ap.add_argument('--shard-size', type=int, default=1000)
    ap.add_argument('--max-length', type=int, default=160)
    ap.add_argument('--max-records', type=int, default=0, help='0 means all rows')
    ap.add_argument('--min-pocket-atoms', type=int, default=10)
    ap.add_argument('--allow-unknown', action='store_true')
    ap.add_argument('--skip-growth-check', action='store_true', help='Only for debugging nonstandard growth representations')
    args = ap.parse_args()
    if args.shard_size < 1 or args.max_length < 1 or args.max_records < 0:
        ap.error('Invalid shard-size, max-length or max-records')
    base = (args.root or args.csv.parent).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # Pass 1: build vocabulary from ONLY structurally valid training samples.
    vocab_counter, counts = Counter(), Counter()
    for n, row in enumerate(row_iter(args.csv)):
        if args.max_records and n >= args.max_records:
            break
        if row['split'].strip().lower() != 'train':
            continue
        try:
            _, tokens = make_sample(row, base, args.max_length, args.min_pocket_atoms,
                                    require_growth_check=not args.skip_growth_check)
            vocab_counter.update(tokens)
        except Exception as e:
            counts['invalid_train_during_vocab'] += 1

            if counts['invalid_train_during_vocab'] <= 10:
                print(
                    f"[ERROR] 样本 {row.get('triplet_id')} "
                    f"预处理失败: {type(e).__name__}: {e}"
             )
    if not vocab_counter:
        raise SystemExit('No valid train samples found. Check split, paths, SDF and rejected filters.')
    vocab = SPECIAL + sorted(vocab_counter)
    token_to_idx = {t: i for i, t in enumerate(vocab)}
    (args.out/'vocab.json').write_text(json.dumps({
        'vocab': vocab, 'char_to_idx': token_to_idx,
        'idx_to_char': {str(i):t for i,t in enumerate(vocab)},
        'tokenizer': 'smiles_regex_v1'
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    buffers = {s:[] for s in ('train','val','test')}
    shards = Counter()
    manifest = []
    def flush(split):
        if not buffers[split]:
            return
        filename = f'{split}_{shards[split]:05d}.pt'
        torch.save({'data':buffers[split]}, args.out/filename)
        manifest.append({'split':split, 'file':filename, 'count':len(buffers[split])})
        shards[split] += 1
        buffers[split] = []
    with (args.out/'rejected.tsv').open('w',encoding='utf-8',newline='') as out:
        wr = csv.writer(out, delimiter='\t')
        wr.writerow(['triplet_id','reason'])
        for n, row in enumerate(row_iter(args.csv)):
            if args.max_records and n >= args.max_records:
                break
            counts['read'] += 1
            try:
                sample, tokens = make_sample(row, base, args.max_length, args.min_pocket_atoms,
                                             require_growth_check=not args.skip_growth_check)
                missing = sorted(set(tokens) - set(token_to_idx))
                if missing and not args.allow_unknown:
                    raise ValueError('Unseen tokens: ' + ','.join(missing))
                sample['target_tokens'] = torch.tensor(
                    [token_to_idx['<SOS>']] + [token_to_idx.get(t, token_to_idx['<UNK>']) for t in tokens]
                    + [token_to_idx['<EOS>']], dtype=torch.long)
                split = sample['split']
                buffers[split].append(sample)
                counts[split+'_ok'] += 1
                if len(buffers[split]) >= args.shard_size:
                    flush(split)
            except Exception as exc:
                counts['rejected'] += 1
                wr.writerow([row.get('triplet_id',''), str(exc).replace('\n',' ')])
        for split in buffers:
            flush(split)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (args.out/'stats.json').write_text(json.dumps(dict(counts),indent=2),encoding='utf-8')
    print('Done:',dict(counts),'vocab_size:',len(vocab),'shards:',len(manifest))
    print('Output:',args.out.resolve())

if __name__ == '__main__':
    main()
