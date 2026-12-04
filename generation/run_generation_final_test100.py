#!/usr/bin/env python3
"""Generate growth fragments with an existing CorePocketCrossGRU checkpoint.

Compatible with the train_crossdock.py that defines CorePocketGRU and ShardDataset.
Requires PyTorch, torch_geometric, RDKit and the project's train_crossdock.py.
"""
import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_mean_pool

from train_crossdock_final import CorePocketFinalGRU, ShardDataset


def canonical(mol):
    m = Chem.Mol(mol)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def check_growth(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, "invalid_growth_smiles"
    dummy = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummy) != 1 or dummy[0].GetAtomMapNum() != 1:
        return None, "invalid_attachment_marker"
    if len(dummy[0].GetNeighbors()) != 1:
        return None, "invalid_attachment_degree"
    return mol, "ok"


def assemble(core_smi, growth_smi):
    if not isinstance(core_smi, str) or not core_smi:
        return None, "missing_core_smiles"
    growth, why = check_growth(growth_smi)
    if growth is None:
        return None, why
    core, why = check_growth(core_smi)
    if core is None:
        return None, "invalid_core_" + why
    try:
        product = Chem.molzip(core, growth)
        if product is None:
            return None, "molzip_failed"
        return canonical(product), "ok"
    except Exception as exc:
        return None, "assembly_failed:" + type(exc).__name__


def get_samples(root, split, n, selected_ids=None):
    ds = ShardDataset(root, split, shuffle=False, seed=0)
    if selected_ids is not None:
        wanted = set(selected_ids)
        matched = {}
        for sample in ds:
            sid = str(sample.get('sample_id', '')).strip()
            if sid in wanted:
                if sid in matched:
                    raise ValueError(f'Duplicate sample_id in processed {split}: {sid}')
                matched[sid] = sample
                if len(matched) == len(wanted):
                    break
        missing = [sid for sid in selected_ids if sid not in matched]
        if missing:
            raise ValueError(
                f'{len(missing)}/{len(selected_ids)} requested IDs not found in processed {split} split; '
                f'examples: {missing[:10]}. Do not silently substitute other test conditions.'
            )
        # Keep test conditions in exactly the same order for all checkpoints.
        for sid in selected_ids:
            yield matched[sid]
        return
    seen = 0
    for sample in ds:
        yield sample
        seen += 1
        if n and seen >= n:
            break


def build_graphs(samples, device):
    cores, pockets = [], []
    for s in samples:
        cz = s['core_z'].long()
        pz = s['pocket_z'].long()
        cp = s['core_pos'].float()
        pp = s['pocket_pos'].float()
        if not (len(cz) and len(pz) and cp.shape == (len(cz), 3) and pp.shape == (len(pz), 3)):
            raise ValueError('invalid core/pocket positions')
        indices = s['attachment_indices'].long()
        if not len(indices) or int(indices.min()) < 0 or int(indices.max()) >= len(cz):
            raise ValueError('invalid attachment indices')
        mask = torch.zeros(len(cz), dtype=torch.float32)
        mask[indices] = 1.0
        cores.append(Data(pos=cp, z=cz, attachment=mask))
        pockets.append(Data(pos=pp, z=pz))
    return Batch.from_data_list(cores).to(device), Batch.from_data_list(pockets).to(device)


@torch.inference_mode()
def encode_context(model, core, pocket):
    return model.encode_context(core, pocket)


@torch.inference_mode()
def generate_batch(model, ctx, vocab, max_len, temp, top_k, sample):
    # Decoder matches CorePocketGRU.forward exactly: concatenated token embedding + context,
    # two-layer GRU, with context initializing BOTH GRU layers.
    bsz = ctx.shape[0]
    tokens = torch.full((bsz, 1), 1, dtype=torch.long, device=ctx.device)  # SOS
    hidden = ctx.unsqueeze(0).expand(model.gru.num_layers, -1, -1).contiguous()
    generated = [[] for _ in range(bsz)]
    finished = [False] * bsz
    for _ in range(max_len):
        step = torch.cat([model.tokens(tokens), ctx.unsqueeze(1)], dim=-1)
        out, hidden = model.gru(step, hidden)
        logits = model.out(out[:, -1, :])
        logits[:, 0] = -float('inf')  # PAD
        logits[:, 1] = -float('inf')  # SOS
        logits[:, 3] = -float('inf')  # UNK
        if not sample:
            next_ids = logits.argmax(-1)
        else:
            logits = logits / temp
            if top_k > 0:
                values, _ = logits.topk(min(top_k, logits.size(1)), dim=-1)
                cutoff = values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, -float('inf'))
            next_ids = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(1)
        for i, t in enumerate(next_ids.tolist()):
            if finished[i]:
                continue
            if t == 2:  # EOS
                finished[i] = True
            else:
                generated[i].append(t)
        if all(finished):
            break
        tokens = next_ids.unsqueeze(-1)
    return [(''.join(vocab[k] for k in seq), fin) for seq, fin in zip(generated, finished)]


def training_molecules(root):
    seen = set()
    for s in get_samples(root, 'train', 0):
        smi = s.get('molecule_smiles', '')
        if smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                seen.add(canonical(m))
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('data/processed_5000'))
    ap.add_argument('--checkpoint', type=Path, default=Path('runs/crossdock_5000_test/best.pt'))
    ap.add_argument('--out', type=Path, default=Path('generation_results'))
    ap.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    ap.add_argument('--count', type=int, default=100, help='number of input core/pocket conditions; 0 = all')
    ap.add_argument('--test-sample-ids', type=Path, default=None, help='One sample_id per line, exact fixed test conditions')
    ap.add_argument('--n-per-core', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-length', type=int, default=160)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=0, help='0 disables top-k filtering')
    ap.add_argument('--greedy', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--skip-novelty', action='store_true', help='avoid reading entire train split for novelty')
    args = ap.parse_args()
    if args.count < 0 or args.n_per_core < 1 or args.batch_size < 1 or args.max_length < 1 or args.temperature <= 0 or args.top_k < 0:
        ap.error('invalid count, samples, batch size, max length, temperature or top-k')
    selected_ids = None
    if args.test_sample_ids is not None:
        if args.split != 'test':
            ap.error('--test-sample-ids requires --split test')
        if not args.test_sample_ids.is_file():
            ap.error(f'Sample ID file not found: {args.test_sample_ids}')
        selected_ids = [line.strip() for line in args.test_sample_ids.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if not selected_ids or len(selected_ids) != len(set(selected_ids)):
            ap.error('Test ID list must be nonempty and contain no duplicates')
        if args.count not in (0, len(selected_ids)):
            ap.error(f'--count must be 0 or exactly {len(selected_ids)} for the selected test IDs')
        print(f'Fixed test list: {len(selected_ids)} unique sample IDs from {args.test_sample_ids}', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA requested but unavailable')

    # Only load a checkpoint generated by your own train_crossdock.py.
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    vocab = json.loads((args.data / 'vocab.json').read_text(encoding='utf-8'))['vocab']
    if ckpt.get('vocab') != vocab:
        raise ValueError('Checkpoint vocabulary differs from data/vocab.json')
    if vocab[:4] != ['<PAD>', '<SOS>', '<EOS>', '<UNK>']:
        raise ValueError('Unexpected special tokens')
    conf = ckpt.get('config', {})
    hidden = int(conf.get('hidden', 128))
    k = int(conf.get('k', 6))
    model = CorePocketFinalGRU(vocab_size=len(vocab), hidden=hidden, k=k,
                               cross_radius=float(conf.get('cross_radius', 4.5))).to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()
    print(f'Loaded epoch={ckpt.get("epoch")}, hidden={hidden}, k={k}, vocab={len(vocab)}, device={device}', flush=True)

    train_set = set() if args.skip_novelty else training_molecules(args.data)
    rows = []
    buffer = []
    def process(items):
        core, pocket = build_graphs(items, device)
        ctx = encode_context(model, core, pocket)
        for attempt in range(args.n_per_core):
            guesses = generate_batch(model, ctx, vocab, args.max_length, args.temperature, args.top_k, not args.greedy)
            for original, (growth, ended) in zip(items, guesses):
                assembled, reason = assemble(original.get('core_smiles', ''), growth)
                if not ended:
                    reason = 'max_length_reached' if reason == 'ok' else reason
                rows.append({
                    'sample_id': original.get('sample_id', ''),
                    'target_id': original.get('target_id', ''),
                    'attempt': attempt + 1,
                    'reference_growth': original.get('target_smi', ''),
                    'generated_growth': growth,
                    'core_smiles': original.get('core_smiles', ''),
                    'generated_molecule': assembled or '',
                    'growth_valid': int(check_growth(growth)[0] is not None),
                    'assembly_success': int(assembled is not None),
                    'ended_with_eos': int(ended),
                    'novel_vs_train': '' if not assembled or args.skip_novelty else int(assembled not in train_set),
                    'reason': reason,
                })

    for item in get_samples(args.data, args.split, args.count, selected_ids=selected_ids):
        buffer.append(item)
        if len(buffer) == args.batch_size:
            process(buffer)
            buffer.clear()
            print(f'Processed {len(rows)} generations', flush=True)
    if buffer:
        process(buffer)
    if not rows:
        raise RuntimeError('No test samples read from split')
    cols = list(rows[0])
    with (args.out / 'generated_molecules.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    valid = [r['generated_molecule'] for r in rows if r['generated_molecule']]
    successes = sum(int(r['assembly_success']) for r in rows)
    metrics = {
        'conditions': len(rows) // args.n_per_core,
        'generations': len(rows),
        'growth_validity': sum(r['growth_valid'] for r in rows) / len(rows),
        'assembly_success_rate': successes / len(rows),
        'molecular_validity': successes / len(rows),
        'uniqueness_among_valid': len(set(valid)) / len(valid) if valid else 0.,
        'novelty_among_valid_vs_train': (sum(int(r['novel_vs_train']) for r in rows if r['generated_molecule']) / len(valid) if valid else 0.) if not args.skip_novelty else None,
        'eos_completion_rate': sum(r['ended_with_eos'] for r in rows) / len(rows),
        'failure_reasons': dict(Counter(r['reason'] for r in rows if r['reason'] != 'ok')),
        'checkpoint_epoch': ckpt.get('epoch'),
        'notes': 'SMILES chemical validity only; no 3D pose generation, docking, or steric clash analysis.',
    }
    (args.out / 'evaluation_metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    with (args.out / 'invalid_molecules.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(r for r in rows if not r['assembly_success'])
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print('Saved:', args.out.resolve())


if __name__ == '__main__':
    main()
