#!/usr/bin/env python3
"""Core/Pocket geometry-conditioned growth SMILES teacher-forcing baseline.
Input format: output of prepare_generation_data.py from the previous adapter.
This is a *generative* baseline, NOT a binding-affinity prediction model.
"""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch_geometric.data import Data, Batch
from torch_geometric.nn import MessagePassing, global_add_pool
from torch_geometric.utils import softmax


class ShardDataset(IterableDataset):
    def __init__(self, root, split, shuffle=False, seed=0):
        self.root = Path(root)
        self.split = split
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        self.shards = [r for r in manifest if r['split'] == split]
        self.count = sum(int(r['count']) for r in self.shards)
        if not self.shards:
            raise RuntimeError(f'No shards for split {split!r}')

    def __iter__(self):
        info = get_worker_info()
        worker_id, num_workers = (info.id, info.num_workers) if info else (0, 1)
        # Worker-local deterministic shard ordering, partitioned without overlap.
        rng = random.Random(self.seed + 1009*self.epoch)
        shards = list(self.shards)
        if self.shuffle:
            rng.shuffle(shards)
        for shard in shards[worker_id::num_workers]:
            # Only open .pt files you created yourself: pickle-based serialization.
            blob = torch.load(self.root / shard['file'], map_location='cpu', weights_only=False)
            samples = blob['data']
            if self.shuffle:
                rng.shuffle(samples)
            for sample in samples:
                yield sample


def collate(samples):
    core, pocket, targets, lengths = [], [], [], []
    for sample in samples:
        cp = sample['core_pos'].float()
        pp = sample['pocket_pos'].float()
        cz = sample['core_z'].long()
        pz = sample['pocket_z'].long()
        if len(cp) != len(cz) or len(pp) != len(pz):
            raise ValueError('Coordinate/atom count mismatch')
        # Preprocessor centered core and pocket together. Do NOT center separately here.
        mask = torch.zeros(len(cz), dtype=torch.float32)
        attachment_indices = sample['attachment_indices'].long()
        if attachment_indices.numel() == 0 or attachment_indices.min() < 0 or attachment_indices.max() >= len(cz):
            raise ValueError('Invalid attachment indices')
        mask[attachment_indices] = 1.0
        core.append(Data(pos=cp, z=cz, attachment=mask))
        pocket.append(Data(pos=pp, z=pz))
        ids = sample['target_tokens'].long()
        if ids.numel() < 2:
            raise ValueError('Growth target missing SOS/EOS')
        targets.append(ids)
        lengths.append(ids.numel())
    tgt = torch.zeros((len(samples), max(lengths)), dtype=torch.long)  # PAD=0 in adapter
    for i, ids in enumerate(targets):
        tgt[i, :len(ids)] = ids
    return Batch.from_data_list(core), Batch.from_data_list(pocket), tgt


def knn_edges(pos, batch, k):
    sources, targets = [], []
    for gid in torch.unique(batch, sorted=True):
        ids = torch.nonzero(batch == gid, as_tuple=True)[0]
        n = ids.numel()
        if n < 2:
            continue
        kk = min(k, n - 1)
        d = torch.cdist(pos[ids].float(), pos[ids].float())
        d.fill_diagonal_(float('inf'))
        ix = torch.topk(d, kk, largest=False, dim=1).indices
        sources.append(ids.repeat_interleave(kk))
        targets.append(ids[ix.reshape(-1)])
    if not sources:
        return torch.empty(2, 0, dtype=torch.long, device=pos.device)
    return torch.stack([torch.cat(sources), torch.cat(targets)], dim=0)


class EquivariantConv(nn.Module):
    """EGNN feature/coordinate update with E(3)-equivariant coordinate vectors.

    Coordinates are latent encoder states, never the observed physical positions
    used for Core--Pocket contact assignment or 3D evaluation.
    """
    def __init__(self, hidden):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.node = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.coordinate = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1, bias=False))
        # Initialize near zero so early coordinate updates do not destabilize training.
        nn.init.zeros_(self.coordinate[-1].weight)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, x, edges):
        if edges.numel() == 0:
            return h, x
        source, target = edges
        delta = x[target] - x[source]
        dist_sq = delta.square().sum(-1, keepdim=True).clamp_min(1e-8)
        msg = self.edge(torch.cat([h[target], h[source], dist_sq / 100.0], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, target, msg)
        count = h.new_zeros((len(h), 1))
        count.index_add_(0, target, torch.ones_like(msg[:, :1]))
        h_new = self.norm(h + self.node(torch.cat([h, agg / count.clamp_min(1)], -1)))
        scalar = self.coordinate(msg).tanh()
        dx = torch.zeros_like(x)
        dx.index_add_(0, target, delta / (dist_sq.sqrt() + 1e-6) * scalar)
        x_new = x + 0.1 * dx / count.clamp_min(1)
        return h_new, x_new


class EquivariantTower(nn.Module):
    def __init__(self, hidden, layers=2, k=6):
        super().__init__()
        self.embed = nn.Embedding(119, hidden)
        self.layers = nn.ModuleList(EquivariantConv(hidden) for _ in range(layers))
        self.k = k

    def forward(self, graph):
        h = self.embed(graph.z.clamp(0, 118))
        x = graph.pos
        edges = knn_edges(x, graph.batch, self.k)
        for layer in self.layers:
            h, x = layer(h, x, edges)
        return h, x


class AttentionPooling(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h, batch):
        weights = softmax(self.gate(h), batch)
        return global_add_pool(h * weights, batch)


class CorePocketFinalGRU(nn.Module):
    """Stage-I: EGNN (h and latent x) + 4.5Å cross contacts + attention + GRU."""
    def __init__(self, vocab_size, hidden=128, layers=2, k=6, dropout=0.1, cross_radius=4.5):
        super().__init__()
        self.core = EquivariantTower(hidden, layers, k)
        self.pocket = EquivariantTower(hidden, layers, k)
        self.cross_radius = float(cross_radius)
        self.cross_message = nn.Sequential(nn.Linear(hidden * 2 + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.cross_update = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.cross_norm = nn.LayerNorm(hidden)
        self.core_pool = AttentionPooling(hidden)
        self.pocket_pool = AttentionPooling(hidden)
        self.context = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.SiLU(), nn.LayerNorm(hidden))
        self.tokens = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.gru = nn.GRU(hidden * 2, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, vocab_size)

    def encode_context(self, core, pocket):
        hc, xc = self.core(core)
        hp, xp = self.pocket(pocket)
        # Cross-contact neighborhood is built from observed coordinates, not
        # the latent EGNN-updated ones. The preprocessor centers both together.
        total = torch.zeros_like(hc)
        count = hc.new_zeros((hc.size(0), 1))
        num_graphs = int(core.ptr.numel() - 1)
        for b in range(num_graphs):
            c0, c1 = int(core.ptr[b]), int(core.ptr[b + 1])
            p0, p1 = int(pocket.ptr[b]), int(pocket.ptr[b + 1])
            if c1 == c0 or p1 == p0:
                continue
            dist = torch.cdist(core.pos[c0:c1].float(), pocket.pos[p0:p1].float())
            ci, pj = torch.where(dist <= self.cross_radius)
            if ci.numel() == 0:
                continue
            ci, pj = ci + c0, pj + p0
            d = dist[ci - c0, pj - p0]
            msg = self.cross_message(torch.cat([hc[ci], hp[pj], (d / self.cross_radius).unsqueeze(-1)], -1))
            total.index_add_(0, ci, msg)
            count.index_add_(0, ci, torch.ones_like(msg[:, :1]))
        candidate = self.cross_norm(hc + self.cross_update(torch.cat([hc, total / count.clamp_min(1)], -1)))
        hc = torch.where(count > 0, candidate, hc)
        core_vec = self.core_pool(hc, core.batch)
        pocket_vec = self.pocket_pool(hp, pocket.batch)
        weight = core.attachment.float().unsqueeze(-1)
        site_sum = torch.zeros_like(core_vec)
        site_num = core_vec.new_zeros((core_vec.size(0), 1))
        site_sum.index_add_(0, core.batch, hc * weight)
        site_num.index_add_(0, core.batch, weight)
        site_vec = site_sum / site_num.clamp_min(1)
        return self.context(torch.cat([core_vec, pocket_vec, site_vec], -1))

    def forward(self, core, pocket, tokens_in):
        ctx = self.encode_context(core, pocket)
        emb = self.tokens(tokens_in)
        seq_in = torch.cat([emb, ctx.unsqueeze(1).expand(-1, emb.shape[1], -1)], -1)
        h0 = ctx.unsqueeze(0).expand(self.gru.num_layers, -1, -1).contiguous()
        output, _ = self.gru(seq_in, h0)
        return self.out(output)


def evaluate(model, loader, device):
    model.eval()
    nll_sum, total_tokens = 0., 0
    with torch.no_grad():
        for core, pocket, ids in loader:
            core, pocket, ids = core.to(device), pocket.to(device), ids.to(device)
            logits = model(core, pocket, ids[:, :-1])
            target = ids[:, 1:]
            nll_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                       ignore_index=0, reduction='sum').item()
            total_tokens += (target != 0).sum().item()
    return nll_sum / max(total_tokens, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--out', default='runs/crossdock_growth', type=Path)
    p.add_argument('--epochs', default=30, type=int)
    p.add_argument('--batch-size', default=16, type=int)
    p.add_argument('--workers', default=0, type=int)
    p.add_argument('--hidden', default=128, type=int)
    p.add_argument('--lr', default=5e-4, type=float)
    p.add_argument('--k', default=6, type=int)
    p.add_argument('--seed', default=42, type=int)
    p.add_argument('--cross-radius', type=float, default=4.5)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if args.cross_radius <= 0 or args.patience < 1:
        p.error('cross-radius and patience must be positive')
    if args.epochs < 1 or args.batch_size < 1:
        p.error('epochs and batch size must be positive')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((args.data/'vocab.json').read_text(encoding='utf-8'))['vocab']
    for ix, tok in enumerate(('<PAD>', '<SOS>', '<EOS>', '<UNK>')):
        if vocab[ix] != tok:
            raise ValueError('Unsupported vocabulary special token order')
    train_data = ShardDataset(args.data, 'train', shuffle=True, seed=args.seed)
    val_data = ShardDataset(args.data, 'val', shuffle=False, seed=args.seed)
    def make_loader(ds):
        return DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                          collate_fn=collate, pin_memory=str(args.device).startswith('cuda'))
    train_loader, val_loader = make_loader(train_data), make_loader(val_data)
    device = torch.device(args.device)
    model = CorePocketFinalGRU(len(vocab), hidden=args.hidden, k=args.k, cross_radius=args.cross_radius).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history, best, stale = [], math.inf, 0
    print(f'Train: {train_data.count} / Val: {val_data.count}, vocab={len(vocab)}, device={device}', flush=True)
    for epoch in range(args.epochs):
        train_data.epoch = epoch
        model.train()
        nll_sum, num_tokens = 0.0, 0
        for core, pocket, ids in train_loader:
            core, pocket, ids = core.to(device), pocket.to(device), ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(core, pocket, ids[:, :-1])
            target = ids[:, 1:]
            loss_sum = F.cross_entropy(logits.reshape(-1, len(vocab)), target.reshape(-1),
                                       ignore_index=0, reduction='sum')
            n_tok = (target != 0).sum().clamp_min(1)
            loss = loss_sum / n_tok
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss; check coordinates and learning rate')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            nll_sum += loss_sum.item()
            num_tokens += n_tok.item()
        train_nll = nll_sum/max(num_tokens, 1)
        val_nll = evaluate(model, val_loader, device)
        record = {'epoch':epoch+1,'train_nll':train_nll,'val_nll':val_nll,
                  'val_ppl':math.exp(min(30, val_nll))}
        history.append(record)
        print(f"Epoch {epoch+1:03d} train_nll={train_nll:.4f} val_nll={val_nll:.4f} val_ppl={record['val_ppl']:.2f}", flush=True)
        checkpoint = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                      'epoch':epoch+1,'vocab':vocab,'config':vars(args)}
        torch.save(checkpoint, args.out/'last.pt')
        if val_nll < best:
            best, stale = val_nll, 0
            torch.save(checkpoint, args.out/'best.pt')
        else:
            stale += 1
        (args.out/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        if stale >= args.patience:
            print(f'Early stopping at epoch {epoch+1}; best validation NLL={best:.4f}', flush=True)
            break
    print('Saved:', args.out/'best.pt')


if __name__ == '__main__':
    main()
