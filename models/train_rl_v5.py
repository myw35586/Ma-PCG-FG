#!/usr/bin/env python3
"""Stage-2 Clash-V5 grouped policy-gradient fine-tuning for TA-CMEG CorePocketFinalGRU.

Reward = alpha * gated_RO5 + beta * signed_clash + gamma * gated_properties.
RO5: fraction of 4 Lipinski criteria; clash: weighted combination of
continuous penetration reward and thresholded 2.5A clash-free acceptance;
properties: Gaussian/Mahalanobis reward for target MW=280, RDKit MolLogP=0.
Invalid SMILES / molzip failures receive --invalid-reward, not silently omitted.

WARNING: 3D scoring is a non-docking, best-of-N conformer screening proxy.
Only load .pt/checkpoints you produced yourself (PyTorch pickle format).
"""
import argparse
import csv
import json
import math
import random
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski
from scipy.spatial import cKDTree

from train_crossdock_final import CorePocketFinalGRU, ShardDataset, collate
from evaluate_3d_clash import get_file, read_molecule, strip_core_dummy, pocket_atoms, make_pose

RDLogger.DisableLog('rdApp.error')


def canonical(mol):
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def assemble(core_smi, growth_smi):
    core, growth = Chem.MolFromSmiles(core_smi), Chem.MolFromSmiles(growth_smi)
    if core is None or growth is None:
        raise ValueError('invalid_smiles')
    for frag in (core, growth):
        dummies = [a for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1 or dummies[0].GetAtomMapNum() != 1 or len(dummies[0].GetNeighbors()) != 1:
            raise ValueError('invalid_attachment')
    mol = Chem.molzip(core, growth)
    if mol is None:
        raise ValueError('molzip_failed')
    Chem.SanitizeMol(mol)
    return canonical(mol), mol


def read_metadata(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return {row['triplet_id'].strip(): row for row in csv.DictReader(f)}


class RewardEvaluator:
    def __init__(self, metadata, root, args):
        self.metadata = metadata
        self.root = root
        self.args = args
        self.template_cache = {}
        self.pocket_cache = {}
        self.memo = {}   # deterministic scores of (sample_id, canonical smiles)
        self.failures = Counter()

    def clash_reward(self, sid, smiles):
        key = (sid, smiles)
        if key in self.memo:
            return self.memo[key]
        info = self.metadata.get(sid)
        if info is None:
            raise ValueError('triplet_id_missing')
        cp = get_file(self.root, info['core_sdf'])
        pp = get_file(self.root, info['pocket_pdb'])
        if not cp.is_file() or not pp.is_file():
            raise ValueError('core_or_pocket_missing')
        if str(cp) not in self.template_cache:
            self.template_cache[str(cp)] = strip_core_dummy(read_molecule(cp))
        if str(pp) not in self.pocket_cache:
            self.pocket_cache[str(pp)] = cKDTree(pocket_atoms(pp)[0])
        template, tree = self.template_cache[str(cp)], self.pocket_cache[str(pp)]
        scores = []
        # Same conformer construction as evaluate_3d_clash.py; deterministic
        # seed per molecule + condition to reduce reward noise on repeats.
        import hashlib
        base_seed = int(hashlib.sha256(f'{sid}|{smiles}|{self.args.seed}'.encode()).hexdigest()[:8], 16) % 1000000
        for j in range(self.args.conformers):
            try:
                _, grow_xyz, rmsd = make_pose(smiles, template, base_seed + j + 1, self.args.max_iters)
                if rmsd > self.args.max_core_rmsd:
                    continue
                distances, _ = tree.query(grow_xyz, k=1)
                # Soft clash penalty per newly grown heavy atom (nearest protein atom).
                # Equal to zero exactly when every distance >= threshold.
                penetration = np.maximum(0., self.args.threshold - distances)
                penalty = float(np.square(penetration).sum())
                pairs = sum(len(n) for n in tree.query_ball_point(grow_xyz, r=self.args.threshold))
                scores.append((pairs, penalty, float(np.min(distances))))
            except Exception:
                continue
        if not scores:
            raise ValueError('all_conformers_failed')
        # Match evaluation logic: fewest pairs, then greatest min distance.
        pairs, penalty, dmin = min(scores, key=lambda x: (x[0], -x[2]))
        continuous = math.exp(-self.args.clash_scale * penalty)
        accepted = pairs == 0
        # V4: zero-penetration conformers receive +1; clashing poses get a
        # negative signed penalty. Pair count is the *acceptance* criterion,
        # identical to the existing best-of-N screening protocol.
        signed_penalty = continuous - 1.0  # [-1, 0]
        reward = ((1. - self.args.clash_lambda) * float(accepted)
                  + self.args.clash_lambda * signed_penalty)
        self.memo[key] = (reward, accepted, dmin)
        return self.memo[key]

    def __call__(self, sid, core_smi, growth_smi):
        try:
            smiles, mol = assemble(core_smi, growth_smi)
        except Exception:
            self.failures['invalid_or_unassembled'] += 1
            return self.args.invalid_reward, dict(valid=0, ro5=0, prop=0, clash=0, accepted=0)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)  # RDKit Crippen logP; not PubChem XLogP!
        hbd, hba = Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)
        ro5 = (int(mw <= 500) + int(logp <= 5) + int(hbd <= 5) + int(hba <= 10)) / 4.
        # Diagonal covariance: MW_std^2 and LogP_std^2. This is a
        # Gaussian target score (diagonal Mahalanobis form).
        d2 = ((mw - self.args.target_mw)/self.args.mw_std)**2 + ((logp - self.args.target_logp)/self.args.logp_std)**2
        prop = math.exp(-0.5*d2)
        try:
            clash, accepted, _ = self.clash_reward(sid, smiles)
        except Exception as exc:
            self.failures[str(exc).split(':', 1)[0]] += 1
            # A molecule with no reliable 3D pose cannot earn a property-only
            # reward by avoiding the spatial term. Treat as failed rollout.
            return self.args.failed_3d_reward, dict(valid=1, ro5=ro5, prop=prop, clash=0., accepted=0)
        # Non-accepted molecules cannot earn the full chemistry/property reward.
        # This is reward shaping, NOT a change to the physical acceptance test.
        gate = 1.0 if accepted else self.args.nonaccepted_property_factor
        total = (self.args.alpha * gate * ro5 + self.args.beta * clash
                 + self.args.gamma * gate * prop)
        return total, dict(valid=1, ro5=ro5, prop=prop, clash=clash, accepted=int(accepted))


def context_from_model(model, core, pocket):
    # Exactly the same encoder, cross contacts and attention used during SFT.
    return model.encode_context(core, pocket)


def rollout(model, ctx, vocab, args):
    """On-policy sampling: log probabilities include sampling temperature."""
    b = ctx.shape[0]
    hidden = ctx.unsqueeze(0).expand(model.gru.num_layers, -1, -1).contiguous()
    token = torch.full((b, 1), 1, device=ctx.device, dtype=torch.long)
    active = torch.ones(b, device=ctx.device, dtype=torch.bool)
    logp_sum = torch.zeros(b, device=ctx.device)
    steps = torch.zeros(b, device=ctx.device)
    ids = [[] for _ in range(b)]
    ended = [False] * b
    for _ in range(args.max_length):
        emb = model.tokens(token)
        out, hidden = model.gru(torch.cat([emb, ctx.unsqueeze(1)], dim=-1), hidden)
        logits = model.out(out[:, -1]) / args.temperature
        # Exclude special tokens PAD / SOS / UNK from generation.
        valid_logits = logits.masked_fill(torch.arange(len(vocab), device=ctx.device)[None, :].eq(0) |
                                           torch.arange(len(vocab), device=ctx.device)[None, :].eq(1) |
                                           torch.arange(len(vocab), device=ctx.device)[None, :].eq(3), -1e9)
        distribution = torch.distributions.Categorical(logits=valid_logits)
        nxt = distribution.sample()
        logp_sum = logp_sum + distribution.log_prob(nxt) * active.float()
        steps = steps + active.float()
        for i, t in enumerate(nxt.tolist()):
            if ended[i]:
                continue
            if t == 2:
                ended[i] = True
            else:
                ids[i].append(t)
        active = active & nxt.ne(2)
        token = nxt.unsqueeze(1)
        if not bool(active.any()):
            break
    strings = [''.join(vocab[t] for t in seq) if ended[i] else '' for i, seq in enumerate(ids)]
    return strings, logp_sum, ended


def evaluate_fixed(model, samples, vocab, rewarder, args, device):
    """Fixed conditions and fixed RNG seeds; never use test split to select weights."""
    model.eval()
    results = []
    val_nll_sum, val_tokens = 0., 0
    # Preserve global RNG streams; same sampling stream on every evaluation.
    cuda_devices = list(range(torch.cuda.device_count())) if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(args.seed + 123456)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(args.seed + 123456)
        with torch.no_grad():
            for start in range(0, len(samples), args.val_batch_size):
                chunk = samples[start:start+args.val_batch_size]
                core, pocket, targets = collate(chunk)
                core, pocket, targets = core.to(device), pocket.to(device), targets.to(device)
                logits = model(core, pocket, targets[:, :-1])
                val_nll_sum += F.cross_entropy(logits.reshape(-1, len(vocab)), targets[:, 1:].reshape(-1),
                                                ignore_index=0, reduction='sum').item()
                val_tokens += int((targets[:, 1:] != 0).sum().item())
                ctx = context_from_model(model, core, pocket)
                for _ in range(args.val_samples_per_condition):
                    growth, _, eos_flags = rollout(model, ctx, vocab, args)
                    for item, smi, eos in zip(chunk, growth, eos_flags):
                        if eos:
                            reward, details = rewarder(str(item.get('sample_id', '')),
                                                       str(item.get('core_smiles', '')), smi)
                        else:
                            reward = args.invalid_reward
                            details = {'valid':0, 'ro5':0, 'prop':0, 'clash':0, 'accepted':0}
                        results.append((reward, details))
    n = len(results)
    ret = {'val_reward': sum(x[0] for x in results)/n,
           'val_valid': sum(x[1]['valid'] for x in results)/n,
           'val_accepted': sum(x[1]['accepted'] for x in results)/n,
           'val_ro5': sum(x[1]['ro5'] for x in results)/n,
           'val_prop': sum(x[1]['prop'] for x in results)/n,
           'val_clash': sum(x[1]['clash'] for x in results)/n,
           'val_nll': val_nll_sum/max(val_tokens,1), 'val_generations': n}
    return ret


def save_checkpoint(path, model, optimizer, step, cfg, vocab, args, baseline, reward_scale):
    torch.save({'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'epoch':cfg.get('epoch'),
                'rl_step':step, 'vocab':vocab, 'config':cfg['config'],
                'rl_config':vars(args), 'reward_baseline':baseline, 'reward_scale':reward_scale}, path)


def write_records(path, records):
    if not records: return
    with path.open('w', encoding='utf-8', newline='') as f:
        fields = list(records[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('data/processed_20000'))
    ap.add_argument('--checkpoint', type=Path, default=Path('runs/final_sft/best.pt'))
    ap.add_argument('--triplets', type=Path, default=Path('data/output_20000/triplets_split_molecule_id.csv'))
    ap.add_argument('--root', type=Path, default=Path('data/output_20000'))
    ap.add_argument('--out', type=Path, default=Path('runs/crossdock_full_45806/rl_v5'))
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--val-random-seed-offset', type=int, default=2026,
                    help='Fixed random subsample from the full validation split')
    ap.add_argument('--batch-size', type=int, default=2, help='Distinct training conditions per step')
    ap.add_argument('--group-size', type=int, default=4, help='Independent on-policy rollouts per condition (>=2)')
    ap.add_argument('--max-length', type=int, default=120)
    ap.add_argument('--conformers', type=int, default=4, help='Training conformer budget (increase to 8 for fidelity)')
    ap.add_argument('--val-conformers', type=int, default=8, help='Independent validation conformer budget')
    ap.add_argument('--clash-lambda', type=float, default=0.5, help='V4 signed penetration penalty weight; (1-weight) for accepted bonus')
    ap.add_argument('--nonaccepted-property-factor', type=float, default=0.25, help='Discount for RO5/property on geometrically clashing molecules')
    ap.add_argument('--max-iters', type=int, default=120)
    ap.add_argument('--val-max-iters', type=int, default=200, help='Use the verified final screening optimization budget')
    ap.add_argument('--max-core-rmsd', type=float, default=0.2)
    ap.add_argument('--threshold', type=float, default=2.5)
    ap.add_argument('--clash-scale', type=float, default=2.0)
    ap.add_argument('--target-mw', type=float, default=280.)
    ap.add_argument('--target-logp', type=float, default=0.)
    ap.add_argument('--mw-std', type=float, default=60.)
    ap.add_argument('--logp-std', type=float, default=1.5)
    ap.add_argument('--alpha', type=float, default=1.)
    ap.add_argument('--beta', type=float, default=2.)
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--invalid-reward', type=float, default=-1.)
    ap.add_argument('--failed-3d-reward', type=float, default=-0.5)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--lr', type=float, default=3e-6)
    ap.add_argument('--ce-weight', type=float, default=0.2, help='teacher-forced supervision anchor')
    ap.add_argument('--ema', type=float, default=0.9, help='advantage moving baseline smoothing')
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--save-every', type=int, default=20)
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--val-conditions', type=int, default=100)
    ap.add_argument('--val-batch-size', type=int, default=8)
    ap.add_argument('--val-samples-per-condition', type=int, default=1)
    ap.add_argument('--patience', type=int, default=4, help='validation events without improvement')
    ap.add_argument('--min-delta', type=float, default=1e-6, help='Continuous reward tie-break minimum improvement')
    ap.add_argument('--kl-weight', type=float, default=0.05, help='KL(reference SFT || policy) on teacher-forced training tokens')
    ap.add_argument('--adv-clip', type=float, default=3.0)
    ap.add_argument('--advantage-mode', choices=['loo', 'ema'], default='loo',
                    help='Same-condition group LOO baseline (recommended), or EMA ablation')
    ap.add_argument('--max-val-nll-rise', type=float, default=0.4, help='reject checkpoint if NLL worsens this much vs reference SFT')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    if (args.steps < 1 or args.batch_size < 1 or args.val_conditions < 1
        or args.val_samples_per_condition < 1 or args.val_batch_size < 1
        or args.eval_every < 1 or args.save_every < 1
        or args.conformers < 1 or args.val_conformers < 1 or args.group_size < 2
        or not (0 <= args.clash_lambda <= 1) or args.max_length < 1
        or args.temperature <= 0 or args.mw_std <= 0 or args.logp_std <= 0
        or args.patience < 1 or not (0 < args.ema < 1) or args.adv_clip <= 0
        or not (0 <= args.nonaccepted_property_factor <= 1)
        or min(args.alpha, args.beta, args.gamma) < 0):
        ap.error('steps, batch-size, conformers, max-length, temperature, property std must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'last.pt').exists() or (args.out / 'history.csv').exists():
        ap.error(f'Output {args.out} already contains a prior RL run; use a fresh --out directory')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA unavailable')
    vocab = json.loads((args.data/'vocab.json').read_text(encoding='utf-8'))['vocab']
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if ckpt['vocab'] != vocab or vocab[:4] != ['<PAD>', '<SOS>', '<EOS>', '<UNK>']:
        raise ValueError('checkpoint/dataset vocabulary mismatch')
    cfg = ckpt.get('config', {})
    hidden, k = int(cfg.get('hidden', 128)), int(cfg.get('k', 6))
    model = CorePocketFinalGRU(len(vocab), hidden=hidden, k=k,
                               cross_radius=float(cfg.get('cross_radius', 4.5))).to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.gru.flatten_parameters()
    ref_model = copy.deepcopy(model).eval()
    ref_model.gru.flatten_parameters()
    for p_ref in ref_model.parameters():
        p_ref.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    metadata = read_metadata(args.triplets)
    # Separate evaluators avoid a cached 2-conformer score being reused in 8-conformer validation.
    # Both share all other reward parameters, and both use stable deterministic seeds.
    train_rewarder = RewardEvaluator(metadata, args.root, args)
    val_args = copy.copy(args)
    val_args.conformers = args.val_conformers
    val_args.max_iters = args.val_max_iters
    val_rewarder = RewardEvaluator(metadata, args.root, val_args)
    val_ds = ShardDataset(args.data, 'val', shuffle=False, seed=args.seed)
    # Reproducible selection across the entire validation split rather than
    # always using the first manifest shard. Reservoir sampling uses O(K) memory.
    validation = []
    rng_val = random.Random(args.seed + args.val_random_seed_offset)
    n_seen = 0
    for val_sample in val_ds:
        n_seen += 1
        if len(validation) < args.val_conditions:
            validation.append(val_sample)
        else:
            idx = rng_val.randrange(n_seen)
            if idx < args.val_conditions:
                validation[idx] = val_sample
    if not validation:
        raise RuntimeError('Empty validation split')
    print(f'Validation subsample: {len(validation)}/{n_seen} '
          f'(seed={args.seed + args.val_random_seed_offset})', flush=True)
    (args.out / 'validation_sample_ids.json').write_text(
        json.dumps([str(x.get('sample_id', '')) for x in validation], indent=2),
        encoding='utf-8')
    # Check all chosen ids can map back to triplets before expensive work.
    missing = [str(x.get('sample_id')) for x in validation if str(x.get('sample_id')) not in metadata]
    if missing: raise ValueError(f'Validation triplet_id mapping missing, examples: {missing[:3]}')
    ds = ShardDataset(args.data, 'train', shuffle=True, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, collate_fn=lambda batch: batch,
                        num_workers=0, pin_memory=False)
    iterator = iter(loader)
    baseline = None
    reward_var = 1.0
    records = []
    val_records = []
    best_score = -math.inf
    best_val_nll = math.inf
    no_improve = 0
    ref_val = evaluate_fixed(ref_model, validation, vocab, val_rewarder, args, device)
    ref_val_nll = ref_val['val_nll']
    print('Reference SFT validation:', json.dumps(ref_val), flush=True)
    best_score = ref_val['val_reward']
    best_accepted = ref_val['val_accepted']  # primary checkpoint selection metric
    torch.save({'model':ref_model.state_dict(),'epoch':ckpt.get('epoch'),'vocab':vocab,
                'config':cfg,'rl_step':0}, args.out/'best.pt')
    val_records.append({'step':0,**ref_val,'eligible':1,'selected_best':1})
    write_records(args.out/'validation.csv',val_records)
    print(f'RL started: supervised epoch={ckpt.get("epoch")}; train={ds.count}, vocab={len(vocab)}, device={device}', flush=True)
    print(f'V5 group-conditioned policy gradient (conditions={args.batch_size}, rollouts per condition={args.group_size}); reward: {args.alpha}*gated_RO5 + {args.beta}*signed_clash + {args.gamma}*gated_property; nonaccepted_factor={args.nonaccepted_property_factor}; train_conformers={args.conformers}; val_conformers={args.val_conformers}', flush=True)
    for step in range(1, args.steps + 1):
        try:
            samples = next(iterator)
        except StopIteration:
            ds.epoch += 1
            iterator = iter(loader)
            samples = next(iterator)
        core, pocket, targets = collate(samples)
        core, pocket, targets = core.to(device), pocket.to(device), targets.to(device)
        model.train()
        ctx = context_from_model(model, core, pocket)
        # Reuse each expensive 3D pocket encoding across K independent rollouts.
        k = args.group_size
        group_ctx = ctx.repeat_interleave(k, dim=0)
        generations, logprobs, completed = rollout(model, group_ctx, vocab, args)
        scores, parts = [], []
        for sample, growth, eos in zip((s for s in samples for _ in range(k)), generations, completed):
            if not eos:
                score, detail = args.invalid_reward, {'valid': 0, 'ro5': 0., 'prop': 0., 'clash': 0., 'accepted': 0}
                train_rewarder.failures['no_eos'] += 1
            else:
                score, detail = train_rewarder(str(sample.get('sample_id', '')), str(sample.get('core_smiles', '')), growth)
            scores.append(score); parts.append(detail)
        rewards = torch.tensor(scores, dtype=torch.float32, device=device)
        current_mean = float(rewards.mean().item())
        if baseline is None:
            baseline = current_mean
        # Group-LOO: compare ONLY sidechains generated under the same condition.
        # This avoids ranking outputs from unrelated pockets against one another.
        groups = rewards.reshape(len(samples), k)
        group_loo = (groups - (groups.sum(dim=1, keepdim=True) - groups) / (k - 1)).reshape(-1)
        if args.advantage_mode == 'loo':
            adv = group_loo
        else:
            adv = rewards - baseline
        reward_var = (args.ema * reward_var
                      + (1 - args.ema) * float(adv.var(unbiased=False).item()))
        advantage = (adv / max(math.sqrt(reward_var), 0.5)).clamp(-args.adv_clip, args.adv_clip)
        baseline = args.ema * baseline + (1 - args.ema) * current_mean
        policy_loss = -(advantage.detach() * logprobs).mean()
        group_reward_std = float(groups.std(dim=1, unbiased=False).mean().item())
        group_accept_diverse = float(((torch.tensor([x['accepted'] for x in parts], device=device).reshape(-1, k).sum(1) > 0) &
                                      (torch.tensor([x['accepted'] for x in parts], device=device).reshape(-1, k).sum(1) < k)).float().mean().item())
        # Cross-entropy anchor helps prevent collapse and catastrophic forgetting.
        supervised = model(core, pocket, targets[:, :-1])
        ce_loss = F.cross_entropy(supervised.reshape(-1, len(vocab)), targets[:, 1:].reshape(-1), ignore_index=0)
        with torch.no_grad():
            ref_logits = ref_model(core, pocket, targets[:, :-1])
            ref_probs = F.softmax(ref_logits, dim=-1)
        kl_token = F.kl_div(F.log_softmax(supervised, dim=-1), ref_probs, reduction='none').sum(-1)
        tok_mask = targets[:, 1:].ne(0)
        kl_loss = (kl_token * tok_mask).sum() / tok_mask.sum().clamp_min(1)
        loss = policy_loss + args.ce_weight * ce_loss + args.kl_weight * kl_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        record = dict(step=step, reward=round(current_mean, 5), valid=round(sum(x['valid'] for x in parts)/len(parts), 4),
                      ro5=round(sum(x['ro5'] for x in parts)/len(parts), 4), prop=round(sum(x['prop'] for x in parts)/len(parts), 4),
                      clash=round(sum(x['clash'] for x in parts)/len(parts), 4),
                      accepted=round(sum(x['accepted'] for x in parts)/len(parts), 4),
                      group_reward_std=round(group_reward_std, 5), group_accept_diverse=round(group_accept_diverse, 4),
                      adv_std=round(float(adv.std(unbiased=False).item()), 5),
                      pg_loss=round(float(policy_loss.detach()), 5), ce_loss=round(float(ce_loss.detach()), 5), kl_loss=round(float(kl_loss.detach()), 5))
        records.append(record)
        if step == 1 or step % args.log_every == 0:
            print('Step', step, json.dumps(record, ensure_ascii=False), 'failure_counts', dict(train_rewarder.failures), flush=True)
        checkpoint_cfg = {'epoch':ckpt.get('epoch'), 'config':{**cfg, 'data':str(args.data)}}
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.out/f'step_{step:04d}.pt', model, opt, step, checkpoint_cfg, vocab, args, baseline, reward_var)
            save_checkpoint(args.out/'last.pt', model, opt, step, checkpoint_cfg, vocab, args, baseline, reward_var)
            write_records(args.out/'history.csv',records)
            (args.out/'reward_failures.json').write_text(json.dumps(train_rewarder.failures, indent=2), encoding='utf-8')
        if step % args.eval_every == 0 or step == args.steps:
            stats = evaluate_fixed(model, validation, vocab, val_rewarder, args, device)
            eligible = (math.isfinite(stats['val_nll']) and
                        math.isfinite(stats['val_reward']) and
                        stats['val_nll'] <= ref_val_nll + args.max_val_nll_rise)
            # Lexicographic selection: higher 8-conformer acceptance first,
            # then higher soft reward on a tie; require NLL guard.
            improved = eligible and (
                stats['val_accepted'] > best_accepted + 1e-12 or
                (abs(stats['val_accepted'] - best_accepted) <= 1e-12 and
                 stats['val_reward'] > best_score + args.min_delta)
            )
            if improved:
                best_accepted = stats['val_accepted']
                best_score = stats['val_reward']
                best_val_nll = stats['val_nll']
                no_improve = 0
                save_checkpoint(args.out/'best.pt',model,opt,step,checkpoint_cfg,vocab,args,baseline,reward_var)
            else:
                no_improve += 1
            val_records.append({'step':step,**stats,'eligible':int(eligible),'selected_best':int(improved)})
            write_records(args.out/'validation.csv', val_records)
            print(f'Validation step={step}: {json.dumps(stats)} eligible={eligible} best_accepted={best_accepted:.4f} best_reward={best_score:.4f} patience={no_improve}/{args.patience}', flush=True)
            model.train()
            if no_improve >= args.patience:
                print('Early stopping on fixed validation conditions.', flush=True)
                break

    print('Saved:', args.out/'last.pt', 'best:', args.out/'best.pt', flush=True)
    print(f'Selection uses {args.val_conformers}-conformer validation accepted rate first, reward second (NLL guard).', flush=True)
    print('Use run_generation_final.py with --checkpoint path and same --data; evaluate independently.', flush=True)


if __name__ == '__main__':
    main()
