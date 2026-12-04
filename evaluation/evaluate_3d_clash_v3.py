#!/usr/bin/env python3
"""Evaluate generated molecules in their original CrossDocked pocket frame.

For each generated full SMILES, locate its triplet by sample_id == triplet_id,
constrained-embed using the original core SDF as 3D template, fix the core
atoms, minimize only the remaining molecule with MMFF, and measure distances
between newly grown heavy atoms and pocket heavy atoms.

This is a fast, approximate steric screening, NOT protein-ligand docking.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from scipy.spatial import cKDTree


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def get_file(base, path):
    p = Path(str(path).strip().replace('\\', '/'))
    return p if p.is_absolute() else base / p


def read_molecule(path):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None or not mol.GetNumConformers():
        raise ValueError('invalid_core_sdf')
    return mol


def strip_core_dummy(core):
    template = Chem.Mol(core)
    for atom in template.GetAtoms():
        atom.SetAtomMapNum(0)
    dummy = Chem.MolFromSmarts('[#0]')
    template = Chem.DeleteSubstructs(template, dummy)
    template = Chem.RemoveHs(template)
    Chem.SanitizeMol(template)
    if template.GetNumAtoms() == 0 or not template.GetNumConformers():
        raise ValueError('empty_core_template')
    return template


def pocket_atoms(path):
    xyz, elements = [], []
    with path.open('r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.startswith(('ATOM  ', 'HETATM')):
                continue
            if line[16:17] not in (' ', 'A'):
                continue
            element = line[76:78].strip().upper()
            if not element:
                name = line[12:16].strip()
                element = ''.join(c for c in name if c.isalpha())[:1].upper()
            if element in ('H', 'D'):
                continue
            try:
                coord = [float(line[i:i + 8]) for i in (30, 38, 46)]
            except ValueError:
                continue
            if np.isfinite(coord).all():
                xyz.append(coord)
                elements.append(element)
    if not xyz:
        raise ValueError('empty_pocket')
    return np.asarray(xyz, dtype=float), elements


def make_pose(smiles, template, seed, max_iters):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('invalid_generated_smiles')
    # The core dummy was removed, so the intact core must be a substructure.
    match = mol.GetSubstructMatch(template, useChirality=True)
    if len(match) != template.GetNumAtoms():
        raise ValueError('core_not_found_in_product')
    heavy_growth = [a.GetIdx() for a in mol.GetAtoms()
                    if a.GetAtomicNum() > 1 and a.GetIdx() not in set(match)]
    if not heavy_growth:
        raise ValueError('no_growth_heavy_atoms')

    mol_h = Chem.AddHs(mol)
    # ConstrainedEmbed maps the template onto the product and aligns to it.
    embedded = AllChem.ConstrainedEmbed(mol_h, template, randomseed=seed,
                                        useTethers=True)
    conf = embedded.GetConformer()
    template_conf = template.GetConformer()
    # Lock the core at EXACT original coordinates, then optimize the growth.
    for core_id, prod_id in enumerate(match):
        conf.SetAtomPosition(prod_id, template_conf.GetAtomPosition(core_id))
    if AllChem.MMFFHasAllMoleculeParams(embedded):
        props = AllChem.MMFFGetMoleculeProperties(embedded)
        ff = AllChem.MMFFGetMoleculeForceField(embedded, props, ignoreInterfragInteractions=False)
    else:
        ff = AllChem.UFFGetMoleculeForceField(embedded)
    if ff is None:
        raise ValueError('no_force_field')
    for prod_id in match:
        ff.AddFixedPoint(prod_id)
    ff.Initialize()
    ff.Minimize(maxIts=max_iters)
    # FF coordinates live in embedded's conformer following Minimize.
    conf = embedded.GetConformer()
    core_rmsd = math.sqrt(sum(
        (np.asarray(conf.GetAtomPosition(pi)) -
         np.asarray(template_conf.GetAtomPosition(ci))) @
        (np.asarray(conf.GetAtomPosition(pi)) -
         np.asarray(template_conf.GetAtomPosition(ci)))
        for ci, pi in enumerate(match)) / len(match))
    growth_xyz = np.asarray([list(conf.GetAtomPosition(i)) for i in heavy_growth])
    return embedded, growth_xyz, core_rmsd


def check_one(row, metadata, args, pocket_cache, template_cache):
    sid = row.get('sample_id', '').strip()
    info = metadata.get(sid)
    if info is None:
        raise ValueError('sample_id_missing_in_triplets')
    smiles = row.get('generated_molecule', '').strip()
    if not smiles:
        raise ValueError('no_generated_molecule')
    core_path = get_file(args.root, info['core_sdf'])
    pocket_path = get_file(args.root, info['pocket_pdb'])
    if not core_path.is_file() or not pocket_path.is_file():
        raise ValueError('core_or_pocket_file_missing')
    ck, pk = str(core_path), str(pocket_path)
    if ck not in template_cache:
        template_cache[ck] = strip_core_dummy(read_molecule(core_path))
    if pk not in pocket_cache:
        pocket_cache[pk] = pocket_atoms(pocket_path)[0]
    template = template_cache[ck]
    xyz_pocket = pocket_cache[pk]
    tree = cKDTree(xyz_pocket)
    poses = []
    errors = []
    for j in range(args.conformers):
        try:
            seed = 10007 + int(args.seed) + int(row['_index']) * 127 + j
            mol, gxyz, rmsd = make_pose(smiles, template, seed, args.max_iters)
            distances, nearest = tree.query(gxyz, k=1)
            # Count ALL atom pairs below threshold, not just nearest neighbors.
            clashes = tree.query_ball_point(gxyz, r=args.threshold)
            pairs = sum(len(item) for item in clashes)
            # Report one heavy-atom pair minimum distance.
            dmin = float(np.min(distances))
            # Ranking: first prefer zero-clash conformers, then fewer pairs;
            # ties break by larger minimum distance.
            poses.append((pairs, dmin, rmsd, mol))
        except Exception as exc:
            errors.append(type(exc).__name__ + ': ' + str(exc)[:100])
    if not poses:
        raise ValueError('all_conformers_failed: ' + (errors[0] if errors else 'unknown'))
    eligible_poses = [
        pose for pose in poses
        if pose[2] <= args.max_core_rmsd
    ]

    if eligible_poses:
        eligible_poses.sort(key=lambda t: (t[0], -t[1], t[2]))
        best = eligible_poses[0]
        accepted = best[0] == 0
    else:
        # Preserve a diagnostic pose when all conformers fail RMSD.
        poses.sort(key=lambda t: (t[0], -t[1], t[2]))
        best = poses[0]
        accepted = False
    if args.save_sdf and accepted:
        out_sdf = args.out / 'accepted_sdf' / f"{sid}_{int(row['_index']):06d}.sdf"
        out_sdf.parent.mkdir(parents=True, exist_ok=True)
        m = Chem.RemoveHs(best[3])
        m.SetProp('_Name', f'{sid}_{row["_index"]}')
        writer = Chem.SDWriter(str(out_sdf))
        writer.write(m)
        writer.close()
    return {
        'status': 'ok', 'min_distance_A': round(best[1], 4),
        'clash_pairs_below_threshold': best[0],
        'clash_free': int(best[0] == 0),
        'core_rmsd_A': round(best[2], 5),
        'accepted': int(accepted), 'successful_conformers': len(poses),
        'attempted_conformers': args.conformers, 'error': ''
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--generated', type=Path, required=True, help='run_generation.py generated_molecules.csv')
    ap.add_argument('--triplets', type=Path, required=True, help='output_20000/triplets_split_molecule_id.csv')
    ap.add_argument('--root', type=Path, required=True, help='output_20000 directory for core/pocket paths')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--conformers', type=int, default=8)
    ap.add_argument('--threshold', type=float, default=2.5)
    ap.add_argument('--max-core-rmsd', type=float, default=0.2)
    ap.add_argument('--max-iters', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--limit', type=int, default=0, help='0 = all rows')
    ap.add_argument('--save-sdf', action='store_true')
    args = ap.parse_args()
    if args.conformers < 1 or args.threshold <= 0 or args.limit < 0:
        ap.error('invalid conformers, threshold, or limit')
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {r['triplet_id'].strip(): r for r in read_csv(args.triplets)}
    generated = read_csv(args.generated)
    if args.limit:
        generated = generated[:args.limit]
    required = {'sample_id', 'generated_molecule'}
    if not generated or not required.issubset(generated[0]):
        ap.error(f'generated CSV must contain {sorted(required)}')
    output = []
    reasons = Counter()
    pocket_cache, template_cache = {}, {}
    for i, row in enumerate(generated):
        base = dict(row)
        base['_index'] = str(i)
        try:
            result = check_one(base, metadata, args, pocket_cache, template_cache)
        except Exception as exc:
            error = str(exc)
            reason = error.split(':', 1)[0]
            reasons[reason] += 1
            result = {'status': 'failed', 'min_distance_A': '',
                      'clash_pairs_below_threshold': '', 'clash_free': '',
                      'core_rmsd_A': '', 'accepted': 0,
                      'successful_conformers': 0, 'attempted_conformers': args.conformers,
                      'error': error}
        base.pop('_index')
        output.append({**base, **result})
        if (i + 1) % 20 == 0:
            print(f'Processed {i+1}/{len(generated)}', flush=True)
    fields = list(output[0]) if output else []
    with (args.out / 'clash_results.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    ok = [r for r in output if r['status'] == 'ok']
    metrics = {
        'total_generations': len(output),
        'chemically_valid_inputs': sum(bool(r.get('generated_molecule')) for r in output),
        'evaluated_3d': len(ok),
        '3d_evaluation_rate_all': len(ok)/len(output) if output else 0,
        'clash_free_best_of_n': sum(r['clash_free'] for r in ok)/len(ok) if ok else None,
        'clash_free_rate_all': sum(r['clash_free'] for r in ok)/len(output) if output else None,
        'accepted_core_fixed_and_clash_free': sum(r['accepted'] for r in ok),
        'min_distance_mean_A': (round(float(np.mean([r['min_distance_A'] for r in ok])), 4) if ok else None),
        'threshold_A': args.threshold, 'conformers_per_molecule': args.conformers,
        'failure_reasons': dict(reasons),
        'notes': ('Screening by constrained core placement and best-of-N growth conformers; '
                  'fixed-core intramolecular minimization does not include protein interactions. '
                  'Not docking, not a binding score, and best-of-N clash rate depends on conformer count.')
    }
    (args.out / 'clash_metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print('Saved:', args.out.resolve())


if __name__ == '__main__':
    main()
