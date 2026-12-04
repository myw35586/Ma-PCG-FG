import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS, Descriptors

FIELDS = [
    'triplet_id','molecule_id','target_id','pocket_id','core_id','source','source_pose',
    'rmsd','score','full_smiles','core_smiles','growth_smiles','core_atom_indices',
    'attachment_core_indices','attachment_full_indices','growth_atom_indices',
    'ligand_sdf','core_sdf','pocket_pdb','receptor_pdb','mw','heavy_atoms',
    'num_core_atoms','num_growth_atoms','reconstruction_status'
]

def digest(value, length=16):
    return hashlib.sha256(str(value).encode('utf-8')).hexdigest()[:length]

def locate(root, ref):
    p = Path(ref)
    if p.is_file():
        return p
    for candidate in (root / p, root / 'CrossDocked2020' / p):
        if candidate.is_file():
            return candidate
    return None

def min_rows(root):
    for sdf in sorted(root.rglob('*_lig_tt_min.sdf.gz')):
        prefix = sdf.name.split('_rec_', 1)[0]
        rec = sdf.parent / (prefix + '_rec.pdb')
        if rec.is_file():
            yield rec, sdf, 0, None, ''

def type_rows(path, root, rmsd_max):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            lhs, _, rhs = line.partition('#')
            parts = lhs.split()
            if len(parts) < 5:
                continue
            try:
                label, rmsd = int(float(parts[0])), float(parts[2])
            except ValueError:
                continue
            if label != 1 or not math.isfinite(rmsd) or rmsd > rmsd_max:
                continue
            rec = locate(root, parts[3])
            lig_ref = parts[4]
            match = re.match(r'^(.*)_(\d+)\.gninatypes$', lig_ref)
            if match:
                lig_ref, pose = match.group(1) + '.sdf.gz', int(match.group(2))
            elif lig_ref.endswith(('.sdf', '.sdf.gz')):
                pose = 0
            else:
                continue
            sdf = locate(root, lig_ref)
            if rec and sdf:
                yield rec, sdf, pose, rmsd, rhs.strip()

def load_pose(path, index):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rb') as f:
        supplier = Chem.ForwardSDMolSupplier(f, removeHs=False, sanitize=True)
        for i, mol in enumerate(supplier):
            if i == index:
                return mol
    return None

@lru_cache(maxsize=128)
def protein_atoms(path):
    coords, lines = [], []
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines(True):
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        if len(line) < 54 or line[16:17] not in (' ', 'A') or line[17:20].strip() in ('HOH', 'WAT'):
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else ''
        if not element:
            element = re.sub(r'^\d+', '', line[12:16].strip())[:1].upper()
        if element in ('H','D'):
            continue
        try:
            xyz = [float(line[j:j+8]) for j in (30,38,46)]
        except ValueError:
            continue
        if np.isfinite(xyz).all():
            lines.append(line)
            coords.append(xyz)
    return np.asarray(coords, dtype=np.float64).reshape(-1,3), lines

def sdf_write(mol, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Python handles Unicode Windows paths; RDKit writer sometimes does not.
    dest.write_text(Chem.MolToMolBlock(mol) + '\n$$$$\n', encoding='utf-8')

def _fragment_original_indices(fragment):
    return [a.GetAtomMapNum()-1 for a in fragment.GetAtoms() if a.GetAtomicNum() != 0]

def canonical(mol):
    # Remove temporary atom maps before comparing, without stripping stereochemistry.
    m = Chem.Mol(mol)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)

def validate_reassembly(core_smiles, growth_smiles, parent_smiles):
    """Real test uses separately serialized fragments, exactly as model will receive."""
    a, b = Chem.MolFromSmiles(core_smiles), Chem.MolFromSmiles(growth_smiles)
    if a is None or b is None:
        return False, 'invalid fragment smiles'
    da = [x for x in a.GetAtoms() if x.GetAtomicNum() == 0]
    db = [x for x in b.GetAtoms() if x.GetAtomicNum() == 0]
    if len(da) != 1 or len(db) != 1 or da[0].GetAtomMapNum() != 1 or db[0].GetAtomMapNum() != 1:
        return False, 'dummy count / map mismatch'
    try:
        recombined = Chem.molzip(a, b)
        if recombined is None:
            return False, 'molzip returned None'
        result = canonical(recombined)
        if result == parent_smiles:
            return True, 'PASS'
        ref = Chem.MolFromSmiles(parent_smiles)
        graph_a = Chem.MolToSmiles(recombined, isomericSmiles=False)
        graph_b = Chem.MolToSmiles(ref, isomericSmiles=False)
        return False, 'stereo mismatch' if graph_a == graph_b else 'topology mismatch'
    except Exception as exc:
        return False, f'molzip error: {exc}'

def grow_candidates(mol, min_core, min_growth, max_core_fraction, max_candidates, stats):
    n = mol.GetNumHeavyAtoms()
    brics = {tuple(sorted(pair)) for pair, _ in BRICS.FindBRICSBonds(mol)}
    bonds = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a,b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if mol.GetAtomWithIdx(a).GetAtomicNum() <= 1 or mol.GetAtomWithIdx(b).GetAtomicNum() <= 1:
            continue
        bonds.append((0 if tuple(sorted((a,b))) in brics else 1, bond.GetIdx(), a,b))
    bonds.sort()
    full_smi = canonical(mol)
    out = []
    for priority, bidx, ai, bi in bonds:
        try:
            cut = Chem.FragmentOnBonds(mol, [bidx], addDummies=True, dummyLabels=[(1,1)])
            frags = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=True)
            if len(frags) != 2:
                continue
            choices = []
            for part in frags:
                orig = _fragment_original_indices(part)
                if not orig:
                    break
                choices.append((part, orig, part.GetRingInfo().NumRings()))
            if len(choices) != 2:
                continue
            choices.sort(key=lambda x:(x[2]>0,len(x[1]),-min(x[1])),reverse=True)
            core, core_idx, _ = choices[0]
            growth, growth_idx, _ = choices[1]
            if len(core_idx) < min_core or len(growth_idx) < min_growth or len(core_idx)/n > max_core_fraction:
                continue
            core_attach = ai if ai in core_idx else bi
            growth_attach = bi if core_attach == ai else ai
            core, growth = Chem.Mol(core), Chem.Mol(growth)
            for frag in (core, growth):
                for atom in frag.GetAtoms():
                    if atom.GetAtomicNum() == 0:
                        atom.SetAtomMapNum(1)
                        atom.SetIsotope(0)
                    else:
                        atom.SetAtomMapNum(0)
            Chem.SanitizeMol(core)
            Chem.SanitizeMol(growth)
            csmi = Chem.MolToSmiles(core, isomericSmiles=True)
            gsmi = Chem.MolToSmiles(growth, isomericSmiles=True)
            ok, reason = validate_reassembly(csmi, gsmi, full_smi)
            if not ok:
                stats['reassembly_rejected'] += 1
                stats['reassembly_' + reason] += 1
                continue
            out.append((priority,csmi,gsmi,core,sorted(core_idx),sorted(growth_idx),core_attach,growth_attach))
            if len(out) >= max_candidates:
                break
        except Exception:
            stats['candidate_errors'] += 1
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--mode', choices=('min','types'),default='min')
    ap.add_argument('--types-file',type=Path)
    ap.add_argument('--rmsd-max',type=float,default=2.0)
    ap.add_argument('--min-core',type=int,default=6)
    ap.add_argument('--min-growth',type=int,default=2)
    ap.add_argument('--max-core-fraction',type=float,default=.85)
    ap.add_argument('--max-candidates',type=int,default=3)
    ap.add_argument('--pocket-radius',type=float,default=10.0)
    ap.add_argument('--min-pocket-atoms',type=int,default=10)
    ap.add_argument('--max-records',type=int,default=0)
    args=ap.parse_args()
    if args.mode=='types' and not args.types_file:
        ap.error('--types-file required for types mode')
    for folder in ('ligands','cores','pockets'):
        (args.out/folder).mkdir(parents=True,exist_ok=True)
    rows=type_rows(args.types_file,args.root,args.rmsd_max) if args.mode=='types' else min_rows(args.root)
    seen=set()
    stats=Counter()
    with (args.out/'triplets.csv').open('w',encoding='utf-8-sig',newline='') as fw, \
         (args.out/'failures.tsv').open('w',encoding='utf-8-sig',newline='') as ferr:
        writer=csv.DictWriter(fw,fieldnames=FIELDS)
        writer.writeheader()
        ferr.write('source\tpose\treason\n')
        for rec,sdf,poseidx,rmsd,score in rows:
            if args.max_records and stats['input']>=args.max_records:
                break
            stats['input']+=1
            try:
                ligand=load_pose(sdf,poseidx)
                if ligand is None or not ligand.GetNumConformers():
                    raise ValueError('invalid pose / missing 3D conformer')
                ligand=Chem.RemoveHs(ligand)
                if len(Chem.GetMolFrags(ligand))!=1:
                    raise ValueError('disconnected ligand')
                coords=np.asarray(ligand.GetConformer().GetPositions(),dtype=np.float64)
                if not np.isfinite(coords).all():
                    raise ValueError('nonfinite ligand coordinates')
                for atom in ligand.GetAtoms():
                    atom.SetAtomMapNum(atom.GetIdx()+1)
                candidates=grow_candidates(ligand,args.min_core,args.min_growth,args.max_core_fraction,args.max_candidates,stats)
                if not candidates:
                    raise ValueError('no stereo-valid eligible growth core')
                for atom in ligand.GetAtoms():
                    atom.SetAtomMapNum(0)
                full_smi=canonical(ligand)
                protein_pos, protein_lines=protein_atoms(str(rec))
                if not len(protein_pos):
                    raise ValueError('empty receptor')
                keep=np.any(((protein_pos[:,None,:]-coords[None,:,:])**2).sum(axis=2)<=args.pocket_radius**2,axis=1)
                if keep.sum()<args.min_pocket_atoms:
                    raise ValueError('empty/small pocket')
                target=str(rec.relative_to(args.root)) if rec.is_relative_to(args.root) else str(rec)
                target_id=digest(target)
                mol_id=digest(full_smi)
                pocket_id=digest(target+'|'+mol_id)
                pocket_dest=args.out/'pockets'/(pocket_id+'.pdb')
                ligand_dest=args.out/'ligands'/(pocket_id+'.sdf')
                emitted=False
                for _,csmi,gsmi,core,core_idx,growth_idx,att_c,att_g in candidates:
                    key=(target_id,full_smi,csmi,tuple(core_idx))
                    if key in seen:
                        stats['duplicates']+=1
                        continue
                    core_id=digest(csmi)
                    triplet_id=digest('|'.join(map(str,key)))
                    core_dest=args.out/'cores'/(triplet_id+'.sdf')
                    if not emitted:
                        pocket_dest.write_text(''.join(line for line,yes in zip(protein_lines,keep) if yes)+'END\n',encoding='utf-8')
                        sdf_write(ligand,ligand_dest)
                        emitted=True
                    sdf_write(core,core_dest)
                    writer.writerow(dict(
                        triplet_id=triplet_id,molecule_id=mol_id,target_id=target_id,pocket_id=pocket_id,
                        core_id=core_id,source=args.mode,source_pose=str(sdf)+'#'+str(poseidx),
                        rmsd='' if rmsd is None else rmsd,score=score,full_smiles=full_smi,
                        core_smiles=csmi,growth_smiles=gsmi,core_atom_indices=json.dumps(core_idx),
                        attachment_core_indices=json.dumps([att_c]),
                        attachment_full_indices=json.dumps([att_c,att_g]),
                        growth_atom_indices=json.dumps(growth_idx),
                        ligand_sdf=str(ligand_dest.relative_to(args.out)),
                        core_sdf=str(core_dest.relative_to(args.out)),
                        pocket_pdb=str(pocket_dest.relative_to(args.out)),receptor_pdb=str(rec),
                        mw=round(Descriptors.MolWt(ligand),3),heavy_atoms=ligand.GetNumHeavyAtoms(),
                        num_core_atoms=len(core_idx),num_growth_atoms=len(growth_idx),
                        reconstruction_status='PASS'))
                    seen.add(key)
                    stats['triplets']+=1
                if emitted:
                    stats['usable_pairs']+=1
            except Exception as exc:
                stats['failed']+=1
                ferr.write(f'{sdf}\t{poseidx}\t{type(exc).__name__}: {str(exc).replace(chr(10)," ")}\n')
            if stats['input']%100==0:
                print(f'Scanned {stats["input"]}, triplets {stats["triplets"]}, failed {stats["failed"]}',flush=True)
    (args.out/'stats.json').write_text(json.dumps(dict(stats),indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(stats),indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
