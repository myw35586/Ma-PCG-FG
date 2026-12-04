import argparse
import csv
from collections import Counter
from pathlib import Path
from build_triplets import validate_reassembly

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True,type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    report=args.out or args.csv.with_name('reconstruction_report.csv')
    counts=Counter()
    with args.csv.open(encoding='utf-8-sig',newline='') as f, report.open('w',encoding='utf-8-sig',newline='') as dest:
        rd=csv.DictReader(f)
        w=csv.DictWriter(dest,fieldnames=['triplet_id','status','reason'])
        w.writeheader()
        for row in rd:
            try:
                ok,reason=validate_reassembly(row['core_smiles'],row['growth_smiles'],row['full_smiles'])
                status='PASS' if ok else 'MISMATCH'
            except Exception as exc:
                status, reason='ERROR',str(exc)
            counts[status]+=1
            w.writerow(dict(triplet_id=row.get('triplet_id',''),status=status,reason=reason))
    print('Total:',sum(counts.values()),'|',dict(counts))
    print('Report:',report)
if __name__=='__main__':
    main()
