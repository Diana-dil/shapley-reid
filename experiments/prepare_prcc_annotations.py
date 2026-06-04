# Allows running this file directly, e.g. python experiments/check_dataset.py
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse, re
from pathlib import Path
import pandas as pd
VALID_EXT={'.jpg','.jpeg','.png','.bmp'}
def infer_camid(path):
    parts=[p.lower() for p in path.parts]; text=str(path).replace('\\','/').lower()
    for p in parts:
        if p in {'a','cam_a','camera_a','cameraa'}: return 1
        if p in {'b','cam_b','camera_b','camerab'}: return 2
        if p in {'c','cam_c','camera_c','camerac'}: return 3
    m=re.search(r'(?:cam|camera|c)[_-]?(\d+)',text)
    return int(m.group(1)) if m else 0
def infer_pid(path):
    for p in reversed(path.parts[:-1]):
        for pat in [r'0*(\d+)',r'(?:id|person|pid)[_-]?0*(\d+)']:
            m=re.fullmatch(pat,p.lower())
            if m: return int(m.group(1))
    stem=path.stem.lower()
    for pat in [r'0*(\d+)',r'.*(?:id|person|pid)[_-]?0*(\d+).*']:
        m=re.match(pat,stem)
        if m: return int(m.group(1))
    raise ValueError(path)
def infer_split(path,camid):
    text=str(path).replace('\\','/').lower()
    if '/train/' in text: return 'train'
    if '/gallery/' in text: return 'gallery'
    if '/query/' in text: return 'query'
    if '/test/' in text: return 'query' if camid==3 else 'gallery'
    if camid==3: return 'query'
    if camid in {1,2}: return 'gallery'
    return 'unknown'
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--output'); ap.add_argument('--make-train-from-gallery',action='store_true'); args=ap.parse_args()
    root=Path(args.root).resolve(); out=Path(args.output).resolve() if args.output else root/'annotations.csv'; rows=[]; skipped=0
    for p in root.rglob('*'):
        if p.suffix.lower() not in VALID_EXT: continue
        rel=p.relative_to(root)
        try: cam=infer_camid(rel); pid=infer_pid(rel); split=infer_split(rel,cam)
        except Exception: skipped+=1; continue
        if cam==0 or split=='unknown': skipped+=1; continue
        rows.append({'path':str(rel).replace('\\','/'),'pid':pid,'camid':cam,'split':split})
    if not rows: raise RuntimeError('No images parsed. Send folder tree or 10 example filenames.')
    df=pd.DataFrame(rows).drop_duplicates()
    if 'train' not in set(df['split']) and args.make_train_from_gallery:
        tr=df[df['split']=='gallery'].copy(); tr['split']='train'; df=pd.concat([df,tr],ignore_index=True)
    df.to_csv(out,index=False)
    print('Saved:',out); print('Images parsed:',len(df)); print('Skipped:',skipped); print('Split counts:\n',df['split'].value_counts()); print('Camera counts:\n',df['camid'].value_counts().sort_index()); print('IDs:',df['pid'].nunique()); print(df.head(10))
if __name__=='__main__': main()
