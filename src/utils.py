import os, random, re
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np, pandas as pd, torch, yaml
@dataclass
class ImageRecord:
    path: str; pid: int; camid: int

def set_seed(seed:int)->None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_config(path:str)->dict:
    with open(path,'r',encoding='utf-8') as f: return yaml.safe_load(f)

def _first_existing_column(df, candidates):
    norm={c.lower().strip():c for c in df.columns}
    for x in candidates:
        if x.lower() in norm: return norm[x.lower()]
    raise ValueError(f'None of {candidates} found. Available: {list(df.columns)}')

def records_from_csv(csv_path, image_root, split=None, path_col=None, pid_col=None, camid_col=None, split_col=None):
    df=pd.read_csv(csv_path)
    if split is not None:
        split_col=split_col or _first_existing_column(df,['split','subset','partition'])
        df=df[df[split_col].astype(str).str.lower()==split.lower()].copy()
    path_col=path_col or _first_existing_column(df,['path','img_path','image_path','image','file','filename','file_name'])
    pid_col=pid_col or _first_existing_column(df,['pid','person_id','identity','id','label'])
    camid_col=camid_col or _first_existing_column(df,['camid','camera_id','camera','cam','cam_id'])
    out=[]
    for _,r in df.iterrows():
        p=str(r[path_col]); path=p if os.path.isabs(p) else os.path.join(image_root,p)
        if not os.path.exists(path):
            alt=os.path.join(image_root,os.path.basename(p))
            if os.path.exists(alt): path=alt
            else: continue
        pid=int(r[pid_col]); camid=int(r[camid_col])
        if pid!=-1: out.append(ImageRecord(path,pid,camid))
    if not out: raise RuntimeError(f'CSV produced zero records. csv={csv_path}, image_root={image_root}, split={split}')
    return out

def load_records_from_config(cfg, split_name):
    ds=cfg['dataset']; root=ds['root']; image_root=ds.get('image_root',root)
    if not os.path.isabs(image_root): image_root=os.path.join(root,image_root)
    csv_path=ds.get('all_annotations_csv')
    if not os.path.isabs(csv_path): csv_path=os.path.join(root,csv_path)
    return records_from_csv(csv_path,image_root,split=ds.get(f'{split_name}_split',split_name),path_col=ds.get('path_col'),pid_col=ds.get('pid_col'),camid_col=ds.get('camid_col'),split_col=ds.get('split_col'))

def ensure_dir(path): os.makedirs(path,exist_ok=True)
