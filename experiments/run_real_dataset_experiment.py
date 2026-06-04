# Allows running this file directly, e.g. python experiments/check_dataset.py
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse, os, pandas as pd, torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from src.datasets import ReIDImageDataset
from src.feature_extractor import ResNetFeatureExtractor
from src.fusion import WeightedFusion, ShapleyFusion
from src.metrics import evaluate_embeddings
from src.utils import ensure_dir, load_config, load_records_from_config, set_seed
from src.visualize import save_metrics_csv, save_shapley_bar
def make_transform(h,w): return transforms.Compose([transforms.Resize((h,w)),transforms.ToTensor(),transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
@torch.no_grad()
def extract(model,records,tf,batch,nw,device):
    loader=DataLoader(ReIDImageDataset(records,tf),batch_size=batch,shuffle=False,num_workers=nw); buckets={}; pids=[]
    for b in tqdm(loader,desc='Extracting features'):
        groups=model.extract_groups(b['image'].to(device))
        for k,t in groups.items(): buckets.setdefault(k,[]).append(t.cpu())
        pids += [int(x) for x in b['pid']]
    return {k:torch.cat(v,0) for k,v in buckets.items()}, torch.tensor(pids,dtype=torch.long)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/prcc_config.yaml'); args=ap.parse_args(); cfg=load_config(args.config); set_seed(cfg['project'].get('seed',42))
    qrec=load_records_from_config(cfg,'query'); grec=load_records_from_config(cfg,'gallery'); print('Query:',len(qrec),'Gallery:',len(grec))
    device='cuda' if torch.cuda.is_available() else 'cpu'; tf=make_transform(cfg['model']['image_height'],cfg['model']['image_width'])
    model=ResNetFeatureExtractor(cfg['model']['embedding_dim'],cfg['model'].get('pretrained',True)).to(device).eval()
    qf,qids=extract(model,qrec,tf,cfg['model']['batch_size'],cfg['model']['num_workers'],device); gf,gids=extract(model,grec,tf,cfg['model']['batch_size'],cfg['model']['num_workers'],device)
    topk=tuple(cfg['evaluation'].get('topk',[1,5,10])); rows=[]
    r=evaluate_embeddings(qf['appearance'],gf['appearance'],qids,gids,topk); rows.append({'method':'appearance_only',**r}); print('appearance_only',r)
    wf=WeightedFusion(cfg['weighted_fusion']); r=evaluate_embeddings(wf.fuse(qf),wf.fuse(gf),qids,gids,topk); rows.append({'method':'weighted_fusion',**r}); print('weighted_fusion',r)
    sf=ShapleyFusion(cfg['features']['names'])
    vals=sf.exact_global_shapley(qf,gf,qids,gids,cfg['shapley'].get('max_gallery_negatives',20))
    mode=cfg.get('shapley',{}).get('fusion_mode','residual')
    alpha=cfg.get('shapley',{}).get('alpha',0.30)
    temperature=cfg.get('shapley',{}).get('temperature',0.05)
    shapley_weights=sf.residual_weights(vals,cfg['weighted_fusion'],alpha=alpha,temperature=temperature) if mode=='residual' else sf.softmax_weights(vals,temperature=temperature) if mode=='softmax' else sf.positive_normalized_weights(vals)
    r=evaluate_embeddings(
        sf.fuse_with_global_weights(qf,vals,mode=mode,base_weights=cfg['weighted_fusion'],alpha=alpha,temperature=temperature),
        sf.fuse_with_global_weights(gf,vals,mode=mode,base_weights=cfg['weighted_fusion'],alpha=alpha,temperature=temperature),
        qids,gids,topk
    )
    rows.append({'method':'shapley_fusion',**r})
    print('shapley_values',vals)
    print('shapley_weights',shapley_weights)
    print('shapley_fusion',r)
    out=cfg['evaluation'].get('output_csv','results/prcc_metrics.csv'); ensure_dir(os.path.dirname(out) or 'results'); save_metrics_csv(rows,out)
    pd.DataFrame([{'feature':k,'shapley_value':v,'normalized_weight':shapley_weights[k]} for k,v in vals.items()]).to_csv('results/shapley_values.csv',index=False)
    save_shapley_bar(vals,'results/shapley_values.png'); print('Saved results to results/')
if __name__=='__main__': main()
