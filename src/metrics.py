import numpy as np, torch.nn.functional as F
def pairwise_distance(q,g): return (1.0-(F.normalize(q,p=2,dim=1)@F.normalize(g,p=2,dim=1).T)).detach().cpu().numpy()
def compute_cmc_map(dist,qids,gids,topk=(1,5,10)):
    qids=np.asarray(qids); gids=np.asarray(gids); aps=[]; hits={k:0 for k in topk}; valid=0
    for i in range(dist.shape[0]):
        order=np.argsort(dist[i]); m=(gids[order]==qids[i]).astype(np.int32)
        if m.sum()==0: continue
        valid+=1
        for k in topk: hits[k]+=int(m[:k].sum()>0)
        c=np.cumsum(m); p=c/(np.arange(len(m))+1); aps.append(float((p*m).sum()/m.sum()))
    if valid==0: return {f'rank{k}':0.0 for k in topk}|{'mAP':0.0}
    return {f'rank{k}':hits[k]/valid for k in topk}|{'mAP':float(np.mean(aps))}
def evaluate_embeddings(q,g,qids,gids,topk=(1,5,10)): return compute_cmc_map(pairwise_distance(q,g),qids,gids,topk)
