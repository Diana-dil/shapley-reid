import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
class ResNetFeatureExtractor(nn.Module):
    def __init__(self, embedding_dim=512, pretrained=True):
        super().__init__(); weights=models.ResNet50_Weights.DEFAULT if pretrained else None; b=models.resnet50(weights=weights)
        self.stem=nn.Sequential(*list(b.children())[:-2]); self.pool=nn.AdaptiveAvgPool2d((1,1)); self.proj=nn.Linear(2048,embedding_dim); self.local_proj=nn.Linear(2048,embedding_dim)
        self.geometry_proj=nn.Sequential(nn.Linear(4,64),nn.ReLU(inplace=True),nn.Linear(64,embedding_dim))
    def _global(self,f): return F.normalize(self.proj(self.pool(f).flatten(1)),p=2,dim=1)
    def _local(self,f,upper=True):
        h=f.shape[2]; part=f[:,:,:h//2,:] if upper else f[:,:,h//2:,:]
        return F.normalize(self.local_proj(self.pool(part).flatten(1)),p=2,dim=1)
    def _geom(self,x):
        b,c,h,w=x.shape; g=torch.tensor([[w/h,h/w,float(w)/max(h,w),float(h)/max(h,w)] for _ in range(b)],dtype=x.dtype,device=x.device)
        return F.normalize(self.geometry_proj(g),p=2,dim=1)
    @torch.no_grad()
    def extract_groups(self,x):
        self.eval(); f=self.stem(x)
        return {'appearance':self._global(f),'geometry':self._geom(x),'local_upper':self._local(f,True),'local_lower':self._local(f,False)}
