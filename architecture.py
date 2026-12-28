"""Near player detector. Outputs stride-8 logits and offsets compatible with net.decode."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import net

def conv(a,b,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.layers=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):return F.silu(x+self.layers(x))
class NearV3(nn.Module):
    def __init__(self,name):
        super().__init__()
        net.configure(name)
        c={'Medium':16,'Large':28}[name]
        self.name=name
        self.local=nn.Sequential(conv(3,c,2),conv(c,2*c,2),Residual(2*c),conv(2*c,4*c,2),Residual(4*c))
        self.context=nn.Sequential(conv(4*c,6*c,2),Residual(6*c),conv(6*c,2*c,k=1))
        self.register_buffer('coords',torch.from_numpy(net.grid.copy()).permute(2,0,1)[None],persistent=False)
        self.head=nn.Sequential(conv(6*c+2,3*c),nn.Conv2d(3*c,5,1))
        nn.init.constant_(self.head[-1].bias[0:1],-4.)
    def forward(self,x):
        f=self.local(x.permute(0,3,1,2).float()/127.5-1)
        g=F.interpolate(self.context(f),size=f.shape[2:],mode='nearest')
        return self.head(torch.cat([f,g,self.coords.expand(len(x),-1,-1,-1)],1)).permute(0,2,3,1)
    def export(self,path):
        np.savez(path,architecture='NearV3',profile=self.name,**{k:v.detach().cpu().numpy() for k,v in self.state_dict().items()})
    @torch.inference_mode()
    def predict(self,x):
        return self(torch.from_numpy(np.ascontiguousarray(x))).numpy()

def restore(z):
    model=NearV3(str(z['profile'])).cpu()
    weights={k:torch.from_numpy(z[k]) for k in model.state_dict()}
    if not all(torch.isfinite(w).all() for w in weights.values()):raise ValueError('Trọng số lỗi')
    model.load_state_dict(weights)
    return model.eval()

def loss(z,y):
    z=z.float()
    scale=y.new_tensor([net.X,net.Y])
    xy=y[:,:2]*scale
    ij=torch.minimum(xy.floor().clamp(min=0),scale-1).long()
    idx=(torch.arange(len(y),device=y.device),ij[:,1],ij[:,0])
    target=torch.cat([xy-ij-.5,(y[:,2:].clamp_min(.001)/y.new_tensor([.091,.35])).log()],1)
    scores=z[...,0];neg=F.softplus(scores)*scores.sigmoid().square()
    mask=torch.zeros_like(scores,dtype=torch.bool);mask[idx]=True
    loc=F.smooth_l1_loss(z[idx][:,1:],target,beta=.2,reduction='sum')
    return (neg.masked_fill(mask,0).sum()+F.softplus(-scores[idx]).sum()+2*loc)/len(y)
