"""Fixed nonlinear scale. No frame-wise normalization or decay."""
import numpy as np

levels=np.array([0,.35,1.,3.,8.,18.,30.,55.,80.,130.,200.])
stops=[0,.06,.2,.3,.4,.5,.6,.73,.8,.91,1]
colors=['07141E','092621','087C42','0CC34F','66DF4B','B2EB42','F3ED39','FFB82A','FF9220','FF5D22','FF3026']
rgb=np.array([list(bytes.fromhex(c)) for c in colors])
table=np.rint(np.stack([np.interp(np.linspace(0,200,40001),levels,ch) for ch in rgb.T],axis=-1)).astype('uint8')
def paint(z):
    return table[np.rint(np.clip(z*200.,0,40000)).astype(np.int32)]
def legend(width):
    return paint(np.interp(np.linspace(0,1,width),stops,levels)[None,:])

# Equivalent to smoothing a density histogram with constant-zero borders.
kernel=np.exp(-.5*(np.arange(-24,25)/3.0)**2)
kernel=kernel/kernel.sum()
class Density:
    def __init__(self,fps):
        self.maps=np.zeros((1,174,162))
        self.weights=np.outer(kernel,kernel)/(fps*.05**2)
        self.peak=0.
    def add(self,k,x,y):
        a=int(np.floor(round((x+1)*20,7)))
        b=int(np.floor(round((y-5.7)*20,7)))
        if not (0<=a<162 and 0<=b<174):return
        l,r=max(0,a-24),min(162,a+25)
        t,u=max(0,b-24),min(174,b+25)
        patch=self.maps[k,t:u,l:r]
        patch+=self.weights[t-b+24:u-b+24,l-a+24:r-a+24]
        self.peak=max(self.peak,float(patch.max()))
