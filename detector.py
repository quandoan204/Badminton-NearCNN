"""Fixed-camera foreground normalization followed by the trained NearCNN."""
import net
import numpy as np
from PIL import Image

def background(video,goal,cv):
    cap=cv.VideoCapture(str(video))
    samples=[]
    try:
        for i in np.linspace(0,goal-1,51,dtype=int):
            cap.set(cv.CAP_PROP_POS_FRAMES,int(i))
            ok,img=cap.read()
            if ok:samples.append(cv.resize(img,(256,144),interpolation=cv.INTER_AREA)[:,:,::-1])
    finally:cap.release()
    if len(samples)<8:raise ValueError('Không đọc được đủ ảnh nền.')
    return np.median(samples,axis=0).astype(np.int16)

class Detector:
    def __init__(self,path,fps,H,bg,width,height):
        self.weights=net.load(path);self.fps=fps;self.last=None;self.tid=0
        self.bg=bg
        self.M=H@np.diag([width/256,height/144,1])
        self.w,self.h=round(.78*net.W),round(.78*net.H)
        self.dx,self.dy=(net.W-self.w)//2,(net.H-self.h)//2
        y,x=np.indices((144,256))
        a,b,c=self.M
        self.zone=np.abs((a[0]*x+a[1]*y+a[2])/(c[0]*x+c[1]*y+c[2]+1e-9)-3.05)<4.25
        self.zone[:29]=False
        self.iy,self.ix=np.indices((net.Y,net.X))
    def infer(self,rgb,i,w,h,cut=False,img=None):
        if cut:self.last=None
        fg=(np.max(np.abs(rgb-self.bg),axis=2)>39)&self.zone
        if fg.sum()<45 or fg.sum()>.23*fg.size:return []
        # Neutral court colour reduces false positives from markings and ads.
        clean=rgb.copy();clean[~fg]=(74,158,123)
        inp=np.full((net.H,net.W,3),[74,158,123],np.uint8)
        inp[self.dy:self.dy+self.h,self.dx:self.dx+self.w]=np.asarray(Image.fromarray(clean).resize((self.w,self.h),Image.Resampling.BILINEAR))
        z=net.forward(self.weights,inp[None])[0]
        x=((self.ix+.5+z[:,:,1].clip(-.75,.75))*8-self.dx)*256/self.w
        y=((self.iy+.5+z[:,:,2].clip(-.75,.75))*8-self.dy)*144/self.h
        bw,bh=(net.anchor*np.exp(z[:,:,3:5].clip(-2,1.2))*[net.W*256/self.w,net.H*144/self.h]).transpose(2,0,1)
        scores=1/(1+np.exp(-z[:,:,0].clip(-30,30)))
        best=None
        for j in np.flatnonzero(scores>.21):
            X,Y,W,T,S=[float(v.flat[j]) for v in (x,y,bw,bh,scores)]
            B=min(143.9,Y+T/2)
            a,b,c=self.M@[X,B,1]
            if abs(c)<1e-7 or not (-.65<a/c<6.75 and 6.65<b/c<14.15) or T<14 or W<4:continue
            l,r=max(0,round(X-W*.44)),min(256,round(X+W*.44))
            if l>=r:continue
            region=fg[max(0,round(Y-T*.36)):round(B),l:r]
            if region.size<25 or region.mean()<.14 or region[-max(3,round(.32*T)):].mean()<.036:continue
            rank=S+.65*min(.55,region.mean())+.08*min(1,T/45)
            if self.last and i-self.last[0]<.30*self.fps:
                rank-=.24*min(1,np.hypot(X-self.last[1],B-self.last[2])/25)
            if best is None or rank>best[0]:best=(rank,X,Y,W,T,S,B)
        if best is None:return []
        _,X,Y,W,T,S,B=best
        # Estimate shoe level from nearby foreground, within a bounded CNN box margin.
        patch=fg[round(B-.24*T):round(B+.20*T),max(0,round(X-.58*W)):round(X+.58*W)]
        ok=np.flatnonzero(patch.sum(1)>=2)
        if len(ok):
            # Near a court line, suppress isolated marks below the shoes.
            u,v,z=self.M@[X,B,1]
            edge=min(u/z,6.1-u/z,13.4-v/z)<.55
            if edge:
                support=patch.sum(1)>=2
                connected=np.flatnonzero(support[1:] & support[:-1])+1
                if len(connected):ok=connected
            B=.2*B+.8*(round(B-.24*T)+ok[-1]+1)
        if self.last is None or i-self.last[0]>.45*self.fps or abs(X-self.last[1])>55:self.tid+=1
        self.last=i,X,B
        return [(max(0,X-W/2)*w/256,max(0,Y-T/2)*h/144,min(256,X+W/2)*w/256,min(144,B)*h/144,self.tid,S)]
