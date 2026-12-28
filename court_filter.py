"""Conservative end-camera filter. Geometry at the foot point scales with perspective."""
import numpy as np

def geometry(H,row,height):
    l,t,r,b=row[-4:]
    u,x=row[4],row[6]
    z=H[2,0]*u+H[2,1]*b+H[2,2]
    # Horizontal magnification from the local derivative of court x in metres.
    scale=abs((H[0,0]-x*H[2,0])/z)/6.1
    return (b-t)*scale,(r-l)*scale,b>=height*.991

def shirt(im,row):
    x,y,r,b=row[-4:];w,h=r-x,b-y
    crop=im[max(0,int(y+.20*h)):int(y+.48*h):3,max(0,int(x+.32*w)):int(x+.68*w):3]
    if crop.size<12:return None
    # Normalized coarse BGR histogram. Include dark shirts and highlights.
    v=crop.reshape(-1,3).astype(np.int32)//64
    return np.sqrt(np.bincount(v@[16,4,1],minlength=64)/len(v))

class CourtFilter:
    def __init__(self,H,fps):
        self.H=H
        self.target=max(12,round(2*fps))
        self.samples=[]
        self.refs=None

    def near(self,group,height):
        result=[]
        for row in group:
            h,w,edge=geometry(self.H,row,height)
            if h<.105 or (edge and (h<.165 or (w>1.25*h and h<.225))):
                continue
            result.append(row)
        return result
