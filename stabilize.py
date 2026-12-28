"""Conservative offline bridge for discontinuities in a continuous body track."""
import numpy as np
from motion import cuts_for

def correct(p,guards,fps,masks=None):
    xy=np.array([[float(a[k]) if a[k]!='' else np.nan for k in ('x_v3','y_v3')] for a in p])
    speed=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    cuts=cuts_for(p,guards)
    for a in p:
        a.update(pre_x=a['x_v3'],pre_y=a['y_v3'],pre_method=a['method_v3'],position_fix=0)
    changed=np.zeros(len(p),bool)
    for i in np.flatnonzero(speed>.16+11/fps)+1:
        if changed[i] or changed[i-1]:continue
        # Search symmetrically for measured anchors with two stable flanks.
        for radius in range(2,1+int(.24*fps)):
            l=i-1-radius;r=i+radius
            if l<2 or r+2>=len(p):break
            if cuts[l-1:r+3].any() or changed[l:r+1].any():break
            region=p[l-2:r+3]
            if not p[l]['track_id'] or len({str(t['track_id']) for t in region})!=1:break
            if any(t['method_v3']!='measured' for t in region):break
            if any(int(t.get('identity_review',0)) for t in region):break
            if min(float(p[j]['confidence']) for j in (l,r))<.45:continue
            if max(speed[l-2:l].max(),speed[r:r+2].max())>8/fps+.04:continue
            if np.linalg.norm(xy[l]-xy[r])>8*(r-l)/fps:continue
            line=np.linspace(xy[l],xy[r],r-l+1)
            if np.linalg.norm(xy[l:r+1]-line,axis=1).max()>2.25:continue
            for j in range(l+1,r):
                p[j].update(x_v3=round(float(line[j-l,0]),4),y_v3=round(float(line[j-l,1]),4),
                    method_v3='interpolated',bridge='position',position_fix=1,break_before=0)
                changed[j]=True
            p[r]['break_before']=0
            break
    if masks is not None:
        masks[0][changed]=False
        masks[1][changed]=True
    return int(changed.sum())

def pilot(data,fps):
    n=round(45*fps)
    if len(data)!=n:return None
    paired=sum(bool(a and b) for a,b in data)
    return paired/n
