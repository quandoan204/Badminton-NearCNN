"""Short, reversible foot-point excursions on a fixed camera."""
import numpy as np

KEYS=('left_px','top_px','right_px','bottom_px')

def refine(rows,guards,fps):
    n=len(rows)
    if not n:return
    xy=np.array([[float(r[k]) if r[k] not in ('',None) else np.nan for k in ('x_v3','y_v3')] for r in rows])
    boxes=np.array([[float(r[k]) if r[k] not in ('',None) else np.nan for k in KEYS] for r in rows])
    visible=np.isfinite(boxes).all(1)&np.array([r['box_display']!='none' for r in rows])
    for r in rows:
        r.update(before_x=r['x_v3'],before_y=r['y_v3'],foot_fix=0,edge_review=0)
        for k in KEYS:r['before_'+k]=r[k]
    hard=set(guards)|{i for i in range(1,n) if rows[i]['segment']!=rows[i-1]['segment']}
    delta=np.diff(xy,axis=0)
    dist=np.linalg.norm(delta,axis=1)
    jumps=np.flatnonzero(dist>max(.45,12/fps))+1
    used=-1
    for a,b in zip(jumps,jumps[1:]):
        if a<=used or a<2 or b+1>=n or b-a>.38*fps:continue
        if any(i in hard for i in range(a-1,b+2)):continue
        part=rows[a-1:b+1]
        ids={str(r['track_id']) for r in part if r['track_id'] not in ('',None)}
        if len(ids)!=1 or not visible[a-1:b+1].all():continue
        if not np.isfinite(xy[a-2:b+2]).all():continue
        if any(rows[k]['method_v3']!='measured' for k in (a-1,b)):continue
        if max(dist[a-2],dist[b])>9/fps+.05:continue
        # Require a depth jump with opposite return and a sudden box extension.
        if delta[a-1,1]<.42 or delta[b-1,1]>-.42:continue
        if np.linalg.norm(xy[b]-xy[a-1])>min(1.35,6*(b-a+1)/fps):continue
        ref=np.linspace(boxes[a-1],boxes[b],b-a+2)[1:-1]
        height=np.median(ref[:,3]-ref[:,1])
        err=boxes[a:b]-ref
        if height<=0 or np.median(err[:,3])<.10*height or np.median(abs(err[:,1]))>.20*height:continue
        if np.max(abs(err[:,0]+err[:,2]))>.55*height:continue
        line=np.linspace(xy[a-1],xy[b],b-a+2)[1:-1]
        if np.max(np.linalg.norm(line-xy[a:b],axis=1))>2:continue
        xy[a:b]=line
        boxes[a:b,3]=ref[:,3]
        for j in range(a,b):
            rows[j].update(x_v3=round(float(xy[j,0]),4),y_v3=round(float(xy[j,1]),4),
                method_v3='interpolated',bridge='foot',position_fix=1,foot_fix=1,
                box_display='estimated',break_before=0)
        rows[b]['break_before']=0
        used=b
    # Symmetric smoothing for display only. Never cross a cut or a missing box.
    breaks=np.array([i in hard or int(r['break_before']) or not visible[i] for i,r in enumerate(rows)])
    breaks[1:] |= ~visible[:-1]
    starts=np.flatnonzero(breaks | (np.arange(n)==0))
    for a,b in zip(starts,np.r_[starts[1:],n]):
        if b-a<3:continue
        z=boxes[a:b].copy()
        mid=z[1:-1]
        h=np.maximum(1,mid[:,3]-mid[:,1])
        adjustment=(z[:-2]+z[2:]-2*mid)*.24
        boxes[a+1:b-1]+=np.clip(adjustment,-.04*h[:,None],.04*h[:,None])
    for i,r in enumerate(rows):
        if visible[i] and boxes[i,3]>boxes[i,1] and boxes[i,2]>boxes[i,0]:
            for k,v in zip(KEYS,boxes[i]):r[k]=round(float(v),2)
        x,y=xy[i]
        valid=bool(0<=x<=6.1 and 6.7<=y<=13.4)
        r['in_heatmap']=int(valid)
        r['edge_review']=int(not valid and -.15<=x<=6.25 and 6.55<=y<=13.55)
