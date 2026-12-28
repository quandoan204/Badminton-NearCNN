"""Offline court-space filtering. No dependency on particular athlete, match or fps."""
import numpy as np

def cuts_for(rows,guards):
    cuts=np.zeros(len(rows),bool)
    cuts[0]=True
    cuts[list(guards)]=True
    cuts[1:] |= [a['side']!=b['side'] for a,b in zip(rows,rows[1:])]
    return cuts

def recover(groups,guards,fps):
    """Resolve ambiguity only when unique detections support the same track on both sides."""
    # Return matched rows without modifying candidate lists used by identity estimation.
    selected=[g[0] if len(g)==1 else None for g in groups]
    anchors=[i for i,r in enumerate(selected) if r is not None]
    for a,b in zip(anchors,anchors[1:]):
        if b<=a+1 or b-a-1>int(.32*fps) or any(i in guards for i in range(a+1,b+1)):continue
        l,r=selected[a],selected[b]
        if l[2]!=r[2] or min(l[3],r[3])<.5:continue
        start,end=np.array(l[6:8]),np.array(r[6:8])
        if np.linalg.norm(end-start)>min(2.,8*(b-a)/fps):continue
        for i in range(a+1,b):
            ref=start+(end-start)*(i-a)/(b-a)
            matches=[x for x in groups[i] if x[2]==l[2] and x[3]>=.45 and np.linalg.norm(ref-x[6:8])<.4]
            if len(matches)==1:selected[i]=matches[0]
    return selected

def choose(pos,ids,confidence,cuts,fps):
    """Maximum score path. Restart costs evidence, but permits genuine shot changes."""
    n=len(pos); score=np.zeros(n); prev=np.full(n,-1,int)
    link=np.zeros(n,bool); keep=np.zeros(n,bool)
    horizon=int(.32*fps)+1
    end=-1; start=0
    for i in range(n):
        if cuts[i]:start=i
        if not np.isfinite(pos[i]).all():continue
        price=2.2
        best=score[end] if end>=0 else 0.
        prev[i]=end
        for j in range(i-1,max(start-1,i-horizon-1),-1):
            if score[j]<=0 or score[j]+price<=best:continue
            dt=(i-j)/fps
            d=float(np.hypot(*(pos[i]-pos[j])))
            if d>.32+8*dt:continue
            same=ids[i]==ids[j] and ids[i]!=''
            if i>j+1 and (d>min(1.8,7*dt) or (not same and (i-j-1>.12*fps or d>.46))):continue
            value=score[j]+price-.10*(i-j-1)-.15*(d/(.12+5*dt))**2-(0 if same else .45)
            if value>best:best,prev[i],link[i]=value,j,True
        score[i]=best+.6+.4*confidence[i]
        end=i
    connected=np.zeros(n,bool)
    while end>=0:
        if link[end]:
            connected[end]=connected[prev[end]]=True
        end=prev[end]
    # A very short fragment between discontinuities is weak evidence.
    # Favor the longer, more confident section when two fragments conflict.
    for _ in range(3):
        idx=np.flatnonzero(connected)
        if len(idx)<2:break
        dt=np.diff(idx)/fps
        d=np.linalg.norm(np.diff(pos[idx],axis=0),axis=1)
        boundaries=np.diff(np.cumsum(cuts)[idx])>0
        conflict=(d>.32+8*dt)&(dt<=.32)&~boundaries
        if not conflict.any():break
        parts=np.split(idx,np.flatnonzero(conflict|boundaries|(dt>.32))+1)
        dropped=False
        for left,right in zip(parts,parts[1:]):
            i,j=left[-1],right[0]
            if cuts[i+1:j+1].any() or j-i>.32*fps or not (connected[i] and connected[j]):continue
            def quality(segment):
                return sum(.5+confidence[u] for u in segment[:max(4,round(fps*.5))])
            weak=left if quality(left)<quality(right) else right
            if len(weak)<=max(2,round(.12*fps)):
                connected[weak]=False
                dropped=True
        if not dropped:break
    return connected

def smooth(z,fps):
    # Constant velocity Kalman filter, then a backward smoothing pass (RTS).
    n=len(z)
    if n<3:return z.copy()
    dt=1/fps
    F=np.array([[1.,dt],[0.,1.]])
    Q=24**2*np.outer([dt**2/2,dt],[dt**2/2,dt])
    R=.105**2
    x=np.array([z[0],[0.,0.]])
    P=np.diag([R,16.])
    states=[x];gains=[]
    for pt in z[1:]:
        pred=F@P@F.T+Q
        gains.append(P@F.T@np.linalg.inv(pred))
        x=F@x
        gain=pred[:,0]/(pred[0,0]+R)
        x=x+np.outer(gain,pt-x[0])
        P=pred-np.outer(gain,pred[0])
        states.append(x)
    for j in range(n-2,-1,-1):
        states[j]+=gains[j]@(states[j+1]-F@states[j])
    out=np.array(states)[:,0]
    return z+(out-z)*np.minimum(1,.28/np.maximum(1e-9,np.linalg.norm(out-z,axis=1)))[:,None]

def clean(rows,guards,fps):
    n=len(rows); cuts=cuts_for(rows,guards)
    pos=np.array([[float(r[k]) if r[k] not in (None,'') else np.nan for k in ('x_own','y_own')] for r in rows])
    ids=[str(r['track_id']) for r in rows]
    valid=choose(pos,ids,[float(r['confidence'] or 0) for r in rows],cuts,fps)
    interp=np.zeros(n,bool);br=np.ones(n,bool)
    good=np.flatnonzero(valid)
    for a,b in zip(good,good[1:]):
        if b-a-1>int(.32*fps) or cuts[a+1:b+1].any():continue
        d=np.linalg.norm(pos[b]-pos[a])
        if d>.32+8*(b-a)/fps:continue
        if b>a+1:
            if d>min(1.8,7*(b-a)/fps):continue
            if ids[a]!=ids[b] and (b-a-1>.12*fps or d>.46):continue
            pos[a+1:b]=np.linspace(pos[a],pos[b],b-a+1)[1:-1]
            interp[a+1:b]=True
        br[a+1:b+1]=False
    use=valid|interp
    starts=np.flatnonzero(br)
    for a,b in zip(starts,np.r_[starts[1:],n]):
        if use[a]:pos[a:b]=smooth(pos[a:b],fps)
    for i,r in enumerate(rows):
        count=int(r['candidates'])
        cause=('resolved' if count>1 else 'observed') if valid[i] else (
            'outlier' if r['x_own'] not in (None,'') else 'ambiguous' if count>1 else 'missing')
        r.update(source_v3=cause,method_v3='interpolated' if interp[i] else 'measured' if valid[i] else 'excluded',
                 x_v3=round(pos[i,0],4) if use[i] else '',y_v3=round(pos[i,1],4) if use[i] else '',
                 break_before=int(br[i]))
    return valid,interp
