"""Offline association for singles. Each candidate has a floor point and a shirt signature."""
import numpy as np
import motion

def similarity(a,b):
    if a is None or b is None:return 0.
    return float(a@b)

def distance(a,b):
    return float(np.hypot(a[6]-b[6],a[7]-b[7]))

def overlap(a,b):
    if a is None or b is None:return False
    l,t,r,u=a[-4:];x,y,z,v=b[-4:]
    return min(r,z)-max(l,x)>.15*min(r-l,z-x) and min(u,v)>max(t,y)

def associate(data,extras,colors,guards,fps):
    """Do not let low-confidence/perimeter detections initialize a player."""
    guards=set(guards)
    choices=[motion.recover([f[j] for f in data],guards,fps) for j in range(1)]
    notes=[['']*len(data) for _ in range(2)]
    for j,track in enumerate(choices):
        anchors=[i for i,b in enumerate(track) if b is not None]
        for a,b in zip(anchors,anchors[1:]):
            if b==a+1 or b-a-1>.72*fps or any(i in guards for i in range(a+1,b+1)):continue
            L,R=track[a],track[b]
            if min(L[3],R[3])<.45 or distance(L,R)>min(3.,.20+8*(b-a)/fps):continue
            for i in range(a+1,b):
                frac=(i-a)/(b-a)
                ref=np.array(L[6:8])*(1-frac)+np.array(R[6:8])*frac
                options=[]
                for c in data[i][j]+extras[i][j]:
                    dist=np.linalg.norm(ref-c[6:8])
                    same=c[2] in (L[2],R[2])
                    col=colors.get(id(c))
                    sim=max(similarity(col,colors.get(id(x))) for x in (L,R))
                    if dist>min(.95,.32+min(i-a,b-i)*4/fps):continue
                    if not same and (sim<.66 or dist>.52 or c[3]<.42):continue
                    if same and sim<.35 and (L[2]!=R[2] or dist>.40):continue
                    if c[8]=='border' and (sim<.50 or not same):continue
                    score=.43*sim+.24*same+.33*c[3]-.55*dist
                    options.append((score,c))
                options.sort(key=lambda pair:-pair[0])
                if not options or options[0][0]<.26:continue
                if len(options)>1 and options[0][0]-options[1][0]<.13:continue
                c=options[0][1]
                notes[j][i]=c[8] or 'ambiguous'
                if c[8]:data[i][j].append(c)
                track[i]=c
        # Short sideline exits: allow continuity from just one direction if
        # the same ID was stable on two frames, never start a new track here.
        for i,items in enumerate(extras):
            if track[i] is not None or data[i][j]:continue
            for c in items[j]:
                if c[8]!='border' or c[3]<.48:continue
                for step in (-1,1):
                    for gap in range(1,max(2,int(.16*fps)+1)):
                        a=i+step*gap; b=a+step
                        if not (0<=b<len(track)):break
                        if any(u in guards for u in range(min(i,b)+1,max(i,b)+1)):break
                        if track[a] is None:continue
                        L,R=track[a],track[b]
                        if notes[j][a] or notes[j][b] or R is None or not (L[2]==R[2]==c[2]):break
                        if distance(L,R)>.22+7/fps or distance(c,L)>.18+6*gap/fps:break
                        if similarity(colors.get(id(c)),colors.get(id(L)))<.48:break
                        notes[j][i]='border';track[i]=c;data[i][j].append(c)
                        break
                    if track[i] is not None:break
                if track[i] is not None:break
    return choices,notes

def finalize(players,choices,colors,guards,fps,H):
    """Bridge supported holes after the original robust outlier filter."""
    lookup=[];masks=[]
    for p in players:
        lookup.append([choices[int(r['side']=='FAR')][i] for i,r in enumerate(p)])
        masks.append(motion.clean(p,guards,fps))
    inv=np.linalg.inv(H)
    for k,p in enumerate(players):
        valid,estimated=masks[k]
        cut=motion.cuts_for(p,guards)
        track=lookup[k]
        for i,r in enumerate(p):
            r['box_display']='detected' if valid[i] else 'none'
            r['association']=r.get('association','')
            r['bridge']=''
            for field in ('left_px','top_px','right_px','bottom_px'):r[field]=''
            if valid[i]:
                for field,v in zip(('left_px','top_px','right_px','bottom_px'),track[i][-4:]):r[field]=round(v,2)
        anchors=np.flatnonzero(valid)
        for a,b in zip(anchors,anchors[1:]):
            gap=b-a-1
            if not gap or gap>.56*fps or cut[a+1:b+1].any():continue
            A,B=track[a],track[b]
            pos=lambda i:np.array([p[i]['x_v3'],p[i]['y_v3']],float)
            start,end=pos(a),pos(b)
            norm=np.linalg.norm(end-start)
            old=estimated[a+1:b].all()
            why='short'
            if not old:
                if min(A[3],B[3])<.45 or norm>min(2.3,.14+7*(b-a)/fps):continue
                if a==0 or b+1>=len(p) or not (valid[a-1] and valid[b+1]):continue
                if cut[a] or cut[b+1] or max(distance(A,track[a-1]),distance(B,track[b+1]))>.30+8/fps:continue
                occluded=False
                sim=max(similarity(colors.get(id(track[x])),colors.get(id(track[y])))
                        for x in (a-1,a) for y in (b,b+1))
                if A[2]!=B[2] and (sim<.50 or (not occluded and (sim<.72 or gap>.32*fps))):continue
                if A[2]==B[2] and sim<.35:continue
                if not occluded and gap>.44*fps:continue
                why='occlusion' if occluded else 'continuity'
            sa=np.subtract(A[-2:],A[-4:-2]);sb=np.subtract(B[-2:],B[-4:-2])
            if not old and (max(sa[1],sb[1])>1.65*min(sa[1],sb[1])):continue
            for i in range(a+1,b):
                f=(i-a)/(b-a);r=p[i]
                if not old:
                    x,y=start*(1-f)+end*f
                    estimated[i]=True
                    r.update(method_v3='interpolated',x_v3=round(x,4),y_v3=round(y,4),break_before=0)
                r['bridge']=why
                x,y=r['x_v3'],r['y_v3']
                if r['side']=='FAR':x,y=6.1-x,13.4-y
                u,v,z=inv@[x,y,1.]
                if abs(z)<1e-8:continue
                u/=z;v/=z
                w,h=sa*(1-f)+sb*f
                for field,val in zip(('left_px','top_px','right_px','bottom_px'),(u-w/2,v-h,u+w/2,v)):
                    r[field]=round(float(val),2)
                r['box_display']='estimated'
            if not old:p[b]['break_before']=0
    return masks

def reserve(H,height,width,row):
    from court_filter import geometry
    x,y=row[6:8];l,t,r,b=row[-4:]
    if not (-.72<x<6.82 and -.71<y<14.11):return False
    if r-l<width*.008 or b-t<height*.068:return False
    h,w,edge=geometry(H,row,height)
    if not (.145<h<.42 and .055<w<.395):return False
    if edge and (h<.22 or w>h):return False
    if row[8]=='outside' and row[3]>=.42:
        row[8]='border'
        return True
    return row[8]=='low_conf' and row[3]>=.20

def box_only(players,data,extras,choices,colors,guards,fps):
    # A visible body can be reliable even when the bottom of the box is not
    # a usable court position (jumping, clipped feet, partial occlusion).
    for p in players:
        cut=motion.cuts_for(p,guards)
        for i,r in enumerate(p):
            if r['method_v3']!='excluded':continue
            side=int(r['side']=='FAR')
            candidates=data[i][side]+[c for c in extras[i][side] if c[8]=='border' and not any(c is q for q in data[i][side])]
            good=[]
            for c in candidates:
                if c[3]<.50:continue
                for a in range(max(i-int(.20*fps),0),min(len(p),i+int(.20*fps)+1)):
                    if p[a]['method_v3']!='measured' or cut[min(i,a)+1:max(i,a)+1].any():continue
                    other=choices[side][a]
                    if other is None or c[2]!=other[2]:continue
                    if similarity(colors.get(id(c)),colors.get(id(other)))<.64:continue
                    x,y,X,Y=c[-4:];l,t,L,T=other[-4:]
                    if min(X,L)-max(x,l)<.35*min(X-x,L-l):continue
                    if min(Y,T)-max(y,t)<.50*max(Y-y,T-t):continue
                    good.append(c);break
            if len(good)!=1:continue
            c=good[0]
            r['box_display']='box_only'
            r['association']='box_'+(c[8] or 'unreliable_floor')
            for field,v in zip(('left_px','top_px','right_px','bottom_px'),c[-4:]):r[field]=round(v,2)
