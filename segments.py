import numpy as np
import csv,math
import recovery,stabilize

def parse(text):
    text=text.strip()
    if not text:return None
    if text=='0':return []
    result=[]
    for item in text.replace(';',',').split(','):
        fields=item.strip().split(':')
        if len(fields) not in (2,3) or any(not t.isdigit() for t in fields[:-1]):raise ValueError('Nhập theo dạng 04:10, 08:35')
        t=float(fields[-1])
        if not 0<=t<60 or len(fields)==3 and int(fields[1])>=60:raise ValueError('Kiểm tra phút và giây.')
        t+=int(fields[-2])*60+(int(fields[0])*3600 if len(fields)==3 else 0)
        if t<=(result[-1] if result else 0):raise ValueError('Các mốc phải tăng dần và lớn hơn 0.')
        result.append(t)
    return result

def automatic(v,fps):
    # Require three consecutive windows of consistent new appearance.
    step=max(1,round(2*fps));pending=[];ref=None;cuts=[];last=0
    def unit(x):return x/max(np.linalg.norm(x),1e-8)
    valid=v.sum(axis=1)>0
    for a in range(0,len(v),step):
        ids=np.flatnonzero(valid[a:a+step])+a
        if len(ids)<.32*step:
            pending=[];continue
        z=unit(v[ids].mean(0))
        if ref is None:ref=z;last=a+len(ids);continue
        sim=z@ref
        if sim>=.82:
            ref=unit(.92*ref+.08*z);pending=[];last=int(ids[-1]);continue
        if sim>.69:pending=[];continue
        if pending and z@pending[0][1]<.80:pending=[]
        pending.append((a,z))
        if len(pending)<3:continue
        new=unit(sum(x[1] for x in pending))
        lo=max((cuts[-1]+1 if cuts else 1),min(last,pending[0][0])-step)
        hi=min(len(v),a+step)
        values=v[lo:hi]@(new-ref)
        ev=np.where(values>.09,1,np.where(values<-.09,-1,0))
        prefix=np.r_[0,np.cumsum(ev)]
        best=np.flatnonzero(prefix==prefix.min())
        cut=lo+int(best[-1])
        if cut<hi and cut-(cuts[-1] if cuts else 0)>=3*fps:
            cuts.append(cut);ref=new;last=int(ids[-1])
        pending=[]
    return cuts

def analyze(data,extras,colors,guards,fps,H,manual=None):
    n=len(data)
    if not n:raise ValueError('Video trống.')
    v=np.zeros((n,64),dtype=np.float32)
    for i,items in enumerate(data):
        g=items[0]
        if len(g)==1 and g[0][3]>.55:
            col=colors.get(id(g[0]))
            if col is not None:v[i]=col
    cuts=automatic(v,fps) if manual is None else [round(t*fps) for t in manual]
    if any(a>=b for a,b in zip([0]+cuts,cuts+[n])):raise ValueError('Mốc đổi sân nằm ngoài thời lượng phân tích hoặc trùng khung.')
    guards=sorted(set(guards)|set(cuts))
    choices,notes=recovery.associate(data,extras,colors,guards,fps)
    rows=[];s=1
    for i,c in enumerate(choices[0]):
        if i in cuts:s+=1
        x,y=c[6:8] if c else (None,None)
        rows.append(dict(frame=i,time_s=round(i/fps,7),segment=s,side='NEAR',track_id=c[2] if c else '',
            confidence=c[3] if c else '',candidates=len(data[i][0]),x_own=x,y_own=y,association=notes[0][i]))
    masks=recovery.finalize([rows],choices,colors,guards,fps,H)
    recovery.box_only([rows],data,extras,choices,colors,guards,fps)
    stabilize.correct(rows,guards,fps,masks[0])
    for row in rows:
        if row['x_v3']!='' and not (-.73<=row['x_v3']<=6.83 and 6.7<=row['y_v3']<=14.12):
            row.update(x_v3='',y_v3='',method_v3='excluded',break_before=1,box_display='none')
        row['in_heatmap']=int(row['x_v3']!='' and 0<=row['x_v3']<=6.1 and 6.7<=row['y_v3']<=13.4)
    from refine import refine
    refine(rows,guards,fps)
    return rows,cuts

def save(out,rows,cuts,fps,mode):
    from display import Report,clock
    from PIL import Image
    def write(path,part):
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(part)
    write(out/'positions.csv',rows)
    from quality import report
    report(out,rows,fps)
    lines=['Near court only | '+mode,f'FPS {fps:.6f} | frames {len(rows)}','Switch times (s) '+(', '.join(f'{i/fps:.3f}' for i in cuts) or 'none')]
    cols=min(3,len(cuts)+1);height=math.ceil((len(cuts)+1)/cols)
    overview=Image.new('RGB',(cols*700,height*900),'#0c1625') if height<=8 else None
    for j,(a,b) in enumerate(zip([0]+cuts,cuts+[len(rows)])):
        part=rows[a:b];folder=out/f'Luot_{j+1:02d}';folder.mkdir(exist_ok=True)
        write(folder/'positions.csv',part)
        report=Report(fps)
        for row in part:report.update(row)
        im=report.card(j+1,a,b)
        im.save(folder/'heatmap.png')
        if overview is not None:overview.paste(im,((j%cols)*700,(j//cols)*900))
        elif j==0:im.save(out/'heatmap.png')
        lines.append(f'Luot {j+1:02d} | [{a/fps:.3f}, {b/fps:.3f}) s | valid {report.count}/{len(part)} | interpolated {sum(r["in_heatmap"] and r["method_v3"]=="interpolated" for r in part)} | peak {report.heat.maps[0,20:154,20:142].max():.2f} s/m2')
    if overview is not None:overview.save(out/'heatmap.png')
    (out/'summary.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
