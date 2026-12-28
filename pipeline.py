import net
from pathlib import Path
from datetime import datetime

import numpy as np
import court_filter,recovery,segments
from detector import Detector,background

def run(video,notify,model,limit=600,output=None,manual=None,preview=None):
    import cv2 as cv, court, movie, time
    started=time.perf_counter()
    out=Path(output or Path.home()/'BadmintonHeatmap'/'Results')/(video.stem[:22]+datetime.now().strftime('_CNN_%Y%m%d_%H%M%S_%f'))
    if not model.is_file():raise FileNotFoundError(str(model))
    cap=cv.VideoCapture(str(video))
    data=[];extras=[];colors={};guards=[];prev=None

    try:
        fps=cap.get(5);width=cap.get(3);total=int(cap.get(7))
        if not cap.isOpened() or not 1<=fps<=240 or total<=0:raise ValueError('Không đọc được thời lượng video.')
        goal=min(total,int(limit*fps+1e-5)) if limit else total
        if goal<fps*2:raise ValueError('Video quá ngắn.')
        points=[round(t*fps) for t in (manual or [])]
        if any(a>=b for a,b in zip([0]+points,points+[goal])):raise ValueError('Mốc đổi sân phải nằm trong thời lượng đã chọn và không trùng nhau.')
        out.mkdir(parents=True)
        notify(1,'Đang xác định nửa sân gần')
        for t in (0,goal/fps*.35,goal/fps*.7):
            try:
                uv,_=court.run(video,t,out)
                break
            except ValueError:continue
        else:raise ValueError('Không xác định được sân. Cần góc quay cố định và thấy rõ bốn góc sân.')
        H=cv.getPerspectiveTransform(uv,court.WORLD)
        notify(3,'Đang đọc mô hình')
        notify(3,'Đang lấy mẫu nền sân')
        bg=background(video,goal,cv)
        predictor=Detector(model,fps,H,bg,width,cap.get(4))
        screen=court_filter.CourtFilter(H,fps)
        for i in range(goal):
            ok,img=cap.read()
            if not ok:break
            gray=cv.cvtColor(cv.resize(img,(160,90)),cv.COLOR_BGR2GRAY)[23:,20:145]
            if i and np.mean(cv.absdiff(gray,prev)>32)>.06:guards.append(i)
            prev=gray
            rgb=cv.resize(img,(256,144),interpolation=cv.INTER_AREA)[:,:,::-1]
            group,extra=observe(predictor,screen,rgb,i,width,img.shape[0],guards,H,colors,img)
            data.append([group]);extras.append([extra])
            if preview and i%max(1,round(fps))==0:
                from PIL import Image,ImageDraw
                thumb=Image.fromarray(cv.cvtColor(img,cv.COLOR_BGR2RGB))
                thumb.thumbnail((960,540))
                if group:
                    sx,sy=thumb.width/width,thumb.height/img.shape[0]
                    coords=[round(u*scale) for u,scale in zip(group[0][-4:],(sx,sy,sx,sy))]
                    ImageDraw.Draw(thumb).rectangle(coords,outline='#58e4c2',width=3)
                preview(thumb,i/fps)
            if i%50==0:notify(4+62*i/goal,f'Theo dõi sân gần   •   {i:,} / {goal:,}')
    finally:cap.release()
    if len(data)<goal-2:raise RuntimeError('Video dừng sớm.')
    notify(67,'Đang tách các lượt sân gần')
    rows,cuts=segments.analyze(data,extras,colors,guards,fps,H,manual)
    notify(70,'Đang lưu từng Heatmap')
    segments.save(out,rows,cuts,fps,'Auto' if manual is None else 'Manual')
    with (out/'summary.txt').open('a',encoding='utf8') as f:
        f.write(f'\nNearCNN V3.1 + masked input | CPU | {net.PROFILE} | input {net.W}x{net.H} | weights {model.parent.name}/{model.name}\n')
    if sum(r['in_heatmap'] for r in rows)<len(rows)*.20:
        with (out/'summary.txt').open('a',encoding='utf8') as f:f.write('Độ phủ dưới 20%. Kiểm tra sân và thử Lite.\n')
    if not any(r['in_heatmap'] for r in rows):raise ValueError('Không có tọa độ hợp lệ trong sân gần. Kiểm tra góc sân và mô hình.')
    movie.make(video,out,rows,fps,notify,preview)
    elapsed=time.perf_counter()-started
    with (out/'summary.txt').open('a',encoding='utf8') as log:
        log.write(f'End-to-end CPU including video export: {elapsed:.2f} s, {len(rows)/elapsed:.2f} FPS\n')
    return out,len(cuts)+1

def observe(predictor,screen,rgb,i,width,height,guards,H,colors,img=None):
    group=[];extra=[]
    for l,t,r,b,tid,conf in predictor.infer(rgb,i,width,height,i in guards,img):
        u=(l+r)/2
        q=H@[u,b,1]
        if abs(q[2])<1e-6:continue
        x,y=q[:2]/q[2]
        if not (-.72<x<6.82 and 6.7<=y<14.11):continue
        issue='outside' if not (-.3<=x<=6.4 and y<=14) else 'low_conf' if conf<.35 else 'small' if b-t<height*.06 or r-l<width*.007 else ''
        c=[i,'NEAR',int(tid),conf,u,b,x,y,issue,0,l,t,r,b]
        if not issue:group.append(c)
        elif recovery.reserve(H,height,width,c):extra.append(c)
    group=screen.near(group,height)
    for c in group+extra:colors[id(c)]=court_filter.shirt(rgb[:,:,::-1],c[:-4]+[v*scale for v,scale in zip(c[-4:],[256/width,144/height]*2)])
    return group,extra
