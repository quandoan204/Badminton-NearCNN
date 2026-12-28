"""Find outer doubles lines in fixed end-on badminton footage. Requires numpy and opencv-python."""
import argparse
from pathlib import Path
from datetime import datetime
import cv2 as cv
import numpy as np

WORLD=np.float32([[0,0],[6.10,0],[6.10,13.40],[0,13.40]])
def sample(cap,start):
    cap.set(cv.CAP_PROP_POS_MSEC,start*1000)
    frames=[]
    for i in range(91):
        if not cap.grab(): break
        if i%10==0:
            ok,f=cap.retrieve()
            if ok: frames.append(cv.resize(f,(1280,720)))
    if not frames: raise ValueError('Cannot decode video')
    return np.median(frames,axis=0).astype('uint8'),frames[0]

def lines(image):
    h,s,v=cv.split(cv.cvtColor(image,cv.COLOR_BGR2HSV))
    mask=np.uint8((s<73)&(v>155))*255
    # Favour bright narrow stripes over plain light backgrounds.
    g=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    contrast=cv.morphologyEx(g,cv.MORPH_TOPHAT,np.ones((21,21),np.uint8))
    mask[contrast<14]=0
    ys=mask.sum(axis=1)/255
    peaks=[]
    for y in np.argsort(-ys):
        if ys[y]<105 or y<115 or any(abs(y-p)<8 for p in peaks):continue
        peaks.append(int(y))
        if len(peaks)==16:break
    hough=cv.HoughLinesP(mask,1,np.pi/720,threshold=55,minLineLength=78,maxLineGap=25)
    left,right=[],[]
    if hough is not None:
        for x1,y1,x2,y2 in sorted(hough.reshape(-1,4),key=lambda r:-abs(int(r[3]-r[1]))):
            if abs(y2-y1)<62:continue
            k=(x2-x1)/(y2-y1)
            if not .035<abs(k)<1.65:continue
            b=x1-k*y1
            bank=left if k<0 else right
            if (k<0 and b+500*k>610) or (k>0 and b+500*k<670):continue
            if len(bank)<10 and not any(abs(b+500*k-d-500*m)<14 and abs(m-k)<.075 for m,d in bank):
                bank.append((float(k),float(b)))
    return mask,peaks,left,right

def template():
    seg=[((x,0),(x,13.4)) for x in (0,.46,5.64,6.1)]
    seg+=[((0,y),(6.1,y)) for y in (0,.76,4.72,8.68,12.64,13.4)]
    seg+=[((3.05,0),(3.05,4.72)),((3.05,8.68),(3.05,13.4))]
    return np.float32([np.linspace(a,b,64) for a,b in seg])

def detect(img):
    mask,peaks,left,right=lines(img)
    grid=template()
    dist=cv.distanceTransform(255-mask,cv.DIST_L2,3)
    def score(p):
        mat=cv.getPerspectiveTransform(WORLD,p)
        uv=cv.perspectiveTransform(grid,mat)
        x,y=np.rint(uv).astype(int).transpose(2,0,1)
        d=dist[y.clip(0,719),x.clip(0,1279)]
        d[(x<0)|(x>=1280)|(y<0)|(y>=720)]=100
        return float(np.mean(np.exp(-.5*(d/3)**2)))
    best=0
    corners=None
    for k,b in left:
        for m,d in right:
            for a in peaks:
                for z in peaks:
                    if z-a<155 or z<400 or a>520:continue
                    l,r=k*a+b,m*a+d
                    L,R=k*z+b,m*z+d
                    if not (0<=L<l<r<R<1280 and r-l>215 and R-L>425 and 390<(l+r)/2<890):continue
                    p=np.float32([[l,a],[r,a],[R,z],[L,z]])
                    s=score(p)
                    if s>best:best,corners=s,p
    if corners is None or best<.67:raise ValueError(f'Court not reliable. Line support {best:.2f}')
    return corners,best

def run(video,start=0,root=None):
    cap=cv.VideoCapture(str(video))
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open {video}')
        scale=np.array([cap.get(3)/1280,cap.get(4)/720])
        background,frame=sample(cap,start)
    finally: cap.release()
    p,s=detect(background)
    uv=(p*scale).astype('float32')
    out=(root or video.parent)/('court_'+video.stem[:16]+datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    np.savetxt(out/'corners_auto.csv',uv,delimiter=',',header='u_px,v_px',comments='',fmt='%.3f')
    np.savetxt(out/'homography.csv',cv.getPerspectiveTransform(uv,WORLD),delimiter=',')
    grid=cv.perspectiveTransform(template(),cv.getPerspectiveTransform(WORLD,p))
    overlay=frame.copy()
    for line in grid:cv.polylines(overlay,[np.rint(line).astype('int32')],False,(67,250,255),2,cv.LINE_AA)
    frame=cv.addWeighted(overlay,.75,frame,.25,0)
    for i,(x,y) in enumerate(np.int32(np.rint(p))):
        cv.circle(frame,(x,y),6,(0,0,240),-1)
        cv.putText(frame,str(i+1),(int(x)-10,int(y)-15),0,.85,(0,235,255),2)
    cv.rectangle(frame,(0,0),(525,48),(42,25,12),-1)
    cv.putText(frame,f'COURT   /   LINE SUPPORT {s:.3f}   /   {start:g} s',(15,32),0,.7,(255,255,255),2)
    (out/'court_preview.jpg').write_bytes(cv.imencode('.jpg',frame)[1].tobytes())
    print('Line support:',round(s,3),'Output:',out)
    return uv,out

