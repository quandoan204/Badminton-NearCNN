import numpy as np,time,net
from PIL import Image,ImageDraw
def metrics(p,x,y):
    pred,q=net.decode(np.concatenate([net.forward(p,x[a:a+24]) for a in range(0,len(x),24)]))
    ov=net.iou(pred,y)
    hits=(ov>=.5)&(q>=.35)
    tp=int(hits.sum());fp=int((q>=.35).sum())-tp;fn=len(y)-tp
    # Proxy for the point on the ground, normalized to the reference image, not metres.
    px=np.abs(pred[:,:2]+pred[:,2:]*[0,.5]-y[:,:2]-y[:,2:]*[0,.5])*[1280,720]
    stats=dict(n=len(y),mean_iou=float(ov.mean()),precision=tp/max(1,tp+fp),recall=tp/len(y),
       f1=2*tp/max(1,2*tp+fp+fn),bottom_center_error_px_1280x720=float(np.linalg.norm(px,axis=1).mean()))
    return stats,pred,q,ov
def speed(p,x):
    times=[]
    for i in range(110):
        im=x[i%len(x)][None]
        start=time.perf_counter_ns()
        net.decode(net.forward(p,im))
        if i>=10:times.append((time.perf_counter_ns()-start)/1e6)
    return float(np.median(times)),float(np.percentile(times,95))
def compare(x,y,pred,q,ov,path):
    img=Image.new('RGB',(1280,4*206),'#0c1625')
    for j,i in enumerate(np.linspace(0,len(y)-1,min(16,len(y)),dtype=int)):
        sub=Image.fromarray(x[i]).resize((320,180))
        d=ImageDraw.Draw(sub)
        for (cx,cy,w,h),c in ((y[i],'yellow'),(pred[i],'cyan')):
            d.rectangle(((cx-w/2)*320,(cy-h/2)*180,(cx+w/2)*320,(cy+h/2)*180),outline=c,width=2)
        a=j%4*320;b=j//4*206;img.paste(sub,(a,b))
        ImageDraw.Draw(img).text((a+4,b+182),f'IoU {ov[i]:.2f}    score {q[i]:.2f}',fill='white')
    img.save(path)
