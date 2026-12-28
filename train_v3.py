import csv, json, time, random, os
import torch
import numpy as np
from torch.utils.data import Dataset,DataLoader
import net,dataset,prepare,settings,measure
from architecture import NearV3,loss

class Images(Dataset):
    def __init__(self,items,aug=False):self.items,self.aug=items,aug
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        x,y=dataset.example(self.items[i]);y=y.copy()
        if self.aug:
            if random.random()<.5:x=x[:,::-1];y[0]=1-y[0]
            x=(x.astype('f')*random.uniform(.8,1.2)+random.uniform(-14,14)).clip(0,255).astype('uint8')
        return x.copy(),y
def loader(items,b,aug=False):
    return DataLoader(Images(items,aug),batch_size=b,shuffle=aug,num_workers=0,pin_memory=torch.cuda.is_available())

def score(out,y):
    a,q=net.decode(np.concatenate(out))
    y=np.concatenate(y)
    iou=net.iou(a,y)
    hit=((iou>=.5)&(q>=.35)).sum().item()
    n=len(y);p=int((q>=.35).sum())
    foot=(a[:,:2]-y[:,:2]+(a[:,2:]-y[:,2:])*[0,.5])*[1280,720]
    return dict(n=n,precision=hit/max(1,p),recall=hit/n,f1=2*hit/(n+p),mean_iou=float(iou.mean()),
                bottom_px=float(np.linalg.norm(foot,axis=1).mean()))
@torch.no_grad()
def evaluate(model,items,dev,b):
    model.eval();outs=[];labels=[];total=0.
    for x,y in loader(items,b):
        z=model(x.to(dev));total+=float(loss(z,y.to(dev)))*len(x)
        outs.append(z.cpu().numpy());labels.append(y.numpy())
    return dict(val_loss=total/len(items),**score(outs,labels))
def rank(r):return (r['f1']+r['mean_iou'])/2
def fit(name,data,root,b):
    torch.manual_seed(42);random.seed(42)
    model=NearV3(name).cuda()
    count=sum(p.numel() for p in model.parameters())
    print(name,count,'tham số | batch',b)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=35,eta_min=.00005)
    folder=root/name;folder.mkdir(exist_ok=True)
    file=folder/'near.npz'
    train=loader(data['train'],b,True)
    best=None
    with (folder/'history.csv').open('w',newline='') as f:
        for epoch in range(1,36):
            model.train();start=time.perf_counter();total=0.
            for x,y in train:
                opt.zero_grad(set_to_none=True)
                val=loss(model(x.cuda()),y.cuda())
                if not torch.isfinite(val):raise ValueError('Loss không hữu hạn')
                val.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                opt.step();total+=val.detach().item()*len(x)
            sched.step()
            r=dict(epoch=epoch,train_loss=total/len(train.dataset),**evaluate(model,data['val'],'cuda',b))
            r['seconds']=round(time.perf_counter()-start,2)
            if epoch==1:
                writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
            writer.writerow(r);f.flush()
            print(f"{name} {epoch}/35  IoU {r['mean_iou']:.4f}  F1 {r['f1']:.4f}  {r['seconds']}s")
            if best is None or rank(r)>rank(best):
                best=r.copy()
                model.export(folder/'temp.npz');os.replace(folder/'temp.npz',file)
            if epoch-best['epoch']>=7:break
    return dict(name=name,parameters=count,**best)

def smoke(folder,dev):
    for name in ['Medium','Large']:
        model=NearV3(name).to(dev)
        x=torch.randint(0,256,(2,net.H,net.W,3),dtype=torch.uint8,device=dev)
        y=torch.tensor([[.4,.6,.1,.3],[.6,.5,.2,.35]],device=dev)
        z=model(x);assert z.shape==(2,net.Y,net.X,5)
        loss(z,y).backward()
        model.cpu().eval()
        f=folder/'check.npz';model.export(f)
        restored=net.load(f)
        with torch.no_grad():torch.testing.assert_close(restored(x.cpu()),model(x.cpu()))
        f.unlink()
        print('OK',name,'forward, backward, CPU, npz',sum(p.numel() for p in model.parameters()))

def main():
    torch.set_num_threads(min(6,os.cpu_count() or 1))
    import tempfile
    from pathlib import Path
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    print('PyTorch',torch.__version__,dev)
    if dev=='cuda':print(torch.cuda.get_device_name())
    with tempfile.TemporaryDirectory() as t:smoke(Path(t),dev)
    if dev!='cuda':raise SystemExit('Không thấy CUDA trong môi trường badminton_train. Đã dừng trước khi train.')
    path=dataset.ROOT/'data/processed/player_detection_v2/data.yaml'
    if not path.exists():
        from tkinter import Tk,filedialog
        root=Tk();root.withdraw()
        path=filedialog.askopenfilename(title='Chọn data.yaml trong player_detection_v2')
        root.destroy()
        if not path:return
    data,out=prepare.inspect_data(path)
    print('Kết quả:',out)
    if input('Khung xanh đúng người gần? Nhập Y để train cả hai: ').strip().lower()!='y':return
    results=[]
    for name,initial in [('Medium',16),('Large',8)]:
        b=initial
        while b>=2:
            try:
                r=fit(name,data,out,b)
                break
            except torch.cuda.OutOfMemoryError:
                print('Thiếu VRAM. Giảm batch và train lại',name);b//=2
            torch.cuda.empty_cache()
        else:raise RuntimeError('Thiếu VRAM ngay cả với batch 2')
        model=net.load(out/name/'near.npz')
        x=np.stack([dataset.example(i)[0] for i in data['val'][:10]])
        r['cpu_ms_median'],r['cpu_ms_p95']=measure.speed(model,x)
        results.append(r)
        (out/'validation.json').write_text(json.dumps(results,indent=2))
        print(r)
    lite=net.load(dataset.ROOT/'near.npz')
    outs=[];ys=[]
    for x,y in loader(data['val'],16):
        outs.append(net.forward(lite,x.numpy()));ys.append(y.numpy())
    base=dict(name='Lite',**score(outs,ys))
    base['cpu_ms_median'],base['cpu_ms_p95']=measure.speed(lite,x.numpy())
    results.append(base)
    winner=max(results,key=lambda r:(rank(r),-r['cpu_ms_median']))
    name=winner['name']
    checkpoint=(dataset.ROOT if name=='Lite' else out/name)/'near.npz'
    model=net.load(checkpoint)
    summary=dict(validation=results,selected=name,criterion='mean of F1 and mean IoU on validation')
    if 'test' in data:
        outs=[];ys=[]
        for x,y in loader(data['test'],8):
            outs.append(net.forward(model,x.numpy()));ys.append(y.numpy())
        summary['test']=score(outs,ys)
    (out/'comparison.json').write_text(json.dumps(summary,indent=2))
    settings.remember(checkpoint)
    print('Đã chọn',name,'|',out/'comparison.json')
    if os.name=='nt':os.startfile(str(out))
if __name__=='__main__':main()
