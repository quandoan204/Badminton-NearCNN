"""NearCNN. NHWC, CPU inference and a small NumPy reference trainer."""
import numpy as np
PROFILES={'Medium':(192,320,16),'Large':(256,416,28),'Lite':(96,160,32),'Plus':(128,224,48)}
def configure(name):
    global PROFILE,H,W,Y,X,SHAPES,grid,C
    PROFILE=name
    H,W,C=PROFILES[name]
    Y,X=H//8,W//8
    SHAPES=[(4,4,3,C//2),(2,2,C//2,C),(3,3,C+2,C),(3,3,C,C),(1,1,C,5)]
    grid=np.stack(np.meshgrid(np.linspace(-1,1,X),np.linspace(-1,1,Y)),-1).astype('f')
configure('Lite')
def init(seed=42):
    rng=np.random.default_rng(seed);p=[]
    for h,w,c,k in SHAPES:
        p.extend([rng.standard_normal((h*w*c,k),dtype='f')*np.float32((2/(h*w*c))**.5),np.zeros(k,'f')])
    p[-2]*=.1;p[-1][0]=-3
    return p
def save(path,p):
    np.savez(path,architecture='NearCNN_RF1',profile=PROFILE,**{f'p{i}':a for i,a in enumerate(p)})
def load(path):
    with np.load(path,allow_pickle=False) as z:
        if 'architecture' in z and str(z['architecture'])=='NearV3':
            from architecture import restore
            return restore(z)
        if 'architecture' not in z or str(z['architecture'])!='NearCNN_RF1':raise ValueError('Chọn near.npz mới được train bằng NearCNN_RF.')
        configure(str(z['profile']))
        params=[z[f'p{i}'].astype('f') for i in range(10)]
    if any(a.shape!=b.shape or not np.isfinite(a).all() for a,b in zip(params,init())):raise ValueError('Sai trọng số NearCNN')
    return params

def cols(x,k):
    n,h,w,c=x.shape
    if k==3:
        z=np.pad(x,((0,0),(1,1),(1,1),(0,0)))
        return np.concatenate([z[:,i:i+h,j:j+w] for i in range(3) for j in range(3)],3)
    return x.reshape(n,h//k,k,w//k,k,c).transpose(0,1,3,2,4,5).reshape(n,h//k,w//k,-1)
def forward(p,images,cache=None):
    if hasattr(p,'predict'):return p.predict(images)
    x=images.astype('f')/127.5-1
    for i,(k,_,c,d) in enumerate(SHAPES):
        if i==2:x=np.concatenate([x,np.broadcast_to(grid,(len(x),Y,X,2))],3)
        a=cols(x,k);z=a@p[2*i]+p[2*i+1]
        x=np.maximum(z,z*.1) if i<4 else z
        if cache is not None:cache.append((a,x))
    return x
def backward(p,cache,g):
    grads=[None]*10
    for i in reversed(range(5)):
        a,x=cache[i];n,h,w,d=x.shape
        if i<4:g*=np.where(x>0,1.,.1).astype('f')
        ga=g.reshape(-1,d)
        grads[2*i]=a.reshape(n*h*w,-1).T@ga
        grads[2*i+1]=ga.sum(0)
        if not i:break
        k,_,c,_=SHAPES[i];u=g@p[2*i].T
        if k==3:
            v=np.zeros((n,h+2,w+2,c),'f')
            for t in range(9):v[:,t//3:t//3+h,t%3:t%3+w]+=u[:,:,:,t*c:(t+1)*c]
            g=v[:,1:-1,1:-1,:C]
        else:g=u.reshape(n,h,w,k,k,c).transpose(0,1,3,2,4,5).reshape(n,h*k,w*k,c)
    return grads
anchor=np.array([.091,.35],'f')
def target(y):
    xy=y[:,:2]*[X,Y]
    ij=np.clip(xy.astype(int),0,[X-1,Y-1])
    tar=np.c_[xy-ij-.5,np.log(np.maximum(.001,y[:,2:])/anchor)].astype('f')
    return (np.arange(len(y)),ij[:,1],ij[:,0]),tar
def gradient(out,y):
    idx,t=target(y)
    g=np.zeros_like(out)
    q=1/(1+np.exp(-out[...,0].clip(-30,30)))
    g[...,0]=q**2*2
    g[...,0][idx]=q[idx]-1
    delta=out[idx][:,1:]-t
    g[...,1:][idx]=np.clip(delta,-.25,.25)*2
    return g/len(y)
def decode(out):
    n=len(out);j=out[...,0].reshape(n,-1).argmax(1)
    z=out[np.arange(n),j//X,j%X]
    xy=(np.stack([j%X,j//X],1)+.5+z[:,1:3].clip(-.75,.75))/[X,Y]
    wh=anchor*np.exp(z[:,3:5].clip(-2,1.2))
    return np.c_[xy,wh],1/(1+np.exp(-z[:,0].clip(-30,30)))
def iou(a,b):
    r=np.minimum(a[:,:2]+a[:,2:]/2,b[:,:2]+b[:,2:]/2)
    l=np.maximum(a[:,:2]-a[:,2:]/2,b[:,:2]-b[:,2:]/2)
    inter=np.prod(np.maximum(r-l,0),1)
    return inter/(np.prod(a[:,2:],1)+np.prod(b[:,2:],1)-inter+1e-8)
