import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import tkinter as tk
from tkinter import filedialog,messagebox,simpledialog
import threading,time,queue,traceback
from pathlib import Path
import numpy as np
from PIL import Image,ImageTk
import ui,pipeline,segments,settings

OUTPUT=Path.home()/'BadmintonHeatmap'/'Results'
class Stopped(Exception):pass

class State:
    links=[('heat','Heatmap','heatmap.png'),('demo','Video demo','demo.mp4'),('coords','Tọa độ CSV','positions.csv'),('stats','Thống kê','tracking.html'),('folder','Mở thư mục','')]
    def __init__(self):
        self.light=self.running=False
        self.focus=self.hover=None
        self.hits={}
        self.cancel=threading.Event()
        self.video=self.folder=self.source=self.image=self.cache=None
        self.limit=600;self.side=0;self.manual=None
        self.frame_time='00:00';self.pct=0;self.note='Chờ chọn video';self.info=''
        self.profile='Large';self.model=settings.HERE/'Large'/'near.npz'
        self.model=settings.locate() or self.model
        try:self.profile=self.read_model(self.model)
        except Exception:self.profile='Chưa chọn'
    def read_model(self,path):
        with np.load(path,allow_pickle=False) as z:
            name=str(z['profile'])
            if (str(z['architecture']),name) not in [('NearV3','Medium'),('NearV3','Large'),('NearCNN_RF1','Lite'),('NearCNN_RF1','Plus')]:
                raise ValueError('Tệp không đúng kiến trúc NearCNN.')
        return name
    def timing(self):
        if not self.running:return ''
        elapsed=time.monotonic()-self.started
        eta='Đang ước tính'
        if self.pct>=6 and elapsed>=5:
            eta='Còn khoảng '+ui.clock(elapsed*(100-self.pct)/self.pct)
        return f'{self.pct:.0f}%   ·   Đã chạy {ui.clock(elapsed)}   ·   {eta}'
    def result(self,path):
        n,v,inter,turns=settings.inspect(path)
        maps=[path/'heatmap.png']
        if turns>1:maps+=sorted(path.glob('Luot_*/heatmap.png'),key=lambda p:int(p.parent.name.split('_')[-1]))
        with Image.open(maps[0]) as im:self.image=im.convert('RGB')
        log=path/'summary.txt'
        info=log.read_text(encoding='utf-8-sig',errors='replace') if log.exists() else ''
        import re
        found=re.search(r'CPU \| (\w+) \|',info)
        self.origin=found[1] if found else ''
        self.summary=f'{turns} lượt sân   /   Độ phủ {v/n:.2%}   /   {v:,} trên {n:,} khung   /   {inter:,} khung nội suy'
        self.maps=maps;self.folder=path;self.index=0;self.cache=None
        self.pct=100
    @property
    def viewname(self):
        if self.index:return 'Lượt '+str(self.index)+' / '+str(len(self.maps)-1)
        return (self.origin+'   /   ' if self.origin else '')+self.folder.name
    def page(self,key):
        j=0 if key=='all' else (self.index+(1 if key=='next' else -1))%len(self.maps)
        with Image.open(self.maps[j]) as im:self.image=im.convert('RGB')
        self.index=j;self.cache=None
    def reset_view(self):
        self.image=self.source;self.folder=None;self.cache=None;self.pct=0
        self.note='Sẵn sàng phân tích' if self.video else 'Chờ chọn video'

class App(State):
    def __init__(self,w):
        super().__init__()
        self.w=w;self.q=queue.Queue();self.closing=False;self.draw_id=None
        w.title('NearCNN  •  Heatmap sân gần')
        w.geometry(f'{min(w.winfo_screenwidth()-50,1210)}x{min(w.winfo_screenheight()-92,790)}')
        w.minsize(min(870,w.winfo_screenwidth()-20),min(560,w.winfo_screenheight()-85))
        self.canvas=tk.Canvas(w,bg='#0c1625',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.item=self.canvas.create_image(0,0,anchor='nw')
        self.canvas.bind('<Configure>',lambda e:self.refresh())
        self.canvas.bind('<Motion>',self.motion)
        self.canvas.bind('<Button-1>',self.click)
        w.bind('<Tab>',self.tab);w.bind('<Shift-Tab>',self.tab)
        w.bind('<Return>',self.enter);w.bind('<space>',self.enter)
        w.bind('<Control-o>',lambda e:self.action('video' if 'video' in self.hits else 'browse') if not self.running else None)
        w.bind('<Escape>',lambda e:self.stop() if self.running else None)
        w.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh();self.poll()
    def refresh(self):
        if self.draw_id is None:self.draw_id=self.w.after(16,self.paint)
    def paint(self):
        self.draw_id=None
        w,h=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        if min(w,h)<20:return
        scale=min(w/1000,h/674,max(1,min(w/1250,h/790)))
        self.sx,self.sy=round(w/scale)/w,round(h/scale)/h
        im=ui.render(self,round(w/scale),round(h/scale))
        if im.size!=(w,h):im=im.resize((w,h),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(im);self.canvas.itemconfig(self.item,image=self.photo)
    def at(self,e):
        if not self.hits:return
        x,y=e.x*self.sx,e.y*self.sy
        return next((k for k,(l,t,r,b) in self.hits.items() if l<=x<=r and t<=y<=b),None)
    def motion(self,e):
        key=self.at(e)
        if key!=self.hover:
            self.hover=key;self.canvas.config(cursor='hand2' if key else '');self.refresh()
    def click(self,e):
        self.focus=None;self.action(self.at(e))
    def tab(self,e):
        keys=list(self.hits)
        if keys:
            j=keys.index(self.focus) if self.focus in keys else (0 if e.state&1 else -1)
            self.focus=keys[(j+(-1 if e.state&1 else 1))%len(keys)];self.refresh()
        return 'break'
    def enter(self,e):
        if self.focus in self.hits:self.action(self.focus)
        return 'break'
    def action(self,key):
        if not key:return
        if key not in self.hits:return
        try:
            if key in ('dark','light'):self.light=key=='light'
            elif self.running:
                if key=='run':self.stop()
            elif key in ('video','browse'):self.pick()
            elif key=='old':
                path=filedialog.askdirectory(title='Chọn thư mục có heatmap.png và positions.csv',initialdir=str(OUTPUT if OUTPUT.exists() else Path.home()))
                if path:
                    self.result(Path(path));self.video=self.source=None;self.manual=None;self.side=0
            elif key in ('Lite','Large','custom'):
                if key=='custom':
                    f=filedialog.askopenfilename(title='Chọn trọng số NearCNN',filetypes=[('NearCNN','*.npz')])
                    if not f:return
                    path=Path(f)
                else:path=settings.HERE/('Large/near.npz' if key=='Large' else 'near.npz')
                name=self.read_model(path)
                if key!='custom' and name!=key:raise ValueError('Tệp không đúng mô hình đã chọn.')
                self.profile=name;self.model=path
                try:settings.remember(path)
                except OSError:pass
                if not self.folder:self.note='Đã chọn '+name+'  ·  Lọc nền'
            elif key in ('0','30','600'):self.limit=int(key)
            elif key in ('side1','times'):
                raw=simpledialog.askstring('Mốc đổi sân','Nhập phút:giây tính từ đầu video, ví dụ 04:10, 08:35.',initialvalue=', '.join(f'{int(t//60):02d}:{t%60:05.2f}' for t in self.manual or []),parent=self.w)
                if raw is None:return
                marks=segments.parse(raw)
                if not marks:raise ValueError('Nhập ít nhất một mốc hoặc chọn Tự động / Không đổi.')
                self.manual=marks;self.side=1
            elif key in ('side0','side2'):
                self.side=int(key[-1]);self.manual=None if self.side==0 else []
            elif key in ('prev','all','next'):self.page(key)
            elif key=='run':self.start()
            elif self.folder:
                file=self.maps[self.index] if key in ('map','heat') else self.folder/next(f for k,t,f in self.links if key==k)
                os.startfile(str(file))
        except Exception as exc:messagebox.showerror('NearCNN',str(exc),parent=self.w)
        finally:self.refresh()
    def pick(self):
        f=filedialog.askopenfilename(title='Chọn video gốc',filetypes=[('Video','*.mp4 *.avi *.mkv *.mov *.m4v'),('Tất cả','*.*')])
        if not f:return False
        import cv2 as cv
        cap=cv.VideoCapture(f)
        try:
            ok,img=cap.read();fps=cap.get(5);n=int(cap.get(7))
            if not ok or not 1<=fps<=240 or n<=0:raise ValueError('Không đọc được video. Hãy chọn lại video gốc.')
        finally:cap.release()
        if self.video and self.video!=Path(f):self.side=0;self.manual=None
        self.video=Path(f);self.length=n/fps;self.fps=fps
        self.source=Image.fromarray(cv.cvtColor(img,cv.COLOR_BGR2RGB))
        self.info=f'{ui.clock(self.length)}    /    {img.shape[1]} × {img.shape[0]}    /    {fps:.2f} FPS'
        self.reset_view();return True
    def start(self):
        if not self.video:
            self.pick();return
        self.read_model(self.model)
        if self.manual and self.manual[-1]>=min(self.limit or self.length,self.length):
            raise ValueError('Mốc đổi sân vượt thời lượng đã chọn. Hãy sửa mốc hoặc tăng thời lượng.')
        self.reset_view();self.cancel.clear();self.frame_time='00:00';self.running=True;self.started=time.monotonic()
        self.focus=None;self.note='Đang chuẩn bị video'
        threading.Thread(target=self.worker,args=(self.video,self.limit,self.model,self.manual),daemon=True).start()
    def worker(self,video,limit,model,manual):
        def notify(p,s):
            if self.cancel.is_set():raise Stopped()
            self.q.put(('progress',p,s))
        def preview(im,t):
            if self.cancel.is_set():raise Stopped()
            self.q.put(('frame',t,im))
        try:
            out,_=pipeline.run(video,notify,model,limit,OUTPUT,manual,preview)
            self.q.put(('done',100,out))
        except Stopped:self.q.put(('stop',0,'Đã dừng. Có thể chạy lại video này.'))
        except Exception as e:
            traceback.print_exc();self.q.put(('error',0,str(e)))
    def poll(self):
        changed=False
        while not self.q.empty():
            what,value,msg=self.q.get();changed=True
            if what=='frame':
                self.frame_time=ui.clock(value);self.image=msg;self.cache=None;continue
            self.pct=value
            if what=='progress':
                if not self.cancel.is_set():self.note=msg
                continue
            self.running=False;self.cancel.clear()
            if self.closing:self.w.destroy();return
            if what=='done':
                try:self.result(msg)
                except Exception as e:
                    self.note='Đã lưu kết quả';messagebox.showerror('Mở kết quả',str(e)+'\n'+str(msg))
            else:
                self.image=self.source;self.cache=None
                self.note=msg if what=='stop' else 'Phân tích chưa hoàn tất'
                if what=='error':messagebox.showerror('Lỗi phân tích',msg)
        if changed or self.running and int(time.monotonic())!=getattr(self,'tick',0):self.refresh()
        self.tick=int(time.monotonic());self.w.after(120,self.poll)
    def stop(self):
        if not self.cancel.is_set() and messagebox.askyesno('Dừng phân tích','Dừng lần chạy này? Kết quả chưa hoàn tất có thể còn trong thư mục riêng.'):
            if self.running:self.cancel.set();self.note='Đang dừng an toàn…';self.refresh()
    def close(self):
        if self.running:
            self.stop()
            if self.running:self.closing=self.cancel.is_set()
            else:self.w.destroy()
        else:self.w.destroy()

if __name__=='__main__':
    import ctypes
    if os.name=='nt':
        try:ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:pass
    root=tk.Tk();App(root);root.mainloop()
