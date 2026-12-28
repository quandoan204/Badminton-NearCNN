from PIL import Image,ImageDraw,ImageFont
from palette import Density,paint,legend
from functools import lru_cache
@lru_cache(None)
def font(size,bold=False):
    for face in (('arialbd.ttf','DejaVuSans-Bold.ttf') if bold else ('arial.ttf','DejaVuSans.ttf')):
        try:return ImageFont.truetype(face,size)
        except OSError:pass
    return ImageFont.load_default()
def clock(t):
    q=round(t*100)
    return f'{q//6000:02d}:{q//100%60:02d}.{q%100:02d}'
mint='#58e4c2';muted='#b7c9db';ink='#f0f6ff'
def label(im,x,y,msg,size,color=ink,bold=False,anchor='mm'):
    ImageDraw.Draw(im).text((x,y),msg,font=font(size,bold),fill=color,anchor=anchor)
class Report:
    def __init__(self,fps):
        self.fps=fps;self.heat=Density(fps);self.count=0
    def update(self,row):
        if row['x_v3']!='' and 0<=float(row['x_v3'])<=6.1 and 6.7<=float(row['y_v3'])<=13.4:
            self.heat.add(0,float(row['x_v3']),float(row['y_v3']));self.count+=1
    def court(self,im,x,y,w):
        unit=w/6.1;h=round(6.7*unit);pad=round(unit)
        field=Image.fromarray(paint(self.heat.maps[0,20:154,20:142])).resize((w,h))
        im.paste(field,(x,y))
        d=ImageDraw.Draw(im)
        for a in (0,.46,5.64,6.1):
            u=x+round(a*unit);d.line((u,y,u,y+h),muted,2)
        for a in (0,1.98,5.94,6.7):
            v=y+round(a*unit);d.line((x,v,x+w,v),ink if not a else muted,4 if not a else 2)
        d.line((x+w//2,y+round(1.98*unit),x+w//2,y+h),muted,2)
        label(im,x+w//2,y-21,'LƯỚI',16,muted,True)
    def bar(self,im,x,y,w):
        im.paste(Image.fromarray(legend(w)).resize((w,10)),(x,y))
        for j,s in enumerate(['0','1','8','30','80','200+']):label(im,x+j*w/5,y+26,s,14,muted)
    def card(self,k,a,b):
        im=Image.new('RGB',(700,900),'#0c1625')
        self.court(im,106,194,488)
        label(im,350,36,f'SÂN GẦN    /    LƯỢT {k:02d}',28,mint,True)
        label(im,350,83,clock(a/self.fps)+'  –  '+clock(b/self.fps),22)
        self.bar(im,106,819,488)
        label(im,350,882,f'Có vị trí {self.count/self.fps:.2f} giây   •   Đỉnh {self.heat.maps[0,20:154,20:142].max():.2f} s/m²' if self.count else 'Không có vị trí hợp lệ',18)
        return im

class Display:
    def __init__(self,n,fps):
        self.n=n;self.fps=fps;self.segment=0
    def frame(self,source,i,row):
        if row['segment']!=self.segment:
            self.segment=row['segment'];self.report=Report(self.fps)
        self.report.update(row)
        im=Image.new('RGB',(1440,640),'#0c1625')
        w,h=source.size;ratio=min(948/w,534/h);W,H=round(w*ratio),round(h*ratio)
        x,y=494-W//2,322-H//2
        im.paste(source.resize((W,H),Image.Resampling.BILINEAR),(x,y))
        label(im,20,28,'BADMINTON    /    SÂN GẦN',22,mint,True,'lm')
        label(im,20,613,clock(i/self.fps)+'   /   '+clock(self.n/self.fps),18,muted,False,'lm')
        self.report.court(im,1047,134,305)
        label(im,1200,44,f'HEATMAP    /    LƯỢT {int(self.segment):02d}',22,mint,True)
        self.report.bar(im,1047,535,305)
        label(im,1200,600,f'{self.report.count/self.fps:.2f} giây   •   s/m²',17,muted)
        d=ImageDraw.Draw(im)
        if row['box_display']!='none':
            l,t,r,b=[float(row[k]) for k in ('left_px','top_px','right_px','bottom_px')]
            a,c=[x+max(0,min(W-1,round(z*ratio))) for z in (l,r)]
            u,v=[y+max(0,min(H-1,round(z*ratio))) for z in (t,b)]
            est=row['method_v3']=='interpolated';color='#ffcd51' if est else mint
            d.rectangle((a,u,c,v),outline=color,width=3)
            d.text((a,max(y,u-21)),f'L{int(self.segment):02d}'+(' EST' if est else ''),fill=color,font=font(16,True),stroke_width=2,stroke_fill='#07141e')
        return im
