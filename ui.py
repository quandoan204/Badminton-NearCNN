"""The window and the offline layout tests use the same renderer."""
from PIL import Image,ImageDraw,ImageFont,ImageOps
from functools import lru_cache
import os,math
from pathlib import Path

@lru_cache(None)
def face(size,bold=False):
    root=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    for f in (root/('seguisb.ttf' if bold else 'segoeui.ttf'),root/('arialbd.ttf' if bold else 'arial.ttf'),
              'LiberationSans-'+('Bold' if bold else 'Regular')+'.ttf','DejaVuSans.ttf'):
        try:return ImageFont.truetype(str(f),size)
        except OSError:pass
    return ImageFont.load_default()
def clock(s):
    m,s=divmod(max(0,round(s)),60)
    return f'{m:02d}:{s:02d}' if m<60 else f'{m//60}:{m%60:02d}:{s:02d}'
def clipped(txt,limit,f):
    if f.getlength(txt)<=limit:return txt
    while txt and f.getlength(txt+'…')>limit:txt=txt[:-1]
    return txt+'…'

def render(a,W,H):
    bg,panel,base,line,ink,mute,accent,soft,hover,off=(
        ('#f1f5f8','#ffffff','#f4f8fa','#d3dfe6','#102b40','#52687b','#007760','#d9f5eb','#e6eff4','#91a3ae') if a.light else
        ('#0c1625','#132338','#0c1b2d','#294059','#f1f6fc','#a8bbce','#58e4c2','#153d40','#203951','#70859d'))
    im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im);a.hits={}
    def box(x,y,w,h,fill,border=None,r=9):
        d.rounded_rectangle((x,y,x+w,y+h),radius=r,fill=fill,outline=border)
    def text(x,y,s,sz=15,c=ink,b=False,mid=False,mx=None):
        f=face(sz,b)
        if mx:s=clipped(str(s),mx,f)
        d.text((x,y),str(s),font=f,anchor='mm' if mid else 'lm',fill=c)
    def rule(x,y,x2):d.line((x,y,x2,y),line)
    def hit(key,x,y,w,h):
        a.hits[key]=(x,y,x+w,y+h)
        if key==a.focus:box(x-2,y-2,w+4,h+4,None,accent)
    def btn(key,x,y,w,h,label,on=False,primary=False,enabled=True,size=14):
        over=a.hover==key and enabled
        fill=accent if primary and enabled else soft if on else hover if over else base
        color=bg if primary and enabled else accent if on else ink if enabled else off
        box(x,y,w,h,fill,accent if on or over else line,8)
        text(x+w/2,y+h/2,label,size,color,True,True,w-8)
        if enabled:hit(key,x,y,w,h)
    def mark(x,y):
        box(x,y,36,36,accent,None,10)
        d.line((x+9,y+24,x+13,y+9,x+28,y+9,x+24,y+24,x+9,y+24),bg,2)
        d.line((x+11,y+16,x+26,y+16),bg,2)
        d.line((x+18,y+16,x+16,y+24),bg,2)
        d.ellipse((x+21,y+11,x+24,y+14),fill=bg)
    busy=a.running;done=a.folder is not None
    mark(24,17);text(71,34,'NearCNN',23,ink,True)
    text(191,36,'Heatmap sân gần',15,mute)
    btn('old',W-352,17,166,36,'Mở kết quả cũ',enabled=not busy)
    btn('dark',W-169,17,70,36,'Tối',not a.light)
    btn('light',W-94,17,70,36,'Sáng',a.light)
    rule(0,69,W)
    R=W-356; L=24;B=H-106;Y=88
    box(L,Y,R-42,B-Y,panel,line,14)
    box(R,Y,332,B-Y,panel,line,14)
    text(44,119,'Heatmap' if done else 'Đang xử lý' if busy else 'Video đầu vào',19,ink,True)
    if busy:text(R-185,119,'Xem trước  ·  '+a.frame_time,14,accent,True)
    elif done or a.video:btn('video',R-181,102,143,34,'Đổi video' if a.video else 'Chọn video')
    vx,vy,vw,vh=40,150,R-74,B-150-71
    box(vx,vy,vw,vh,'#0c1625' if done else base,line,10)
    source=a.image
    if source is None:
        cx=vx+vw//2;cy=vy+vh//2
        # Court glyph
        x=cx-54;y=cy-103
        box(x,y,108,74,soft,accent,2)
        for i in (8,37,66):d.line((x,y+i,x+108,y+i),accent,1)
        for i in (13,54,95):d.line((x+i,y,x+i,y+74),accent,2 if i==54 else 1)
        for u,v,r in [(78,52,8),(27,24,5)]:
            d.ellipse((x+u-r,y+v-r,x+u+r,y+v+r),fill=accent)
        text(cx,cy+3,'Chọn video để bắt đầu',22,ink,True,True)
        text(cx,cy+34,'Dùng video đánh đơn, máy quay cố định và thấy rõ bốn góc sân.',14,mute,False,True,vw-20)
        btn('browse',cx-94,cy+62,188,42,'+  Chọn video',primary=True,enabled=not busy,size=16)
    else:
        size=(vw-4,vh-4)
        if a.cache is None or a.cache[:2]!=(id(source),size):
            a.cache=(id(source),size,ImageOps.contain(source,size,Image.Resampling.LANCZOS))
        photo=a.cache[2];im.paste(photo,(vx+(vw-photo.width)//2,vy+(vh-photo.height)//2))
        if done:hit('map',vx,vy,vw,vh)
    if done:
        text(43,B-37,a.viewname,15,ink,True,mx=vw-275 if len(a.maps)>1 else vw-10)
        if len(a.maps)>1:
            btn('prev',R-290,B-54,65,35,'Trước')
            btn('all',R-218,B-54,105,35,'Tổng hợp',a.index==0)
            btn('next',R-106,B-54,65,35,'Sau')
    elif a.video:
        text(44,B-43,a.video.name,16,ink,True,mx=vw-10)
        text(44,B-20,a.info,14,mute,mx=vw-10)
    else:
        text(44,B-34,'MP4   /   AVI   /   MKV   /   MOV   /   M4V',13,mute,True)
    x=R+20
    text(x,119,'Thiết lập phân tích',19,ink,True)
    text(x+256,119,'CPU',13,accent,True)
    rule(x,146,x+292)
    text(x,169,'Mô hình',15,ink,True)
    if not busy:
        text(x+208,169,'Tệp khác…',13,accent,True)
        hit('custom',x+199,154,93,30)
    for j,(name,desc) in enumerate([('Large','Chi tiết'),('Lite','Nhanh')]):
        k=x+j*150;sel=a.profile==name
        box(k,190,142,61,soft if sel else hover if a.hover==name else base,accent if sel else line)
        text(k+13,208,name,16,accent if sel else ink,True)
        text(k+13,232,desc,13,mute)
        d.ellipse((k+112,203,k+127,218),outline=accent if sel else mute,width=2)
        if sel:d.ellipse((k+116,207,k+123,214),fill=accent)
        if not busy:hit(name,k,190,142,61)
    text(x,270,a.profile+'  ·  Lọc nền  ·  '+a.model.name,13,mute,mx=292)
    text(x,304,'Thời lượng',15,ink,True)
    for k,v,t,w in [(0,30,'30 giây',77),(83,600,'10 phút đầu',105),(194,0,'Toàn video',98)]:
        btn(str(v),x+k,324,w,36,t,a.limit==v,enabled=not busy,size=13)
    text(x,388,'Đổi sân',15,ink,True)
    for j,t in enumerate(['Tự động','Nhập mốc','Không đổi']):
        btn('side'+str(j),x+j*99,408,94,36,t,a.side==j,enabled=not busy,size=13)
    if a.side==1:
        btn('times',x,452,292,30,'Sửa mốc  ·  '+', '.join(clock(t) for t in a.manual),enabled=not busy,size=13)
    else:text(x,467,'Mỗi lần đổi sân tạo một heatmap mới.' if a.side==0 else 'Gộp cả đoạn vào một heatmap.',13,mute)
    if B>604:
        rule(x,495,x+292)
        text(x,522,'Phân tích nửa sân gần camera',14,mute)
        if B>633:text(x,545,'Bao gồm thời gian nghỉ.',13,mute)
    if a.video:btn('run',x,B-62,292,44,('Đang dừng…' if a.cancel.is_set() else 'Dừng phân tích') if busy else ('Chạy thử 30 giây' if a.limit==30 else 'Phân tích lại' if done else 'Chạy phân tích'),primary=not busy,enabled=not(busy and a.cancel.is_set()),size=16)
    if not a.video:
        rule(x,B-58,x+292)
        text(x,B-31,'Chọn video để chạy phân tích',14,mute,True)
    if done:
        text(25,B+26,a.summary,15,ink,True,mx=W-54)
        for j,(key,t,file) in enumerate(a.links):
            w=(W-48-4*10)//5
            btn(key,24+(w+10)*j,B+49,w,39,t,enabled=(a.folder/file).exists())
    else:
        text(25,B+34,a.note,16,ink,True,mx=W-425)
        text(W-206,B+34,a.timing(),14,accent,True,True,366)
        box(25,B+63,W-50,8,line,None,4)
        if a.pct:box(25,B+63,max(8,int((W-50)*a.pct/100)),8,accent,None,4)
    return im
