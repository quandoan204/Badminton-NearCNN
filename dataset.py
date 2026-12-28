from pathlib import Path
import random,os
import numpy as np
from PIL import Image,ImageDraw
import net,hashlib
ROOT=Path(__file__).resolve().parent
def choose(file=None):
    import yaml
    file=file or ROOT/'data/processed/player_detection_v2/data.yaml'
    file=Path(file).absolute()
    if not file.is_file():
        raise FileNotFoundError(f'Chưa có {file}. Kiểm tra bản sao của player_detection_v2 trong dự án mới.')
    root=file.parent.resolve()
    print('Dữ liệu',file)
    if file.resolve().parent!=root:raise ValueError('data.yaml trỏ ra ngoài thư mục dữ liệu.')
    cfg=yaml.safe_load(file.read_text(encoding='utf-8-sig')) or {}
    out={}
    for split in ('train','val','test'):
        parts=['valid','val'] if split=='val' else [split]
        choices=[]
        for part in parts:
            for images,labels in [(root/part/'images',root/part/'labels'),(root/'images'/part,root/'labels'/part)]:
                if images.is_dir() and labels.is_dir():
                    if not all(q.resolve().is_relative_to(root) for q in (images,labels)):
                        raise ValueError(f'Thư mục {part} trỏ ra ngoài {root}')
                    choices.append((images,labels))
        if not choices:
            if split=='test' and not cfg.get('test'):continue
            raise FileNotFoundError(f'Thiếu images hoặc labels cho {split} trong {root}. Hãy kiểm tra bản sao, chương trình không tự dùng dữ liệu cũ.')
        if len(choices)>1:
            raise ValueError(f'Có nhiều thư mục {split} trong {root}. Kiểm tra lại trước khi train.')
        images,labels=choices[0]
        out[split]=read_split(images,labels)
    seen=set()
    for split,items in out.items():
        keys={a.resolve() for a,b in items}
        if keys & seen:raise ValueError('Trùng đường dẫn ảnh giữa các tập.')
        seen.update(keys)
    # Retain test and validation first. Exact duplicate files are excluded from training.
    hashes=set()
    for split in ('test','val','train'):
        if split not in out:continue
        unique=[]
        for path,y in out[split]:
            digest=hashlib.sha256(path.read_bytes()).digest()
            if digest in hashes:continue
            hashes.add(digest)
            unique.append((path,y))
        print(split,len(unique),'ảnh sau loại trùng | đã loại',len(out[split])-len(unique))
        if not unique:raise ValueError(f'Tập {split} trống sau lọc. Kiểm tra việc chia dữ liệu.')
        out[split]=unique
    return out
def read_split(images,labels):
    found=[];skip=0
    for path in sorted(images.rglob('*')):
        if path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp','.bmp'):continue
        f=labels/path.relative_to(images).with_suffix('.txt')
        if not path.resolve().is_relative_to(images.resolve()) or not f.resolve().is_relative_to(labels.resolve()):
            raise ValueError(f'Liên kết ảnh hoặc nhãn ngoài thư mục hiện tại: {path.name}')
        lines=f.read_text(encoding='utf-8-sig').strip().splitlines() if f.exists() else []
        boxes=[]
        for line in lines:
            r=line.split()
            if len(r)!=5 or float(r[0])!=0:raise ValueError(f'Cần nhãn 1 lớp player, mỗi dòng 5 cột. Kiểm tra {f}')
            x,y,w,h=map(float,r[1:])
            if 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1:boxes.append((x,y,w,h))
        # Singles, fixed end-on camera. Do not treat a lone far player as the target.
        if len(boxes)!=2:skip+=1;continue
        a,b=sorted(boxes,key=lambda z:z[1]+z[3]/2)
        if b[1]+b[3]/2-a[1]-a[3]/2<.045:skip+=1;continue
        found.append((path,np.float32(b)))
    print(images,len(found),'ảnh dùng được | bỏ qua',skip)
    if not found:raise ValueError('Không có cặp nhãn hợp lệ. Kiểm tra images / labels và định dạng bbox của bộ đánh đơn.')
    return found
def example(item):
    path,y=item
    with Image.open(path) as im:x=np.asarray(im.convert('RGB').resize((net.W,net.H),Image.Resampling.BOX))
    return x,y
def preview(items,path):
    sample=random.Random(42).sample(items,min(16,len(items)))
    sheet=Image.new('RGB',(1280,768),'#142438')
    for i,(x,y) in enumerate(map(example,sample)):
        im=Image.fromarray(x).resize((320,192));a,b,w,h=y
        ImageDraw.Draw(im).rectangle(((a-w/2)*320,(b-h/2)*192,(a+w/2)*320,(b+h/2)*192),outline='cyan',width=2)
        sheet.paste(im,(i%4*320,i//4*192))
    sheet.save(path)
    if os.name=='nt':os.startfile(str(path))
