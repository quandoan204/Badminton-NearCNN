import cv2 as cv
import numpy as np

def make(video,out,rows,fps,notify,preview=None):
    n=len(rows)
    cap=cv.VideoCapture(str(video))
    writer=cv.VideoWriter(str(out/'demo.partial.mp4'),cv.VideoWriter_fourcc(*'mp4v'),fps,(1440,640))
    if not writer.isOpened():raise RuntimeError('Không ghi được video MP4. Kiểm tra codec hoặc dung lượng.')
    from display import Display
    from PIL import Image
    view=Display(n,fps)
    try:
        for i in range(n):
            ok,img=cap.read()
            if not ok:raise RuntimeError('Lỗi đọc video')
            source=Image.fromarray(cv.cvtColor(img,cv.COLOR_BGR2RGB))
            frame=view.frame(source,i,rows[i])
            if preview and i%max(1,round(fps))==0:preview(frame.copy(),i/fps)
            writer.write(cv.cvtColor(np.asarray(frame),cv.COLOR_RGB2BGR))
            if i%30==0:notify(72+27*i/n,'Đang xuất video')
    finally:
        cap.release();writer.release()
    check=cv.VideoCapture(str(out/'demo.partial.mp4'))
    ok=check.read()[0]
    count=round(check.get(cv.CAP_PROP_FRAME_COUNT))
    rate=check.get(cv.CAP_PROP_FPS)
    check.release()
    if count!=n or not 1<=rate<=240 or abs(count/rate-n/fps)>max(.08,2/fps):
        raise RuntimeError(f'Demo không khớp thời lượng. Đã ghi {count}/{n} khung ở {rate:.3f} FPS.')
    if not ok:raise RuntimeError('Không thể mở video vừa xuất.')

    (out/'demo.partial.mp4').replace(out/'demo.mp4')
