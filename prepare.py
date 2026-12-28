from pathlib import Path
import dataset,net,csv,os
from datetime import datetime
def inspect_data(file=None):
    net.configure('Lite')
    data=dataset.choose(file)
    folder=dataset.ROOT/'training'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    with (folder/'split.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['split','filename','cx','cy','width','height'])
        for key,items in data.items():
            for path,y in items:w.writerow([key,path.name,*y])
    preview=folder/'preview.jpg'
    print('Xem nhãn màu xanh tại',preview)
    dataset.preview(data['train'],preview)
    return data,folder
if __name__=='__main__':
    data,folder=inspect_data()
    print('Chỉ kiểm tra dữ liệu. Không có tệp gốc nào bị sửa.')
