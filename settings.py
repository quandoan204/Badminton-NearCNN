import sys
from pathlib import Path
import os,csv
from itertools import groupby

HERE=Path(__file__).resolve().parent
CONFIG=HERE/'current.txt'
def locate():
    if CONFIG.is_file():
        p=HERE/CONFIG.read_text(encoding='utf8').strip()
        if p.is_file() and p.suffix=='.npz':return p
    if (HERE/'Large'/'near.npz').is_file():return HERE/'Large'/'near.npz'
    return HERE/"near.npz"  if (HERE/"near.npz").is_file() else None
def remember(path):
    CONFIG.write_text(str(path.resolve()),encoding='utf8')

def inspect(folder):
    with (folder/'positions.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if not rows or 'in_heatmap' not in rows[0]:raise ValueError('Hãy chọn kết quả bản Sân gần.')
    valid=[r for r in rows if r['in_heatmap']=='1']
    return len(rows),len(valid),sum(r['method_v3']=='interpolated' for r in valid),len(set(r['segment'] for r in rows))
