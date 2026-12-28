from itertools import groupby
import math
def metrics(rows):
    n=len(rows)
    valid=[r for r in rows if int(r['in_heatmap'])]
    inter=sum(r['method_v3']=='interpolated' for r in valid)
    jumps=sum(math.hypot(float(a['x_v3'])-float(b['x_v3']),float(a['y_v3'])-float(b['y_v3']))>.6
              for a,b in zip(rows,rows[1:]) if a['segment']==b['segment'] and int(a['in_heatmap']) and int(b['in_heatmap']))
    return (n,len(valid),len(valid)-inter,inter,sum(r['box_display']=='none' for r in rows),
            sum(int(r.get('foot_fix',0)) for r in rows),sum(int(r.get('edge_review',0)) for r in rows),jumps)
def report(out,rows,fps):
    groups=[('Toàn video',rows)]+[(f'Lượt {k}',list(g)) for k,g in groupby(rows,lambda r:r['segment'])]
    body=''
    for label,part in groups:
        n,v,m,i,l,f,e,j=metrics(part)
        body+=f'<tr><th>{label}</th><td>{n:,}</td><td><b>{v/n:.2%}</b></td><td>{m:,}</td><td>{i:,}</td><td>{l}</td><td>{f}</td><td>{e}</td><td>{j}</td></tr>'
    html="""<!doctype html><html lang="vi"><meta charset="utf-8"><title>NearCNN · Thống kê</title>
<style>body{background:#0c1625;color:#e3effa;font:16px/1.6 "Segoe UI",sans-serif;margin:5% auto;width:92%;max-width:1120px}b,h2{color:#58e4c2}table{width:100%;border-collapse:collapse;background:#142438}th,td{text-align:right;padding:12px;border-bottom:1px solid #39506b}th:first-child{text-align:left}p{color:#bfd1de}img{max-width:100%;max-height:560px}</style>
<b>NEARCNN / SÂN GẦN</b><h1>Chất lượng theo dõi</h1>
<p>Độ phủ là tỷ lệ khung có tọa độ trong sân, bao gồm cả nội suy. Cần nhãn chuẩn để đánh giá độ chính xác.</p>
<table><tr><th>Phạm vi</th><th>Số khung</th><th>Độ phủ</th><th>Đo trong sân</th><th>Nội suy trong sân</th><th>Mất khung bao</th><th>Sửa điểm chân</th><th>Ngoài sát biên</th><th>Bước &gt; 0,6 m</th></tr>"""+body+"""</table>
<p>Sửa điểm chân là số khung được nội suy lại do khung bao kéo dài đột ngột. Điểm ngoài sân trong phạm vi 15 cm được đánh dấu để xem lại và không cộng nhiệt. Bước lớn tính giữa hai khung liên tiếp trong cùng lượt, kể cả khi cắt cảnh.</p>
<h2>Phân bố vị trí từng lượt</h2><img src="heatmap.png" alt="Heatmap">
<h2>Đoạn cần kiểm tra</h2><p>Thời gian tính theo giây từ đầu video. CSV lưu tọa độ trước hiệu chỉnh trong before_x và before_y.</p>"""
    for title,check in [('Sửa điểm chân',lambda r:r['foot_fix']),('Ngoài sát biên',lambda r:r['edge_review']),('Mất khung bao',lambda r:r['box_display']=='none')]:
        spans=[]
        for value,g in groupby(rows,check):
            if value:
                seq=list(g);spans.append(f"{float(seq[0]['time_s']):.2f}–{float(seq[-1]['time_s'])+1/fps:.2f}")
        html+=f'<p><b>{title}</b> '+(', '.join(spans) or 'Không có')+'</p>'
    (out/'tracking.html').write_text(html+curves(rows,fps)+'</html>',encoding='utf8')

def curves(rows,fps):
    events=[list(g) for fixed,g in groupby(rows,lambda r:int(r.get('foot_fix',0))) if fixed]
    if not events:return ''
    html='<h2>Điểm chân trước và sau xử lý</h2><p>Trục đứng là khoảng cách từ lưới về cuối sân (m). Đường màu cam là kết quả ban đầu, đường xanh là kết quả sau nội suy. Hai đường có thể trùng nhau. Đồ thị chỉ cho thấy độ liên tục.</p>'
    for event in events[:12]:
        a=int(event[0]['frame']);b=int(event[-1]['frame'])
        part=[r for r in rows[max(0,a-round(.4*fps)):b+round(.4*fps)+1] if r['segment']==event[0]['segment']]
        vals=[float(r[k])-6.7 for r in part for k in ('before_y','y_v3') if r[k]!='']
        lo,hi=min(vals)-.12,max(vals)+.12
        html+=f'<h3>{a/fps:.2f} – {(b+1)/fps:.2f} s · {len(event)} khung</h3><svg viewBox="0 0 800 200" style="width:100%;max-width:850px;background:#142438">'
        for j in range(4):
            y=20+j*47
            html+=f'<path d="M60 {y}H775" stroke="#39506b"/><text x="10" y="{y+5}" fill="white">{hi-j*(hi-lo)/3:.2f}</text>'
        for k,col in [('before_y','#ffad57'),('y_v3','#58e4c2')]:
            pen='M';path=''
            for j,r in enumerate(part):
                if r[k]=='':pen='M';continue
                path+=f'{pen}{60+715*j/(len(part)-1):.1f},{20+141*(hi-float(r[k])+6.7)/(hi-lo):.1f} '
                pen='L'
            html+=f'<path d="{path}" stroke="{col}" stroke-width="3" fill="none"/>'
        html+=f'<text x="60" y="189" fill="white">{float(part[0]["time_s"]):.2f} s</text><text x="775" text-anchor="end" y="189" fill="white">{float(part[-1]["time_s"]):.2f} s</text></svg>'
    return html
