"""Produce a self-contained chart from the summary CSV without plotting dependencies."""
from common import read, P
from decimal import Decimal, ROUND_HALF_UP
def label(n):
    d=Decimal(n).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)
    return f'{d:,.1f}'.replace(',',' ').replace('.',',')

rows=read('summary.csv')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="486" viewBox="0 0 940 486" role="img">',
     '<title>Успешно воспроизведённые задачи из 5 000</title>',
     '<rect width="940" height="486" rx="14" fill="#f7f9fb"/>',
     '<g font-family="DejaVu Sans, sans-serif" fill="#162e45">']
def txt(x,y,t,n=16,w=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{w}">{t}</text>')

txt(30,42,'Сколько задач удалось воспроизвести из 5 000',25,700)
txt(30,73,'Среднее по 40 потокам и трём инициализациям  ·  RMSE ≤ 0,05',16)
for i,(kind,order,title) in enumerate([('overflow','cycle','Девятая форма'),
                                      ('repeat','cycle','Пять новых форм по очереди'),
                                      ('repeat','random','Тот же набор вперемешку')]):
    top=109+122*i
    txt(30,top,title,17,700)
    for j,(name,model,color) in enumerate([('И-2','I2','#547898'),('К','K','#008170'),('Правило L2','L2','#a86123')]):
        y=top+11+j*26
        row,=[r for r in rows if (r['kind'],r['order'],r['model'])==(kind,order,model)]
        width=float(row['total'])*.13
        txt(30,y+15,name,14)
        svg.append(f'<rect x="146" y="{y}" width="650" height="18" rx="3" fill="#e1e7ed"/>')
        svg.append(f'<rect x="146" y="{y}" width="{width}" height="18" rx="3" fill="{color}"/>')
        txt(815,y+15,label(row['total']),15,700)
svg.append('</g></svg>')
(P/'comparison.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')
