"""Render an SVG from the stored CSV. No third-party plotting packages."""
from commands import np
from common import read, P
from decimal import Decimal, ROUND_HALF_UP

def fmt(x):
    n = Decimal(x).quantize(Decimal(".1"),rounding=ROUND_HALF_UP)
    return f"{n:,.1f}".replace(","," ").replace(".",",")

def chart():
    rows = read("summary.csv")
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="628" viewBox="0 0 960 628" role="img">',
        '<title>Воспроизведение задач при одном и нескольких переполнениях словаря</title>',
        '<rect width="960" height="628" rx="12" fill="#F6F9FC"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#19334C">']
    def text(x,y,s,n=16,weight=400):
        out.append(f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{weight}">{s}</text>')
    text(28,42,"Сколько задач удалось воспроизвести из 5 000",26,700)
    text(28,72,"40 потоков × 3 инициализации   ·   RMSE ≤ 0,05   ·   лимит 28 080 байт")
    panels = [("overflow","cycle","Одна новая форма после заполнения словаря"),
              ("repeat","cycle","Пять новых форм после заполнения словаря"),
              ("repeat","random","Тот же сложный набор вперемешку")]
    for i,(kind,order,title) in enumerate(panels):
        top = 113+i*172
        text(28,top,title,18,700)
        for j,(name,mode,color) in enumerate([
                ("К","K","#4D7393"),("Фрагменты","bits","#007D6B"),
                ("Адреса","address","#B75228"),("Прямой int8","int8","#6F56A3")]):
            y = top+14+j*30
            row, = [r for r in rows if (r["kind"],r["order"],r["model"])==(kind,order,mode)]
            width = float(row["total"])*660/5000
            text(28,y+16,name,15)
            for length,shade in [(660,"#DFE8F0"),(width,color)]:
                out.append(f'<rect x="153" y="{y}" width="{length:.2f}" height="20" rx="3" fill="{shade}"/>')
            text(834,y+16,fmt(row["total"]),16,700)
    out.append("</g></svg>")
    (P/"comparison.svg").write_text("\n".join(out)+"\n",encoding="utf-8")

if __name__=="__main__":
    chart()
