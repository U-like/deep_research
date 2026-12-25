"""Static, data-driven SVG for the GitHub report."""
from decimal import Decimal, ROUND_HALF_UP
from routes import P
from common import read


def number(v):
    n = Decimal(v).quantize(Decimal(".1"),rounding=ROUND_HALF_UP)
    return f"{n:,.1f}".replace(","," ").replace(".",",")


def chart():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="700" viewBox="0 0 1000 700" role="img">',
           '<title>Н-3 в сравнении с К и М. Сохранение знаний после восьмой формы.</title>',
           '<rect width="1000" height="700" fill="#F6F9FD" rx="12"/>',
           '<g fill="#152D44" font-family="DejaVu Sans, sans-serif">']
    def text(x,y,txt,size=15,bold=400,anchor="start",color="#152D44"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{bold}">{txt}</text>')
    def rect(x,y,w,h,color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}" rx="3"/>')
    text(30,40,"Сколько задач модель воспроизводит из 5 000",25,700)
    text(30,69,"Сложный набор вперемешку   ·   40 потоков × 3 инициализации   ·   RMSE ≤ 0,05")
    table = {r["model"]:r["total"] for r in read("summary.csv")
             if r["kind"]=="repeat" and r["order"]=="random"}
    for i,(mode,name) in enumerate(zip(("K","bits","address","int8","fixed","N1","N2","N3"),
            ("К","М-1 · фрагменты","М-2 · адреса","М-3 · int8","М-4 · ссылки","Н-1 · адреса","Н-2 · биты","Н-3 · генератор"))):
        y = 93+31*i
        color = "#057E70" if mode=="N3" else "#316BA6" if mode.startswith("N") else "#738BA4"
        rect(206,y,655,19,"#E0E8F0")
        rect(206,y,655*float(table[mode])/5000,19,color)
        text(30,y+15,name,15,700 if mode=="N3" else 400)
        text(955,y+15,number(table[mode]),16,700,"end")
    text(30,383,"Что произойдёт, если записывать дальше",22,700)
    text(30,410,"Отдельная проверка   ·   2 000 знакомых задач и 12 новых форм по 250 задач")
    xloc = lambda i: 110+(i-8)*205
    yloc = lambda n: 610-145*(n-1500)/3500
    for n in (1500,2500,3500,4500,5000):
        y = yloc(n)
        rect(100,y,842,1,"#D7E1EB")
        text(85,y+5,f"{n:,}".replace(","," "),13,400,"end")
    for i in range(8,13):
        text(xloc(i),633,str(i),14,400,"middle")
    text(520,666,"Сколько новых форм уже предъявлено",15,400,"middle")
    cap = read("capacity_mean.csv")
    for mode,label,color,x in [("wide11","11 скрытых единиц","#316BA6",30),
                               ("N3","8 единиц, остановка","#057E70",320),
                               ("overlap","8 единиц, продолжение записи","#BC5127",599)]:
        rect(x,432,23,6,color)
        text(x+32,440,label,14,600)
        points = [(xloc(int(r["step"])),yloc(float(r["total"]))) for r in cap
                  if r["model"]==mode and int(r["step"])>=8]
        path = " ".join(f"{a},{b:.2f}" for a,b in points)
        svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3"/>')
        for a,b in points:
            svg.append(f'<circle cx="{a}" cy="{b:.2f}" r="4" fill="{color}"/>')
    svg.append("</g></svg>")
    (P/"comparison.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")


if __name__=="__main__":
    chart()
