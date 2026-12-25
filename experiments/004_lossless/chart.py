"""SVG figures from the published paired scores."""
from decimal import Decimal, ROUND_HALF_UP
import csv
from pathlib import Path


def fmt(x):
    n=Decimal(str(x)).quantize(Decimal(".1"),rounding=ROUND_HALF_UP)
    return f"{n:,.1f}".replace(","," ").replace(".",",")


def chart():
    p=Path("results")
    with (p/"summary.csv").open() as f:
        scores={r["method"]:float(r["extra_success"]) for r in csv.DictReader(f)
                if r["case"]=="repeat" and r["model"]=="N3"}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="772" viewBox="0 0 980 772" role="img">',
         '<title>Прирост числа успешных ответов Н-3 за счёт сжатия без потерь</title>',
         '<rect width="980" height="772" rx="12" fill="#F6F9FC"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#1A3045">']
    def text(x,y,s,size=15,weight=400,align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{s}</text>')
    def bar(y,method,name,color):
        v=scores[method]
        text(30,y+16,name,15,650 if method=="adaptive" else 400)
        svg.append(f'<rect x="320" y="{y}" width="550" height="18" rx="3" fill="#E0E9F1"/>')
        svg.append(f'<rect x="320" y="{y}" width="{v:.2f}" height="18" rx="2" fill="{color}"/>')
        text(950,y+15,"+"+fmt(v),16,650,"end")
    text(30,41,"Сколько дополнительных задач воспроизвела Н-3",25,700)
    text(30,72,"Перемешанные задачи   ·   40 потоков × 3 инициализации   ·   28 080 байт   ·   RMSE ≤ 0,05")
    labels=[("adaptive","Выбор по частям"),("mirror","Отражение + Zstd"),
            ("neural_zstd","Нейросеть + Zstd"),("zstd","Zstandard"),
            ("arithmetic","Арифметическое кодирование"),("huffman","Хаффман"),
            ("xor","XOR + Zstd"),("blocks","Блочный доступ"),
            ("delta","Разности + Zstd"),("planes","Битовые плоскости + Zstd"),
            ("neural_rle","Нейросеть + RLE"),("pack39","Упаковка в 39 бит"),("rle","RLE")]
    for i,(m,name) in enumerate(labels):
        bar(104+32*i,m,name,"#008171" if i==0 else "#376B9D")
    text(30,558,"Что даёт сжатие отдельных частей",20,700)
    text(30,584,"Каждый вариант проверяли отдельно. Складывать эти результаты нельзя.",14)
    for i,(m,name) in enumerate([("records","Таблица задач и индекс"),("projection","Матрица проекции"),
                                 ("trained","Банк, шкалы и генератор"),("net","Только генератор")]):
        bar(608+30*i,m,name,"#9D551E")
    text(30,750,"За точку отсчёта взяты 4 956,875 успешного ответа без сжатия. Лучший итог — 5 489,867.",14)
    svg.append("</g></svg>")
    (p/"comparison.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")


if __name__=="__main__":
    chart()
