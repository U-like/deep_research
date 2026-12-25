"""Regenerate the figures from the saved results and one fixed demonstration."""
import math
from html import escape
from run import read, P, np, build, make_data, ingest, BASE, images, score

INK, GRAY, PAPER = "#112942", "#476078", "#ffffff"
TEAL, BLUE, RED = "#007868", "#2456a8", "#b33c23"


def fmt(value, digits=0):
    return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")


class Figure:
    def __init__(self, width, height, title):
        self.tags = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                     f'<title>{escape(title)}</title>',
                     '<g font-family="DejaVu Sans, Arial, sans-serif">']
        self.rect(0, 0, width, height, PAPER)
        self.text(36, 52, title, 30, bold=True)

    def rect(self, x, y, w, h, color, r=0):
        self.tags.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" rx="{r}"/>')

    def text(self, x, y, s, size=16, color=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.tags.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')

    def save(self, path):
        (P / path).write_text("\n".join(self.tags + ["</g>", "</svg>", ""]), encoding="utf-8")


def weights():
    g = Figure(1200, 555, "Повторяющиеся значения в матрице из 96 весов")
    g.text(36, 86, "Перемешанный поток 81000  ·  старт 101  ·  после обучения на 5 000 задачах", 18, GRAY)
    h, y, z = make_data(81000, "repeat")
    for i, (model, name) in enumerate([("N3", "Н-3  ·  исходная"), ("O4", "О-4  ·  сильный штраф"),
                                      ("L1", "О-Л1  ·  отдельные строки")]):
        x = 36 + 384*i
        m = build(model, 101)
        ingest(m, h[:BASE], y[:BASE])
        w = m.codec.net
        ok = int((score(m, images(m, model), h, z)[1] <= .05).sum())
        row = next(r for r in read("runs_"+model+".csv") if r["seed"] == "81000" and r["start"] == "101")
        assert ok == int(row["before"]) and len(np.unique(w)) == int(row["distinct"])
        g.text(x, 138, name, 20, bold=True)
        g.text(x, 167, f'Разных значений {len(np.unique(w))}  ·  Нулей {(w==0).sum()}', 16, GRAY)
        for (j, k), v in np.ndenumerate(w):
            a, b = x+30*k, 187+30*j
            rgb = [39, 92, 176] if v > 0 else [186, 68, 33]
            alpha = .12 + .88 * math.sqrt(abs(int(v))/127)
            fill = "#" + "".join(f"{round(255+(u-255)*alpha):02x}" for u in rgb) if v else "#e4eaf0"
            g.rect(a, b, 28, 28, fill, 3)
            g.text(a+14, b+18, int(v), 11, "#ffffff" if alpha > .73 else INK, "middle")
        g.text(x, 462, fmt(ok), 25, RED if model == "O4" else TEAL, bold=True)
        g.text(x+87, 461, "задач с RMSE ≤ 0,05", 16, GRAY)
    g.rect(36, 491, 1126, 1, "#cfdae4")
    for x, color, name in [(36, "#275cb0", "Положительные"), (240, "#ba4421", "Отрицательные"), (454, "#e4eaf0", "Нули")]:
        g.rect(x, 513, 16, 16, color, 3)
        g.text(x+24, 527, name, 15, GRAY)
    g.text(1162, 527, "Цвет темнее при большем модуле веса", 15, GRAY, "end")
    g.save("weights.svg")


def comparison():
    stats = {(r["case"], r["model"]): float(r["total"]) for r in read("summary.csv")}
    rows = [("N3", "Н-3"), ("O1", "О-1"), ("L1", "О-Л1"), ("N3+", "Н-3+"),
            ("O1+", "О-1+"), ("L1+", "О-Л1+"), ("N1+", "Н-1+"), ("int8+", "М-3+")]
    g = Figure(1140, 656, "Сколько дополнительных задач удалось сохранить")
    g.text(36, 86, "Разница с Н-3 после заполнения памяти  ·  28 080 байт  ·  RMSE ≤ 0,05", 18, GRAY)
    s = max(abs(stats[c, m] - stats[c, "N3"]) for m, _ in rows for c in ("full", "repeat"))
    factor = 225 / max(1., s)
    for x, label in [(36, "Модель"), (190, "Последовательный поток"), (654, "Перемешанный поток")]:
        g.text(x, 142, label, 20, bold=True)
    for k, (m, label) in enumerate(rows):
        y = 181 + k*51
        if k in (0, 5):
            g.rect(23, y-25, 1094, 47, "#eff5f8" if k == 0 else "#e2f6ef", 6)
        g.text(36, y+5, label, 19, bold=True)
        for x, case in [(190, "full"), (654, "repeat")]:
            value = stats[case, m]
            delta = value - stats[case, "N3"]
            g.text(x+88, y+5, fmt(value, 1), 18, INK, "end")
            g.text(x+174, y+5, ("+" if delta > 0 else "")+fmt(delta, 1), 17,
                   GRAY if not delta else RED if delta < 0 else TEAL, "end", True)
            origin = x+198
            g.rect(origin-1, y-13, 2, 26, "#bfccd7")
            if delta:
                g.rect(origin+min(0., factor*delta), y-8, abs(factor*delta), 16,
                       RED if delta < 0 else TEAL if m.endswith("+") else BLUE, 3)
    g.rect(36, 577, 1068, 1, "#cfdae4")
    g.text(36, 605, "В каждом столбце указаны среднее число успешных задач и разница с Н-3 за 120 прогонов.", 16, GRAY)
    g.text(36, 632, "Знак + в названии модели означает, что дополнительно применялась обратимая упаковка кодов задач.", 16, GRAY)
    g.save("comparison.svg")


if __name__ == "__main__":
    weights()
    comparison()
