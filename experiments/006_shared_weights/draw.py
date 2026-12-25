"""Reconstruct the first sequential run and show the cost of the exact codes."""
from html import escape
from benchmark import np, run_one, make_data, read, writerows
from upstream import P

INK, NOTE, MUTED = "#132942", "#38516a", "#e1e9ef"
SWATCHES = ["#115bac", "#a0480d", "#067567", "#7d479d", "#af384f", "#465e91"]


def draw():
    r = next(row for row in read("runs_P0.csv") if row["case"] == "full")
    seed, start = int(r["seed"]), int(r["start"])
    data = make_data(seed, "full")
    ref, states = run_one("L1+", start, data, None)
    alt, (_, (_, _, w)) = run_one("P0", start, data, states)
    for key in ("accepted", "size_final", "total", "entries", "grouped", "changed"):
        assert alt[key] == int(r[key])
    counts = np.bincount(np.abs(w).ravel())
    groups = [i for i, n in enumerate(counts) if i > 0 and n > 1]
    colors = dict(zip(groups, SWATCHES))
    assert len(colors) == len(groups) == 6 and w.shape == (4, 12)
    vals = sorted({abs(x) for x in w.ravel().tolist() if x})
    writerows("example.csv", [dict(seed=seed, start=start, row=i+1, col=j+1, weight=int(x),
                                    entry=vals.index(abs(int(x)))+1,
                                    count=int(counts[abs(int(x))]))
                               for (i, j), x in np.ndenumerate(w) if x])
    g = ['<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="690" viewBox="0 0 1170 690">',
         '<title>Как 24 ненулевых веса хранятся через 17 общих величин</title>',
         '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def box(x, y, width, height, color, rad=0):
        g.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}" rx="{rad}"/>')

    def label(x, y, text, size=17, color=INK, bold=False, anchor="start"):
        g.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(text))}</text>')

    box(0, 0, 1170, 690, "white")
    label(36, 51, "24 ненулевых веса, 17 величин в словаре", 32, bold=True)
    label(36, 84, f'Строгая П  ·  поток {seed}  ·  старт {start}  ·  {alt["accepted"]:,} записей'.replace(","," "), 19, NOTE)
    for (i, j), x in np.ndenumerate(w):
        a, b = 36 + 63*j, 118 + 60*i
        color = colors.get(abs(x))
        box(a, b, 58, 55, color or (MUTED if x else "#f5f8fa"), 7)
        label(a+29, b+34, str(x).replace("-", "−"), 18, "#ffffff" if color else INK if x else "#8999aa", True, "middle")
    box(812, 118, 320, 235, "#f2f6fa", 12)
    label(834, 152, "Повторные вхождения", 19, bold=True)
    for i, k in enumerate(groups):
        x, y = 834 + (i%2)*139, 171 + (i//2)*46
        box(x, y, 54, 36, colors[k], 5)
        label(x+27, y+24, k, 17, "white", True, "middle")
        label(x+62, y+24, f"× {counts[k]}", 17, NOTE)
    label(834, 333, "13 позиций в 6 группах", 17, bold=True)
    label(36, 388, "Одинаковый цвет означает общий модуль. Знак сохранён для каждой связи.", 18, NOTE)
    box(36, 416, 1098, 1, "#cbd8e4")
    label(36, 456, "Сколько бит занимает матрица при той же записи нулей", 23, bold=True)
    shares = [int(r[k]) for k in ("mask_bits", "entry_bits", "link_bits", "sign_bits")]
    literal = [shares[0], alt["nz"] * 8]
    assert sum(shares) == sum(literal) == 200
    for y, name, sizes, fills, labs in [
            (479, "Без словаря", literal, ["#536b80", "#32639a"], ["", "Веса"]),
            (547, "Со словарём", shares, ["#536b80", "#067567", "#32639a", "#794c91"],
             ["", "Словарь", "Ссылки", "Знаки"])]:
        label(36, y+31, name, 19, bold=True)
        a = 208
        for size, fill, lab in zip(sizes, fills, labs):
            width = size*4
            box(a, y, width-1, 48, fill, 3)
            label(a+width/2, y+30, f"{lab} {size}".strip(), 16, "white", True, "middle")
            a += width
        label(1128, y+31, "25 байт", 18, INK, True, "end")
    label(36, 633, "Первые 8 бит в каждой полосе указывают расположение нулей. Здесь обе записи одинаковы по длине.", 16, NOTE)
    label(36, 662, "Показана только матрица. В лимите памяти учтены также заголовки, масштаб, буферы и все остальные данные.", 15, NOTE)
    (P/"sharing.svg").write_text("\n".join(g+['</g>', '</svg>', '']), encoding="utf-8")


if __name__ == "__main__":
    draw()
