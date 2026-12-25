"""Paired effects per stream, with all three initializations kept together."""
from run import ALL, BONUS, RATES, MODES, STARTS, P, PREV, np, read, writerows, verify_004, LIMIT
from learner import jobs

PAIRS = ([(m, "N3") for m in ALL if m != "N3"]
         + [(m, m[0]+"0") for m in RATES if m[1] != "0"]
         + [(m, m[:-1]) for m in BONUS if m != "N3+"]
         + [("L1", "N1"), ("L1", "int8"), ("L1", "O1"), ("O1", "N3w"),
            ("L1+", "N3+"), ("L1+", "N1+"), ("L1+", "int8+"), ("O1+", "N3+")])
FIELDS = ("total", "before", "accepted", "size5000", "core", "codes",
          "strict", "tight5000", "rmse5000", "lost", "old", "new")


def all_rows():
    data = []
    expected = [(str(s), c, str(init)) for s, c in jobs() for init in STARTS]
    for model in ALL:
        rows = read("runs_"+model+".csv")
        assert [(r["seed"], r["case"], r["start"]) for r in rows] == expected
        assert all(r["model"] == model and 0 < int(r["size_final"]) <= LIMIT for r in rows)
        data.extend(rows)
    return data


def check_inputs(rows):
    count004 = verify_004(rows)
    assert count004 == 1080
    ref = {(r['seed'], r['start'], r['model']): r
           for r in read(PREV.parent / "003_neural_routing/results/repeat.csv")
           if r["order"] == "random" and r['model'] in MODES}
    count003 = 0
    for r in rows:
        if r["case"] == "repeat" and r["model"] in MODES:
            s = ref[r['seed'], r['start'], r['model']]
            assert (r["before"], r["tight5000"]) == (s["total"], s["strict"])
            count003 += 1
        if r["model"] in ("N3+", "N3w"):
            assert r["changed5000"] == r["changed"] == '0'
        if r["distinct"]:
            assert int(r["distinct"]) + int(r["nonzero_dups"]) + max(0, int(r["zeros"])-1) == 96
    assert count003 == 960
    return dict(runs=len(rows), matches004=count004, matches003=count003,
                checks=sum(int(r["checks"]) for r in rows),
                max_bytes=max(int(r["size_final"]) for r in rows),
                changed_exact=sum(int(r["changed"]) for r in rows if r["model"] == "N3+"),
                common_exact=sum(int(r["common"]) for r in rows if r["model"] == "N3+"))


def stats(rows):
    # Input ordering validated against (seed, start) in all_rows().
    groups = {}
    for r in rows:
        groups.setdefault((r["case"],r["model"]), []).append(r)
    out, diff = [], []
    boot = np.random.default_rng(5305).integers(40, size=(10000, 40))
    for case in ("full", "repeat"):
        values = {}
        for m in ALL:
            sub = groups[case, m]
            assert len(sub) == 120
            values[m] = {k: np.array([float(r[k]) for r in sub]) for k, v in sub[0].items()
                         if k not in ("case", "model", "seed", "start") and v != ""}
            avg = {k: round(v.mean(), 9) for k, v in values[m].items()}
            out.append(dict(case=case, model=m, runs=len(sub), **avg,
                            max_size=max(values[m]["size_final"]),
                            max_same_shapes=max(values[m].get("same_shapes", [""]))))
        for a, b in PAIRS:
            for field in FIELDS:
                d = (values[a][field] - values[b][field]).reshape(40, len(STARTS)).mean(axis=1)
                lo, hi = np.quantile(d[boot].mean(axis=1), [.025, .975])
                diff.append(dict(case=case, model=a, reference=b, field=field,
                                 delta=round(d.mean(), 9), low=round(lo, 9), high=round(hi, 9),
                                 positive=int((d > 0).sum()), equal=int((d == 0).sum()),
                                 negative=int((d < 0).sum())))
    writerows("summary.csv", out)
    writerows("paired.csv", diff)


if __name__ == "__main__":
    rows = all_rows()
    info = check_inputs(rows)
    print(info)
    writerows("verification.csv", [info])
    stats(rows)
