"""Paired bootstrap over streams, keeping all three initializations together."""
from benchmark import MODES, jobs, STARTS, LIMIT, read, writerows, np, verify, CHECK

PAIRS = [(m, "L1+") for m in MODES[1:]] + [
    ("P0", "mask"), ("dict", "mask"), ("P0", "dict"),
    ("P1", "P0"), ("P1", "distance"), ("search", "P1"), ("search", "P0"), ("P2", "P0"), ("P3", "P0")]
FIELDS = ("total", "accepted", "strict", "before", "tight5000", "rmse5000",
          "size5000", "bytes_saved", "entries", "actual_reuse", "worse", "better")


def load_data():
    expected = [(case, seed, start) for seed, case in jobs() for start in STARTS]
    data = {}
    for m in MODES:
        rows = read("runs_"+m+".csv")
        assert [(r["case"], int(r["seed"]), int(r["start"])) for r in rows] == expected
        assert all(r["model"] == m and int(r["size_final"]) <= LIMIT for r in rows)
        for r in rows:
            assert int(r["same"]) + int(r["opposite"]) == int(r["reuse"])
            assert int(r["reuse"]) + int(r["entries"]) == int(r["nz"])
            assert int(r["actual_reuse"]) == int(r["stored"])*int(r["reuse"])
            assert int(r["old"]) + int(r["new"]) == int(r["total"])
            if m == "P0":
                assert r["changed"] == r["changed5000"] == r["worse"] == "0"
        for case in ("full", "repeat"):
            data[case, m] = [r for r in rows if r["case"] == case]
    return data


def summarize(data):
    rows = [r for sub in data.values() for r in sub]
    assert verify(rows) == 240
    exact = [r for r in rows if r["model"] == "P0"]
    audit = read("audit.csv")
    info = dict(runs=len(rows), reference_matches=verify(rows), reference_fields=len(CHECK),
                max_frame=max(int(r["size_final"]) for r in rows),
                roundtrips=sum(int(r["checks"]) for r in rows),
                common_exact=sum(int(r["common"]) for r in exact),
                changed_exact=sum(int(r["changed"]) for r in exact),
                same_weights=sum(int(r["equal_net"]) for r in exact),
                audited_directions=len(audit))
    writerows("checks.csv", [info])
    print(info)
    boot = np.random.default_rng(6006).integers(40, size=(10000, 40))
    summary, pairs, diag = [], [], []
    for case in ("full", "repeat"):
        values = {}
        for mode in MODES:
            sub = data[case, mode]
            values[mode] = v = {k:np.array([float(r[k]) for r in sub]) for k in sub[0]
                                if k not in ("model","case","start","seed")}
            avg = {k:round(x.mean(), 9) for k, x in v.items()}
            success = (v["worse"] == 0) & (v["fewer_entries"] > 0)
            summary.append(dict(case=case, model=mode, runs=len(sub), **avg,
                                fewer_no_losses=int(success.sum()),
                                max_fewer_no_losses=int(v["fewer_entries"][success].max(initial=0)),
                                total_worse=int(v["worse"].sum()),
                                total_better=int(v["better"].sum()),
                                dict_runs=int(v["stored"].sum()),
                                share_if_used=round(v["reuse"][v["stored"] > 0].mean(), 6)
                                if v["stored"].any() else "",
                                any_loss=int((v["worse"] > 0).sum()),
                                any_change=int((v["changed"] > 0).sum()),
                                same_weights=int(v["equal_net"].sum()),
                                common_tasks=int(v["common"].sum())))
        for a, b in PAIRS:
            for key in FIELDS:
                delta = values[a][key]-values[b][key]
                d = delta.reshape(40, 3).mean(axis=1)
                lo, hi = np.quantile(d[boot].mean(axis=1), [.025, .975])
                pairs.append(dict(case=case, model=a, reference=b, field=key,
                                  mean=round(d.mean(), 9), low=round(lo, 9), high=round(hi, 9),
                                  min_run=delta.min(), max_run=delta.max(),
                                  positive=int((d > 0).sum()), equal=int((d == 0).sum()),
                                  negative=int((d < 0).sum())))
        sub = [r for r in audit if r["case"] == case]
        a = {k:np.array([int(r[k]) for r in sub]) for k in
             ("exact_rows", "exact_saving", "proposals", "safe", "oracle", "neural", "distance")}
        diag.append(dict(case=case, directions=len(sub),
                         alternatives=int((a["exact_rows"]-1).sum()),
                         **{k:int(x.sum()) for k, x in a.items()},
                         **{k+"_hits":int((a[k]>0).sum()) for k in ("oracle","neural","distance")}))
    writerows("summary.csv", summary)
    writerows("paired.csv", pairs)
    writerows("controller.csv", diag)


if __name__ == "__main__":
    summarize(load_data())
