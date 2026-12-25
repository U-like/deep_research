"""Test every new table codec against its own learner at both stopping points."""
from run import (BONUS, np, build, make_data, ingest, BASE, STARTS, snapshot, jobs,
                 read, writerows, score, images, restore, load, changes, ProcessPoolExecutor)
from states import fields


def compare(job):
    seed, case, plans = job
    h, y, z = make_data(seed, case)
    rows = []
    for start in STARTS:
        for plus in BONUS:
            base = plus[:-1]
            # The prefix fits uncompressed for every model.
            m = build(base, start)
            ingest(m, h[:BASE], y[:BASE])
            raw = snapshot(m)
            final, params, counts = [], [], []
            for name in (base, plus):
                ref = plans[start, name]
                n = int(ref['accepted'])
                clone = build(name, STARTS[(STARTS.index(start)+1) % len(STARTS)])
                first = images(m, name)
                assert restore(first) == raw and len(first) == int(ref["size5000"])
                load(clone, restore(first), n)
                # Independent replay from the restored state, stopping at the
                # recorded prefix instead of searching again for the boundary.
                for i in range(BASE, n, 25):
                    clone.push(h[i:min(i+25, n)], y[i:min(i+25, n)])
                msg = images(clone, name)
                assert len(msg) == int(ref["size_final"])
                pred, e = score(clone, msg, h, z)
                assert int((e <= .05).sum()) == int(ref["total"])
                final.append((pred, e))
                params.append({k: v.tobytes() for k, v in fields(clone)})
                counts.append(n)
            delta = changes(*final)
            assert params[0].keys() == params[1].keys()
            diff = [k for k in params[0] if params[0][k] != params[1][k]]
            same_weights = all(k not in diff for k in ("net", "scale", "bank", "base_q", "routes", "programs"))
            rows.append(dict(case=case, seed=seed, start=start, model=plus,
                             extra=counts[1]-counts[0], same_params=int(not diff),
                             same_weights=int(same_weights), different_fields=" ".join(diff),
                             **delta))
    return rows


if __name__ == "__main__":
    plans = {s: {} for s, _ in jobs()}
    for name in BONUS:
        for model in (name, name[:-1]):
            for r in read("runs_"+model+".csv"):
                plans[int(r["seed"])][int(r["start"]), model] = r
    with ProcessPoolExecutor(6) as pool:
        rows = [r for block in pool.map(compare, [(s, c, plans[s]) for s, c in jobs()])
                for r in block]
    assert len(rows) == 1200
    writerows("audit.csv", rows)
    print("Runs, identical parameter blocks, identical weights, common tasks, changed tasks, fewer records")
    for m in BONUS:
        group = [r for r in rows if r["model"] == m]
        print(m, len(group), *(sum(r[k] for r in group) for k in
                            ("same_params", "same_weights", "common", "changed")), sum(r["extra"] < 0 for r in group))
