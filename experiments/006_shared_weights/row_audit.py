"""Independent check on unmodified O-L1+ rows, never called by the writer."""
from upstream import (np, Local, jobs, STARTS, OLD, load, build, make_data, BASE,
                      ingest, snapshot, pack, ProcessPoolExecutor, read, writerows)
from sharing import decide, proposals, created, decoded


def equivalents(q):
    # A nonzero component is normal in FP16 since it is >= 1/(127*sqrt(12)).
    # The FP16 direction fixes signs, zeros and ratios to well within half
    # an integer unit, even for a candidate peak of 127. Try every peak.
    d = decoded(q).astype(float)
    peaks = np.arange(1, 128)[:, None]
    candidates = np.rint(peaks * d / np.max(abs(d))).astype(np.int8)
    same = (decoded(candidates).view("u4") == decoded(q).view("u4")).all(axis=1)
    assert (candidates[same] == q).all(axis=1).any()
    return candidates[same]


class Audit(Local):
    def learn(self, idx, v):
        super().learn(idx, v)
        previous, q = self.net[:idx], self.net[idx]
        old = np.unique(np.abs(previous[previous != 0]))
        variants = equivalents(q)
        budget = int(created(q[None], old)[0])
        pool = proposals(v, q, old)
        costs = created(pool, old)
        pool, costs = pool[costs < budget], costs[costs < budget]
        valid = ((decoded(pool)-v)**2).sum(axis=1) <= np.sum((decoded(q)-v)**2)
        oracle = budget-int(costs[valid].min()) if valid.any() else 0
        neural = decide("P1", v, q, previous)[1][-1]
        rule = decide("distance", v, q, previous)[1][-1]
        assert 0 <= neural <= oracle and 0 <= rule <= oracle
        self.record(dict(row=idx, exact_rows=len(variants),
                         exact_saving=budget-int(created(variants, old).min()),
                         proposals=len(pool), safe=int(valid.sum()), oracle=oracle,
                         neural=neural, distance=rule))


def trial(job):
    seed, case, refs = job
    h, y, _ = make_data(seed, case)
    out = []
    for start in STARTS:
        m = build("L1+", start)
        m.codec.__class__ = Audit
        trace = []
        m.codec.record = trace.append
        n = m.cap = int(refs[start]["accepted"])
        m.table = np.zeros((n, 5), np.uint8)
        ingest(m, h[:BASE], y[:BASE])
        for i in range(BASE, n, 25):
            m.push(h[i:min(i+25, n)], y[i:min(i+25, n)])
        assert len(pack(snapshot(m), "L1+")) == int(refs[start]["size_final"])
        out.extend(dict(case=case, seed=seed, start=start, **r) for r in trace)
    return out


if __name__ == "__main__":
    refs = {s: {} for s, _ in jobs()}
    for r in read(OLD/"results/runs_L1+.csv"):
        refs[int(r["seed"])][int(r["start"])] = r
    with ProcessPoolExecutor(3) as pool:
        rows = [r for block in pool.map(trial, [(s, c, refs[s]) for s, c in jobs()]) for r in block]
    writerows("audit.csv", rows)
    for case in ("full", "repeat"):
        part = [r for r in rows if r["case"] == case]
        keys = ("exact_rows", "exact_saving", "proposals", "safe", "oracle", "neural", "distance")
        print(case, len(part), {k:sum(r[k] for r in part) for k in keys})
        print({k:sum(r[k]>0 for r in part) for k in keys[-3:]})
