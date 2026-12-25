"""Paired runs. No held-out target is passed to the training or packing calls."""
from upstream import (np, OLD, jobs, STARTS, make_data, ingest, load, snapshot,
                      BASE, EXTRA, LIMIT, pack, split, directory, tags, error,
                      test_basis, ProcessPoolExecutor, read, writerows)
from sharing import model, ALLOW
from dictionary import wrap, unpack, MODES, SHARED, LITERAL, alternatives


def checkpoint(m, mode):
    raw = snapshot(m)
    frame = wrap(pack(raw, "L1+"), raw, mode)
    assert unpack(frame) == raw
    return frame


def train(mode, start, h, y):
    events = []
    m = model(mode, start, events.append)
    ingest(m, h[:BASE], y[:BASE])
    assert len(snapshot(m)) <= LIMIT
    first = msg = checkpoint(m, mode)
    assert len(msg) <= LIMIT
    checks = 1
    for n in range(BASE, BASE+EXTRA, 25):
        base = unpack(msg)
        load(m, base, n+25)
        prior = len(events)
        m.push(h[n:n+25], y[n:n+25])
        attempt = checkpoint(m, mode)
        checks += 1
        if len(attempt) <= LIMIT:
            msg = attempt
            continue
        # Apply 005's stopping rule. Failed attempts and their diagnostic
        # events are discarded. Every short batch restarts at the same base.
        lo, hi, upper = 0, 25, len(attempt)
        saved = events[:prior]
        while hi-lo > 1:
            guess = lo + int((hi-lo)*(LIMIT-len(msg))/max(1, upper-len(msg)))
            k = min(hi-1, max(lo+1, guess))
            load(m, base, n+k)
            del events[prior:]
            m.push(h[n:n+k], y[n:n+k])
            trial = checkpoint(m, mode)
            checks += 1
            if len(trial) <= LIMIT:
                lo, msg, saved = k, trial, events.copy()
            else:
                hi, upper = k, len(trial)
        assert len(msg) <= LIMIT and int.from_bytes(msg[2:4], "little") == n+lo
        return first, msg, checks, saved
    raise AssertionError("extend data stream")


def evaluate(frame, mode, start, h, z):
    # Use a fresh template with a different initialization for the decoder.
    m = model(mode, STARTS[(STARTS.index(start)+1) % len(STARTS)])
    raw = unpack(frame)
    n = int.from_bytes(raw[:2], "little")
    load(m, raw, n)
    p = m.recall(h[:n]) @ test_basis.T
    e = error(p, z[:n])
    assert np.all(np.isfinite(e))
    w = m.codec.net[:int(m.codec.sizes[0])-5]
    assert np.count_nonzero(m.codec.net[len(w):]) == 0
    return p, e, w.copy()


def compare(ref, current):
    (a, e, old), (b, f, new) = ref, current
    n = min(len(e), len(f))
    changed = np.any(a[:n].view("u4") != b[:n].view("u4"), axis=1)
    ok, now = e[:n] <= .05, f[:n] <= .05
    return dict(common=n, changed=int(changed.sum()), worse=int((ok & ~now).sum()),
                better=int((~ok & now).sum()), beyond=int((f[n:] <= .05).sum()),
                missing=int((e[n:] <= .05).sum()), equal_net=int(np.array_equal(old, new)),
                fewer_entries=len(np.unique(abs(old[old != 0])))-len(np.unique(abs(new[new != 0]))))


def stats(frame, w):
    active = w[w != 0]
    entries, counts = np.unique(np.abs(active), return_counts=True)
    signed = len(np.unique(active))
    k = len(entries)
    nz = len(active)
    tag, core = directory(frame)[1]
    stored = int(SHARED <= tag <= SHARED+96)
    if stored:
        assert tag == SHARED+k
    raw = unpack(frame)
    alts = alternatives(split(raw, "N3")[1][1])
    size = len(pack(raw, "L1+"))
    return dict(rows=len(w), nz=nz, signed=signed, entries=k, same=nz-signed,
                opposite=signed-k, reuse=nz-k, grouped=int(counts[counts > 1].sum()),
                groups=int((counts > 1).sum()), stored=stored,
                actual_reuse=stored*(nz-k), actual_grouped=stored*int(counts[counts > 1].sum()),
                mask_used=int(tag == LITERAL), core=core, literal_core=len(alts[LITERAL][0]),
                dict_core=len(alts[SHARED][0]), **alts[SHARED][1],
                bytes_saved=size-len(frame))


def run_one(mode, start, data, reference):
    h, y, z = data
    first, last, checks, log = train(mode, start, h, y)
    pre = evaluate(first, mode, start, h, z)
    final = evaluate(last, mode, start, h, z)
    if reference is None:
        reference = (pre, final)
    q = compare(reference[0], pre)
    d = compare(reference[1], final)
    b, e, w = pre
    a, f, u = final
    n = len(f)
    early = e <= .05
    old = f[:BASE] <= .05
    info = stats(first, w)
    lastinfo = stats(last, u)
    event = np.array(log, dtype=int).reshape(-1, 6)
    _, proposals, tried, valid, removed, touched = map(int, event.sum(axis=0))
    if mode in ("P0", "dict", "mask"):
        assert q["changed"] == d["changed"] == 0
    if mode in ALLOW:
        assert len(event) == len(u)
    out = dict(size5000=len(first), before=int(early.sum()), tight5000=int((e <= .01).sum()),
               rmse5000=float(np.mean(e.astype(float)**2)**.5),
               **{k+"5000": v for k, v in info.items()},
               **{k+"5000": v for k, v in q.items()},
               size_final=len(last), accepted=n, total=int((f <= .05).sum()),
               strict=int((f <= .01).sum()), old=int(old.sum()), new=int((f[BASE:] <= .05).sum()),
               lost=int((early & ~old).sum()), recovered=int((~early & old).sum()),
               drift=int(np.any(b.view("u4") != a[:BASE].view("u4"), axis=1).sum()),
               checks=checks, collisions=n-len(np.unique(tags(h[:n]))),
               proposals=proposals, tried=tried, approved=valid,
               changed_rows=int((event[:, 4] > 0).sum()), avoided_writes=removed,
               changed_positions=touched, **lastinfo, **d)
    assert out["total"] == out["old"]+out["new"]
    assert out["total"] == int((reference[1][1] <= .05).sum()) + d["better"]-d["worse"]+d["beyond"]-d["missing"]
    return out, (pre, final)


def run(job, modes=MODES):
    seed, case = job
    data = make_data(seed, case)
    rows = []
    for start in STARTS:
        ref = None
        for mode in modes:
            values, results = run_one(mode, start, data, ref)
            if mode == "L1+":
                ref = results
            rows.append(dict(case=case, seed=seed, start=start, model=mode, **values))
    return rows


CHECK = ("size5000", "before", "tight5000", "rmse5000", "size_final",
         "accepted", "total", "strict", "old", "new", "lost", "recovered",
         "drift", "checks", "collisions")


def verify(rows):
    published = {(int(r["seed"]), int(r["start"])): r for r in read(OLD/"results/runs_L1+.csv")}
    count = 0
    for r in rows:
        if r["model"] == "L1+":
            prior = published[int(r["seed"]), int(r["start"])]
            for key in CHECK:
                assert float(r[key]) == float(prior[key]), (key, r[key], prior[key])
            count += 1
    return count


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(7) as pool:
        for i, block in enumerate(pool.map(run, jobs()), 1):
            rows.extend(block)
            if i % 4 == 0:
                print(i, len(rows), verify(rows), flush=True)
            if i % 40 == 0:
                for mode in MODES:
                    writerows("runs_"+mode+".csv", [r for r in rows if r["model"] == mode])
