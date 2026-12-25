"""Paired replay with a byte cap, matching the batch policy of experiment 004."""
import sys
from learner import (np, build, BASE, EXTRA, STARTS, jobs, snapshot, ingest, load,
                     PREV, P, read, writerows, test_basis, error, tags, family,
                     make_data, MODES, RATES, ProcessPoolExecutor, LIMIT, budget)
from packing import pack, restore, directory, PACKED, FACTORS, ARCH

CONTROL = ("N3",) + tuple(m for m in MODES if m != "N3") + ("N3w",)
BONUS = ("N3+", "L1+", "O1+", "N1+", "int8+")
ALL = CONTROL + tuple(RATES) + BONUS


def images(model, name):
    raw = snapshot(model)
    msg = pack(raw, name)
    assert ARCH[msg[0]] == name and restore(msg) == raw
    return msg


def train(model, name, h, y):
    # No reserve for unused rows. Even the uncompressed state fits up to 5000.
    ingest(model, h[:BASE], y[:BASE])
    assert len(snapshot(model)) <= LIMIT
    first = msg = images(model, name)
    assert len(msg) <= LIMIT
    checks = 1
    for n in range(BASE, BASE + EXTRA, 25):
        raw = restore(msg)
        load(model, raw, n+25)
        model.push(h[n:n+25], y[n:n+25])
        attempt = images(model, name)
        checks += 1
        if len(attempt) <= LIMIT:
            msg = attempt
            continue
        # The same interpolation rule as 004, always replaying the last
        # short batch from the previous complete image, no target peeking.
        lo, hi, upper = 0, 25, len(attempt)
        while hi-lo > 1:
            guess = lo + int((hi-lo)*(LIMIT-len(msg))/max(1, upper-len(msg)))
            k = min(hi-1, max(lo+1, guess))
            load(model, raw, n+k)
            model.push(h[n:n+k], y[n:n+k])
            trial = images(model, name)
            checks += 1
            if len(trial) <= LIMIT:
                lo, msg = k, trial
            else:
                hi, upper = k, len(trial)
        assert len(msg) <= LIMIT and int.from_bytes(msg[2:4], "little") == n+lo
        return first, msg, checks
    raise AssertionError("increase EXTRA")


def score(model, msg, h, z):
    raw = restore(msg)
    n = int.from_bytes(raw[:2], "little")
    load(model, raw, n)
    pred = model.recall(h[:n]) @ test_basis.T
    e = error(pred, z[:n])
    assert np.all(np.isfinite(e))
    return pred, e


def study_weights(codec):
    out = dict(distinct="", zeros="", nonzero_dups="", max_count="", width="",
               net_bytes="", rows_used="", equal_rows="", same_shapes="")
    if hasattr(codec, "net"):
        w = codec.net
        vals, freq = np.unique(w, return_counts=True)
        width, sparse, size = budget(w)
        n = int(codec.sizes[0]) - 5
        active = w[:n] if codec.__class__.__name__ == "Local" else w
        generated = codec.generate(n).astype(np.float16)
        out.update(distinct=len(vals), zeros=int((w == 0).sum()),
                   nonzero_dups=int((freq[vals != 0] - 1).sum()), max_count=int(freq.max()),
                   width=int(width), net_bytes=int(size), rows_used=len(active),
                   equal_rows=len(active)-len(np.unique(active, axis=0)),
                   same_shapes=n-len(np.unique(generated, axis=0)))
    return out


def changes(ref, alt):
    (p, e), (q, f) = ref, alt
    k = min(len(e), len(f))
    diff = np.any(p[:k].view('u4') != q[:k].view('u4'), axis=1)
    a, b = e[:k] <= .05, f[:k] <= .05
    return dict(common=k, changed=int(diff.sum()), worse=int((a & ~b).sum()),
                better=int((~a & b).sum()), beyond=int((f[k:] <= .05).sum()),
                missing=int((e[k:] <= .05).sum()))


def evaluate(seed, case, start, name, data, reference):
    h, y, z = data
    m = build(name, start)
    first, last, checks = train(m, name, h, y)
    sizes = directory(first)
    before = score(m, first, h, z)
    w = study_weights(m.codec)
    p, e = before
    ok = e <= .05
    final = score(m, last, h, z)
    q, f = final
    n = len(f)
    old = f[:BASE] <= .05
    if reference is None:
        reference = (before, final)
    delta = changes(reference[0], before)
    paired = changes(reference[1], final)
    row = dict(seed=seed, case=case, start=start, model=name,
               size5000=len(first), core=sizes[1][1], codes=sizes[3][1]+sizes[4][1],
               packed=int(sizes[1][0] == PACKED), grouped=int(sizes[3][0] == FACTORS),
               before=int(ok.sum()), tight5000=int((e <= .01).sum()),
               rmse5000=float(np.mean(e.astype(float)**2)**.5),
               changed5000=delta['changed'], worse5000=delta['worse'], better5000=delta['better'],
               **w, size_final=len(last), accepted=n, total=int((f <= .05).sum()),
               strict=int((f <= .01).sum()), old=int(old.sum()), new=int((f[BASE:] <= .05).sum()),
               lost=int((ok & ~old).sum()), recovered=int((~ok & old).sum()),
               drift=int(np.any(p.view("u4") != q[:BASE].view("u4"), axis=1).sum()),
               forms=int(m.codec.sizes[0]), pairs=int(m.codec.sizes[1]), checks=checks,
               collisions=n-len(np.unique(tags(h[:n]))), **paired)
    assert row["total"] == row["old"] + row["new"]
    assert row["total"] == int((reference[1][1] <= .05).sum()) + paired['better'] - paired['worse'] + paired['beyond'] - paired['missing']
    return row, (before, final)


def trial(job):
    seed, case, names = job
    data = make_data(seed, case)
    rows = []
    for start in STARTS:
        ref = None
        for name in names:
            row, states = evaluate(seed, case, start, name, data, ref)
            if name == "N3":
                ref = states
            rows.append(row)
    return rows


def verify_004(rows):
    expected = {}
    for mode in MODES:
        for r in read(PREV / "results" / ("full_"+mode+".csv")):
            if r["method"] == "adaptive":
                expected[int(r["seed"]), int(r["start"]), mode] = r
    for r in read(PREV / "results" / "repeat.csv"):
        if r["method"] == "adaptive":
            expected[int(r["seed"]), int(r["start"]), "N3"] = r
    count = 0
    for r in rows:
        prior = expected.get((int(r["seed"]), int(r["start"]), r["model"]))
        if prior is not None:
            for key in ("size5000", "size_final", "accepted", "before", "old", "new",
                        "lost", "recovered", "total", "strict", "checks", "collisions"):
                assert int(r[key]) == int(prior[key]), (key, r, prior)
            count += 1
    return count


def main(names):
    rows = []
    with ProcessPoolExecutor(7) as pool:
        for i, block in enumerate(pool.map(trial, [(s, c, names) for s, c in jobs()]), 1):
            rows.extend(block)
            if i % 4 == 0:
                print(i, len(rows), flush=True)
            if i % 40 == 0:
                print("matched 004", verify_004(rows), flush=True)
                for name in names:
                    writerows("runs_"+name+".csv", [r for r in rows if r["model"] == name])


if __name__ == "__main__":
    chosen = tuple(sys.argv[1:]) or ALL
    assert chosen[0] == "N3" and set(chosen).issubset(ALL)
    main(chosen)
