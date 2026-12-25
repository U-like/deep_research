"""Row-local proposals, a transient learned risk predictor and a hard veto."""
from upstream import np, norm, F, build, Local

# Bounds on the increase of squared error of one normalized direction.
ALLOW = {"P0": 0., "P1": 0., "search": 0., "distance": 0., "P2": .000025, "P3": .0004}
SHORTLIST = 12


def decoded(q):
    return norm(q.astype(F)).astype(np.float16).astype(F)


def risk_features(v, rows):
    # Approximate a common scale from the dominant coefficient. The evaluator's
    # 200 test points and the exact normalized decoding are not inputs.
    x = rows.astype(np.float64)
    z = v.astype(np.float64)
    peak = np.max(abs(x), axis=1)
    d = x * (np.max(abs(z)) / peak)[:, None] - z
    return np.column_stack((np.sum(abs(d), axis=1), np.max(abs(d), axis=1),
                            (d*d).sum(axis=1), abs(d @ z), peak,
                            np.sum(abs(d*z), axis=1)))


def predictor(v, q):
    # A new 6-12-1 MLP for this write only. Teach it using 256 artificial
    # roundings of this observed direction. Discard it before serialization.
    rng = np.random.default_rng(5606)
    unit = v / np.max(abs(v))
    u = unit * rng.uniform(55., 127., size=(256, 1))
    noise = rng.normal(size=u.shape) * rng.choice([0., .12, .35, .6, 1.2], size=(256, 1))
    noise *= rng.random(u.shape) < .35
    u = np.clip(np.rint(u+noise), -127, 127).astype(np.int8)
    u[:, q == 0] = 0
    x = risk_features(v, u)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-9)
    x = (x-center)/scale
    y = np.linalg.norm(decoded(u)-v, axis=1, keepdims=True).astype(float)
    level, spread = y.mean(), max(1e-8, y.std())
    y = (y-level)/spread
    a = rng.normal(0., .28, (6, 12))
    b = np.zeros(12)
    c = rng.normal(0., .28, (12, 1))
    d = np.zeros(1)
    for _ in range(30):
        hidden = np.tanh(x @ a + b)
        grad = (hidden @ c + d - y) / len(x)
        step = (grad @ c.T) * (1-hidden*hidden)
        a -= .13 * (x.T @ step)
        b -= .13 * step.sum(axis=0)
        c -= .13 * (hidden.T @ grad)
        d -= .13 * grad.sum(axis=0)
    def estimate(rows):
        test = (risk_features(v, rows)-center)/scale
        prediction = np.tanh(test @ a + b) @ c + d
        return np.maximum(0., prediction[:, 0]*spread + level)
    return estimate


def proposals(v, q, old):
    # Try different scales, tying nearby magnitudes first. Never turn
    # an occupied position into a zero or change the sign of a weight.
    mask = q != 0
    sign = np.sign(q)
    magnitudes = np.abs(q)
    upper = (1 << int(magnitudes.max()).bit_length()) - 1
    peaks = np.arange((upper+1)//2, upper+.1, .5)
    base = np.rint(peaks[:, None]*abs(v)/np.max(abs(v))).astype(np.int16)
    base = np.where(mask, np.maximum(base, 1), 0)
    base = np.vstack([magnitudes, base])
    blocks = [base]
    if len(old):
        idx = np.searchsorted(old, base)
        left, right = old[np.maximum(0, idx-1)], old[np.minimum(len(old)-1, idx)]
        closest = np.where(abs(left-base) <= abs(right-base), left, right)
        for limit in (1, 2, 4):
            share = (abs(closest-base) <= limit) & mask
            tied = np.where(share, closest, base)
            blocks.append(tied)
            # Split one of the tentative links when its change is largest.
            split = tied.copy()
            j = abs(tied-base).argmax(axis=1)
            split[np.arange(len(base)), j] = base[np.arange(len(base)), j]
            blocks.append(split)
    # A pair of similar new entries can also share a newly created value.
    a = np.vstack(blocks)
    indices = np.argsort(a, axis=1)
    s = np.take_along_axis(a, indices, axis=1)
    before = np.roll(s, 1, axis=1)
    tied = np.where((before > 0) & (s-before == 1), before, s)
    fixed = np.take_along_axis(tied, np.argsort(indices, axis=1), axis=1)
    values = np.vstack((a, fixed))
    peak = values.max(axis=1)
    values = values[(peak > upper//2) & (peak <= upper)]
    w = np.ascontiguousarray((values*sign).astype(np.int8))
    _, take = np.unique(w.view("V12").ravel(), return_index=True)
    return w[take]


def created(rows, old):
    # Only count genuinely new dictionary entries, ignoring zero and sign.
    present = np.zeros(128, bool)
    present[old] = True
    present[0] = True
    x = np.sort(np.abs(rows), axis=1)
    first = np.column_stack((np.ones(len(x), bool), x[:, 1:] != x[:, :-1]))
    return (first & ~present[x]).sum(axis=1)


def decide(mode, v, q, previous):
    old = np.unique(np.abs(previous[previous != 0]))
    pool = proposals(v, q, old)
    cost = created(pool, old)
    original = int(created(q[None], old)[0])
    useful = cost < original
    pool, cost = pool[useful], cost[useful]
    if not len(pool):
        return q, (0, 0, 0, 0)
    if mode == "search":
        shortlist = np.arange(len(pool))
    else:
        if mode == "distance":
            pred = np.abs(pool.astype(float)/np.abs(pool).max(axis=1)[:, None]
                          - v/np.max(abs(v))).sum(axis=1) * np.max(abs(v))/3.
        else:
            pred = predictor(v, q)(pool)
        # Take the three most promising proposals per saving, up to the same
        # evaluation budget for the learned and hand-written rankings.
        shortlist = []
        for k in sorted(set(cost.tolist())):
            ix = np.flatnonzero(cost == k)
            shortlist.extend(ix[np.argsort(pred[ix], kind="stable")[:3]])
        shortlist = shortlist[:SHORTLIST]
    trial = pool[shortlist]
    target = decoded(q)
    directions = decoded(trial)
    errors = ((directions-v)**2).sum(axis=1)
    if mode == "P0":
        safe = (directions.view("u4") == target.view("u4")).all(axis=1)
    else:
        safe = errors <= float(np.sum((target-v)**2)) + ALLOW[mode]
    accepted = np.flatnonzero(safe)
    if not len(accepted):
        return q, (len(pool), len(trial), 0, 0)
    best = min(accepted, key=lambda i: (cost[shortlist[i]], errors[i]))
    gain = original - int(cost[shortlist[best]])
    return trial[best], (len(pool), len(trial), int(safe.sum()), gain)


class Shared(Local):
    def learn(self, idx, v):
        # Copy on write. No old connection changes when a new row is attached.
        super().learn(idx, v)
        q = self.net[idx].copy()
        chosen, stats = decide(self.policy, v, q, self.net[:idx])
        assert np.array_equal(np.sign(chosen), np.sign(q))
        self.net[idx] = chosen
        # Optional, write-only evaluator hook. Never read by the learner.
        if self.observe is not None:
            self.observe((idx, *stats, int(np.count_nonzero(q != chosen))))


def model(mode, start, observe=None):
    m = build("L1+", start)
    if mode in ALLOW:
        m.codec.__class__ = Shared
        m.codec.policy = mode
        m.codec.observe = observe
    return m
