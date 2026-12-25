"""Is the set of attainable scalar values sensitive to the order of source weights?"""
from commands import lookup, Codec, WEIGHTS, build, np, norm, F, encode_direction
from common import STARTS, writerows

def probe():
    # All models see the same 256 synthetic directions with no task labels.
    dirs = norm(np.random.default_rng(2401).normal(size=(256,12)).astype(F))
    rows = []
    for start in STARTS:
        source = Codec.load(WEIGHTS/f"codec_{start}.npz")
        bank = build(source,"bits").codec.bank
        for mode in ("bits","address","int8","fixed"):
            reference = lookup(bank,mode)
            for perm in range(11):
                raw = bank.ravel()
                if perm:
                    raw = np.random.default_rng(85000+perm).permutation(raw)
                table = lookup(raw.reshape(5,12),mode)
                values = np.unique(table)
                ids = np.array([encode_direction(v,table) for v in dirs])
                distance = np.linalg.norm(norm(table[ids])-dirs,axis=1)
                rows.append(dict(start=start,mode=mode,permutation=perm,
                         levels=len(values),same_codes=int(np.sum(table==reference)),
                         largest_gap=np.max(np.diff(values[np.abs(values)<=1.])),
                         mean_l2=distance.mean(),p95_l2=np.percentile(distance,95)))
    writerows("diagnostic.csv",rows)
    for mode in ("bits","address","int8","fixed"):
        for changed in (False,True):
            sub=[r for r in rows if r["mode"]==mode and bool(r["permutation"])==changed]
            print(mode,changed,*[np.mean([r[k] for r in sub]) for k in
                                ("levels","same_codes","largest_gap","mean_l2","p95_l2")])

if __name__=="__main__":
    probe()
