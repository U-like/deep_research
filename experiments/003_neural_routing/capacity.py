"""Independent capacity test with 12 new shapes in the common 12-D feature space."""
from experiment import (WEIGHTS, Codec, build, ingest, error, test_basis, tags, np,
                        STARTS, ProcessPoolExecutor, writerows)
from common import train_basis, F
from streams import mixed
from compressor import softdir, norm

VARIANTS = ("N3","direct8","wide11","int8","overlap")


def data(seed):
    h,y,z = mixed(seed)
    _,y2,z2 = mixed(seed+300000)
    y[1000:2000],z[1000:2000] = y2[:1000],z2[:1000]
    rng = np.random.default_rng(seed+370000)
    raw = rng.normal(size=(12,12)).astype(F)
    dc = softdir()
    shapes = norm(raw-(raw@dc)[:,None]*dc)
    a = (rng.choice([-1,1],3000)*rng.uniform(.45,1.05,3000)).astype(F)
    b = rng.uniform(-.4,.4,3000).astype(F)
    coef = a[:,None]*np.repeat(shapes,250,axis=0)+b[:,None]*dc
    y[2000:] = coef@train_basis.T
    z[2000:] = coef@test_basis.T
    return h,y,z


def trial(seed):
    h,y,z = data(seed)
    rows = []
    for s in STARTS:
        source = Codec.load(WEIGHTS/f"codec_{s}.npz")
        for mode in VARIANTS:
            mem = build(source,mode,s)
            ingest(mem,h[:2000],y[:2000])
            passed_first = None
            for j in range(1,13):
                t = 2000+250*j
                ingest(mem,h[t-250:t],y[t-250:t])
                ok = error(mem.recall(h[:t])@test_basis.T,z[:t])<=.05
                if j==8:
                    passed_first = ok.copy()
                after = int((passed_first&~ok[:4000]).sum()) if j>=8 else 0
                rows.append(dict(seed=seed,start=s,model=mode,step=j,n=t,
                                 bytes=mem.size(),forms=mem.codec.sizes[0],
                                 pairs=mem.codec.sizes[1],new=ok[-250:].sum(),
                                 total=ok.sum(),lost_since_8=after,
                                 collisions=t-len(np.unique(tags(h[:t])))))
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = [x for block in pool.map(trial,range(92000,92040)) for x in block]
    writerows("capacity.csv",rows)
    avg = []
    for mode in VARIANTS:
        for step in range(1,13):
            group = [r for r in rows if r['model']==mode and r['step']==step]
            avg.append(dict(model=mode,step=step,n=group[0]["n"],
                            **{k:np.mean([r[k] for r in group]) for k in
                               ("new","total","forms","pairs","lost_since_8","collisions")}))
    writerows("capacity_mean.csv",avg)
