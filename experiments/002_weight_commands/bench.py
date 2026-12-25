"""Re-run K alongside four fixed-bank alternatives on the data from experiment 001."""
from commands import build, MODES, WEIGHTS, Codec, np
from streams import challenge, mixed, STARTS, ingest, test_basis, error, tags, order_index
from common import ProcessPoolExecutor, writerows, read
from evaluate import jobs
import sys


def stream(seed,kind,order):
    if kind=="full":
        base = challenge(seed,"overflow")
        extra = mixed(seed+200000)
        return tuple(np.concatenate([a[:4000],b[:1000],a[4000:4150]])
                     for a,b in zip(base,extra)),5000
    data = challenge(seed,kind)
    ix = order_index(seed,5000,order)
    return tuple(a[ix] for a in data), 2500 if kind=="repeat" else 4000


def run(job):
    seed,kind,order = job
    (h,y,z),split = stream(*job)
    collisions = len(h)-len(np.unique(tags(h)))
    rows = []
    for start in STARTS:
        source = Codec.load(WEIGHTS/f"codec_{start}.npz")
        for mode in MODES:
            mem = build(source,mode)
            before_bytes = mem.size()
            if mode!="K":
                frozen = mem.codec.bank.tobytes()
            ingest(mem,h[:split],y[:split])
            prev = mem.recall(h[:split])
            ok = error(prev@test_basis.T,z[:split])<=.05
            initial = int(mem.codec.sizes[0])
            ingest(mem,h[split:],y[split:])
            assert mem.sizes.tolist()==[min(mem.cap,len(h)),0]
            decoded = mem.recall(h)
            assert mem.size()==before_bytes<=28080
            if mode!="K":
                assert mem.codec.bank.tobytes()==frozen
            e = error(decoded@test_basis.T,z)
            passed = e<=.05
            old = passed[:split]
            rows.append(dict(seed=seed,kind=kind,order=order,start=start,model=mode,
                bytes=before_bytes,accepted=mem.sizes[0],n=len(h),collisions=collisions,
                split=split,initial=initial,final=mem.codec.sizes[0],pairs=mem.codec.sizes[1],
                before=ok.sum(),old=old.sum(),lost=(ok&~old).sum(),recovered=(~ok&old).sum(),
                changed=np.any(prev!=decoded[:split],axis=1).sum(),new=passed[split:].sum(),
                total=passed.sum(),strict=(e<=.01).sum(),rmse=np.mean(e.astype(float)**2)**.5))
    return rows


def compare_k(part,rows):
    # All previous scores must match, even on the stream with a key collision.
    prior = read(WEIGHTS/f"{part}.csv")
    def scores(data):
        return {(int(r["seed"]),int(r["start"]),r.get("kind",part),r.get("order","cycle")):
                tuple(int(r[k]) for k in ("total","before","old","new","lost"))
                for r in data if r["model"]=="K"}
    assert scores(rows)==scores(prior)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        for part in sys.argv[1:] or ["overflow","mixed","repeat","full"]:
            tasks = [(s,"full","cycle") for s in range(71000,71040)] if part=="full" else jobs(part)
            out = []
            for j,block in enumerate(pool.map(run,tasks),1):
                out.extend(block)
                if j%10==0:
                    print(part,j,flush=True)
            compare_k(part,out)
            writerows(part+".csv",out)
