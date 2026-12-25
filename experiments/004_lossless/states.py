"""Re-run the upstream writers and save uncompressed reference states for the evaluator."""
from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"003_neural_routing"))
from models import build, REFERENCE, np
import models
models.P = ROOT/"003_neural_routing"/"results"
from routes import STARTS, WEIGHTS, Codec
from common import PROJ, X, Z, F, tags, bank, error, writerows, read, ProcessPoolExecutor
from bench import stream, ingest
from streams import mixed, funcs

LIMIT = 28080
BASE = 5000
EXTRA = 1000
MODES = REFERENCE + ("N1","N2","N3")
WORK = Path(os.environ.get("LOSSLESS_CACHE",".cache"))
WORK.mkdir(exist_ok=True)
# Fixed buffers: two uint16 sizes, 25 packed observations and pair staging.
RESERVE = 4+700+192
SCENARIOS = (("full",71000),("repeat",81000))


def make_data(seed,case):
    (h,y,z),_ = stream(seed,case,"cycle" if case=="full" else "random")
    r = np.random.default_rng(640000+seed)
    n = BASE+EXTRA-len(h)
    add_h = mixed(seed+401000)[0][:n]
    a = (r.uniform(.6,1.5,n)*r.choice([-1,1],n)).astype(F)
    b = r.uniform(-.5,.5,n).astype(F)
    ids = r.integers(13,size=n)
    def sample(x):
        waves = np.vstack([f(k*np.pi*x) for k in (2,3) for f in (np.sin,np.cos)])
        if case=="full":
            return a[:,None]*waves[3]+b[:,None]
        # New independent parameters, same 13 directions as experiment 003.
        base = np.vstack((funcs(x),waves))
        u = np.random.default_rng(321000+seed).normal(size=(4,len(base)))
        u = (u/np.linalg.norm(u,axis=1,keepdims=True)).astype(F)
        return a[:,None]*np.vstack((base,u@base))[ids]+b[:,None]
    return np.vstack((h,add_h)),np.vstack((y,sample(X))),np.vstack((z,sample(Z)))


def fields(m):
    # This order is also used by the decoder. All non-array attributes are
    # fixed by model firmware or derived from the active record count.
    return [(k,a) for k,a in vars(m.codec).items() if isinstance(a,np.ndarray) and k!="pending"]


def create(mode,start,capacity=BASE+EXTRA):
    m = build(Codec.load(WEIGHTS/f'codec_{start}.npz'),mode,start)
    m.cap = capacity
    m.table = np.zeros((capacity,5),np.uint8)
    return m


def snapshot(m):
    n = int(m.sizes[0])
    temp = b"".join(a.tobytes() for a in (m.sizes,m.recent_id,m.recent,m.codec.pending))
    coeff = b"".join(a.tobytes() for _,a in fields(m))
    raw = temp+PROJ.tobytes()+coeff+m.counts.tobytes()+m.table[:n].tobytes()
    assert len(temp)==RESERVE and len(raw)==m.size()-5*(m.cap-n)
    return raw


def dataset(job):
    seed,case = job
    h,y,z = make_data(seed,case)
    np.savez(WORK/f"{seed}.npz",h=h,y=y,z=z)
    for start in STARTS:
        for mode in (MODES if case=="full" else ("N3",)):
            model = create(mode,start)
            ingest(model,h[:BASE],y[:BASE])
            prefix = WORK/f"{seed}_{mode}_{start}"
            # These evaluator snapshots are never counted as model input.
            with prefix.with_suffix(".raw").open("wb") as f:
                f.write(snapshot(model))
                for i in range(BASE,BASE+EXTRA,25):
                    ingest(model,h[i:i+25],y[i:i+25])
                    f.write(snapshot(model))
    return seed


def jobs():
    return [(seed,case) for case,start in SCENARIOS for seed in range(start,start+40)]


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        for i,s in enumerate(pool.map(dataset,jobs()),1):
            if i%5==0: print(i,s,flush=True)
