"""Persist all numerical N3 state, then restore without any training weights or commands."""
from models import np, Learned, StableMemory, build
from routes import P, WEIGHTS, Codec
from common import bank, Z, PROJ, error
from bench import stream, ingest

SNAPSHOT = P/"N3_81000.npz"


def save():
    m = build(Codec.load(WEIGHTS/"codec_101.npz"),"N3",101)
    (h,y,_),_ = stream(81000,"repeat","cycle")
    ingest(m,h,y)
    state = {"projection":PROJ}
    for name,obj in [("mem",m),("codec",m.codec)]:
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray):
                state[name+"_"+k] = v
    assert sum(a.nbytes for a in state.values())==m.size()==28077
    np.savez_compressed(SNAPSHOT,**state)
    return m.recall(h)


def restore():
    m = StableMemory.__new__(StableMemory)
    m.codec = Learned.__new__(Learned)
    m.codec.mode = "N3"
    m.full = False
    with np.load(SNAPSHOT,allow_pickle=False) as data:
        proj = data["projection"]
        for k in data.files:
            if k!="projection":
                prefix,attr = k.split("_",1)
                setattr(m if prefix=="mem" else m.codec,attr,data[k])
    m.cap = len(m.table)
    m.codec.bank.flags.writeable = False
    assert not hasattr(m.codec,"programs") and not hasattr(m.codec,"w")
    assert m.size()==28077
    return m,proj


def probe():
    m,proj = restore()
    (h,_,z),_ = stream(81000,"repeat","cycle")
    ix = np.random.default_rng(2015).permutation(len(h))
    decoded = m.recall(h[ix])[np.argsort(ix)]
    rows = []
    for condition in ("restored","net_zero"):
        if condition=="net_zero":
            m.codec.net.fill(0)
        passed = error(m.recall(h)@(bank(Z)@proj).T,z)<=.05
        rows.append(dict(condition=condition,original=passed[:1000].sum(),
                         new_shapes=passed[1000:].sum(),total=passed.sum()))
    return decoded,rows


if __name__=="__main__":
    import sys
    from common import writerows
    if "--read" in sys.argv:
        _,rows = probe()
        writerows("snapshot.csv",rows)
        print(rows)
    else:
        original = save()
        decoded,rows = probe()
        np.testing.assert_array_equal(original,decoded)
        print(rows)
