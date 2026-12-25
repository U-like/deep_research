"""Direct reads and an independent replay from the published 003 snapshot."""
from experiment import (P, WORK, MODES, NAMES, BASE, RESERVE, CORE, STARTS, np,
                        create, snapshot, split, load, bank, Z, jobs, error,
                        make_frames, Reader, restored, read, writerows, ProcessPoolExecutor)
from states import ROOT, PROJ
from bench import stream
import snapshot as old

old.SNAPSHOT = ROOT/"003_neural_routing/results/N3_81000.npz"


def access(job):
    seed,case = job
    net = (P/"predictor.bin").read_bytes()
    rows=[]
    for start in STARTS:
        n=RESERVE+1200+CORE["N3"]+512+5*BASE
        with (WORK/f"{seed}_N3_{start}.raw").open('rb') as f:
            raw=f.read(n)
        frames=make_frames(raw,"N3",net)
        _,parts,_=split(raw,"N3")
        rng=np.random.default_rng(seed+start)
        probes = [(0,int(k)*4,4) for k in rng.integers(0,300,32)]
        probes += [(1,96+int(k)*2,2) for k in rng.integers(0,60,32)]
        probes += [(1,296+int(k),1) for k in rng.integers(0,96,32)]
        for method in ("adaptive","blocks"):
            reader=Reader(frames[method])
            assert reader.method==method
            amounts=[]
            for field,a,k in probes:
                reader.touched=0
                result=reader.read(field,a,k)
                assert result==parts[field][a:a+k]
                amounts.append(reader.touched)
            rows.append(dict(seed=seed,case=case,start=start,method=method,
                             size=len(frames[method]),probes=len(amounts),
                             avg_bytes=np.mean(amounts),max_bytes=max(amounts)))
    return rows


def demo(save):
    orig,projection=old.restore()
    assert projection.tobytes()==PROJ.tobytes()
    raw=snapshot(orig)
    assert np.all(orig.table[5000:]==0)
    (h,_,z),_=stream(81000,"repeat","cycle")
    order=np.random.default_rng(2001).permutation(BASE)
    expected=orig.recall(h[order])
    net=(P/"predictor.bin").read_bytes()
    frames=make_frames(raw,"N3",net,verify=True)
    results=[]
    for method,msg in frames.items():
        if method in ("adaptive","blocks","neural_zstd"):
            path=P/f"N3_{method}.bin"
            if save: path.write_bytes(msg)
            msg=path.read_bytes()
        data=restored(msg,method)
        assert data==raw
        m=create("N3",101)
        rebuilt=load(m,data,orig.cap)
        assert rebuilt.tobytes()==projection.tobytes()
        assert m.table.tobytes()==orig.table.tobytes()
        actual=m.recall(h[order])
        assert actual.tobytes()==expected.tobytes()
        passed=error(actual@(bank(Z)@rebuilt).T,z[order])<=.05
        assert passed.sum()==4956
        results.append(dict(method=method,used=len(raw),archived=len(msg),
                            state_bit_errors=0,answer_bit_errors=0,passed=passed.sum()))
    if not save:
        writerows("demo.csv",results)
    print("N3_81000",len(results),"formats, 4956 passing, no bit errors")


if __name__=="__main__":
    import sys
    if "--demo" in sys.argv:
        demo(False)
    else:
        demo(True)
        with ProcessPoolExecutor(4) as pool:
            writerows("access.csv",[r for block in pool.map(access,jobs()) for r in block])
