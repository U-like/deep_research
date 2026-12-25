"""A streaming check: between writes the only model-specific state is a packed frame."""
from experiment import (create, snapshot, make_frames, restored, load, LIMIT, BASE, EXTRA,
                        P, read, np, Z, bank, error, writerows)
from states import make_data, ingest


def online(seed,case,mode,start,method):
    h,y,z=make_data(seed,case)
    net=(P/"predictor.bin").read_bytes()
    def pack(m):
        raw=snapshot(m)
        msg=make_frames(raw,mode,net,[method])[method]
        assert restored(msg,method)==raw
        return msg
    def unpack(msg,cap):
        # All template arrays, including frozen weights, are overwritten.
        m=create(mode,start,cap)
        proj=load(m,restored(msg,method),cap)
        return m,proj

    initial=create(mode,start,BASE)
    ingest(initial,h[:BASE],y[:BASE])
    msg=pack(initial)
    assert len(msg)<=LIMIT
    del initial
    n=BASE
    while n+25<=BASE+EXTRA:
        m,_=unpack(msg,n+25)
        m.push(h[n:n+25],y[n:n+25])
        trial=pack(m)
        del m
        if len(trial)>LIMIT:
            break
        msg=trial
        n+=25
    lo,hi=0,25
    candidate=msg
    upper=len(trial)
    while hi-lo>1:
        k=min(hi-1,max(lo+1,lo+int((hi-lo)*(LIMIT-len(candidate))/max(1,upper-len(candidate)))))
        m,_=unpack(msg,n+k)
        m.push(h[n:n+k],y[n:n+k])
        trial=pack(m)
        del m
        if len(trial)>LIMIT:
            hi,upper=k,len(trial)
        else:
            lo,candidate=k,trial
    n+=lo
    m,proj=unpack(candidate,n)
    e=error(m.recall(h[:n])@(bank(Z)@proj).T,z[:n])
    expected=read("repeat.csv" if case=="repeat" else "full_"+mode+".csv")
    expected,=[r for r in expected if int(r["seed"])==seed and int(r["start"])==start and r["method"]==method]
    assert (n,len(candidate),int((e<=.05).sum()))==tuple(int(expected[k]) for k in ("accepted","size_final","total"))
    return dict(seed=seed,case=case,mode=mode,start=start,method=method,
                accepted=n,bytes=len(candidate),total=int((e<=.05).sum()))


if __name__=="__main__":
    rows=[online(seed,case,mode,101,method) for seed,case,mode in
          [(71000,"full","N3"),(81000,"repeat","N3"),(71000,"full","int8"),(71000,"full","K")]
          for method in ("adaptive","blocks","neural_zstd")]
    writerows("replay.csv",rows)
    print(len(rows),"online replays matched")
