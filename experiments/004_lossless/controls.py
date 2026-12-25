"""N3 ablations: isolate trainable arrays, projection, records, and the old 39-bit layout."""
from experiment import (load,create,WORK,LIMIT,BASE,EXTRA,RESERVE,STARTS,ProcessPoolExecutor,
                        np,error,Z,bank,jobs,writerows,read,P)
from formats import NAMES, CORE, options, choice, decode, HEADER, blocked

METHODS=("net","trained","projection","records","pack39")
C=RESERVE+1200+CORE["N3"]
T=C+512


def spans(k,n):
    return {"net":[(C-98,C,1)],"trained":[(C-298,C,1)],
            "projection":[(RESERVE,RESERVE+1200,0)],
            "records":[(C,T,2),(T,T+n,3),(T+n,T+2*n,4)]}[k]


def frame(data,k,net):
    n=int.from_bytes(data[:2],"little")
    header=bytes([7,METHODS.index(k)+1])
    if k=="pack39":
        # Same lossless remapping as 001; keep 16-bit words if a pair exists.
        t=np.frombuffer(data,np.uint8,offset=T).copy().reshape(n,5)
        u=t[:,3:].view("<u2").reshape(-1)
        assert np.shares_memory(t,u)
        if data[RESERVE+1200+93] or not np.all((u<16384)|((u>=40960)&(u<57344))):
            return bytes([7,0])+data
        u[u>=40960]-=24576
        payload=np.packbits(np.unpackbits(t,axis=1,bitorder="little")[:,:39].ravel(),bitorder="little")
        return header+data[:T]+payload.tobytes()
    if k=="records":
        t=np.frombuffer(data,np.uint8,offset=T).reshape(n,5)
        data=data[:T]+t[:,3].tobytes()+t[:,4].tobytes()+t[:,:3].tobytes()
    blobs=[]
    pos=0
    for start,stop,j in spans(k,n):
        raw=data[start:stop]
        codec,msg=choice("adaptive",options(raw,j,net),j)
        blobs.extend([data[pos:start],HEADER.pack(NAMES.index(codec),len(msg)),msg])
        pos=stop
    blobs.append(data[pos:])
    return header+b"".join(blobs)


def restore(blob):
    data=blob[2:]
    if not blob[1]: return data
    k=METHODS[blob[1]-1]
    n=int.from_bytes(data[:2],"little")
    if k=="pack39":
        bits=np.unpackbits(np.frombuffer(data,np.uint8,offset=T),bitorder="little")[:n*39].reshape(n,39)
        t=np.packbits(bits,axis=1,bitorder="little")
        u=t[:,3:].view("<u2").reshape(-1)
        assert np.shares_memory(t,u)
        u[u>=16384]+=24576
        return data[:T]+t.tobytes()
    pieces=[]
    pos=offset=0
    for start,stop,j in spans(k,n):
        pieces.append(data[pos:pos+start-offset])
        pos+=start-offset
        cid,length=HEADER.unpack_from(data,pos)
        pos+=HEADER.size
        pieces.append(decode(data[pos:pos+length],NAMES[cid],j,stop-start,b""))
        pos+=length
        offset=stop
    data=b"".join(pieces)+data[pos:]
    if k!="records": return data
    t=np.empty((n,5),np.uint8)
    t[:,:3]=np.frombuffer(data,np.uint8,offset=T+2*n).reshape(n,3)
    t[:,3:]=np.frombuffer(data,np.uint8,offset=T,count=n*2).reshape(2,n).T
    return data[:T]+t.tobytes()


def trial(job):
    seed,case=job
    net=(P/"predictor.bin").read_bytes()
    with np.load(WORK/f"{seed}.npz") as data:
        h,y,z=data["h"],data["y"],data["z"]
    scores=[]
    sizes=[]
    for start in STARTS:
        model=create("N3",start)
        snapshots=[]
        with (WORK/f"{seed}_N3_{start}.raw").open("rb") as f:
            for n in range(BASE,BASE+EXTRA+1,25):
                snapshots.append(f.read(T+5*n))
        for field in ("net","trained","projection"):
            a,b,j=spans(field,BASE)[0]
            raw=snapshots[0][a:b]
            opts=options(raw,j,net,verify=True)
            for method in NAMES:
                if method=="blocks":
                    blocks=[blocked(raw[i:i+128]) for i in range(0,len(raw),128)]
                    rebuilt=b"".join(decode(msg,m,j,min(128,len(raw)-128*k),net)
                                      for k,(m,msg) in enumerate(blocks))
                    assert rebuilt==raw
                    payload=sum(len(msg) for _,msg in blocks)
                    declared=payload+2+len(blocks)*HEADER.size
                elif method=="raw":
                    declared=payload=len(raw)
                else:
                    if method=="adaptive":
                        payload=len(choice(method,opts,j)[1])
                    else:
                        payload=len(opts[method])
                    declared=payload+2+HEADER.size+(64 if method.startswith("neural") else 0)
                sizes.append(dict(case=case,seed=seed,start=start,section=field,method=method,
                                  original=len(raw),payload=payload,framed=declared,
                                  net_gain=max(0,len(raw)-declared)))
        for method in METHODS:
            prev=None
            for idx,raw in enumerate(snapshots):
                msg=frame(raw,method,net)
                assert restore(msg)==raw
                if idx==0: size0=len(msg)
                if len(msg)>LIMIT: break
                prev=msg
            assert prev is not None and len(msg)>LIMIT
            lo,hi=0,25
            raw=snapshots[idx-1]
            n=BASE+25*(idx-1)
            while hi-lo>1:
                q=(hi+lo)//2
                load(model,raw,n+q)
                model.push(h[n:n+q],y[n:n+q])
                from states import snapshot
                base=snapshot(model)
                msg=frame(base,method,net)
                assert restore(msg)==base
                if len(msg)<=LIMIT: prev=msg;lo=q
                else: hi=q
            proj=load(model,restore(prev),n+lo)
            ok=error(model.recall(h[:n+lo])@(bank(Z)@proj).T,z[:n+lo])<=.05
            scores.append(dict(case=case,seed=seed,start=start,method=method,size5000=size0,
                    size_final=len(prev),accepted=n+lo,new=ok[BASE:].sum(),old=ok[:BASE].sum(),total=ok.sum()))
    return scores,sizes


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        all_results=list(pool.map(trial,jobs()))
    writerows("controls.csv",[r for a,b in all_results for r in a])
    for case in ("full","repeat"):
        writerows("weights_"+case+".csv",[r for a,b in all_results for r in b if r["case"]==case])
