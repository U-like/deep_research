"""Compare complete state images. The cache contains the evaluator's oracle snapshots."""
from states import (WORK, RESERVE, LIMIT, BASE, EXTRA, MODES, STARTS, create, snapshot,
                    fields, jobs, np, error, Z, bank, PROJ, ProcessPoolExecutor, tags)
from formats import (NAMES, CORE, make_frames, restored, Reader, split, options,
                     choice, encode, decode, chunks, blocked)
from common import P, writerows, read
from pathlib import Path
import sys


def load(model,raw,capacity):
    """Restore all arrays from bytes. Do not retain parameters from the template."""
    offset=0
    def take(a):
        nonlocal offset
        data = np.frombuffer(raw,dtype=a.dtype,count=a.size,offset=offset).reshape(a.shape)
        offset+=a.nbytes
        if not a.flags.writeable:
            a.flags.writeable=True
            a[:]=data
            a.flags.writeable=False
        else:
            a[:]=data
    for a in (model.sizes,model.recent_id,model.recent,model.codec.pending):
        take(a)
    projection=np.empty_like(PROJ)
    take(projection)
    for _,a in fields(model):
        take(a)
    take(model.counts)
    model.cap=capacity
    model.table=np.zeros((capacity,5),np.uint8)
    n=int(model.sizes[0])
    take(model.table[:n])
    assert offset==len(raw) and model.sizes[1]==0 and model.counts.sum()==n
    assert projection.tobytes()==PROJ.tobytes() and snapshot(model)==raw
    return projection


def profile(raw,mode,net):
    # Per-section sizes after any local raw fallback, without frame header.
    _,parts,_=split(raw,mode)
    records={m:{} for m in NAMES}
    for j,src in enumerate(parts):
        opts=options(src,j,net,verify=True)
        key=("projection","codec","index","lo","hi")[j]
        for m in NAMES:
            if m=="blocks":
                k=chunks(j)
                payload=sum(len(blocked(src[i:i+k])[1]) for i in range(0,len(src),k))
            else:
                payload=len(choice(m,opts,j)[1])
            records[m][key]=payload
    return records


def terminal(model,mode,base,prev,next_size,method,net,h,y):
    # The refused batch is never committed. Re-run short final batches from
    # the preceding snapshot, even when adding the first example changes the codec.
    n=int.from_bytes(base[:2],"little")
    hi=25
    lo=0
    low_size=len(prev)
    trials=0
    while hi-lo>1:
        if method=="raw":
            k=min(24,(LIMIT-low_size)//5)
            if k==0: break
        else:
            guess=lo+int((hi-lo)*(LIMIT-low_size)/max(1,next_size-low_size))
            k=min(hi-1,max(lo+1,guess))
        load(model,base,n+k)
        model.push(h[n:n+k],y[n:n+k])
        assert model.sizes.tolist()==[n+k,0]
        reference=snapshot(model)
        msg=make_frames(reference,mode,net,[method])[method]
        assert restored(msg,method)==reference
        trials+=1
        if len(msg)<=LIMIT:
            lo,prev,low_size=k,msg,len(msg)
        else:
            hi,next_size=k,len(msg)
        if method=="raw": break
    return prev,trials


def measure(seed,case,mode,start,net,h,y,z):
    model=create(mode,start)
    fixed=RESERVE+1200+CORE[mode]+512
    assert fixed==len(snapshot(model))
    prefix=WORK/f"{seed}_{mode}_{start}.raw"
    last={}
    counts={m:0 for m in NAMES}
    active=list(NAMES)
    checks={}
    with prefix.open("rb") as f:
        for k in range(BASE,BASE+EXTRA+1,25):
            raw=f.read(fixed+5*k)
            assert len(raw)==fixed+5*k and int.from_bytes(raw[:2],"little")==k
            frames=make_frames(raw,mode,net,active)
            if k==BASE:
                parts=profile(raw,mode,net)
                for method in active:
                    assert len(frames[method])<=LIMIT
                    parts[method]["size5000"]=len(frames[method])
                load(model,raw,k)
                before=model.recall(h[:k])
                passed=error(before@(bank(Z)@PROJ).T,z[:k])<=.05
            for method in active.copy():
                msg=frames[method]
                assert restored(msg,method)==raw, (method,k)
                counts[method]+=1
                if len(msg)<=LIMIT:
                    last[method]=msg
                else:
                    active.remove(method)
                    last[method],trials=terminal(model,mode,previous,last[method],
                                                len(msg),method,net,h,y)
                    counts[method]+=trials
            if not active: break
            previous=raw
    assert not active, ("increase EXTRA",seed,case,mode,start,active)
    rows=[]
    for method,msg in last.items():
        assert len(msg)<=LIMIT
        raw=restored(msg,method)
        n=int.from_bytes(raw[:2],"little")
        projection=load(model,raw,n)
        pred=model.recall(h[:n])
        e=error(pred@(bank(Z)@projection).T,z[:n])
        ok=e<=.05
        if n in checks:
            assert checks[n]==pred.tobytes()
        else:
            checks[n]=pred.tobytes()
        rows.append(dict(seed=seed,case=case,mode=mode,start=start,method=method,
                    **parts[method],size_final=len(msg),accepted=n,extra=n-BASE,
                    before=passed.sum(),old=ok[:BASE].sum(),lost=(passed&~ok[:BASE]).sum(),
                    recovered=(~passed&ok[:BASE]).sum(),new=ok[BASE:].sum(),total=ok.sum(),
                    strict=(e<=.01).sum(),checks=counts[method],collisions=n-len(np.unique(tags(h[:n])))))
    return rows


def trial(job):
    seed,case=job
    net=(P/'predictor.bin').read_bytes()
    with np.load(WORK/f"{seed}.npz",allow_pickle=False) as data:
        h,y,z=data['h'],data['y'],data['z']
    return [r for start in STARTS for mode in (MODES if case=="full" else ("N3",))
            for r in measure(seed,case,mode,start,net,h,y,z)]


if __name__=="__main__":
    with ProcessPoolExecutor(7) as pool:
        for case in sys.argv[1:] or ["repeat","full"]:
            rows=[]
            for i,block in enumerate(pool.map(trial,[j for j in jobs() if j[1]==case]),1):
                rows.extend(block)
                if i%5==0: print(case,i,len(rows),flush=True)
            if case=="full":
                for mode in MODES:
                    writerows("full_"+mode+".csv",[r for r in rows if r["mode"]==mode])
            else:
                writerows(case+".csv",rows)
