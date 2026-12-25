"""Paired evaluation. The evaluator owns all original functions and checkpoint masks."""
from streams import (challenge, ingest, STARTS, Codec, P, np, tags, order_index, test_basis,
                     error, writerows, json, ProcessPoolExecutor, coeffs, Stable)
from controller import Controller, StableMemory
import sys

def build(source,mode):
    if mode=='I2':
        return StableMemory(Stable(source))
    return StableMemory(Controller(source,json.loads((P/'policy.json').read_text()),mode))

def run(job):
    seed,kind,order=job
    h,y,z=challenge(seed,kind)
    ix=order_index(seed,5000,order)
    h,y,z=h[ix],y[ix],z[ix]
    collision=5000-len(np.unique(tags(h)))
    rows=[]
    modes=['I2','K'] if kind=='mixed' else ['I2','first','L2','K']
    split = 2500 if kind=='repeat' else 4000
    upper = (error(coeffs(y)@test_basis.T,z)<=.05).sum()
    for start in STARTS:
        source=Codec.load(P/f'codec_{start}.npz')
        for mode in modes:
            mem=build(source,mode)
            assert mem.cap>=5000
            ingest(mem,h[:split],y[:split])
            before=mem.recall(h[:split])
            ok=error(before@test_basis.T,z[:split])<=.05
            initial=int(mem.codec.sizes[0])
            ingest(mem,h[split:],y[split:])
            assert mem.sizes.tolist()==[5000,0]
            assert mem.size()<=28080
            decoded=mem.recall(h)
            err=error(decoded@test_basis.T,z)
            passed=err<=.05
            old=passed[:split]
            row=dict(seed=seed,kind=kind,order=order,start=start,model=mode,
                     bytes=mem.size(),collisions=collision,raw_pass=upper,split=split,
                     initial=initial,final=int(mem.codec.sizes[0]),
                     pairs=int(mem.codec.sizes[1]),before=ok.sum(),old=old.sum(),
                     lost=(ok&~old).sum(),recovered=(~ok&old).sum(),
                     changed=np.any(before!=decoded[:split],axis=1).sum(),
                     new=passed[split:].sum(),total=passed.sum(),
                     strict=(err<=.01).sum(),rmse=np.mean(err.astype(float)**2)**.5)
            for i,v in enumerate(passed[np.argsort(ix)].reshape(10,500).sum(axis=1)):
                row['group'+str(i)]=v
            rows.append(row)
    return rows

def jobs(which):
    if which=='repeat':
        return [(s,'repeat',o) for s in range(81000,81040) for o in ('cycle','random')]
    if which=='overflow':
        return [(s,k,'cycle') for s in range(71000,71040) for k in ('overflow','reverse')]
    if which=='mixed':
        return [(s,'mixed',o) for s in range(71000,71040) for o in ('cycle','random')]
    raise ValueError(which)

def main():
    with ProcessPoolExecutor(5) as pool:
        for part in sys.argv[1:] or ['overflow','repeat','mixed']:
            out=[]
            for i,block in enumerate(pool.map(run,jobs(part))):
                out.extend(block)
                if (i+1)%10==0:
                    print(part,i+1,flush=True)
            writerows(part+'.csv',out)

if __name__=='__main__':
    main()
