"""Paired repeats of 001 and 002, plus a direct-storage and a wider generator control."""
from models import build, NEW, REFERENCE, np
from routes import Codec, WEIGHTS, M_ROOT, STARTS, writerows
from bench import stream, ingest, test_basis, error, tags, ProcessPoolExecutor, jobs, read
import sys


def run(job):
    seed,kind,order,group = job
    (h,y,z),cut = stream(seed,kind,order)
    collisions = len(h)-len(np.unique(tags(h)))
    out = []
    for start in STARTS:
        source = Codec.load(WEIGHTS/f"codec_{start}.npz")
        for mode in group:
            mem = build(source,mode,start)
            size = mem.size()
            codec = mem.codec
            bank = codec.bank.tobytes() if mode!="K" else None
            ingest(mem,h[:cut],y[:cut])
            at_cut = mem.recall(h[:cut])
            old_err = error(at_cut@test_basis.T,z[:cut])
            ok = old_err<=.05
            initial = int(codec.sizes[0])
            ingest(mem,h[cut:],y[cut:])
            assert mem.sizes.tolist()==[min(mem.cap,len(h)),0]
            pred = mem.recall(h)
            assert mem.size()==size<=28080
            if mode!="K":
                assert codec.bank.tobytes()==bank
            e = error(pred@test_basis.T,z)
            passed = e<=.05
            old = passed[:cut]
            out.append(dict(seed=seed,kind=kind,order=order,start=start,model=mode,
                     bytes=size,accepted=mem.sizes[0],n=len(h),collisions=collisions,
                     split=cut,initial=initial,final=codec.sizes[0],pairs=codec.sizes[1],
                     before=ok.sum(),old=old.sum(),lost=(ok&~old).sum(),
                     recovered=(~ok&old).sum(),changed=np.any(at_cut!=pred[:cut],axis=1).sum(),
                     new=passed[cut:].sum(),total=passed.sum(),strict=(e<=.01).sum(),
                     rmse=np.mean(e.astype(float)**2)**.5))
    return out


def check_reference(part,rows):
    def index(data):
        return {(int(r['seed']),r['kind'],r['order'],int(r['start']),r['model']):
                tuple(int(r[k]) for k in ('total','strict','new','old','before','lost','accepted'))
                for r in data if r['model'] in REFERENCE}
    assert index(rows)==index(read(M_ROOT/'results'/f'{part}.csv'))


if __name__=="__main__":
    with ProcessPoolExecutor(7) as pool:
        for part in sys.argv[1:] or ['repeat','overflow','mixed','full']:
            tests = [(s,'full','cycle') for s in range(71000,71040)] if part=='full' else jobs(part)
            tasks = [(*job,group) for job in tests for group in (NEW,REFERENCE)]
            out = []
            for i,block in enumerate(pool.map(run,tasks),1):
                out.extend(block)
                if i%20==0:
                    print(part,i,len(tasks),flush=True)
            check_reference(part,out)
            writerows(part+'.csv',out)
