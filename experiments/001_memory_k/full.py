"""Second capacity limit: lossless 39-bit records when no pairs are registered."""
from evaluate import build
from controller import Controller, StableMemory
from streams import challenge, mixed, ingest, np, json, P, STARTS, Codec, tags, error, test_basis, ProcessPoolExecutor, writerows

class Compact(StableMemory):
    def __init__(self,codec):
        super().__init__(codec)
        self.packed=np.zeros(1,np.uint8)
        assert self.size()==28079

    def _store(self,table):
        # In the single-form mode a 16-bit word has only 32768 legal values.
        raw=table[:int(self.sizes[0])].copy()
        code=raw[:,3:].view('<u2').reshape(-1)
        assert np.all((code<16384)|((code>=40960)&(code<57344)))
        code[code>=40960]-=24576
        bits=np.unpackbits(raw,axis=1,bitorder='little')[:,:39]
        payload=np.packbits(bits.reshape(-1),bitorder='little')
        self.table.fill(0)
        self.table.ravel()[:len(payload)]=payload

    def _load(self):
        n=int(self.sizes[0])
        table=np.zeros((self.cap,5),np.uint8)
        bits=np.unpackbits(self.table.ravel(),bitorder='little')[:39*n].reshape(n,39)
        table[:n]=np.packbits(bits,axis=1,bitorder='little')
        code=table[:n,3:].view('<u2').reshape(-1)
        code[code>=16384]+=24576
        return table

    def push(self,pack,samples):
        if not self.packed[0] and self.sizes[0]==self.cap and self.codec.sizes[1]==0:
            self._store(self.table)
            self.cap=self.table.nbytes*8//39
            self.packed[0]=1
        super().push(pack,samples)

    def flush(self):
        if not self.packed[0]:
            return super().flush()
        working=self._load()
        storage,self.table=self.table,working
        self.codec.singles_only=True
        try:
            super().flush()
        finally:
            del self.codec.singles_only
            self.table=storage
        self._store(working)

    def recall(self,pack):
        if not self.packed[0]:
            return super().recall(pack)
        working=self._load()
        storage,self.table=self.table,working
        try:
            return super().recall(pack)
        finally:
            self.table=storage

def hard(seed):
    h,y,z=challenge(seed,'overflow')
    extra=mixed(seed+200000)
    h,y,z=[np.concatenate([a[:4000],b[:1000],a[4000:4150]]) for a,b in zip((h,y,z),extra)]
    rows=[]
    for start in STARTS:
        source=Codec.load(P/f'codec_{start}.npz')
        for mode in ('I2','K','K+'):
            if mode=='K+':
                mem=Compact(Controller(source,json.loads((P/'policy.json').read_text())))
            else:
                mem=build(source,mode)
            ingest(mem,h[:5000],y[:5000])
            assert list(mem.codec.sizes)==[8,0]
            old=mem.recall(h[:5000])
            before=error(old@test_basis.T,z[:5000])<=.05
            ingest(mem,h[5000:],y[5000:])
            pred=mem.recall(h)
            passed=error(pred@test_basis.T,z)<=.05
            taken=int(mem.sizes[0])-5000
            assert taken=={'K+':128,'K':0,'I2':11}[mode]
            assert mem.size()<=28080
            rows.append(dict(seed=seed,start=start,model=mode,bytes=mem.size(),
                tags_lost=len(h)-len(np.unique(tags(h))),before=before.sum(),old=passed[:5000].sum(),
                lost=(before&~passed[:5000]).sum(),new=passed[5000:].sum(),accepted=taken,
                total=passed.sum(),final=int(mem.codec.sizes[0])))
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        rows=[a for block in pool.map(hard,range(71000,71040)) for a in block]
    writerows('full.csv',rows)
    for mode in ('I2','K','K+'):
        sub=[r for r in rows if r['model']==mode]
        print(mode,{k:float(np.mean([r[k] for r in sub])) for k in sub[0] if k!='model'})
