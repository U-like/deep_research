"""Pack two sparse vectors into one physical slot under a learned loss budget."""
from stable import Stable, StableMemory, F, np, norm, LIMIT, signed_decode, signed_quant, quant
from policy import features, forward

def prune(v):
    keep = np.argsort(-np.abs(v),kind='stable')[:5]
    out = np.zeros(12,np.float16)
    out[keep] = v[keep]
    return out

def pack(v):
    mask = (v != 0)
    ids = np.flatnonzero(mask)
    assert len(ids)<=5
    a = np.zeros(6,np.uint16)
    a[0] = (1 << ids).sum()
    a[1:len(ids)+1] = v[ids].astype(np.float16).view(np.uint16)
    return a.view(np.float16)

def unpack(a):
    ids = np.flatnonzero(int(a.view(np.uint16)[0]) & (1<<np.arange(12)))
    out = np.zeros(12,np.float16)
    out[ids] = a[1:len(ids)+1]
    return out

class Controller(Stable):
    def __init__(self,source,theta,mode='K'):
        super().__init__(source,mode)
        self.theta = np.array(theta,np.float16)
        assert self.theta.shape==(19,)
        self.layout = np.full((8,2),255,np.uint8)
        self.layout[:,0]=np.arange(8)

    def begin(self):
        # Unpack into temporary working arrays. Only the original buffers persist.
        self.storage,self.scales = self.w,self.q
        self.w = np.zeros((16,12),np.float16)
        self.q = np.zeros((16,4),F)
        self.q[:8] = self.scales
        self.q[8:] = [0.,1.4,0.,1.35]
        for j,(a,b) in enumerate(self.layout):
            if b==255:
                self.w[a] = self.storage[j]
            else:
                self.w[a] = unpack(self.storage[j,:6])
                self.w[b] = unpack(self.storage[j,6:])

    def finish(self,write):
        if write:
            for j,(a,b) in enumerate(self.layout):
                if b==255:
                    self.storage[j] = self.w[a]
                else:
                    self.storage[j,:6] = pack(self.w[a])
                    self.storage[j,6:] = pack(self.w[b])
            self.scales[:] = self.q[:8]
        self.w,self.q = self.storage,self.scales
        del self.storage,self.scales

    def expand(self,words):
        self.begin()
        try:
            return super().expand(words)
        finally:
            self.finish(False)

    def compress(self,u):
        self.begin()
        try:
            return super().compress(u)
        finally:
            self.finish(True)

    def risks(self):
        # Pair components stay protected. Estimate how many stored answers
        # would cross the error threshold when pruning each other direction.
        used = self.pairs[:int(self.sizes[1])].ravel()
        old = self.old_records.astype(np.int32)
        if self.sizes[0]>8:
            old[(old>=16384)&(old<40960)] = -1
            old[old>=40960] -= 24576
        else:
            old[old>=16384] = -1
        ids = old//2048
        scores = []
        for slot,(i,b) in enumerate(self.layout):
            if b!=255 or i in used:
                continue
            v = self.w[i].astype(F)
            diff = prune(v).astype(F)-v
            scale = float(np.linalg.norm(diff))
            codes = old[ids==i]
            lo,hi,_,width = self.q[i]
            amp = signed_decode(codes//64%32,lo,hi)
            shift = np.abs(amp)*scale
            if self.mode=='K':
                cosine = np.sign(amp)*float(diff@self.dc)/max(scale,1e-9)
                x = features(shift,(hi-lo)/15,2*width/63,cosine)
                cost = float(forward(x,self.theta)[1].sum())
            elif self.mode=='L2':
                cost = float(np.sum((shift/.05)**2))
            else:
                cost = float(slot)/1000
            scores.append((cost,slot,int(i)))
        return sorted(scores)

    def rearrange(self,v,x):
        choices = self.risks()
        if not choices:
            return False
        # Compare keeping the new vector dense vs storing its five largest weights.
        def benefit(w):
            w = w.astype(F)
            a = signed_quant(x@w,0.,1.4)[1]
            e = np.linalg.norm(x-a[:,None]*w,axis=1)
            return int((e<=.05).sum())
        m = int(self.sizes[0])
        risk,slot,i = choices[0]
        thin = prune(v)
        shared = benefit(thin)-risk
        dense = benefit(v)-risk-choices[1][0] if len(choices)>1 else -np.inf
        if self.mode=='first' and len(choices)>1:
            dense = shared+1
        elif max(dense,shared)<=0:
            return False
        self.w[i] = prune(self.w[i])
        if dense >= shared and len(choices)>1:
            _,free,j = choices[1]
            self.layout[slot] = [i,j]
            self.w[j] = prune(self.w[j])
            self.layout[free] = [m,255]
            self.w[m] = v
        else:
            self.layout[slot] = [i,m]
            self.w[m] = thin
        self.sizes[0]+=1
        return True

    def grow(self,x,err):
        super().grow(x,err)
        if self.sizes[0]<8 or self.sizes[1]==2:
            return
        while self.sizes[0]<16:
            basis = self.w[:self.sizes[0]].astype(F)
            dots = x@basis.T
            best = np.abs(dots).argmax(1)
            delta = x-dots[np.arange(len(x)),best,None]*basis[best]
            ids = np.flatnonzero(np.linalg.norm(delta,axis=1)>.05)
            if not len(ids):
                return
            ids = ids[self.find(x[ids])[2]>LIMIT]
            chosen = self.choose(x,ids) if len(ids) else None
            if chosen is None:
                return
            v = norm(x[chosen])
            scaling = x@v
            match = np.linalg.norm(x-scaling[:,None]*v,axis=1)<=LIMIT
            v = norm((x[match]*scaling[match,None]).sum(axis=0))
            if not self.rearrange(v,x[match]):
                return
