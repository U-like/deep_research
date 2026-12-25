"""Two compiled neural routing policies and a shared online direction generator."""
from routes import Commands, F, np, norm, actions, codebook, unpack, P
from commands import StableMemory, LIMIT, encode_direction, build as baseline

REFERENCE = ("K","bits","address","int8","fixed")
NEW = ("N1","N2","N3","direct8","wide11")


def features(width):
    # Hidden units indexed by frequency. Each row is a form-ID embedding.
    i = np.arange(width,dtype=float)
    h = np.cos(np.pi*(i[:,None]+.5)*i[None,:]/width)*np.sqrt(2/width)
    h[:,0] /= np.sqrt(2)
    return h.astype(F)


def transform(bank):
    # Rows of the frozen bank define five reflections in coefficient space.
    basis = np.eye(12,dtype=F)
    for w in bank.astype(F):
        basis -= (2/(w@w))*np.outer(basis@w,w)
    return basis


class Learned(Commands):
    def __init__(self,source,mode,start):
        super().__init__(source,mode)
        if mode in ("N1","N2"):
            self.routes = np.frombuffer((P/f"{mode}_{start}.bin").read_bytes(),np.uint8).copy()
            assert self.routes.shape==(40,)
        elif mode=="direct8":
            self.programs = np.zeros((8,12),np.uint8)
        else:
            assert mode in ("N3","wide11","overlap")
            del self.programs
            self.net = np.zeros((11 if mode=="wide11" else 8,12),np.int8)
            self.scale = np.ones(1,np.float16)

    def hidden(self):
        h = features(len(self.net))
        if self.mode=="overlap":
            # An additional three orthogonal mixtures of the first eight IDs.
            i = np.arange(8)
            signs = 1 - 2*np.array([i&1, (i>>1)&1, (i>>2)&1],F)
            h = np.vstack([h,signs@h/F(np.sqrt(8))])
        return h

    def generate(self,m):
        h = self.hidden()[:m]
        return norm(h@self.net.astype(F)@transform(self.bank))

    def learn(self,idx,v):
        # One normalized LMS step on the output layer. All rows participate.
        h = self.hidden()[idx]
        target = v@transform(self.bank).T
        a = self.net.astype(F)*F(self.scale[0])
        a += np.outer(h,target-h@a)
        self.scale[0] = np.max(np.abs(a))/127
        self.net[:] = np.clip(np.rint(a / F(self.scale[0])),-127,127).astype(np.int8)

    def begin(self):
        self.w = np.zeros((16,12),np.float16)
        self.w[:5] = self.bank
        self.q = np.empty((16,4),F)
        self.q[:5] = self.base_q
        self.q[5:] = [0.,1.4,0.,1.35]
        m = int(self.sizes[0])
        if hasattr(self,"net"):
            if m>5:
                self.w[5:m] = self.generate(m-5)
        else:
            if hasattr(self,"routes"):
                self.table_values = codebook(actions(self.bank,self.mode),unpack(self.routes),self.mode)
            else:
                self.table_values = np.arange(256,dtype=np.uint8).view(np.int8).astype(F)/128
            self.w[5:m] = norm(self.table_values[self.programs[:m-5]])

    def finish(self):
        del self.w,self.q
        if hasattr(self,"table_values"):
            del self.table_values

    def grow(self,x,err):
        # Same eligibility and pair constraints as 002. Recheck every old
        # direction after rounding the new shared generator parameters.
        width = len(self.net) if hasattr(self,"net") else len(self.programs)
        if self.mode=="overlap":
            width = 11
        cap = 8 if self.sizes[1]==2 else width+5
        while self.sizes[0]<cap:
            m = int(self.sizes[0])
            ids = np.flatnonzero(err>LIMIT)
            if not len(ids):
                return
            similar = np.max(abs(norm(x[ids])@self.w[:m].astype(F).T),axis=1)
            ids = ids[similar<.998]
            if not len(ids):
                return
            ids = ids[self.find(x[ids])[2]>LIMIT]
            if not len(ids):
                return
            chosen = self.choose(x,ids)
            if chosen is None:
                return
            v = norm(x[chosen])
            a = x@v
            matched = np.linalg.norm(x-a[:,None]*v,axis=1)<=LIMIT
            v = norm((x[matched]*a[matched,None]).sum(axis=0))
            v *= np.sign(v[np.argmax(abs(v))])
            if hasattr(self,"net"):
                self.learn(m-5,v)
                self.w[5:m+1] = self.generate(m-4)
                bank = self.w[:m+1].astype(F)
                dots = x@bank.T
                j = abs(dots).argmax(1)
                err = np.linalg.norm(x-dots[np.arange(len(j)),j,None]*bank[j],axis=1)
            else:
                ids = encode_direction(v,self.table_values)
                vec = norm(self.table_values[ids])
                if np.max(abs(self.w[:m].astype(F)@vec))>.9995:
                    return
                self.programs[m-5] = ids
                self.w[m] = vec
                err = np.minimum(err,np.linalg.norm(x-(x@vec)[:,None]*vec,axis=1))
            self.sizes[0] += 1


def build(source,mode,start):
    if mode in REFERENCE:
        return baseline(source,mode)
    return StableMemory(Learned(source,mode,start))
