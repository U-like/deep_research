"""Packed online record store. No task indexes enter the encoder or lookup."""
from compressor import *
def keybytes(headers,full):
    if full:return headers.copy()
    return tags(headers).astype('>u4').view('u1').reshape(-1,4)
def as_symbols(k):
    return np.ascontiguousarray(k).view('V'+str(k.shape[1])).ravel()
class Memory:
    def __init__(self,codec,full=False):
        self.codec=codec
        self.full=full
        h=21 if full else 4
        p=24 if codec is None else 2
        self.sizes=np.zeros(2,np.uint16)
        self.recent_id=np.zeros((25,h),np.uint8)
        self.recent=np.zeros((25,12),np.float16)
        self.counts=np.zeros(256,np.uint16)
        self.cap=(28080-self.size())//(h-1+p)
        # First byte is implicit in the group of a record (256 counts).
        self.table=np.zeros((self.cap,h-1+p),np.uint8)
        assert self.size()<=28080
    def size(self):
        return PROJ.nbytes+(self.codec.nbytes() if self.codec else 0)+sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))
    def ids(self):
        h=self.recent_id.shape[1]
        n=int(self.sizes[0])
        out=np.empty((n,h),np.uint8)
        out[:,0]=np.repeat(np.arange(256,dtype=np.uint8),self.counts)
        out[:,1:]=self.table[:n,:h-1]
        return out
    def push(self,pack,samples):
        # The caller passes at most 25 observations. At capacity, stop writing.
        n,k=map(int,self.sizes)
        assert len(pack)<=25-k
        num=min(self.cap-n-k,len(pack))
        if num<=0:return
        self.recent_id[k:k+num]=keybytes(pack[:num],self.full)
        self.recent[k:k+num]=samples[:num]@train_basis/len(X)
        self.sizes[1]+=num
        if k+num==25 or n+k+num==self.cap:self.flush()
    def flush(self):
        n,k=map(int,self.sizes)
        if k==0:return
        data=self.recent[:k]
        if self.codec is not None:
            vals=self.codec.compress(data.astype(F)).astype('<u2').view('u1').reshape(k,2)
        else: vals=data.astype('<f2',copy=False).view('u1').reshape(k,24)
        recent=self.recent_id[:k]
        ix=np.argsort(recent[:,0],kind='stable')
        recent=recent[ix]
        # Merge new records into the 256 buckets; equal tags decode to latest.
        pos=np.cumsum(self.counts)[recent[:,0]].astype(int)+np.arange(k)
        take=np.zeros(n+k,bool);take[pos]=True
        merged=self.table[:n+k].copy()
        merged[~take]=self.table[:n]
        merged[take]=np.column_stack([recent[:,1:],vals[ix]])
        self.table[:n+k]=merged
        self.counts+=np.bincount(recent[:,0],minlength=256).astype(np.uint16)
        self.sizes[:]=n+k,0
        self.recent.fill(0);self.recent_id.fill(0)
    def recall(self,pack):
        assert not self.sizes[1]
        n=int(self.sizes[0])
        queries=as_symbols(keybytes(pack,self.full))
        symbols=as_symbols(self.ids())
        ix=np.argsort(symbols,kind='stable')
        pos=np.searchsorted(symbols[ix],queries,side='right')-1
        sel=ix[pos]
        found=(pos>=0)&(symbols[sel]==queries)
        payload=self.table[sel,self.recent_id.shape[1]-1:].copy()
        if self.codec is not None:
            pred=self.codec.expand(payload.view('<u2').ravel())
        else:pred=payload.view('<f2').astype(F)
        pred[~found]=0
        return pred
