"""Confirm a new shape with repeated examples, calibrate pairs on 16+ samples."""
from adaptive import *
class Stable(Adaptive):
    def __init__(self,source,mode='stable'):
        super().__init__(source,mode)
        self.w=self.w.astype(np.float16)
        self.pending=np.zeros((2,16,3),np.float16)
        self.status=np.zeros(2,np.uint8) # 255 means committed
    def choose(self,x,ids):
        if self.mode=='delay':return ids[0]
        dirs=norm(x[ids])
        corr=dirs@dirs.T
        support=(np.abs(corr)>1-2.e-6).sum(axis=1)
        if support.max()<2:return None
        return ids[support.argmax()]
    def register(self,ij,coeff,off):
        if self.mode=='repeat':
            self.status[self.sizes[1]]=255
            return super().register(ij,coeff,off)
        i=int(self.sizes[1])
        self.pairs[i]=ij
        self.sizes[1]+=1
    def encode_pair(self,k,c,off):
        n=int(self.status[k])
        if n==255:return super().encode_pair(k,c,off)
        if n+len(c)<16:
            self.pending[k,n:n+len(c)]=np.column_stack([c,off])
            self.status[k]+=len(c)
            return 16384+24576*k+np.arange(n,n+len(c))
        # Use all available examples for this new pair, never future ones.
        all_data=np.vstack((self.pending[k,:n].astype(F),np.column_stack([c,off])))
        # Register exactly this slot, leaving other slots untouched.
        count=self.sizes[1]
        self.sizes[1]=k
        super().register(self.pairs[k].copy(),all_data[:,:2],all_data[:,2])
        self.sizes[1]=count
        result=super().encode_pair(k,all_data[:,:2],all_data[:,2])
        if n:
            codes=self.old_records
            pos=codes.astype(np.int32)-16384-24576*k
            use=(pos>=0)&(pos<n)
            assert int(use.sum())==n
            codes[use]=result[pos[use]]
        self.pending[k]=0
        self.status[k]=255
        return result[n:]
    def expand(self,words):
        out=super().expand(words)
        for i in range(int(self.sizes[1])):
            if self.status[i]==255:continue
            pos=words.astype(np.int32)-16384-24576*i
            rows=(pos>=0)&(pos<self.status[i])
            a=self.pending[i,pos[rows]].astype(F)
            out[rows]=a[:,:2]@self.w[self.pairs[i]].astype(F)+a[:,2:3]*self.dc
        return out
class StableMemory(Memory):
    def flush(self):
        # The view references existing bytes only during consolidation.
        self.codec.old_records=self.table[:self.sizes[0],-2:].view('<u2').reshape(-1)
        assert not len(self.codec.old_records) or np.shares_memory(self.table,self.codec.old_records)
        try:super().flush()
        finally:del self.codec.old_records
