"""Online dictionary with one- or two-unit sparse codes. No label inputs."""
from memory import *
from itertools import combinations
LIMIT=.015         # RMS in the orthonormal training coordinates, before quantisation
def quant(v,low,high,n):
    return np.rint(np.clip((v-low)/(high-low),0,1)*(n-1)).astype(np.int32)
def signed_quant(x,lo,hi):
    # 32 levels, sixteen magnitudes for each sign
    u=quant(abs(x),lo,hi,16)+16*(x<0)
    return u,signed_decode(u,lo,hi)
def signed_decode(k,lo,hi):
    return (lo+(hi-lo)*(k%16)/15)*(1.-2.*(k>=16))
class Adaptive:
    def __init__(self,source,mode='adapt'):
        # A nonzero lower quantile indicates a used unit of the old codec.
        active=source.q[:,0]>0
        assert active.sum()==5
        self.w=np.zeros((8,12),F);self.w[:5]=source.w[active]
        self.q=np.zeros((8,4),F);self.q[:5]=source.q[active]
        self.dc=source.dc.copy()
        self.pairs=np.full((2,2),255,np.uint8)
        self.pq=np.zeros((2,5),F)
        self.sizes=np.array([5,0],np.uint8)
        self.mode=mode
    def nbytes(self):return sum(a.nbytes for a in vars(self).values() if isinstance(a,np.ndarray))
    def single(self,u):
        off=u@self.dc
        x=u-off[:,None]*self.dc
        m=int(self.sizes[0])
        emb=x@self.w[:m].astype(F).T
        j=abs(emb).argmax(1)
        gain=emb[np.arange(len(j)),j]
        err=np.linalg.norm(x-gain[:,None]*self.w[j],axis=1)
        return x,off,j,gain,err
    def find(self,x):
        """Least-squares best compatible pair for each row; no persistent cache."""
        m=int(self.sizes[0])
        p=np.asarray(list(combinations(range(m),2)))
        base=self.w[p].astype(F)
        gram=base@base.transpose(0,2,1)
        det=gram[:,0,0]*gram[:,1,1]-gram[:,0,1]**2
        ok=det>.015
        p,base,gram=p[ok],base[ok],gram[ok]
        # Projection onto each two-atom plane.
        co=np.linalg.solve(gram,base)
        c=(x@co.reshape(-1,12).T).reshape(len(x),len(p),2)
        rem=x[:,None,:]-np.einsum('npc,pcd->npd',c,base)
        loss=np.sum(rem**2,axis=2)
        j=np.argmin(loss,axis=1)
        return p[j],c[np.arange(len(x)),j],np.sqrt(loss[np.arange(len(x)),j])
    def choose(self,x,ids):return ids[0]
    def grow(self,x,err):
        # Within each 25-task window, consider novel directions first. Recheck
        # candidates after each addition. Only append, never rotate saved atoms.
        if self.mode in ('static','pair_only'):return
        while self.sizes[0]<8:
            ids=np.flatnonzero(err>LIMIT)
            if not len(ids):break
            if self.mode!='grow_only':
                _,_,res=self.find(x[ids])
                ids=ids[res>LIMIT]
                if not len(ids):break
            chosen=self.choose(x,ids)
            if chosen is None:break
            v=norm(x[chosen])
            # Fit a new direction using aligned examples from the current window.
            s=x@v
            matched=(np.linalg.norm(x-s[:,None]*v,axis=1)<=LIMIT)
            v=norm((x[matched]*s[matched,None]).sum(axis=0))
            i=int(self.sizes[0])
            self.w[i]=v
            self.q[i]=[0.,1.4,0.,1.35] # fallback scale for new units
            self.sizes[0]+=1
            err=np.minimum(err,np.linalg.norm(x-(x@v)[:,None]*v,axis=1))
    def register(self,ij,coeff,off):
        k=int(self.sizes[1])
        self.pairs[k]=ij
        q=self.q[ij]
        scale=q[:,:2].copy()
        residue=off-coeff@q[:,2]
        width=.56 if max(ij)<5 else 1.0
        # Fit ranges only with enough examples from the SAME window.
        # Otherwise use fixed fallback ranges. Preserve the decoder thereafter.
        if len(coeff)>=8 and self.mode!='no_cal':
            for j in range(2):
                if ij[j]<5:continue
                vals=abs(coeff[:,j])
                slack=.2*np.ptp(vals)+.02
                scale[j]=[max(0.,vals.min()-slack),vals.max()+slack]
            width=max(.56,1.2*abs(residue).max()+.04)
        self.pq[k]=np.r_[scale.ravel(),width]
        self.sizes[1]+=1
    def compress(self,u):
        x,off,j,gain,err=self.single(u)
        old=self.sizes[0]
        self.grow(x,err)
        if self.sizes[0]!=old:x,off,j,gain,err=self.single(u)
        lo,hi,tilt,width=self.q[j].T
        amp,aq=signed_quant(gain,lo,hi)
        dc=quant(off-aq*tilt,-width,width,64)
        words=j*2048+amp*64+dc
        words[j>=8]+=24576  # K can repurpose the second pair range
        ids=np.flatnonzero(err>LIMIT)
        if len(ids) and self.mode not in ('grow_only','static'):
            p,c,res=self.find(x[ids])
            good=res<=LIMIT
            pair_limit=1 if self.sizes[0]>8 else 2
            if getattr(self,'singles_only',False):pair_limit=0
            if self.sizes[1]<pair_limit:
                for ij in p[good]:
                    if self.sizes[1]==pair_limit:break
                    if np.any(np.all(self.pairs==ij,axis=1)):continue
                    take=np.all(p==ij,axis=1)&good
                    self.register(ij,c[take],off[ids[take]])
            for k in range(int(self.sizes[1])):
                ij=self.pairs[k]
                take=np.all(p==ij,axis=1)&good
                if not take.any():continue
                ix=ids[take]
                words[ix]=self.encode_pair(k,c[take],off[ix])
        assert np.all((words>=0)&(words<65536))
        return words.astype(np.uint16)
    def encode_pair(self,k,c,off):
        ij=self.pairs[k]
        l1,h1,l2,h2,scale=self.pq[k]
        a,qa=signed_quant(c[:,0],l1,h1)
        b,qb=signed_quant(c[:,1],l2,h2)
        offset=off-qa*self.q[ij[0],2]-qb*self.q[ij[1],2]
        dc=quant(offset,-scale,scale,24)
        return 16384+24576*k+(32*a+b)*24+dc
    def expand(self,words):
        w=words.astype(np.int32)
        out=np.zeros((len(w),12),F)
        hit=w<16384
        if self.sizes[0]>8:
            extra=w>=40960
            w[extra]-=24576
            hit|=extra
        j=w[hit]//2048
        lo,hi,tilt,width=self.q[j].T
        a=signed_decode(w[hit]//64%32,lo,hi)
        off=a*tilt+width*(2*(w[hit]%64)/63-1)
        out[hit]=a[:,None]*self.w[j]+off[:,None]*self.dc
        for k in range(int(self.sizes[1])):
            ix=((w-16384)//24576==k)&(~hit)
            if not ix.any():continue
            u=w[ix]-16384-k*24576
            i,j=self.pairs[k]
            lo,hi,l2,h2,width=self.pq[k]
            a=signed_decode(u//(24*32),lo,hi)
            b=signed_decode(u//24%32,l2,h2)
            dc=a*self.q[i,2]+b*self.q[j,2]+width*(2*(u%24)/23-1)
            out[ix]=a[:,None]*self.w[i]+b[:,None]*self.w[j]+dc[:,None]*self.dc
        return out
