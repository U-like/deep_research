"""Tied sparse autoencoder for learned readouts. No family labels at training."""
from common import *
def coeffs(examples):
    return ((examples@train_basis)/len(X)).astype(np.float16).astype(F)
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def softdir():
    return norm(train_basis.mean(axis=0))
class Codec:
    def __init__(self,dictionary,centre,quantizer):
        self.w=dictionary.astype(F)
        self.dc=centre.astype(F)
        self.q=quantizer.astype(F)
        assert self.w.shape==(8,12) and self.q.shape==(8,4)
    def save(self,path):np.savez(path,w=self.w,dc=self.dc,q=self.q)
    @classmethod
    def load(cls,path):
        with np.load(path) as m:return cls(m['w'],m['dc'],m['q'])
    def nbytes(self):return self.w.nbytes+self.dc.nbytes+self.q.nbytes
    def compress(self,u):
        # Each neuron competes to encode a 12-vector as one signed activation.
        offset=u@self.dc
        emb=(u-offset[:,None]*self.dc)@self.w.T
        j=np.abs(emb).argmax(axis=1)
        gain=emb[np.arange(len(j)),j]
        lo,hi,tilt,width=self.q[j].T
        mag=np.rint(np.clip((np.abs(gain)-lo)/(hi-lo),0,1)*63).astype(np.uint16)
        sign=(gain<0).astype(np.uint16)
        approx=(lo+(hi-lo)*mag/63)*(1-2*sign.astype(F))
        shift=np.rint(np.clip(.5+.5*(offset-tilt*approx)/width,0,1)*63).astype(np.uint16)
        # 3 bits direction, 1 polarity, 6 amplitude, 6 residual offset
        return (j.astype(np.uint16)<<13)|(sign<<12)|(mag<<6)|shift
    def expand(self,word):
        j=word>>13
        lo,hi,tilt,width=self.q[j].T
        gain=(lo+(hi-lo)*((word>>6)&63).astype(F)/63)*(1-2*((word>>12)&1).astype(F))
        offset=tilt*gain+width*(2*(word&63).astype(F)/63-1)
        return gain[:,None]*self.w[j]+offset[:,None]*self.dc
def calibrate(u,w,dc):
    off=u@dc
    h=(u-off[:,None]*dc)@w.T
    j=np.abs(h).argmax(1)
    params=[]
    for i in range(8):
        active=j==i
        if active.sum()<4:
            params.append([0.,1.5,0.,1.1]);continue
        s=h[active,i];b=off[active]
        t=float((s@b)/(s@s+1e-9))
        width=1.01*max(.01,np.max(np.abs(b-t*s)))
        params.append([.995*np.abs(s).min(),1.005*np.abs(s).max(),t,width])
    return Codec(w,dc,np.array(params))
def synthetic(seed,n):
    r=rng(seed)
    # Draw examples independently. Labels are discarded before training.
    family=r.integers(5,size=n)
    gain=r.uniform(.6,1.5,n)*r.choice([-1.,1.],n)
    off=r.uniform(-.5,.5,n)
    return (gain[:,None]*funcs(X)[family]+off[:,None]).astype(F)
def train(seed,source=synthetic,prefix=""):
    u=coeffs(source(900000+seed,24000))
    val=coeffs(source(920000+seed,4000))
    r=rng(seed);dc=softdir()
    x=u-(u@dc)[:,None]*dc
    w=r.normal(size=(8,12)).astype(F)
    w=norm(w-(w@dc)[:,None]*dc)
    logs=[]
    for ep in range(21):
        c=calibrate(u,w,dc)
        rec=c.expand(c.compress(val))
        err=np.linalg.norm(rec-val,axis=1)
        logs.append(dict(start=seed,epoch=ep,val_RMSE=float(np.mean(err**2)**.5),val_pass05=float((err<=.05).mean())))
        if ep==0:c.save(P/f'{prefix}random_{seed}.npz')
        if ep==20:break
        for batch in r.permutation(len(x)).reshape(-1,300):
            a=x[batch];h=a@w.T
            win=np.abs(h).argmax(1)
            # Gradient descent on ||a-(a.w)w||^2 constrained to unit directions.
            # Updating selected tied units, normalising after each minibatch.
            scores=np.zeros_like(h)
            scores[np.arange(len(a)),win]=h[np.arange(len(a)),win]
            g=scores.T@a
            g-=np.sum(g*w,axis=1,keepdims=True)*w
            w=norm(w+(0.36/(1+.12*ep))*g/(np.sum(scores*scores,axis=0)[:,None]+.01))
        # Revive unused units with high-residual training samples.
        h=x@w.T
        win=np.abs(h).argmax(1)
        dead=np.flatnonzero(np.bincount(win,minlength=8)==0)
        if ep<5:
            for j in dead:
                loss=np.sum(x*x,axis=1)-(np.abs(x@w.T).max(axis=1))**2
                if loss.max()<1.e-6:break
                w[j]=norm(x[loss.argmax()])
    c.save(P/f'{prefix}codec_{seed}.npz')
    print('seed',seed,'validation',logs[0],logs[-1])
    return logs

if __name__=='__main__':
    writerows('training.csv',[row for s in STARTS for row in train(s)])
