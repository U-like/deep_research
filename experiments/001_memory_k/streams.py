from stable import *
def ingest(mem,h,y):
    assert len(h)%25==0
    for pos in range(0,len(h),25):
        mem.push(h[pos:pos+25],y[pos:pos+25])
    assert mem.sizes[1]==0 and not mem.recent.any() and not mem.recent_id.any()
def mixed(seed):
    h=packed_keys(keys_and_examples(seed)[0])
    r=rng(280000+seed)
    a,b=[(r.choice([-1.,1.],5000)*r.uniform(.6,1.5,5000)).astype(F)[:,None] for _ in range(2)]
    c=r.uniform(-.5,.5,5000).astype(F)[:,None]
    fam=r.permutation(np.arange(1000)%5)
    def sample(x):
        x=x[None,:]
        sn,cs=np.sin(2*np.pi*x),np.cos(2*np.pi*x)
        def mix(j,v,w=0):
            sl=slice(j*1000,j*1000+1000)
            return a[sl]*v+b[sl]*w+c[sl]
        return np.vstack([mix(0,funcs(x[0])[fam]),mix(1,x*x,x),mix(2,sn),mix(3,cs),mix(4,sn,cs)]).astype(F)
    return h,sample(X),sample(Z)

def challenge(seed,kind):
    h,y,z=mixed(seed)
    if kind=='mixed':
        return h,y,z
    r=rng(432100+seed)
    a=(r.uniform(.6,1.5,(4000,1))*r.choice([-1.,1.],(4000,1))).astype(F)
    c=r.uniform(-.5,.5,(4000,1)).astype(F)
    for x,m in ((X,y),(Z,z)):
        fs=np.vstack([f(k*np.pi*x) for k in (2,3) for f in (np.sin,np.cos)])
        if kind=='reverse':
            fs[[2,3]]=fs[[3,2]]
        if kind=='repeat':
            # Eight unfamiliar shapes, including random dense linear mixtures.
            base = np.vstack((funcs(x),fs))
            u = norm(rng(321000+seed).normal(size=(4,len(base)))).astype(F)
            fs = np.vstack((fs,u@base))
        m[1000:]=a*np.repeat(fs,4000//len(fs),axis=0)+c
    return h,y,z
