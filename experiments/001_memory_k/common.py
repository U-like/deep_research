"""Shared projection, evaluation grids and keyed data generator."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv, json
P=Path('results')
P.mkdir(exist_ok=True)
R=12
F=np.float32
rng=np.random.default_rng
X=np.linspace(-1,1,25,dtype=F)
Z=np.linspace(-.995,.995,200,dtype=F)
assert not set(X)&set(Z)
def bank(x):
    return np.column_stack([np.ones(len(x),F),np.tanh(3*(x[:,None]-np.linspace(-1.2,1.2,24,dtype=F)))])
_,s,vt=np.linalg.svd(bank(X).astype(float),full_matrices=False)
PROJ=(vt[:R].T*(np.sqrt(len(X))/s[:R])).astype(F)
def phi(x):return bank(x)@PROJ
def funcs(x):
    return np.array([x,x*x,x**3,np.sin(np.pi*x),np.cos(np.pi*x)],F)
def writerows(name,rows):
    with open(P/name,'w',encoding='utf-8',newline='') as fh:
        out=csv.DictWriter(fh,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
STARTS=[101,202,303]
train_basis=phi(X)
test_basis=phi(Z)
def encode(key):
    # Each participating group has 10 of 80 addresses, each with a sign.
    idx=np.flatnonzero(key)
    group=idx%10
    low,high=int(group.min()),int(group.max())
    idx=np.r_[idx[group==low],idx[group==high]]
    out=np.empty(21,np.uint8)
    out[0]=10*low+high
    out[1:]=(idx//10)+128*(key[idx]<0)
    return out
import zlib
LENGTHS=(750,1000,2000,5000)
def keys_and_examples(seed):
    # One 5000-task chain. 69 and 5000 are coprime, so the previous cycle
    # of coefficient pairs does not repeat after 500 tasks.
    n=5000
    r=rng(seed+881000)
    sign=int(r.choice([-1,1]))
    g=(r.integers(10)+sign*np.arange(n+1))%10
    loc=np.argsort(r.random((n+1,80)),axis=1)[:,:10]*10+g[:,None]
    val=r.choice([-1,1],(n+1,10)).astype(F)/np.sqrt(F(20))
    K=np.zeros((n,800),F)
    for j in [0,1]:
        K[np.arange(n)[:,None],loc[j:j+n]]=val[j:j+n]
    r=rng(77000+seed)
    phase=r.uniform(0,2*np.pi)+np.arange(n)*2*np.pi*69/n
    fam=r.permutation(5)[np.arange(n)%5]
    a=(r.choice([-1,1],5)[fam]*(1.05+.45*np.sin(phase))).astype(F)
    b=(.5*np.cos(phase)).astype(F)
    assert len(np.unique(np.column_stack([fam,a,b]),axis=0))==n
    def target(x):return funcs(x)[fam]*a[:,None]+b[:,None]
    return K,g[:n],target(X),target(Z)
def packed_keys(keys):
    i=np.nonzero(keys)[1].reshape(len(keys),20)
    i=np.take_along_axis(i,np.argsort(i%10,axis=1,kind='stable'),axis=1)
    out=np.empty((len(keys),21),np.uint8)
    out[:,0]=(i[:,0]%10)*10+(i[:,-1]%10)
    out[:,1:]=(i//10)+128*(np.take_along_axis(keys,i,axis=1)<0)
    assert np.array_equal(out[0],encode(keys[0]))
    assert len(np.unique(out,axis=0))==len(out)
    return out
def tags(packed):
    return np.fromiter((zlib.crc32(a) for a in packed),dtype=np.uint32,count=len(packed))
def order_index(seed,n,order):
    if order=='cycle':return np.arange(n)
    return rng(500000+seed*10+LENGTHS.index(n)).permutation(n)
def error(pred,y):return np.sqrt(((pred-y)**2).mean(axis=1))
def read(path):
    with open(P/path,encoding='utf-8') as f:return list(csv.DictReader(f))
