"""Learn causal byte predictions. No float arithmetic in the deployed predictor."""
from states import np, F, WORK, PROJ, create, ingest, mixed, fields
from common import P, writerows

# Predict zero, first byte of this byte pair, mirror, or mirror with flipped MSB.
# Projection is 25 rows of 48 bytes. The unmatched constant row is at index 0.
def features(n,projection):
    i = np.arange(n)
    row = i//48
    return np.stack([np.full(n,projection), row>=13, i//4%2, i%4==3, i%2],axis=1)*2-1


def examples(data,projection):
    i = np.arange(len(data))
    x = features(len(data),projection)
    a = np.frombuffer(data,np.uint8)
    action = np.zeros((len(i),4),np.uint8)
    action[:,1] = np.where(i%2,a[i-i%2],0)
    if projection:
        keep = i>=13*48
        j = (25-i[keep]//48)*48+i[keep]%48
        action[keep,2] = a[j]
        action[keep,3] = a[j]^128
    residual = np.bitwise_xor(action,a[:,None])
    # Prefer a zero prediction for ties, then copying. Reward zero XOR residuals.
    score = (residual!=0).astype(float)*16+np.log2(1.+residual.astype(float))
    return x, np.argmin(score,axis=1)


def synthetic(seed):
    r = np.random.default_rng(seed)
    x = np.linspace(-1,1,25)
    centres = np.linspace(-r.uniform(1,1.4),0,13)[:-1]
    centres = np.r_[centres,-centres[::-1]]
    bank = np.column_stack([np.ones(len(x)),np.tanh(r.uniform(2.4,3.6)*(x[:,None]-centres))])
    _,s,vt = np.linalg.svd(bank,full_matrices=False)
    return (vt[:12].T*(5/s[:12])).astype("<f4").tobytes()


def data(seed,count):
    parts = []
    for j in range(count):
        parts.append(examples(synthetic(seed+j),True))
        h,y,_ = mixed(seed+j)
        m = create(("N3","K","int8","N1")[j%4],101)
        ingest(m,h[:1500],y[:1500])
        parts.append(examples(b"".join(a.tobytes() for _,a in fields(m)),False))
    return tuple(np.concatenate(t) for t in zip(*parts))


def pack(params):
    return np.rint(np.clip(np.concatenate([p.ravel() for p in params])*16,-127,127)).astype(np.int8).tobytes()


def policy(x,weights):
    t = np.frombuffer(weights,np.int8).astype(np.int32)
    h = np.maximum(0,x@t[:30].reshape(5,6)+t[30:36])
    return (h@t[36:60].reshape(6,4)+16*t[60:64]).argmax(axis=1)


def train():
    x,y = data(131000,12)
    v,t = data(132000,4)
    u,ix = np.unique(x,axis=0,return_inverse=True)
    counts = np.zeros((len(u),4))
    np.add.at(counts,(ix,y),1)
    r = np.random.default_rng(179)
    params = [r.normal(0,.4,(5,6)),np.zeros(6),r.normal(0,.3,(6,4)),np.zeros(4)]
    m = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    rows = []
    for step in range(501):
        if step%25==0:
            w = pack(params)
            rows.append(dict(step=step,train_accuracy=np.mean(policy(x,w)==y),
                             validation_accuracy=np.mean(policy(v,w)==t)))
        if step==500: break
        a,b,c,d = params
        h = np.maximum(0,u@a+b)
        logits = h@c+d
        prob = np.exp(logits-logits.max(axis=1,keepdims=True))
        dy = (prob/prob.sum(axis=1,keepdims=True)*counts.sum(axis=1,keepdims=True)-counts)/len(x)
        dh = (dy@c.T)*(h>0)
        for j,g in enumerate([u.T@dh,dh.sum(0),h.T@dy,dy.sum(0)]):
            m[j] = .9*m[j]+.1*g
            var[j] = .999*var[j]+.001*g*g
            params[j] -= .025*(m[j]/(1-.9**(step+1)))/(np.sqrt(var[j]/(1-.999**(step+1)))+1e-8)
    (P/"predictor.bin").write_bytes(w)
    writerows("training.csv",rows)
    print(rows[0],rows[-1])


def plan(n,projection,weights):
    i = np.arange(n)
    p = policy(features(n,projection),weights)
    prev = i[(i%2==1)&(p==1)]
    j = i[(i>=624)&(p>=2)] if projection else i[:0]
    return prev,j,(25-j//48)*48+j%48,((p[j]==3)*128).astype(np.uint8)


def residual(src,projection,weights,decode=False):
    # Dependencies point to an earlier byte. Reconstruct the first half first.
    raw = np.frombuffer(src,np.uint8)
    a = raw.copy()
    prev,j,ref,flip = plan(len(src),projection,weights)
    if not decode:
        a[prev] ^= raw[prev-1]
        a[j] ^= raw[ref]^flip
    else:
        left = prev[prev<624]
        right = prev[prev>=624]
        a[left] ^= a[left-1]
        a[j] ^= a[ref]^flip
        a[right] ^= a[right-1]
    return a.tobytes()


if __name__=="__main__":
    train()
