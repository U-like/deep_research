"""Train a tiny per-record risk predictor on independent quantization trials."""
from common import F, rng, np, P, writerows, json

def features(shift, amplitude_step, offset_step, cosine):
    return np.column_stack(np.broadcast_arrays(
        np.minimum(shift / .05, 2.), amplitude_step / .1, offset_step / .05, cosine))

def examples(seed, n):
    # A reconstruction error in the basis direction and one in the DC direction.
    # The candidate pruning displacement has a DC and an orthogonal component.
    r = rng(seed)
    step = r.uniform(.01,.10,n)
    off = r.uniform(.01,.05,n)
    a = r.uniform(-.5,.5,n) * step
    b = r.uniform(-.5,.5,n) * off
    cost = r.uniform(0,.105,n)
    cosine = r.uniform(-1.,1.,n)
    before = a*a + b*b
    after = before + cost**2 + 2*b*cost*cosine
    loss = ((before <= .05**2) & (after > .05**2)).astype(float)
    return features(cost,step,off,cosine), loss

def forward(x, theta):
    p = theta.astype(F)
    hidden = np.tanh(x @ p[:12].reshape(4,3) + p[12:15])
    logits = hidden @ p[15:18] + p[18]
    return hidden, 1/(1+np.exp(-logits))

def train():
    r = rng(91013)
    x,y = examples(91011, 65536)
    v,t = examples(91012, 16384)
    p = r.normal(0,.4,19)
    m = np.zeros_like(p)
    s = np.zeros_like(p)
    log = []
    it = 0
    for epoch in range(33):
        prob = forward(v,p.astype(np.float16))[1]
        log.append(dict(epoch=epoch, brier=np.mean((prob-t)**2),
                        baseline=np.mean((y.mean()-t)**2)))
        if epoch == 32:
            break
        for idx in r.permutation(len(x)).reshape(-1,256):
            h,prob = forward(x[idx],p)
            d = (prob-y[idx])/len(idx)
            dh = d[:,None]*p[15:18]*(1-h*h)
            g = np.r_[(x[idx].T@dh).ravel(),dh.sum(0),h.T@d,d.sum()]
            it += 1
            m = .9*m + .1*g
            s = .999*s + .001*g*g
            p -= .01 * (m/(1-.9**it))/(np.sqrt(s/(1-.999**it))+1e-8)
    writerows('policy_training.csv',log)
    theta = p.astype(np.float16)
    (P/'policy.json').write_text(json.dumps(theta.tolist())+'\n')
    print(log[0],log[-1])
    return theta

if __name__=='__main__':
    train()
