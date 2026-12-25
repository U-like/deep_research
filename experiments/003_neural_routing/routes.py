"""Learn 32 discrete routing decisions using a small neural policy per source bank."""
from pathlib import Path
import sys

M_ROOT = Path(__file__).resolve().parents[1] / "002_weight_commands"
sys.path.insert(0, str(M_ROOT))
from commands import Codec, WEIGHTS, Commands, np, F, norm
from common import P, STARTS, writerows


def actions(bank, mode):
    # Each action fits in 10 bits. The bank is the same 60 frozen scalars as in M.
    idx = np.arange(960)
    source = idx % 60
    op = idx // 60
    if mode == "N1":
        scales = np.array([1, .5, .25, .125, .75, 1.5, .0625, .03125], F)
        return bank.ravel()[source].astype(F)*scales[op % 8]*np.where(op<8, F(1), F(-1))
    assert mode == "N2"
    raw = bank.ravel().view(np.uint16)
    field = (raw[source] >> (2*(op % 4))) & 15
    spread = sum(((field >> j)&1) << (2*j) for j in range(4))
    return np.choose(op//4, [field,field<<4,spread,spread<<1]).astype(np.uint8)


def pack(ids):
    bits = (ids[:,None] >> np.arange(10)) & 1
    return np.packbits(bits.ravel(),bitorder="little")


def unpack(payload):
    bits = np.unpackbits(payload,bitorder="little").reshape(32,10)
    return bits @ (1 << np.arange(10))


def codebook(values,ids,mode):
    a,b = values[ids[:16],None],values[ids[16:]][None,:]
    if mode=="N1":
        return (a+b).ravel()
    return (a|b).ravel().view(np.int8).astype(F)/128


def cluster(x,values):
    # Discrete Lloyd updates. Project each centroid onto an allowed scalar.
    centres = np.quantile(x,(np.arange(16)+.5)/16)
    for _ in range(30):
        idx = np.searchsorted((centres[1:]+centres[:-1])/2,x)
        sums = np.bincount(idx,x,minlength=16)
        sizes = np.bincount(idx,minlength=16)
        means = np.divide(sums,sizes,out=centres.copy(),where=sizes>0)
        centres = values[np.argmin(abs(means[:,None]-values),axis=1)]
    return centres


def losses(values,mode,train):
    # The policy receives all action costs during training, no test functions.
    if mode=="N1":
        high = cluster(train,values)
        i = np.searchsorted((high[1:]+high[:-1])/2,train)
        low = cluster(train-high[i],values)
        target = np.r_[high,low]
        return (values[None,:].astype(float)-target[:,None])**2
    # Teach complementary fragments by reconstruction of all 256 byte targets.
    # Each candidate is tested against each of the 16 complementary values.
    low = np.arange(16)
    high = 16*low
    out = []
    for want,other in ((high,low),(low,high)):
        pred = values[:,None] | other
        goal = want[:,None] | other
        out.extend(np.mean((goal[:,None,:]-pred[None,:,:])**2,axis=-1))
    return np.array(out)


def fit(seed, mode):
    source = Codec.load(WEIGHTS/f"codec_{seed}.npz")
    bank = Commands(source,"bits").bank
    values = actions(bank,mode)
    rng = np.random.default_rng(2800000+seed)
    train = norm(rng.standard_normal((8192,12))).ravel()
    valid = norm(rng.standard_normal((2048,12))).ravel()
    cost = losses(values,mode,train)
    # Soft targets proportional to exp(-regret / temperature). Candidates
    # tied in reconstruction cost get equal probability.
    regret = cost - cost.min(axis=1,keepdims=True)
    temp = np.min(np.where(regret>1.e-12,regret,np.inf),axis=1,keepdims=True)/16
    target = np.exp(-regret/temp)
    target /= target.sum(axis=1,keepdims=True)
    x = 2*((np.arange(32)[:,None] >> np.arange(5))&1)-1.
    params = [rng.normal(0,.4,(5,48)),np.zeros(48),
              rng.normal(0,.06,(48,960)),np.zeros(960)]
    mom = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    log = []
    for step in range(301):
        a,b,c,d = params
        h = np.tanh(x@a+b)
        logits = h@c+d
        ids = logits.argmax(axis=1)
        if step%25==0:
            table = np.sort(codebook(values,ids,mode))
            j = np.searchsorted((table[1:]+table[:-1])/2,valid)
            log.append(dict(start=seed,model=mode,epoch=step,
                            optimal_actions=int((regret[np.arange(32),ids]<1e-12).sum()),
                            distinct=len(np.unique(table)),
                            validation_rmse=np.mean((table[j]-valid)**2)**.5))
        if step==300:
            break
        prob = np.exp(logits-logits.max(axis=1,keepdims=True))
        dz = (prob/prob.sum(axis=1,keepdims=True)-target)/32
        dh = dz@c.T*(1-h*h)
        grads = [x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
        for k,g in enumerate(grads):
            mom[k] = .9*mom[k]+.1*g
            var[k] = .999*var[k]+.001*g*g
            params[k] -= .035*(mom[k]/(1-.9**(step+1)))/(np.sqrt(var[k]/(1-.999**(step+1)))+1e-8)
    # Exhaustive compilation of the 32 possible inputs, no large net at recall.
    payload = pack(ids)
    np.testing.assert_array_equal(ids,unpack(payload))
    (P/f"{mode}_{seed}.bin").write_bytes(payload.tobytes())
    print(log[0],log[-1])
    return log


if __name__=="__main__":
    writerows("training.csv",[r for s in STARTS for mode in ("N1","N2") for r in fit(s,mode)])
