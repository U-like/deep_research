"""Frozen source weights, one byte per coordinate of a newly stored direction."""
import sys
from pathlib import Path

PREVIOUS = Path(__file__).resolve().parents[1] / "001_memory_k"
sys.path.insert(0, str(PREVIOUS))
from stable import Stable, StableMemory, np, F, norm, LIMIT, Codec
from controller import Controller
import json

WEIGHTS = PREVIOUS / "results"
MODES = ("K","bits","address","int8","fixed")


def fragment_donors(bank):
    """IDs of the representatives of two 4-bit fields of FP16 significands."""
    raw = bank.ravel().view(np.uint16)
    a, b = raw & 15, (raw >> 4) & 15
    # Enumeration is deterministic. Duplicate selectors wrap around.
    high = np.unique(a, return_index=True)[1]
    low = len(b)-1-np.unique(b[::-1], return_index=True)[1]
    return np.resize(high,16), np.resize(low,16)


def lookup(bank, mode):
    """Return all possible scalar outputs from immutable FP16 values."""
    cmd = np.arange(256, dtype=np.int32)
    if mode == "int8":
        return (cmd.astype(np.uint8).view(np.int8).astype(F)/128)
    if mode == "bits":
        a,b = fragment_donors(bank)
        raw = bank.ravel().view(np.uint16)
        hi = raw[a[cmd >> 4]] & 15
        lo = (raw[b[cmd & 15]] >> 4) & 15
        codes = ((hi << 4) | lo).astype(np.uint8)
        return codes.view(np.int8).astype(F)/128
    if mode not in ("address","fixed"):
        raise ValueError(mode)
    w = bank.ravel().astype(F)
    i = (cmd & 63) % len(w)
    # The numerical value both selects the next node and contributes to the sum.
    if mode == "address":
        jump = np.floor(np.abs(w.astype(float))*1_000_000).astype(int)
    else:
        jump = np.arange(len(w))*37 + 17
    links = (np.arange(len(w)) + 1 + jump % (len(w)-1)) % len(w)
    j = links[i]
    delta = np.where(cmd & 64, -w[links[j]], w[j])
    return (w[i]+delta)*np.where(cmd & 128, F(-1.), F(1.))


def encode_direction(v, table):
    """Search for the best normalized approximation over 32 common scales."""
    # Only the commands are stored. Both sides normalize the selected vector.
    order = np.argsort(table,kind="stable")
    values = table[order]
    targets = np.linspace(.2,1.,32,dtype=F)[:,None]*v[None,:]
    hi = np.clip(np.searchsorted(values,targets),1,len(values)-1)
    choose_low = targets-values[hi-1] <= values[hi]-targets
    codes = order[hi-choose_low.astype(int)]
    err = np.sum((norm(table[codes])-v)**2,axis=1)
    return codes[err.argmin()].astype(np.uint8)


class Commands(Stable):
    """Keep the five source directions intact. Learn only discrete commands."""
    def __init__(self,source,mode):
        super().__init__(source,mode)
        self.bank = self.w[:5].copy()
        self.base_q = self.q[:5].copy()
        del self.w,self.q
        self.bank.flags.writeable = False
        self.programs = np.zeros((11,12),np.uint8)

    def begin(self):
        # Temporary decoded coordinates are discarded after every operation.
        self.table_values = lookup(self.bank,self.mode)
        self.w = np.zeros((16,12),np.float16)
        self.q = np.empty((16,4),F)
        self.w[:5] = self.bank
        self.q[:5] = self.base_q
        self.q[5:] = [0.,1.4,0.,1.35]
        m = int(self.sizes[0])
        self.w[5:m] = norm(self.table_values[self.programs[:m-5]])

    def finish(self):
        del self.w,self.q,self.table_values

    def compress(self,u):
        self.begin()
        try:
            return super().compress(u)
        finally:
            self.finish()

    def expand(self,words):
        self.begin()
        try:
            return super().expand(words)
        finally:
            self.finish()

    def grow(self,x,err):
        # Like K, keep both pair slots while m<=8. Only one after expansion.
        cap = 8 if self.sizes[1]==2 else 16
        while self.sizes[0]<cap:
            m = int(self.sizes[0])
            ids = np.flatnonzero(err>LIMIT)
            if not len(ids):
                return
            # Do not allocate almost identical instructions for a noisy match.
            similar = np.max(abs(norm(x[ids])@self.w[:m].astype(F).T),axis=1)
            ids = ids[similar < .998]
            if not len(ids):
                return
            ids = ids[self.find(x[ids])[2]>LIMIT]
            if not len(ids):
                return
            chosen = self.choose(x,ids)
            if chosen is None:
                return
            v = norm(x[chosen])
            s = x@v
            aligned = np.linalg.norm(x-s[:,None]*v,axis=1)<=LIMIT
            v = norm((x[aligned]*s[aligned,None]).sum(axis=0))
            v *= np.sign(v[np.argmax(abs(v))])
            codes = encode_direction(v,self.table_values)
            vec = norm(self.table_values[codes])
            if np.max(abs(self.w[:m].astype(F)@vec))>.9995:
                return
            self.programs[m-5] = codes
            self.w[m] = vec
            self.sizes[0] += 1
            err = np.minimum(err,np.linalg.norm(x-(x@vec)[:,None]*vec,axis=1))


def build(source,mode):
    if mode=="K":
        theta = json.loads((WEIGHTS/"policy.json").read_text())
        return StableMemory(Controller(source,theta))
    return StableMemory(Commands(source,mode))
