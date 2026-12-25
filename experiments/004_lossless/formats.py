"""Lossless framed memory. No tensor or model-specific dictionary outside the frame."""
import ctypes as ct
from pathlib import Path
import struct
import zstandard as zstd
from states import RESERVE, MODES, np
from predictor import residual

# Raw firmwares in experiments 001-003 have a fixed field layout per model.
CORE = dict(zip(MODES,(470,428,428,428,428,468,468,394)))
NAMES = ("raw","rle","huffman","arithmetic","zstd","delta","xor","planes",
         "neural_rle","neural_zstd","mirror","adaptive","blocks")
# IDs in segment descriptors. Preprocessing delta/XOR/planes needs an entropy coder.
CLASSICAL = ("raw","rle","huffman","arithmetic","zstd","delta","xor","planes","mirror")
NATIVE = ct.CDLL(str(Path(__file__).resolve().with_name("entropy.so")))
NATIVE.convert.argtypes = [ct.c_int,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int]
NATIVE.convert.restype = ct.c_int
ZC = zstd.ZstdCompressor(level=7)
ZD = zstd.ZstdDecompressor()
HEADER = struct.Struct("<BH")


def native(src,k,size=0):
    buf = ct.create_string_buffer(max(4*len(src)+512,size))
    n = NATIVE.convert(k,src,len(src),buf,len(buf),size)
    if n<0: raise ValueError("invalid stream")
    return buf[:n]


def transform(src,method,decode=0):
    a = np.frombuffer(src,np.uint8)
    if method=="mirror":
        # Complement the sign orientation only. Store XOR corrections for every byte.
        b = a.copy().reshape(25,48)
        b[13:] ^= b[12:0:-1]
        b[13:,3::8] ^= 128
        return b.tobytes()
    if method=="delta" or method=="xor":
        op = np.add if method=="delta" else np.bitwise_xor
        if decode: return op.accumulate(a,dtype=np.uint8).tobytes()
        t = a.copy()
        if method=="delta": t[1:] -= a[:-1]
        else: t[1:] ^= a[:-1]
        return t.tobytes()
    if method=="planes":
        bits = np.unpackbits(a)
        if decode:
            return np.packbits(bits.reshape(8,decode).T.ravel()).tobytes()
        return np.packbits(bits.reshape(-1,8).T.ravel()).tobytes()
    raise ValueError(method)


def encode(src,method,field,network):
    if method=="raw": return src
    if method in ("rle","huffman","arithmetic"):
        return native(src,("rle","huffman","arithmetic").index(method))
    if method.startswith("neural"):
        stream = residual(src,field==0,network) if field<=1 else src
        return native(stream,0) if method=="neural_rle" else ZC.compress(stream)
    if method=="zstd": return ZC.compress(src)
    return ZC.compress(transform(src,method))


def decode(msg,method,field,n,network):
    if method=="raw": a=msg
    elif method in ("rle","huffman","arithmetic"):
        a=native(msg,("rle","huffman","arithmetic").index(method),n)
    elif method.startswith("neural"):
        s = native(msg,0,n) if method=="neural_rle" else ZD.decompress(msg)
        a = residual(s,field==0,network,True) if field<=1 else s
    elif method=="zstd": a=ZD.decompress(msg)
    else: a=transform(ZD.decompress(msg),method,n)
    if len(a)!=n: raise ValueError("wrong length")
    return a


def lengths(mode,n):
    return (1200,CORE[mode],512,n,n)


def split(raw,mode):
    n = int.from_bytes(raw[:2],"little")
    a = RESERVE
    b = a+1200
    c = b+CORE[mode]
    d = c+512
    assert len(raw)==d+n*5
    table = np.frombuffer(raw,np.uint8,offset=d).reshape(n,5)
    return raw[:a],(raw[a:b],raw[b:c],raw[c:d],table[:,3].tobytes(),table[:,4].tobytes()),table[:,:3].tobytes()


def join(header,parts,tags):
    proj,core,counts,lo,hi = parts
    n = len(lo)
    table = np.empty((n,5),np.uint8)
    table[:,:3] = np.frombuffer(tags,np.uint8).reshape(n,3)
    table[:,3] = np.frombuffer(lo,np.uint8)
    table[:,4] = np.frombuffer(hi,np.uint8)
    return header+proj+core+counts+table.tobytes()


def options(src,field,network,verify=False,wanted=NAMES):
    out = {"raw":src}
    if not verify and len(wanted)==1 and "adaptive" not in wanted:
        m = next(iter(wanted))
        if m in ("raw","blocks"): return out
        if field!=0 and m=="mirror": m="zstd"
        if field>=2 and m.startswith("neural"): m="rle" if m=="neural_rle" else "zstd"
        out[m] = encode(src,m,field,network)
        return out
    for m in NAMES[1:11]:
        if m=="mirror" and field!=0:
            out[m]=out["zstd"]
        elif field>=2 and m.startswith("neural"):
            out[m]=out["rle" if m=="neural_rle" else "zstd"]
        else:
            out[m]=encode(src,m,field,network)
            if verify:
                assert decode(out[m],m,field,len(src),network)==src, (m,field)
    return out


def choice(method,opts,field):
    if method=="adaptive":
        actual=min(CLASSICAL,key=lambda k:len(opts[k]))
    else:
        actual=method
    if field!=0 and actual=="mirror": actual="zstd"
    if field>=2 and actual.startswith("neural"):
        actual="rle" if actual=="neural_rle" else "zstd"
    if len(opts[actual])>=len(opts["raw"]): actual="raw"
    return actual,opts[actual]


def chunks(field):
    return 128 if field<=2 else 512


def blocked(src):
    z = ZC.compress(src)
    r = native(src,0)
    return min([("raw",src),("rle",r),("zstd",z)],key=lambda kv:len(kv[1]))


def make_frames(raw,mode,network,wanted=NAMES,verify=False):
    """Compute bytes once per field; never use metadata shared across models."""
    temp,parts,keys = split(raw,mode)
    frames={"raw":raw}
    if not any(m!="raw" for m in wanted): return frames
    desc = {m:[] for m in wanted if m!="raw"}
    for j,src in enumerate(parts):
        opts = options(src,j,network,verify,wanted)
        for m,sections in desc.items():
            if m=="blocks":
                n=chunks(j)
                sections.extend(blocked(src[i:i+n]) for i in range(0,len(src),n))
            else:
                sections.append(choice(m,opts,j))
    for m,sections in desc.items():
        index = b"".join(HEADER.pack(NAMES.index(kind),len(msg)) for kind,msg in sections)
        extra = network if m.startswith("neural") else b""
        blob = bytes([MODES.index(mode),NAMES.index(m)])+temp+extra+index+b"".join(s for _,s in sections)+keys
        # A firmware can always decline compression and store a raw snapshot.
        frames[m] = blob if len(blob)<len(raw)+2 else bytes([MODES.index(mode),0])+raw
    return frames


class Reader:
    """Parse only the frame directory. No restored tensors are cached."""
    def __init__(self,blob):
        self.blob = blob
        self.mode = MODES[blob[0]]
        self.method = NAMES[blob[1]]
        self.n = int.from_bytes(blob[2:4],"little")
        self.lens = lengths(self.mode,self.n)
        self.start = 2+RESERVE
        self.sections = []
        self.touched = 0
        self.network = b""
        if self.method=="raw": return
        if self.method.startswith("neural"):
            self.network=blob[self.start:self.start+64]
            self.start+=64
        sizes = []
        for j,n in enumerate(self.lens):
            step = chunks(j) if self.method=="blocks" else n
            sizes.append([min(step,n-i) for i in range(0,n,step)])
        entry = self.start
        payload = entry+HEADER.size*sum(map(len,sizes))
        for group in sizes:
            entries = []
            for length in group:
                alg,size = HEADER.unpack_from(blob,entry)
                entries.append((NAMES[alg],payload,size,length))
                entry+=HEADER.size
                payload+=size
            self.sections.append(entries)
        if payload+3*self.n!=len(blob): raise ValueError("length mismatch")
        self.keys = payload

    def chunk(self,field,k):
        alg,start,size,n = self.sections[field][k]
        self.touched += n
        return decode(self.blob[start:start+size],alg,field,n,self.network)

    def read(self,field,offset,size):
        if not 0<=offset<offset+size<=self.lens[field]: raise IndexError
        if self.method=="raw":
            if field>2: raise ValueError("use restore for an interleaved raw table")
            pos = 2+RESERVE+sum(self.lens[:field])+offset
            return self.blob[pos:pos+size]
        step = chunks(field) if self.method=="blocks" else self.lens[field]
        i,j = offset//step,(offset+size-1)//step
        data = b"".join(self.chunk(field,k) for k in range(i,j+1))
        return data[offset-i*step:offset-i*step+size]

    def restore(self):
        if self.method=="raw": return self.blob[2:]
        parts = [self.read(j,0,n) for j,n in enumerate(self.lens)]
        return join(self.blob[2:2+RESERVE],parts,self.blob[self.keys:])


def restored(msg,method):
    return msg if method=="raw" else Reader(msg).restore()
