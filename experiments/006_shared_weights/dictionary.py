"""The P frame changes only the representation of the online weight matrix."""
from math import comb
from upstream import (np, split, HEADER, ARCH, NAMES, RESERVE, CORE, adaptive,
                      decode, pack, restore, directory)

MODES = ("L1+", "mask", "dict", "P0", "P1", "distance", "P2", "P3", "search")
REFERENCE = ARCH.index("L1+")
LITERAL, SHARED = 249, 128  # 128..224 encode dictionary length in the existing one-byte tag
# Two size bytes in the 005 codec after dc, pairs, pq. The current size is
# also sufficient to reconstruct the trailing unused zero rows.
ACTIVE_OFFSET = 48 + 4 + 40


def nbits(n):
    return (n-1).bit_length()


class Bits:
    def __init__(self, raw=b""):
        self.word = int.from_bytes(raw, "little")
        self.pos = 0

    def put(self, x, k):
        assert 0 <= x < 1 << k
        self.word |= int(x) << self.pos
        self.pos += k

    def get(self, k):
        x = (self.word >> self.pos) & ((1 << k)-1)
        self.pos += k
        return x

    def blob(self):
        return self.word.to_bytes((self.pos+7)//8, "little")


def put_mask(bits, mask):
    for row in mask:
        w = int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
        if w in (0x555, 0xaaa):
            bits.put(int(w == 0xaaa), 2)
        elif w & (w+1) == 0:
            bits.put(2, 2)
            bits.put(w.bit_length(), 4)
        else:
            bits.put(3, 2)
            bits.put(w, 12)


def get_mask(bits, n):
    mask = np.zeros((n, 12), bool)
    for row in mask:
        tag = bits.get(2)
        if tag < 2:
            row[tag::2] = True
        elif tag == 2:
            row[:bits.get(4)] = True
        else:
            row[:] = (bits.get(12) >> np.arange(12)) & 1
    return mask


def put_entries(bits, entries):
    # Enumerate a sorted subset of 1..127. No dictionary outside the frame.
    k = len(entries)
    rank = sum(comb(v-1, i) for i, v in enumerate(entries, 1))
    bits.put(rank, nbits(comb(127, k)))


def get_entries(bits, k):
    rank = bits.get(nbits(comb(127, k)))
    entries = [0]*k
    v = 127
    for i in range(k, 0, -1):
        while comb(v-1, i) > rank:
            v -= 1
        entries[i-1] = v
        rank -= comb(v-1, i)
        v -= 1
    assert rank == 0
    return entries


def put_links(bits, refs, radix):
    value = 0
    for r in reversed(refs):
        value = value*radix + r
    bits.put(value, nbits(radix**len(refs)))


def get_links(bits, n, radix):
    value = bits.get(nbits(radix**n))
    refs = []
    for _ in range(n):
        value, r = divmod(value, radix)
        refs.append(r)
    assert not value
    return refs


def encode_net(active, shared):
    bits = Bits()
    mask = active != 0
    put_mask(bits, mask)
    x = active[mask].tolist()
    positions = bits.pos
    values = signs = links = 0
    if not shared:
        for v in x:
            bits.put(v & 255, 8)
        values = 8*len(x)
    elif x:
        entries = sorted({abs(v) for v in x})
        put_entries(bits, entries)
        values = bits.pos - positions
        ids = {v: r for r, v in enumerate(entries)}
        refs = [ids[abs(v)] for v in x]
        for v in x:
            bits.put(int(v < 0), 1)
        signs = len(x)
        put_links(bits, refs, len(entries))
        links = bits.pos - positions - values - signs
    return bits.blob(), dict(mask_bits=positions, entry_bits=values, sign_bits=signs,
                             link_bits=links, padding=(-bits.pos) % 8)


def decode_net(blob, rows, k):
    bits = Bits(blob)
    mask = get_mask(bits, rows)
    nz = int(mask.sum())
    out = np.zeros((8, 12), np.int8)
    if nz and k:
        entries = get_entries(bits, k)
        signs = [1 - 2*bits.get(1) for _ in range(nz)]
        refs = get_links(bits, nz, len(entries))
        x = [s*entries[r] for s, r in zip(signs, refs)]
    else:
        x = [(bits.get(8) ^ 128)-128 for _ in range(nz)]
    out[:rows][mask] = x
    assert (bits.pos+7)//8 == len(blob)
    return out.tobytes()


def alternatives(src):
    prefix, net, scale = src[:-98], src[-98:-2], src[-2:]
    n = prefix[ACTIVE_OFFSET]-5
    w = np.frombuffer(net, np.int8).reshape(8, 12)
    assert 0 <= n <= 8 and not w[n:].any()
    kind, head = adaptive(prefix, 1)
    header = HEADER.pack(kind, len(head)) + head
    out = {}
    for code in (LITERAL, SHARED):
        payload, cost = encode_net(w[:n], code == SHARED)
        out[code] = (header + payload + scale, cost)
    return out


def unpack_core(payload, code):
    kind, k = HEADER.unpack_from(payload)
    i = HEADER.size + k
    prefix = decode(payload[HEADER.size:i], NAMES[kind], 1, CORE["N3"]-98, b"")
    rows = prefix[ACTIVE_OFFSET]-5
    net = decode_net(payload[i:-2], rows, 0 if code == LITERAL else code-SHARED)
    return prefix + net + payload[-2:]


def replace(frame, mode, kind, core):
    desc = directory(frame)
    start = 2 + RESERVE + 5*HEADER.size + desc[0][1]
    end = start + desc[1][1]
    b = bytearray(frame[:start])
    b[0] = REFERENCE if mode == "L1+" else len(ARCH) + MODES.index(mode)
    HEADER.pack_into(b, 2+RESERVE+HEADER.size, kind, len(core))
    return bytes(b) + core + frame[end:]


def wrap(frame, raw, mode):
    if mode == "L1+":
        return frame
    core = split(raw, "N3")[1][1]
    alts = alternatives(core)
    # Two diagnostic modes force the selected representation. The P models
    # pay the whole directory and can reject a dictionary on size grounds.
    if mode == "mask":
        code = LITERAL
    elif mode == "dict":
        code = SHARED
    else:
        code = min((SHARED, LITERAL), key=lambda key: len(alts[key][0]))
        if len(alts[code][0]) > directory(frame)[1][1]:
            return bytes([len(ARCH) + MODES.index(mode)]) + frame[1:]
    tag = code
    if code == SHARED:
        tag += len(set(abs(int(v)) for v in np.frombuffer(core[-98:-2], np.int8) if v))
    return replace(frame, mode, tag, alts[code][0])


def unpack(frame):
    if frame[0] == REFERENCE:
        return restore(frame)
    assert MODES[frame[0]-len(ARCH)] != "L1+"
    desc = directory(frame)
    kind, size = desc[1]
    if kind != LITERAL and not SHARED <= kind <= SHARED+96:
        return restore(bytes([REFERENCE]) + frame[1:])
    start = 2 + RESERVE + 5*HEADER.size + desc[0][1]
    core = unpack_core(frame[start:start+size], kind)
    return restore(replace(frame, "L1+", NAMES.index("raw"), core))
