"""Compatible with the 004 adaptive format. Two optional lossless extensions."""
from functools import lru_cache
from learner import np, RESERVE, MODES, CORE, budget, family, RATES
from formats import (NAMES, CLASSICAL, HEADER, encode, decode, split, join, choice,
                     lengths, native)

# The first two frame bytes still identify the architecture and method.
MODE_IDS = MODES + ("N3w",) + tuple(RATES)
ARCH = MODE_IDS + tuple(m + "+" for m in MODE_IDS)
PACKED, FACTORS = 254, 255


def pack_net(src):
    q = np.frombuffer(src, np.int8).reshape(8, 12)
    width, sparse, size = budget(q)
    width = int(width)
    mask = q.ravel() != 0
    a = q.ravel()[mask] if sparse else q.ravel()
    bits = np.unpackbits(a.view(np.uint8)[:, None], axis=1)[:, -width:]
    raw = bytes([width + 16 * int(sparse)])
    if sparse:
        raw += np.packbits(mask).tobytes()
    raw += np.packbits(bits).tobytes()
    assert len(raw) == size
    return raw


def unpack_net(raw):
    width, sparse = raw[0] & 15, raw[0] >> 4
    assert 2 <= width <= 8 and sparse in (0, 1)
    mask = np.ones(96, bool)
    if sparse:
        mask[:] = np.unpackbits(np.frombuffer(raw[1:13], np.uint8))
    k = int(mask.sum())
    bits = np.unpackbits(np.frombuffer(raw[1+12*sparse:], np.uint8))[:width*k]
    bits = bits.reshape(k, width)
    padded = np.pad(bits, ((0, 0), (8-width, 0)), mode="edge") if k else bits
    out = np.zeros(96, np.uint8)
    out[mask] = np.packbits(padded)
    return out.tobytes()


def adaptive(src, j):
    opts = {k: encode(src, k, j, b"") for k in CLASSICAL if j == 0 or k != "mirror"}
    opts.setdefault("mirror", opts["zstd"])
    method, msg = choice("adaptive", opts, j)
    return NAMES.index(method), msg


@lru_cache(maxsize=1)
def projection(src):
    return adaptive(src, 0)


def parameters(src, packed):
    original = adaptive(src, 1)
    if not packed:
        return original
    alg, prefix = adaptive(src[:-98], 1)
    weights = pack_net(src[-98:-2])
    msg = HEADER.pack(alg, len(prefix)) + prefix + weights + src[-2:]
    return (PACKED, msg) if len(msg) < len(original[1]) else original


def pack_codes(lo, hi):
    """Rearrange all 16 bits, including pair and staging codes, bijectively."""
    words = np.frombuffer(lo, np.uint8) + (np.frombuffer(hi, np.uint8).astype('<u2') << 8)
    shape = (words >> 11).astype('u1')
    first = shape < 5
    amp = ((words >> 6) & 31).astype('u1')
    dc = (words & 63).astype('u1')
    fields = (shape, amp[first], dc[first], amp[~first], dc[~first])
    streams = [native(x.tobytes(), 2) if len(x) else b"" for x in fields]
    sizes = np.array(list(map(len, streams[:-1])), '<u2').tobytes()
    return sizes + b"".join(streams)


def unpack_codes(blob, n):
    lens = np.frombuffer(blob[:8], '<u2').tolist()
    lens.append(len(blob) - 8 - sum(lens))
    offset = 8
    def get(i, length):
        nonlocal offset
        chunk = blob[offset:offset+lens[i]]
        offset += lens[i]
        data = native(chunk, 2, length) if length else b""
        return np.frombuffer(data, 'u1').astype('<u2')
    shape = get(0, n)
    first = shape < 5
    w = shape << 11
    for i, mask in [(1, first), (3, ~first)]:
        k = int(mask.sum())
        w[mask] |= (get(i, k) << 6) | get(i+1, k)
    assert offset == len(blob)
    return w.astype('u1').tobytes(), (w >> 8).astype('u1').tobytes()


def pack(raw, name):
    header, (proj, core, index, lo, hi), keys = split(raw, family(name))
    special = name.removesuffix("+") in (*RATES, "N3w")
    rows = [projection(proj), parameters(core, special), adaptive(index, 2),
            adaptive(lo, 3), adaptive(hi, 4)]
    if name.endswith("+"):
        msg = pack_codes(lo, hi)
        if len(msg) < len(rows[3][1]) + len(rows[4][1]):
            rows[3:] = [(FACTORS, msg), (FACTORS, b"")]
    directory = b"".join(HEADER.pack(k, len(v)) for k, v in rows)
    frame = bytes([ARCH.index(name), NAMES.index("adaptive")]) + header + directory
    frame += b"".join(v for _, v in rows) + keys
    if len(frame) >= len(raw)+2:
        return bytes([ARCH.index(name), 0]) + raw
    return frame


def directory(frame):
    assert frame[1]
    a = 2 + RESERVE
    return list(HEADER.iter_unpack(frame[a:a+5*HEADER.size]))


def restore(frame):
    name = ARCH[frame[0]]
    mode = family(name)
    if not frame[1]:
        return frame[2:]
    n = int.from_bytes(frame[2:4], "little")
    start = 2 + RESERVE + 5*HEADER.size
    parts = []
    for j, ((alg, size), length) in enumerate(zip(directory(frame), lengths(mode, n))):
        msg = frame[start:start+size]
        start += size
        if alg == PACKED:
            assert j == 1 and mode == "N3"
            idx, k = HEADER.unpack_from(msg, 0)
            p = HEADER.size + k
            prefix = decode(msg[HEADER.size:p], NAMES[idx], 1, CORE[mode]-98, b"")
            parts.append(prefix + unpack_net(msg[p:-2]) + msg[-2:])
        elif alg == FACTORS:
            assert j in (3, 4)
            if j == 3:
                parts.extend(unpack_codes(msg, n))
            else:
                assert not size
        else:
            parts.append(decode(msg, NAMES[alg], j, length, b""))
    assert len(frame) == start+3*n
    return join(frame[2:2+RESERVE], parts, frame[start:])
