"""Online training of the shared generator. No labels or test data enter learn()."""
from pathlib import Path
import sys

PREV = Path(__file__).resolve().parents[1] / "004_lossless"
sys.path.insert(0, str(PREV))
from experiment import load
from states import (np, F, create, snapshot, MODES, BASE, EXTRA, RESERVE, LIMIT,
                    make_data, STARTS, jobs, tags, ingest, ProcessPoolExecutor)
from models import Learned, norm, transform
from common import test_basis, error, writerows, read, P
from formats import CORE

# The architecture and the optimization strength are fixed by the model ID.
RATES = {"O0": 0., "O1": .0002, "O2": .001, "O3": .01, "O4": .1,
         "L0": 0., "L1": .0002, "L2": .001, "L3": .01}
RANGE_FRACTIONS = np.array([1.0, .96, .92, .88, .84, .80, .76, .72], F)
# k bits in signed symmetric representation with one unused value.
MAXIMA = np.array([127, 63, 31, 15, 7, 3, 1], F)
THRESHOLDS = np.array([0., .0015, .003, .006, .012, .024, .048], F)


def budget(q):
    """Exact bytes of the optional packed 96-weight block, without FP16 gain."""
    maximum = np.max(np.abs(q.astype(np.int16)), axis=(-1, -2))
    bits = np.searchsorted(MAXIMA[::-1], maximum) + 2
    nonzero = np.count_nonzero(q, axis=(-1, -2))
    dense = 12 * bits
    sparse = 12 + (bits * nonzero + 7) // 8
    return bits, sparse < dense, 1 + np.minimum(dense, sparse)


def candidates(a):
    # Include the unmodified N3 update as candidate 0. All operations below
    # use the gain as it will actually be stored (binary16).
    peak = np.max(np.abs(a))
    scales = ((peak / MAXIMA[:, None]) / RANGE_FRACTIONS).ravel().astype(np.float16)
    scales = np.maximum(scales, np.float16(2**-24))
    q = np.clip(np.rint(a / scales.astype(F)[:, None, None]), -127, 127).astype(np.int8)
    keep = np.abs(a) >= THRESHOLDS[:, None, None]
    mat = (q[None] * keep[:, None]).reshape(-1, 8, 12)
    return mat, np.tile(scales, len(keep))


class Compressible(Learned):
    def learn(self, idx, v):
        # First optimize a new direction by N3's normalized LMS update.
        h = self.hidden()[:idx+1]
        rot = transform(self.bank)
        a = self.net.astype(F) * F(self.scale[0])
        a += np.outer(h[idx], v @ rot.T - h[idx] @ a)
        q, gains = candidates(a)
        # Then choose the discrete update. Match what the decoder will see,
        # including the FP16 rounding of the rows after normalization.
        decoded = norm((h @ q.astype(F)) @ rot).astype(np.float16).astype(F)
        new_loss = np.sum((decoded[:, idx] - v)**2, axis=1)
        prev = self.w[5:5+idx].astype(F)
        drift = np.sum((decoded[:, :idx] - prev)**2, axis=(1, 2))
        rate = budget(q)[2] / 96.
        i = int(np.argmin(new_loss + drift + self.penalty * rate))
        self.net[:] = q[i]
        self.scale[0] = gains[i]


class Local(Compressible):
    """One-hot hidden IDs in the original coordinates. Freeze older rows."""
    def generate(self, m):
        return norm(self.net[:m].astype(F))

    def learn(self, idx, v):
        # For a one-hot input the least-squares update sets row idx to v.
        # Independent normalization makes its gain redundant. Keep the same
        # 98-byte allocation, including the unused 2 bytes, for the control.
        a = np.zeros_like(self.net, dtype=F)
        a[idx] = v
        q, _ = candidates(a)
        q[:, :idx] = self.net[:idx]
        decoded = norm(q[:, idx].astype(F)).astype(np.float16).astype(F)
        loss = np.sum((decoded - v)**2, axis=1)
        rate = budget(q)[2] / 96.
        i = int(np.argmin(loss + self.penalty * rate))
        self.net[idx] = q[i, idx]


def family(name):
    stem = name.removesuffix("+")
    return "N3" if stem in RATES or stem == "N3w" else stem


def build(name, start):
    m = create(family(name), start)
    stem = name.removesuffix("+")
    if stem in RATES:
        # Reuse all arrays from the N3 template. Only the update and
        # generation rules change. The penalty is fixed by the frame ID.
        m.codec.__class__ = Local if stem.startswith("L") else Compressible
        m.codec.penalty = RATES[stem]
    assert len(snapshot(m)) == RESERVE + 1200 + CORE[family(name)] + 512
    return m
