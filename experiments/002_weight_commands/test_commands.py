"""Run with python -m unittest -v from this directory."""
import unittest

from commands import (Codec, WEIGHTS, np, MODES, build, lookup, fragment_donors)
from common import PROJ, read, STARTS
from streams import ingest
from bench import stream, compare_k


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.source = Codec.load(WEIGHTS/"codec_101.npz")

    def test_fragments(self):
        bank = build(self.source,"bits").codec.bank
        a,b = fragment_donors(bank)
        words = bank.ravel().view(np.uint16)
        values = lookup(bank,"bits")
        for cmd,y in enumerate(values):
            hi = int(words[a[cmd//16]]) & 15
            lo = (int(words[b[cmd%16]])>>4)&15
            self.assertEqual(int(y*128)%256,16*hi+lo)
        self.assertEqual(len(np.unique(values)),208)

    def test_address(self):
        bank = build(self.source,"address").codec.bank
        w = bank.ravel()
        def next_id(i):
            return (i+1+int(abs(float(w[i]))*1_000_000)%59)%60
        for cmd,y in enumerate(lookup(bank,"address")):
            i = (cmd%64)%60
            j = next_id(i)
            term = -float(w[next_id(j)]) if cmd&64 else float(w[j])
            out = np.float32(float(w[i])+term)
            self.assertEqual(y, -out if cmd&128 else out)

    def test_reorder(self):
        for seed in STARTS:
            source = Codec.load(WEIGHTS/f"codec_{seed}.npz")
            bank = build(source,"bits").codec.bank
            swapped = bank[::-1].copy()
            np.testing.assert_array_equal(lookup(bank,"bits"),lookup(swapped,"bits"))
            self.assertFalse(np.array_equal(lookup(bank,"address"),lookup(swapped,"address")))

    def test_memory_and_restore(self):
        (h,y,_),_ = stream(81001,"repeat","random")
        for mode in MODES:
            mem = build(self.source,mode)
            clean = build(self.source,mode)
            ingest(mem,h,y)
            size = PROJ.nbytes
            for src,dst in ((mem,clean),(mem.codec,clean.codec)):
                for key,a in vars(src).items():
                    if isinstance(a,np.ndarray):
                        size += a.nbytes
                        if key=="bank":
                            self.assertFalse(a.flags.writeable)
                            np.testing.assert_array_equal(a,dst.bank)
                        else:
                            getattr(dst,key)[:] = a
            self.assertEqual(mem.size(),size)
            self.assertEqual(size,28078 if mode=="K" else 28076)
            queries=np.random.default_rng(999).permutation(5000)
            np.testing.assert_array_equal(clean.recall(h[queries]),mem.recall(h)[queries])

    def test_runs(self):
        for name,n in (("mixed",1200),("overflow",1200),("repeat",1200),("full",600)):
            rows = read(name+".csv")
            self.assertEqual(len(rows),n)
            compare_k(name,rows)
            for r in rows:
                self.assertLessEqual(int(r["bytes"]),28080)
                self.assertEqual(int(r["total"]),int(r["old"])+int(r["new"]))
                self.assertEqual(int(r["before"])-int(r["lost"])+int(r["recovered"]),int(r["old"]))
                if r["model"]!="K":
                    self.assertLessEqual(int(r["lost"]),int(r["collisions"]))
                if r["model"]!="K" and int(r["changed"])>int(r["collisions"]):
                    # Temporary pair codes are committed after >=16 observations.
                    # Reproduce each such transition and check its exact extent.
                    self.check_pair_commit(r)

    def check_pair_commit(self,r):
        (h,y,_),cut = stream(int(r["seed"]),r["kind"],r["order"])
        src = Codec.load(WEIGHTS/("codec_"+r["start"]+".npz"))
        m = build(src,r["model"])
        ingest(m,h[:cut],y[:cut])
        status = m.codec.status.copy()
        before = m.recall(h[:cut])
        ingest(m,h[cut:],y[cut:])
        changes = np.any(before!=m.recall(h[:cut]),axis=1)
        committed = (status<16)&(status>0)&(m.codec.status==255)
        self.assertEqual(int(status[committed].sum()),int(changes.sum()))
        self.assertEqual(int(changes.sum()),int(r["changed"]))


if __name__=="__main__":
    unittest.main()
