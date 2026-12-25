import unittest

from models import build, features, transform, NEW, np
from routes import actions, codebook, pack, unpack, P, Codec, WEIGHTS, STARTS
from common import read, PROJ
from snapshot import probe, restore
from experiment import check_reference, stream, ingest


class TestResearch(unittest.TestCase):
    def test_routes(self):
        for start in STARTS:
            src = Codec.load(WEIGHTS/f"codec_{start}.npz")
            for mode in ("N1","N2"):
                m = build(src,mode,start)
                ids = unpack(m.codec.routes)
                self.assertTrue(np.all(ids<960))
                self.assertEqual(m.codec.routes.nbytes,40)
                np.testing.assert_array_equal(pack(ids),m.codec.routes)
                table = codebook(actions(m.codec.bank,mode),ids,mode)
                if mode=="N2":
                    direct = np.arange(256,dtype=np.uint8).view(np.int8)/128
                    np.testing.assert_array_equal(table,direct)

    def test_generator(self):
        m,_ = restore()
        for n in [8,11]:
            h = features(n)
            np.testing.assert_allclose(h@h.T,np.eye(n),atol=1e-6)
        t = transform(m.codec.bank)
        np.testing.assert_allclose(t@t.T,np.eye(12),atol=1e-6)
        self.assertFalse(hasattr(m.codec,"programs"))
        self.assertEqual(m.codec.net.nbytes+m.codec.scale.nbytes,98)

    def test_snapshot(self):
        (h,y,z),_ = stream(81000,"repeat","cycle")
        m = build(Codec.load(WEIGHTS/"codec_101.npz"),"N3",101)
        ingest(m,h,y)
        pred,rows = probe()
        np.testing.assert_array_equal(m.recall(h),pred)
        self.assertEqual(rows[0]["total"],4956)
        self.assertEqual(rows[1]["new_shapes"],0)
        self.assertEqual(rows[1]["original"],1000)

    def test_state(self):
        src = Codec.load(WEIGHTS/"codec_101.npz")
        (h,y,z),_ = stream(71001,"overflow","cycle")
        for mode in NEW+("overlap",):
            m = build(src,mode,101)
            ingest(m,h,y)
            size = PROJ.nbytes + sum(a.nbytes for obj in (m,m.codec)
                        for a in vars(obj).values() if isinstance(a,np.ndarray))
            self.assertEqual(size,m.size())
            self.assertLessEqual(size,28080)
            self.assertFalse(hasattr(m.codec,"w"))
            self.assertFalse(m.codec.bank.flags.writeable)

    def test_benchmark(self):
        for part in ("mixed","overflow","repeat","full"):
            rows = read(part+".csv")
            self.assertEqual(len(rows),1200 if part=="full" else 2400)
            check_reference(part,rows)
            direct = {(r["seed"],r["start"],r["kind"],r["order"]):r
                      for r in rows if r["model"]=="int8"}
            for r in rows:
                self.assertLessEqual(int(r["bytes"]),28080)
                if part!="full" and r["model"]=="N2":
                    old = direct[r["seed"],r["start"],r["kind"],r["order"]]
                    self.assertEqual(r["total"],old["total"])
        cap = read("capacity.csv")
        self.assertEqual(len(cap),7200)
        for r in cap:
            self.assertLessEqual(int(r["bytes"]),28080)
            if r["model"]=="N3" and int(r["step"])>8:
                self.assertEqual(int(r["new"]),0)


if __name__=="__main__":
    unittest.main()
