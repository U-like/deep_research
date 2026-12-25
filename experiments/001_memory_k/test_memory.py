"""Fast regression tests. Run from the directory containing this file."""
import unittest
from full import Compact, hard
from controller import prune, pack, unpack
from evaluate import build
from streams import Codec, P, np, rng, challenge, ingest, error, test_basis, read

class Tests(unittest.TestCase):
    def test_sparse_format(self):
        for v in rng(732).normal(size=(100,12)):
            sparse=prune(v)
            self.assertEqual(pack(sparse).nbytes,12)
            np.testing.assert_array_equal(unpack(pack(sparse)),sparse)

    def test_budget_and_portable_state(self):
        h,y,z=challenge(71000,'overflow')
        source=Codec.load(P/'codec_101.npz')
        for mode,budget in [('I2',28079),('K',28078)]:
            m=build(source,mode)
            ingest(m,h,y)
            other=build(source,mode)
            size=0
            for obj,dest in ((m,other),(m.codec,other.codec)):
                for k,a in vars(obj).items():
                    if isinstance(a,np.ndarray):
                        getattr(dest,k)[:]=a
                        size+=a.nbytes
            self.assertEqual(size+1200,budget)
            self.assertEqual(m.size(),budget)
            self.assertEqual(m.codec.sizes[0],9 if mode=='K' else 8)
            perm=rng(493).permutation(5000)
            np.testing.assert_array_equal(m.recall(h)[perm],other.recall(h[perm]))
            self.assertEqual(int((error(m.recall(h)@test_basis.T,z)<=.05).sum()),
                             4973 if mode=='K' else 3974)

    def test_packed_table(self):
        source=Codec.load(P/'codec_101.npz')
        m=Compact(build(source,'K').codec)
        m.cap=m.table.nbytes*8//39
        m.sizes[0]=m.cap
        t=rng(313).integers(0,256,(m.cap,5),dtype=np.uint8)
        codes=t[:,3:].view('<u2').reshape(-1)
        codes[:]=np.arange(m.cap)*11%32768
        codes[codes>=16384]+=24576
        m._store(t)
        np.testing.assert_array_equal(m._load(),t)
        self.assertEqual(m.size(),28079)

    def test_full_stream(self):
        for r in hard(71000):
            self.assertEqual(r['lost'],0)
            self.assertEqual(r['new'],128 if r['model']=='K+' else 0)

    def test_paired_data(self):
        for name,n in [('mixed',480),('overflow',960),('repeat',960),('full',360)]:
            data=read(name+'.csv')
            self.assertEqual(len(data),n)
            for r in data:
                self.assertLessEqual(int(r['bytes']),28080)
                self.assertEqual(int(r['total']),int(r['old'])+int(r['new']))

if __name__=='__main__':
    unittest.main()
