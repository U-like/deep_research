"""Regression tests including signed zero, infinities, subnormals and NaN payloads."""
import unittest
from experiment import (create,snapshot,load,P,MODES,NAMES,np,make_frames,restored,Reader,
                        split,encode,decode,BASE,LIMIT,read)
from states import ROOT, PROJ
from access import old, demo
from controls import METHODS, frame, restore
from summary import summarize


class LosslessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=(P/"predictor.bin").read_bytes()
        cls.m,_=old.restore()
        cls.raw=snapshot(cls.m)

    def test_byte_patterns(self):
        r=np.random.default_rng(842031)
        words=[0,0x80000000,1,0x007fffff,0x7f800000,0xff800000,0x7fc00001,0x7f800103,0xffffffff]
        data=[np.array(words,dtype="<u4").tobytes(),bytes(range(256)),b"\xff"*5015]
        data += [r.bytes(k) for k in (1,2,17,128,129,257,511,5000,5999)]
        for raw in data:
            for name in NAMES[:10]:
                for field in (1,4):
                    msg=encode(raw,name,field,self.net)
                    self.assertEqual(raw,decode(msg,name,field,len(raw),self.net))

    def test_saved_snapshot(self):
        demo(False)
        for method in METHODS:
            self.assertEqual(restore(frame(self.raw,method,self.net)),self.raw)

    def test_39bit_upper_words(self):
        m,_=old.restore()
        m.codec.sizes[1]=0
        codes=m.table[:BASE,3:].view("<u2").reshape(-1)
        self.assertTrue(np.shares_memory(m.table,codes))
        codes[:]=np.resize([0,16383,40960,57343],BASE)
        raw=snapshot(m)
        self.assertEqual(restore(frame(raw,"pack39",self.net)),raw)

    def test_random_access(self):
        msg=(P/"N3_blocks.bin").read_bytes()
        r=Reader(msg)
        _,parts,_=split(self.raw,"N3")
        for j,src in enumerate(parts):
            for offset in (0,126,128,len(src)-5):
                self.assertEqual(r.read(j,offset,5),src[offset:offset+5])
        self.assertEqual(r.restore(),self.raw)

    def test_models(self):
        for mode in MODES:
            m=create(mode,101,BASE)
            m.sizes[0]=BASE
            m.counts[0]=BASE
            m.table[:]=np.random.default_rng(905).integers(0,256,(BASE,5),dtype=np.uint8)
            raw=snapshot(m)
            msgs=make_frames(raw,mode,self.net,verify=True)
            for k,v in msgs.items():
                self.assertEqual(restored(v,k),raw)
                self.assertLessEqual(len(v),LIMIT)

    def test_results(self):
        stats=summarize()
        self.assertEqual(sum(r.get("checks",0) for r in stats if r["method"]!="raw"),250325)
        self.assertEqual(len(read("controls.csv")),1200)
        self.assertEqual(len(read("access.csv")),480)
        self.assertEqual(len(read("replay.csv")),12)
        self.assertTrue(all(int(r["size_final"])<=LIMIT for r in read("controls.csv")))


if __name__=="__main__":
    unittest.main()
