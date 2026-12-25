"""Independent edge cases and check against the previous implementation."""
import unittest
from learner import (np, build, snapshot, make_data, ingest, BASE, PREV,
                     F, norm, load, budget)
from packing import (pack, restore, pack_net, unpack_net, pack_codes, unpack_codes,
                     MODES, directory, PACKED, FACTORS)
from formats import make_frames
from run import evaluate, verify_004


class CodingTests(unittest.TestCase):
    def test_all_16_bit_words(self):
        # Test the entire alphabet in 4096-record chunks within the 004 limits.
        words = np.arange(65536, dtype="<u2")
        for w in np.split(words, 16):
            lo = w.astype('u1').tobytes()
            hi = (w >> 8).astype('u1').tobytes()
            self.assertEqual(unpack_codes(pack_codes(lo, hi), len(w)), (lo, hi))

    def test_weights_dense_sparse_and_signed(self):
        g = np.random.default_rng(4)
        for limit in [1, 3, 7, 15, 31, 63, 127]:
            for k in [0, 1, 7, 39, 96]:
                w = np.zeros(96, np.int8)
                w[:k] = g.integers(-limit, limit+1, k)
                if k:
                    w[0] = -limit
                blob = pack_net(w.tobytes())
                self.assertEqual(len(blob), int(budget(w.reshape(8, 12))[2]))
                self.assertEqual(unpack_net(blob), w.tobytes())

    def test_match_old_encoder(self):
        h, y, _ = make_data(71236, "full")
        net = (PREV / "results/predictor.bin").read_bytes()
        for mode in MODES:
            model = build(mode, 101)
            ingest(model, h[:250], y[:250])
            raw = snapshot(model)
            old = make_frames(raw, mode, net, ["adaptive"])["adaptive"]
            self.assertEqual(pack(raw, mode), old)
            self.assertEqual(restore(old), raw)

    def test_joint_format_and_resume(self):
        h, y, z = make_data(71235, "full")
        m = build("L1+", 101)
        ingest(m, h[:BASE], y[:BASE])
        raw = snapshot(m)
        msg = pack(raw, "L1+")
        kinds = [i[0] for i in directory(msg)]
        self.assertIn(PACKED, kinds)
        self.assertIn(FACTORS, kinds)
        clone = build("L1+", 303)
        load(clone, restore(msg), BASE + 25)
        for model in (clone, m):
            model.push(h[BASE:BASE+25], y[BASE:BASE+25])
        self.assertEqual(snapshot(m), snapshot(clone))
        self.assertEqual(m.recall(h[:BASE+25]).tobytes(), clone.recall(h[:BASE+25]).tobytes())


class LearningTests(unittest.TestCase):
    def test_local_preserves_old_rows(self):
        rng = np.random.default_rng(31)
        for name in ("L0", "L1", "L2", "L3"):
            codec = build(name, 101).codec
            for idx in range(8):
                old = codec.generate(idx).tobytes()
                codec.learn(idx, norm(rng.normal(size=12).astype(F)))
                self.assertEqual(codec.generate(idx).tobytes(), old)
                self.assertGreater(np.linalg.norm(codec.net[idx]), 0)

    def test_penalty_changes_training(self):
        h, y, _ = make_data(81102, "repeat")
        sizes = []
        for name in ("O0", "O4"):
            m = build(name, 101)
            ingest(m, h[:500], y[:500])
            sizes.append(int(budget(m.codec.net)[2]))
        self.assertLess(sizes[1], sizes[0])

    def test_repeated_shapes_in_extreme_run(self):
        h, y, _ = make_data(81002, "repeat")
        model = build("O4", 202)
        ingest(model, h[:BASE], y[:BASE])
        q = model.codec.net
        self.assertFalse(q[1::2].any())
        shapes = model.codec.generate(8).astype(np.float16)
        _, counts = np.unique(shapes, axis=0, return_counts=True)
        self.assertEqual(counts.tolist(), [2, 2, 2, 2])

    def test_previous_and_new_exact_codes(self):
        data = make_data(81000, "repeat")
        r, ref = evaluate(81000, "repeat", 101, "N3", data, None)
        self.assertEqual(verify_004([r]), 1)
        other, _ = evaluate(81000, "repeat", 101, "N3+", data, ref)
        self.assertEqual(other['changed5000'], 0)
        self.assertEqual(other['changed'], 0)
        self.assertGreater(other['accepted'], r['accepted'])


if __name__ == "__main__":
    unittest.main()
