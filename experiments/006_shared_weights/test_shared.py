import unittest
from upstream import (np, F, make_data, snapshot, pack, BASE, load, ingest, norm, directory)
from sharing import model, predictor, decoded
from dictionary import (encode_net, decode_net, Bits, put_entries, get_entries,
                        put_mask, get_mask, unpack, wrap, MODES, SHARED)
from benchmark import checkpoint, run_one, verify
from row_audit import equivalents


class FormatTests(unittest.TestCase):
    def test_all_row_patterns(self):
        mask = (np.arange(4096)[:, None] >> np.arange(12)) & 1
        bits = Bits()
        put_mask(bits, mask.astype(bool))
        self.assertTrue(np.array_equal(mask, get_mask(Bits(bits.blob()), len(mask))))

    def test_all_sizes_and_extreme_signed_weights(self):
        rng = np.random.default_rng(6)
        for count in range(97):
            subset = sorted(rng.choice(np.arange(1, 128), count, replace=False).tolist())
            bits = Bits()
            put_entries(bits, subset)
            self.assertEqual(subset, get_entries(Bits(bits.blob()), count))
            w = np.zeros(96, np.int8)
            w[:count] = np.array(subset)*rng.choice([-1, 1], count)
            rng.shuffle(w)
            if count == 1:
                w[:] = np.tile([127, -127], 48)
            for flag in (False, True):
                msg, cost = encode_net(w.reshape(8, 12), flag)
                self.assertEqual(len(msg)*8, sum(cost.values()))
                self.assertEqual(decode_net(msg, 8, count if flag else 0), w.tobytes())

    def test_format_switch_and_active_rows(self):
        h, y, _ = make_data(71444, "full")
        m = model("P0", 101)
        ingest(m, h[:BASE], y[:BASE])
        for n in (BASE, BASE+25):
            if n > BASE:
                m.push(h[BASE:n], y[BASE:n])
            raw = snapshot(m)
            old = pack(raw, "L1+")
            for policy in MODES:
                self.assertEqual(unpack(wrap(old, raw, policy)), raw)
            if n > BASE:
                self.assertEqual(directory(checkpoint(m, "P0"))[1][0], SHARED+17)


class PolicyTests(unittest.TestCase):
    def test_equivalence_search_can_find_alternatives(self):
        q = np.array([1, -2] + [0]*10, np.int8)
        self.assertEqual(len(equivalents(q)), 63)
        self.assertTrue(np.all(decoded(equivalents(q)) == decoded(q)))

    def test_predictor_is_deterministic_and_orders_risks(self):
        q = np.array([120, 95, -53, -44, 1, 3]+[0]*6, np.int8)
        v = norm(q.astype(F))
        variants = np.tile(q, (3, 1))
        variants[:, 2] += [0, 1, 3]
        estimates = predictor(v, q)(variants)
        self.assertTrue(np.array_equal(estimates, predictor(v, q)(variants)))
        self.assertLess(estimates[0], estimates[2])

    def test_never_change_existing_rows_or_zeros(self):
        rng = np.random.default_rng(876)
        for mode in ("P0", "P1", "P2", "P3", "distance", "search"):
            m = model(mode, 101)
            for i in range(8):
                v = norm(rng.normal(size=12).astype(F))
                before = m.codec.net[:i].tobytes()
                m.codec.learn(i, v)
                self.assertEqual(m.codec.net[:i].tobytes(), before)
                self.assertTrue(m.codec.net[i].any())

    def test_replay_from_only_the_frame(self):
        h, y, _ = make_data(81222, "repeat")
        for mode in ("P0", "P2", "search"):
            a, b = model(mode, 101), model(mode, 303)
            a.push(h[:25], y[:25])
            load(b, unpack(checkpoint(a, mode)), BASE)
            ingest(a, h[25:250], y[25:250])
            ingest(b, h[25:250], y[25:250])
            self.assertEqual(snapshot(a), snapshot(b))
            self.assertEqual(a.recall(h[:250]).tobytes(), b.recall(h[:250]).tobytes())

    def test_paired_baseline(self):
        data = make_data(81000, "repeat")
        row, ref = run_one("L1+", 101, data, None)
        self.assertEqual(verify([dict(row, model="L1+", seed=81000, start=101)]), 1)
        p, _ = run_one("P0", 101, data, ref)
        self.assertEqual(p["changed"], 0)
        self.assertEqual(p["equal_net"], 1)


if __name__ == "__main__":
    unittest.main()
