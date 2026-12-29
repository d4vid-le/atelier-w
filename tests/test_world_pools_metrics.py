import unittest

import numpy as np

from atelier_w import cem as CM
from atelier_w import metrics as MT
from atelier_w import pools as PL
from atelier_w import puckworld as PW


class TestPuckWorld(unittest.TestCase):
    def test_simulate_shapes_and_determinism(self):
        d1 = PW.simulate(PW.DYN_A, 3, 123)
        d2 = PW.simulate(PW.DYN_A, 3, 123)
        self.assertEqual(d1["obs"].shape, (3, PW.T + 1, PW.IMG, PW.IMG))
        self.assertEqual(d1["actions"].shape, (3, PW.T, 2))
        np.testing.assert_array_equal(d1["obs"], d2["obs"])
        self.assertTrue(np.isfinite(d1["obs"]).all())
        self.assertGreaterEqual(float(d1["obs"].min()), 0.0)
        self.assertLessEqual(float(d1["obs"].max()), 1.0)

    def test_regime_shift_changes_states_not_actions(self):
        a = PW.simulate(PW.DYN_A, 4, 7)
        b = PW.simulate(PW.DYN_B, 4, 7)
        c = PW.simulate(PW.DYN_C, 4, 7)
        np.testing.assert_array_equal(a["actions"], b["actions"])
        np.testing.assert_array_equal(a["actions"], c["actions"])
        self.assertGreater(float(np.abs(a["states"] - b["states"]).max()), 1e-3)
        self.assertGreater(float(np.abs(a["states"] - c["states"]).max()), 1e-3)

    def test_to_transitions_counts(self):
        tr = PW.to_transitions(PW.simulate(PW.DYN_A, 5, 11))
        n = 5 * (PW.T - 1)
        self.assertEqual(tr["prev"].shape, (n, 1, PW.IMG, PW.IMG))
        self.assertEqual(tr["act"].shape, (n, 2))
        self.assertEqual(tr["state_cur"].shape, (n, 4))


class TestPools(unittest.TestCase):
    def test_control_pools_match_stream_slices(self):
        eps = CM.control_episodes_n(0, 1064)
        self.assertEqual(len(eps), 1064)
        val = PL.control_pool(0, "validation")
        test = PL.control_pool(0, "test")
        self.assertEqual(len(val), 64)
        self.assertEqual(len(test), 64)
        for (s0a, ga), (s0b, gb) in zip(val, eps[300:364]):
            np.testing.assert_array_equal(s0a, s0b)
            np.testing.assert_array_equal(ga, gb)
        for (s0a, ga), (s0b, gb) in zip(test, eps[1000:1064]):
            np.testing.assert_array_equal(s0a, s0b)
            np.testing.assert_array_equal(ga, gb)

    def test_pools_are_disjoint_and_fresh(self):
        sets = [set(PL.control_pool_indices(name)) for name in PL.CONTROL_POOLS]
        union = set().union(*sets)
        self.assertEqual(len(union), sum(len(s) for s in sets))
        self.assertEqual(min(PL.control_pool_indices("test")), 1000)
        for s0, g in PL.control_pool(0, "test"):
            self.assertGreaterEqual(float(np.linalg.norm(g - s0[:2])), 0.3)

    def test_sim_pool_seeds(self):
        self.assertEqual(PL.sim_data_seed(2, "A", "train"), 2001)
        self.assertEqual(PL.sim_data_seed(2, "B", "test"), 2006)
        self.assertEqual(PL.sim_data_seed(2, "C", "val"), 2009)


class TestMetrics(unittest.TestCase):
    def test_bootstrap_ci(self):
        ci = MT.bootstrap_ci_mean([1, 2, 3, 4, 5], n_boot=300, seed=0)
        self.assertAlmostEqual(ci["mean"], 3.0)
        self.assertLessEqual(ci["lo"], 3.0)
        self.assertGreaterEqual(ci["hi"], 3.0)

    def test_paired_summary(self):
        ps = MT.paired_summary([1.1, 1.2, 1.3], [1.0, 1.0, 1.0], n_boot=200)
        self.assertAlmostEqual(ps["delta_mean"], 0.2)
        self.assertEqual(ps["frac_positive"], 1.0)
        self.assertGreater(ps["ci_lo"], 0.0)
        self.assertTrue(MT.ci_excludes_zero({"lo": ps["ci_lo"], "hi": ps["ci_hi"]}))

    def test_memory_report(self):
        mr = MT.memory_report(2115, 2115 * 32 * 4)
        self.assertEqual(mr["read_state_bytes_M"], 270720)
        self.assertEqual(mr["write_state_bytes_A"], 2115 * 2115 * 4)


if __name__ == "__main__":
    unittest.main()
