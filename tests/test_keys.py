import unittest

import numpy as np
import torch

from atelier_w import keys as KY


def _const_pred(c, dim=4):
    def f(zp, zc, act):
        return torch.full((zp.shape[0], dim), float(c))
    return f


def _feed(key, preds, targets, dev):
    """Simulate one episode with scalar constant states z_t = targets[t] and call observe()."""
    states = [torch.full((4,), float(targets[0]))]
    actions = []
    for t in range(len(targets) - 1):
        states.append(torch.full((4,), float(targets[t + 1])))
        actions.append(np.zeros(3, np.float32))
        key.observe(preds, states, actions, dev)


class TestKeys(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cpu")
        self.preds = [_const_pred(0.0), _const_pred(1.0), _const_pred(2.0)]

    def test_one_step(self):
        key = KY.OneStepKey(alpha=0.5)
        self.assertEqual(key.choose(), 0)
        _feed(key, self.preds, [0.0, 0.0, 2.0], self.dev)          # t=1: target 2 -> errors 4,1,0
        np.testing.assert_allclose(key.s, [2.0, 0.5, 0.0], atol=1e-6)
        self.assertEqual(key.choose(), 2)
        _feed(key, self.preds, [0.0, 0.0, 2.0], self.dev)          # second scored update
        np.testing.assert_allclose(key.s, [3.0, 0.75, 0.0], atol=1e-6)

    def test_h8_key_waits_for_full_window(self):
        key = KY.H8Key(h=2, alpha=0.5)
        # len(targets)=3 -> actions len 2 -> t=1 -> s0=0 < 1: no update
        _feed(key, self.preds, [0.0, 0.0, 0.0], self.dev)
        np.testing.assert_allclose(key.s, [0.0, 0.0, 0.0], atol=1e-9)
        # len(targets)=4 -> actions len 3 -> t=2 -> s0=1: one 2-step update targeting z_3=0
        _feed(key, self.preds, [0.0, 0.0, 0.0, 0.0], self.dev)
        np.testing.assert_allclose(key.s, [0.0, 0.5, 2.0], atol=1e-6)
        self.assertEqual(key.choose(), 0)

    def test_guard_enters_and_exits(self):
        key = KY.GuardKey(a_mean=1.0, enter=1.5, exit_=1.1, alpha_fast=0.5, alpha_slow=0.5)
        self.assertEqual(key.choose(), 0)
        # z2=2 -> P_A error 4 -> eA = 2.0 > 1.5 -> enters write mode; write scores: B=0.5, C=0 -> picks C (2)
        _feed(key, self.preds, [0.0, 0.0, 2.0], self.dev)
        self.assertTrue(key.in_write)
        self.assertEqual(key.n_enter, 1)
        self.assertEqual(key.choose(), 2)
        # another target 2 -> eA = 3.0, stays in write mode
        _feed(key, self.preds, [0.0, 0.0, 2.0, 2.0], self.dev)
        self.assertTrue(key.in_write)
        # target 0 -> eA = 1.5 (not < 1.1) -> still in write mode
        _feed(key, self.preds, [0.0, 0.0, 2.0, 2.0, 0.0], self.dev)
        self.assertTrue(key.in_write)
        # another target 0 -> eA = 0.75 < 1.1 -> exits to P_A
        _feed(key, self.preds, [0.0, 0.0, 2.0, 2.0, 0.0, 0.0], self.dev)
        self.assertFalse(key.in_write)
        self.assertEqual(key.choose(), 0)

    def test_bandit(self):
        b = KY.CostBandit(alpha=0.5, eps=0.0, seed=0)
        self.assertEqual(b.choose(), 0)
        b.update(0, 0.3)
        self.assertEqual(b.choose(), 1)
        b.update(1, 0.1)
        self.assertEqual(b.choose(), 2)
        b.update(2, 0.2)
        self.assertEqual(b.choose(), 1)             # lowest cost 0.1
        b.update(1, 0.9)                            # EWMA 0.5 -> 0.5
        self.assertEqual(b.choose(), 2)             # cost 0.2 < 0.3 < 0.5
        self.assertTrue(all(b.tried))


if __name__ == "__main__":
    unittest.main()
