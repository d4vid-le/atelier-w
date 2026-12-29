"""Golden smoke tests: the atelier_w package must reproduce frozen seed-0 numbers.

Golden values below are from the committed Exp 2/4/6/9 reports (`exp9-frozen` tag):
  * frozen one-step A/B MSE            (written_dynamics_report.json, seed 0)
  * tanh2048 / quad one-step B MSE     (written_dynamics_report.json seed 0; tanh == Exp 4 written_tanh)
  * anchored lambda, validation MSE, one-step A/B   (written_coherence_report.json seed 0)
  * gamma selection (tanh 0.5, anchored 1.0)        (written_coherence_report.json seed 0)
  * ensemble member 0 == anchored write, member val MSEs (written_ensemble_report.json seed 0)
  * true_sim / anchored CEM H = 8 first 3 episodes   (freshly computed with the frozen scripts)
"""
import unittest

import numpy as np
import torch

from atelier_w import cem as CM
from atelier_w import models as MD
from atelier_w import pools as PL
from atelier_w import puckworld as PW
from atelier_w import writes as WR


def _run_fixed_pred(E, pred_fn, W, dev, episodes, dyn, H=8):
    succ, dists = [], []
    for ei, (s0, goal) in enumerate(episodes):
        rng = np.random.default_rng(7000 + ei)
        s = s0.copy()
        z0 = CM.encode_state(E, s, dev)
        zp, zc = z0.clone(), z0.clone()
        gt = torch.from_numpy(goal.astype(np.float32)).to(dev)
        for _ in range(CM.CTRL_STEPS):
            with torch.no_grad():
                a = CM.cem_plan_cost(pred_fn, zp.to(dev), zc.to(dev), gt, W, rng, dev,
                                     S=128, iters=10, H=H, topk=16, cost_mode="run")
            s = CM.step_state(s, a, dyn)
            zn = CM.encode_state(E, s, dev)
            zp, zc = zc, zn
        d = float(np.linalg.norm(s[:2] - goal))
        succ.append(float(d < CM.SUCCESS_R))
        dists.append(d)
    return succ, dists


class TestGoldenSeed0(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        cls.A_tr = PL.sim_transitions(0, "A", "train")
        cls.A_te = PL.sim_transitions(0, "A", "test")
        cls.B_te = PL.sim_transitions(0, "B", "test")
        cls.B_tr = PL.sim_transitions(0, "B", "train")
        cls.B_va = PL.sim_transitions(0, "B", "val")
        cls.E, cls.P_A = MD.train_academy(0, cls.A_tr, cls.dev)
        cls.wt = WR.fit_tanh_write(cls.E, cls.P_A, cls.A_tr, cls.B_tr, cls.B_va, cls.dev)
        cls.wt_dev = WR.write_tensors(cls.wt, cls.dev)
        cls.anch = WR.fit_anchored(cls.E, cls.P_A, 0, cls.dev, cls.wt)
        cls.members = WR.fit_ensemble(cls.E, cls.P_A, 0, cls.dev)
        cls.W = CM.make_probe(cls.E, cls.A_tr, cls.dev)

    # ---- Academy / frozen model -------------------------------------------
    def test_frozen_one_step(self):
        mse_a = MD.latent_mse(self.E, self.P_A, self.A_te, self.dev)
        mse_b = MD.latent_mse(self.E, self.P_A, self.B_te, self.dev)
        self.assertAlmostEqual(mse_a, 0.0269538, places=5)
        self.assertAlmostEqual(mse_b, 0.1206597, places=5)

    def test_state_probe_and_effective_rank(self):
        with torch.no_grad():
            z_tr = self.E(self.A_tr["cur"].to(self.dev)).cpu().numpy()
            z_a = self.E(self.A_te["cur"].to(self.dev)).cpu().numpy()
            z_b = self.E(self.B_te["cur"].to(self.dev)).cpu().numpy()
        r2a = MD.linear_probe_r2(z_tr, self.A_tr["state_cur"].numpy(), z_a, self.A_te["state_cur"].numpy())
        r2b = MD.linear_probe_r2(z_tr, self.A_tr["state_cur"].numpy(), z_b, self.B_te["state_cur"].numpy())
        for got, want in zip(r2a, [0.962, 0.957, -0.002, 0.012]):
            self.assertAlmostEqual(got, want, delta=0.0015)
        for got, want in zip(r2b, [0.965, 0.956, 0.001, 0.017]):
            self.assertAlmostEqual(got, want, delta=0.0015)
        s = np.linalg.svd(z_a - z_a.mean(0), compute_uv=False)
        p = s ** 2 / (s ** 2).sum()
        eff = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
        self.assertAlmostEqual(eff, 25.845, places=2)

    # ---- single writes ----------------------------------------------------
    def test_tanh_write_golden(self):
        self.assertEqual(self.wt["lam"], 1.0)
        enc = MD.encode_dataset(self.E, self.B_te, self.dev)
        pred = WR.write_pred_fn(self.P_A, self.wt_dev, self.wt["M"], 1.0, self.dev)
        with torch.no_grad():
            p = pred(enc["prev"].to(self.dev), enc["cur"].to(self.dev), enc["act"].to(self.dev)).cpu()
        mse = float(((p - enc["nxt"]) ** 2).mean())
        self.assertAlmostEqual(mse, 0.0527955, places=5)   # == Exp 4 written_tanh one-step B, seed 0

    def test_quad_write_golden(self):
        wq = WR.fit_quad_write(self.E, self.P_A, self.A_tr, self.B_tr, self.B_va, self.dev)
        self.assertEqual(wq["lam"], 1.0)
        enc = MD.encode_dataset(self.E, self.B_te, self.dev)
        x = (WR.u_raw(enc) - wq["mu_u"].numpy()) / wq["sd_u"].numpy()
        q = (x[:, :, None] * x[:, None, :])[:, wq["iu"][0], wq["iu"][1]]
        F = np.concatenate([x, q, np.ones((len(x), 1), np.float32)], 1).astype(np.float64)
        res = WR.resid_of(self.P_A, enc, self.dev)
        self.assertAlmostEqual(float(((F @ wq["M"] - res) ** 2).mean()), 0.0494517, places=5)

    # ---- anchored write, gamma selection, ensemble ------------------------
    def test_anchored_write_golden(self):
        self.assertEqual(self.anch["lam"], 3.0)
        self.assertAlmostEqual(self.anch["val_resid"], 0.03850583, places=7)
        pred = WR.write_pred_fn(self.P_A, self.wt_dev, self.anch["M"], 1.0, self.dev)
        for te, gold in ((self.A_te, 0.0240603), (self.B_te, 0.0549299)):
            enc = MD.encode_dataset(self.E, te, self.dev)
            with torch.no_grad():
                p = pred(enc["prev"].to(self.dev), enc["cur"].to(self.dev), enc["act"].to(self.dev)).cpu()
            self.assertAlmostEqual(float(((p - enc["nxt"]) ** 2).mean()), gold, places=5)

    def test_gamma_selection_golden(self):
        g_tanh, _ = WR.select_gamma(self.E, self.P_A, self.wt_dev, self.wt["M"], 0, self.dev)
        g_anch, _ = WR.select_gamma(self.E, self.P_A, self.wt_dev, self.anch["M"], 0, self.dev)
        self.assertEqual(g_tanh, 0.5)
        self.assertEqual(g_anch, 1.0)

    def test_ensemble_golden(self):
        resids = [m["val_resid"] for m in self.members]
        for got, want in zip(resids, [0.03850583, 0.03851719, 0.03855618]):
            self.assertAlmostEqual(got, want, places=7)
        # member 0 must equal the Exp 6 single anchored write exactly
        self.assertEqual(float(np.abs(self.members[0]["M"] - self.anch["M"]).max()), 0.0)

    # ---- CEM golden -------------------------------------------------------
    def test_true_sim_cem_golden(self):
        eps = PL.control_pool(0, "stream_legacy")[:3]
        want_dist = [0.01331, 0.00675, 0.00833]
        for ei, (s0, goal) in enumerate(eps):
            rng = np.random.default_rng(7000 + ei)
            s = s0.copy()
            for _ in range(CM.CTRL_STEPS):
                a = CM.cem_true_cost(s, goal, PW.DYN_A, rng, S=128, iters=10, H=8, topk=16, cost_mode="run")
                s = CM.step_state(s, a, PW.DYN_A)
            self.assertAlmostEqual(float(np.linalg.norm(s[:2] - goal)), want_dist[ei], delta=5e-4)

    def test_anchored_cem_golden(self):
        eps = PL.control_pool(0, "stream_legacy")[:3]
        pred = WR.write_pred_fn(self.P_A, self.wt_dev, self.anch["M"], 1.0, self.dev)
        succ, dists = _run_fixed_pred(self.E, pred, self.W, self.dev, eps, PW.DYN_A, H=8)
        self.assertEqual(succ, [1.0, 1.0, 1.0])
        for got, want in zip(dists, [0.00905, 0.11376, 0.06324]):
            self.assertAlmostEqual(got, want, delta=2e-3)

    # ---- memory accounting -------------------------------------------------
    def test_feature_dim_and_bytes(self):
        D = WR.feature_dim()
        self.assertEqual(D, 2115)
        self.assertEqual(WR.read_bytes(self.anch["M"]), 2115 * 32 * 4)     # 270,720 B
        self.assertEqual(WR.write_state_bytes(D), 2115 * 2115 * 4)          # ~17.9 MB


if __name__ == "__main__":
    unittest.main()
