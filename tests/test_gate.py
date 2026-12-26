import unittest
import numpy as np
import torch
from grist import urban_backbone as ub
from grist.settings import URBAN_GATE_500 as HP
from grist.theory import opening_lower_bound, miss_upper_bound, ranking_weights
from tests.synthetic import urban


def pooled(H):
    t = np.array([-2, -1.5, -1, -.5, 0.]); P = np.stack([t ** 0, t, t * t], 1); R = np.eye(5) - P @ np.linalg.pinv(P)
    r = np.einsum("ij,bajd->baid", R, H[..., :2].astype(float)); return (r ** 2).sum((1, 2, 3)) / (4 * H.shape[1])


class Gate(unittest.TestCase):
    def test_pooled_statistic(self):
        b = urban(6, 9, .6); s2 = ub.GatedHeadingSmoother(HP)(b["H5"], b["AS"])[4].numpy()
        np.testing.assert_allclose(s2, pooled(b["H5"].numpy()) - HP["q0"], rtol=1e-4)

    def test_bound_holds_for_implemented_gate(self):
        k = ub.GatedHeadingSmoother(HP); n = 1500
        for agents, curved in ((2, False), (2, True), (6, False)):
            for sigma in (.2, .3, .4, .6):
                b = urban(n, agents, sigma, seed=agents, curved=curved); f = float((k(b["H5"], b["AS"])[4] > 0).float().mean()); lb = float(opening_lower_bound(sigma, HP["tau"], 4 * agents))
                self.assertGreaterEqual(f + 4 * np.sqrt(max(f * (1 - f), 1 / n) / n), lb, (agents, curved, sigma))

    def test_chernoff(self):
        for d in (4, 16, 64): self.assertLessEqual(1 - opening_lower_bound(.4, HP["tau"], d), miss_upper_bound(.4, HP["tau"], d))
        with self.assertRaises(ValueError): miss_upper_bound(.2, HP["tau"], 4)

    def test_lateral_only_combination(self):
        b = urban(1, 9, 0.); H = b["H5"]
        H[0, :, :, 1] += torch.linspace(-2, 0, 5) * 1.4  # sideways drift: a perfect quadratic fit, large lateral slip
        D, n_l = 36., 36.; lat = (1.4 * .5) ** 2 / 2; V_l = lat - HP["q0_ls"]; V_q = max(0 - HP["q0"], 0)
        self.assertGreater(lat, HP["tau_ls"]); s2 = float(ub.GatedHeadingSmoother(HP)(H, b["AS"])[4][0])
        self.assertLess(pooled(H.numpy())[0], HP["tau"]); self.assertAlmostEqual(s2, (D * V_q + n_l * V_l) / (D + n_l), delta=.06 * s2)

    def test_missing_histories(self):
        b = urban(1, 3, .8); H = b["H5"]; H[:, :, :4] = 0
        self.assertEqual(float(ub.GatedHeadingSmoother(HP)(H, b["AS"])[4][0]), 0.0)

    def test_ranking_minimizer(self):
        g = np.random.default_rng(0); m = g.uniform(0, 5, 5); T = .21; f = lambda p: p @ m + T * (p * np.log(np.maximum(p, 1e-300))).sum(); p = ranking_weights(m, T)
        self.assertEqual(p.argmax(), m.argmin()); self.assertTrue(all(f(p) <= f(q) + 1e-12 for q in g.dirichlet(np.ones(5), 5000)))


class Smoother(unittest.TestCase):
    def test_reduces_position_error(self):
        c, n = urban(300, 9, 0., seed=3), urban(300, 9, .6, seed=3); H, _, _, off, s2 = ub.GatedHeadingSmoother(HP)(n["H5"], n["AS"]); est = H[..., :2] + off[:, None, None]; e = lambda x: float((x - c["H5"][..., :2]).norm(dim=-1).mean())
        self.assertTrue(bool((s2 > 0).all())); self.assertLess(e(est), .8 * e(n["H5"][..., :2]))

    def test_rotation(self):
        b = urban(4, 9, .6); k = ub.GatedHeadingSmoother(HP); a = torch.tensor(.7); R = torch.tensor([[a.cos(), -a.sin()], [a.sin(), a.cos()]]); H = b["H5"].clone(); H[..., :2] = H[..., :2] @ R.T; H[..., 3:] = H[..., 3:] @ R.T
        x, y = k(b["H5"], b["AS"]), k(H, b["AS"]); self.assertLess(float((x[4] - y[4]).abs().max()), 1e-5); self.assertLess(float((x[0][..., :2] @ R.T - y[0][..., :2]).abs().max()), 1e-4)


if __name__ == "__main__": unittest.main()
