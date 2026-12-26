"""Input checks and reference values for the helpers. Needs NumPy, plus SciPy for the bound; no PyTorch."""
import itertools
import math
import unittest
import warnings
from unittest import mock
import numpy as np
from grist import settings as S
from grist.stats import paired_clusters
from grist.theory import miss_upper_bound, opening_lower_bound, ranking_weights

FEW = dict(n_boot=200, n_perm=500)


def unequal(seed=0, n=8):
    """Clusters with 1 to 40 windows and a difference that depends on the cluster size."""
    g = np.random.default_rng(seed); size = g.integers(1, 41, n); size[0], size[1] = 1, 40; c = np.repeat(np.arange(n), size)
    a = g.gamma(2, 1, c.size); return a, a - (.3 * g.normal(size=n) + .2)[c] + g.normal(0, .3, c.size), c


class PairedInput(unittest.TestCase):
    def bad(self, *a, **k):
        """Invalid input must raise before any random number is drawn."""
        with mock.patch("numpy.random.default_rng", side_effect=AssertionError("random draw before validation")):
            with self.assertRaises(ValueError): paired_clusters(*a, **{**FEW, **k})

    def test_nonfinite_errors(self):
        for x in (np.nan, np.inf, -np.inf, None): self.bad([1, x], [0, 0], [1, 2]); self.bad([0, 0], [1, x], [1, 2])
        self.bad([1e308, 0], [-1e308, 0], [1, 2])

    def test_shapes(self):
        ok = [0., 1., 2.]
        for b in ([0.], 0., [0., 1.], [ok], np.zeros((3, 1)), []): self.bad(ok, b, [1, 2, 3]); self.bad(b, ok, [1, 2, 3])
        self.bad([], [], []); self.bad([ok], [ok], [[1, 2, 3]])
        for c in ([1, 2], [1, 2, 3, 4], 1, "abc", [[1, 2, 3]], [[1], [2], [3]], [(1, 1), (1, 2), (2, 1)]): self.bad(ok, ok, c)

    def test_types(self):
        ok = [0., 1., 2.]
        for x in (["a", "b", "c"], ["1", "2", "3"], [1j, 2, 3], [True, False, True], np.ma.array(ok, mask=[0, 1, 0])): self.bad(x, ok, [1, 2, 3])

    def test_labels(self):
        z = [0., 1., 2.]
        for c in ([1, 2, np.nan], [1, 2, None], ["a", "b", None], ["a", "b", np.nan], ["a", "b", " "], [1, 2, "3"], [1, 2, np.inf], [.5, 1.5, 2.5], [True, False, True], np.array(["2020", "2021", "NaT"], "M8[ns]"), np.ma.array([1, 2, 3], mask=[0, 0, 1])): self.bad(z, z, c)

    def test_counts(self):
        a, b, c = unequal(); self.bad(a, b, np.zeros(len(a), int)); self.bad([1.], [0.], [1])
        for k in ("n_boot", "n_perm"):
            for v in (0, -5, 99, 1000., "500", None, True, np.nan): self.bad(a, b, c, **{k: v})
        self.bad(a, b, c, equal_weight=2000)

    def test_few_clusters_warn(self):
        with self.assertWarns(RuntimeWarning): r = paired_clusters([1., 2., 3.], [0., 0., 0.], [1, 2, 2], **FEW)
        self.assertGreater(r["p"], .4)


class PairedValues(unittest.TestCase):
    def test_means_by_hand(self):
        d, c = [6., 1, 1, 1, -1, -1, 0, 0, 0, 2], [0, 1, 1, 1, 2, 2, 3, 3, 4, 5]; z = np.zeros(10)
        self.assertAlmostEqual(paired_clusters(d, z, c, **FEW)["difference"], 9 / 10); self.assertAlmostEqual(paired_clusters(d, z, c, True, **FEW)["difference"], (6 + 1 - 1 + 0 + 0 + 2) / 6)

    def test_modes_can_disagree(self):
        d, c = np.r_[-np.ones(50), np.ones(7)], np.r_[np.zeros(50, int), np.arange(1, 8)]
        self.assertLess(paired_clusters(d, 0 * d, c, **FEW)["difference"], 0); self.assertGreater(paired_clusters(d, 0 * d, c, True, **FEW)["difference"], 0)

    def test_p_against_enumeration(self):
        for seed in range(4):
            a, b, c = unequal(seed); d = a - b; k = c.max() + 1; signs = np.array(list(itertools.product((-1., 1.), repeat=k)))
            for eq in (False, True):
                u = np.array([d[c == i].mean() if eq else d[c == i].sum() for i in range(k)]); exact = np.mean([abs((s * u).sum()) >= abs(u.sum()) - 1e-9 for s in signs])
                p = paired_clusters(a, b, c, eq, n_boot=100, n_perm=20000)["p"]; self.assertLess(abs(p - exact), 5 * math.sqrt(exact * (1 - exact) / 20000) + 1e-4, (seed, eq))

    def test_interval_against_window_resampling(self):
        a, b, c = unequal(5); d = a - b; k = c.max() + 1; draw = np.random.default_rng(3).integers(0, k, (400, k))
        for eq in (False, True):
            m = [np.mean([d[c == i].mean() for i in r]) if eq else np.concatenate([d[c == i] for i in r]).mean() for r in draw]
            np.testing.assert_allclose(paired_clusters(a, b, c, eq, n_boot=400, n_perm=100, seed=3)["interval"], np.percentile(m, [2.5, 97.5]), atol=1e-12)

    def test_order_labels_and_sign(self):
        a, b, c = unequal(2); i = np.random.default_rng(0).permutation(len(a))
        for eq in (False, True):
            r = paired_clusters(a, b, c, eq, **FEW)
            for q in (paired_clusters(a[i], b[i], c[i], eq, **FEW), paired_clusters(a, b, [f"s{x}" for x in c], eq, **FEW), paired_clusters(a, b, c.astype(float), eq, **FEW)):
                self.assertEqual(q["p"], r["p"]); np.testing.assert_allclose([q["difference"], *q["interval"]], [r["difference"], *r["interval"]], atol=1e-12)
            q = paired_clusters(b, a, c, eq, **FEW); self.assertEqual(q["p"], r["p"]); self.assertAlmostEqual(q["difference"], -r["difference"])

    def test_no_difference(self):
        a, _, c = unequal(); r = paired_clusters(a, a, c, **FEW); self.assertEqual((r["difference"], r["interval"], r["p"]), (0., [0., 0.], 1.))

    def test_no_numerical_warnings(self):
        g = np.random.default_rng(0); c = np.repeat(np.arange(138), g.integers(1, 289, 138)); e = g.normal(size=c.size)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for eq in (False, True): self.assertTrue(np.isfinite(paired_clusters(e, 0 * e, c, eq, n_boot=1000, n_perm=5000)["p"]))


class Theory(unittest.TestCase):
    def test_bound_values(self):
        for d in (2, 4, 16, 64):  # closed form of the chi-square tail for even degrees of freedom
            for s in (.1, .2, .284, .4, .6):
                y = d * .08 / s ** 2 / 2; self.assertAlmostEqual(opening_lower_bound(s, .08, d), math.fsum(math.exp(-y + k * math.log(y) - math.lgamma(k + 1)) for k in range(d // 2)), 9)

    def test_bound_limits_and_shape(self):
        s = np.array([0., .1, .3, .6, 1.]); b = opening_lower_bound(s, .08, 16); self.assertEqual(b.shape, s.shape); self.assertEqual(b[0], 0.); self.assertTrue((np.diff(b) >= 0).all()); self.assertIsInstance(opening_lower_bound(.3, .08, 16), float)
        self.assertEqual(opening_lower_bound(.3, 0., 16), 1.); self.assertEqual(miss_upper_bound(.3, 0., 16), 0.)

    def test_gate_domain(self):
        for f in (opening_lower_bound, miss_upper_bound):
            for a in ((-.4, .08, 4), (np.nan, .08, 4), (np.inf, .08, 4), ([], .08, 4), ([[.4]], .08, 4), ("0.4", .08, 4), (.4, -.08, 4), (.4, np.nan, 4), (.4, [.08, .1], 4), (.4, .08, 0), (.4, .08, -4), (.4, .08, 2.5), (.4, .08, True), (.4, .08, np.nan), (.4, .08, [4, 8])):
                with self.assertRaises(ValueError, msg=(f.__name__, a)): f(*a)
        for s in (.2, [.4, .2], 0.):
            with self.assertRaises(ValueError): miss_upper_bound(s, .08, 4)

    def test_ranking_domain(self):
        m = [1., 2., 3.]
        for a in ((m, -.2), (m, 0.), (m, np.nan), (m, np.inf), (m, [.2, .2, .2]), (m, "0.2"), (m, None), ([m, m], .2), (2., .2), ([], .2), ([1., np.nan], .2), ([1., np.inf], .2)):
            with self.assertRaises(ValueError, msg=a): ranking_weights(*a)

    def test_ranking_values(self):
        m = np.array([.3, .1, .9, .1]); p = ranking_weights(m, .21); np.testing.assert_allclose(p, np.exp(-m / .21) / np.exp(-m / .21).sum(), rtol=1e-12); np.testing.assert_allclose(ranking_weights(m + 1e6, .21), p, rtol=1e-6); np.testing.assert_allclose(ranking_weights([5.], .21), [1.])
        with warnings.catch_warnings(): warnings.simplefilter("error"); np.testing.assert_allclose(ranking_weights([0., 1e300, 1.7e308], 1e-9), [1., 0., 0.])


class Settings(unittest.TestCase):
    def test_transfer_directions(self):
        a, b = S.HIGHWAY_TRANSFER_I80_TO_US101, S.HIGHWAY_TRANSFER_US101_TO_I80; self.assertIs(S.HIGHWAY_TRANSFER, a); self.assertEqual({k: (a[k], b[k]) for k in a if a[k] != b[k]}, dict(drop=(.08, .09), drop_path=(.15, .16))); self.assertEqual(set(a), set(b)); self.assertEqual(a["use_loc"], 0)


if __name__ == "__main__": unittest.main()
