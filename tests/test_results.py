import json
import unittest
from pathlib import Path
import numpy as np
from grist.stats import paired_clusters
D = json.loads((Path(__file__).resolve().parents[1] / "results" / "aggregates.json").read_text())


class Aggregates(unittest.TestCase):
    def test_run_means(self):
        for c in D["cohorts"].values():
            for r in c.values():
                for v in (r or {}).values(): self.assertAlmostEqual(np.mean(v["per_seed"]), v["mean"], 9); self.assertAlmostEqual(np.std(v["per_seed"], ddof=1), v["sd_ddof1"], 9)

    def test_paired_differences(self):
        N = D["noise"]["6"]
        for k, a, b in (("rho6_gated_backbone_vs_gate_disabled", "gated_backbone", "gate_disabled"), ("rho6_full_vs_gated_backbone", "full", "gated_backbone")):
            for m, v in D["paired"][k].items(): self.assertAlmostEqual(N[a][m] - N[b][m], v["delta"], 6)

    def test_likelihood_steps(self):
        for v in D["nll"].values(): self.assertAlmostEqual(v["full_scaled_nll"] - v["gated_backbone_constant_nll"], v["delta"], 5)

    def test_highway_pooling(self):
        for r in D["ngsim"].values():
            for g in ("session", "speed"):
                n = np.array([x["n"] for x in r[g].values()], float); e = np.array([x["vec_rmse"] for x in r[g].values()]); self.assertEqual(n.sum(), r["n"]); np.testing.assert_allclose(np.sqrt((n[:, None] * e ** 2).sum(0) / n.sum()), r["rmse"], atol=2e-4)

    def test_per_axis_convention(self):
        for r in D["ngsim"].values(): np.testing.assert_allclose(np.array(r["axis"]) * 2 ** .5, r["rmse"], atol=2e-4)

    def test_cluster_statistics(self):
        g = np.random.default_rng(0); c = np.repeat(np.arange(40), g.integers(1, 60, 40)); e = g.normal(0, 1, 40)[c]; d = paired_clusters(e, 0 * e, c, n_boot=2000, n_perm=4000); q = paired_clusters(e, 0 * e, c, True, 2000, 4000)
        self.assertAlmostEqual(d["difference"], e.mean()); self.assertAlmostEqual(q["difference"], np.mean([e[c == i].mean() for i in range(40)])); self.assertTrue(d["interval"][0] < d["difference"] < d["interval"][1])


if __name__ == "__main__": unittest.main()
