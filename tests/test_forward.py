import copy
import unittest
import torch
from grist import highway as hw, highway_filter as hf, settings as S, urban_backbone as ub, urban_denoiser as ud, urban_full as uf
from tests.synthetic import highway, urban

SMALL = dict(D=64, L_enc=1, M_sub=8, L_ref=1, n_subheads=2, heads=4, drop=0., drop_path=0.); count = lambda m: sum(p.numel() for p in m.parameters())
call = lambda m, b: m.forward_full(*[b[k] for k in ub.MK])


class Urban(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0); cls.back = ub.GatedBackbone(S.URBAN_GATE_500, **SMALL).eval(); den = ud.SceneDenoiser(S.URBAN_GATE_500, D=64, L_enc=1, heads=4, drop=0.).eval(); cls.full = uf.FullUrbanSystem(den, copy.deepcopy(cls.back), D=64, heads=4, drop=0.).eval()

    def test_shapes_and_weights(self):
        for m in (self.back, self.full):
            for s in (0., .6):
                with torch.no_grad(): o = call(m, urban(2, sigma=s))
                self.assertEqual(tuple(o["pred"].shape), (2, 5, 12, 2)); self.assertTrue(torch.isfinite(o["pred"]).all()); self.assertTrue(torch.allclose(o["logit"].exp().sum(1), torch.ones(2), atol=1e-4))

    def test_closed_batch_matches_backbone(self):
        with torch.no_grad(): self.assertEqual(float((call(self.full, urban(3))["pred"] - call(self.full.pred_v60, urban(3))["pred"]).abs().max()), 0.)

    def test_closed_window_depends_on_batch(self):
        """Documents a property of the evaluated code: the ego state is recomputed if any window in the batch is open."""
        b = urban(4); n = {k: v.clone() for k, v in b.items()}; n["H5"][3, ..., :2] += .6 * torch.randn_like(n["H5"][3, ..., :2]); same = ub.compute_state_gpu(b["H5"])
        with torch.no_grad():
            d = (call(self.back, b)["pred"][:3] - call(self.back, n)["pred"][:3]).abs().max(); b["state"] = n["state"] = same; e = (call(self.back, b)["pred"][:3] - call(self.back, n)["pred"][:3]).abs().max()
        self.assertGreater(float(d), 1e-2); self.assertLess(float(e), 1e-2)

    def test_one_view_setting_uses_the_mirror(self):
        a, c, f = (ub.predict_multiview(self.back, urban(2, sigma=.6), n_views=n, use_bf16=False)[0] for n in (1, 2, 4)); self.assertTrue(torch.equal(a, c)); self.assertFalse(torch.equal(a, f))

    def test_evaluated_sizes(self):
        b = ub.GatedBackbone(S.URBAN_GATE_500, **S.URBAN_BACKBONE); self.assertEqual(count(b), S.PARAMETERS["urban_backbone"]); d = ud.SceneDenoiser(S.URBAN_GATE_500, **S.URBAN_DENOISER); self.assertEqual(count(d), S.PARAMETERS["urban_denoiser"])
        self.assertEqual(count(uf.FullUrbanSystem(d, b, **S.URBAN_ADAPTERS)), S.PARAMETERS["urban_full"])


class Highway(unittest.TestCase):
    def test_forward(self):
        torch.manual_seed(0); m = hw.HighwayForecaster(D=64, L_enc=1, M=4, n_subheads=2, heads=4, drop=0., drop_path=0., use_loc=0).eval()
        with torch.no_grad(): o = m.forward_full(**highway()); f = m.forward_full(**highway(), lat_flip=True)
        self.assertEqual(tuple(o["pred_rel"].shape), (2, 25, 2)); self.assertTrue(torch.isfinite(o["pred_rel"]).all() and torch.isfinite(f["pred_rel"]).all())

    def test_evaluated_sizes(self):
        self.assertEqual(count(hw.HighwayForecaster(**S.HIGHWAY_MIXED)), S.PARAMETERS["highway_mixed"])
        for s in (S.HIGHWAY_TRANSFER_I80_TO_US101, S.HIGHWAY_TRANSFER_US101_TO_I80): self.assertEqual(count(hw.HighwayForecaster(**s)), S.PARAMETERS["highway_transfer"])

    def test_filter(self):
        b = highway(); x, v = b["H10_all_rel"], b["v10_all"]; torch.manual_seed(0); y, _, s = hf.gated_highway_smoother(x, v, v[:, ::2], S.HIGHWAY_GATE); self.assertTrue(torch.equal(y, x[:, ::2])); self.assertEqual(float(s.max()), 0.)
        n = x + .3 * torch.randn_like(x); y, _, s = hf.gated_highway_smoother(n, v, v[:, ::2], S.HIGHWAY_GATE); self.assertTrue(bool((s > 0).all())); self.assertLess(float((y - x[:, ::2]).norm(dim=-1).mean()), .7 * float((n - x).norm(dim=-1).mean()))


if __name__ == "__main__": unittest.main()
