"""Learned scene denoiser used when the urban gate is open.

Extracted from the evaluated source. Comments and docstrings were removed and some class and
function names changed; parameter names are unchanged. See PROVENANCE.md.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import urban_backbone as ub


HIST, FUT, DT = (ub.HIST, ub.FUT, ub.DT)


class SceneDenoiser(nn.Module):

    def __init__(self, hp, D=192, L_enc=4, heads=8, drop=0.1):
        super().__init__()
        self.D = D
        self.h = heads
        self.denoiser = ub.GatedHeadingSmoother(hp)
        self.ag_in = nn.Sequential(nn.Linear(62, D), nn.SiLU(), nn.LayerNorm(D), nn.Linear(D, D))
        self.ob_in = nn.Sequential(nn.Linear(7 + ub.N_OCLS, D), nn.SiLU(), nn.LayerNorm(D), nn.Linear(D, D))
        self.ln_enc = ub.HybridLaneEncoder(12, D)
        self.me_enc = ub.HybridLaneEncoder(11, D)
        self.tok_type = nn.Embedding(5, D)
        self.pair_mlp = nn.Sequential(nn.Linear(9, D // 2), nn.SiLU(), nn.Linear(D // 2, heads))
        self.multirel_mlp = nn.Sequential(nn.Linear(heads * 3, D // 2), nn.SiLU(), nn.Linear(D // 2, heads))
        self.etype_emb = nn.Embedding(5, heads)
        self.enc = nn.ModuleList([ub.GeoTransformerBlock(D, heads, drop=drop, drop_path=0.05 * i / max(L_enc - 1, 1)) for i in range(L_enc)])
        self.ego_loc_head = nn.Sequential(nn.LayerNorm(D + 25), nn.Linear(D + 25, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, 6))
        nn.init.zeros_(self.ego_loc_head[-1].weight)
        nn.init.zeros_(self.ego_loc_head[-1].bias)
        with torch.no_grad():
            self.ego_loc_head[-1].bias[2] = math.log(0.45)
            self.ego_loc_head[-1].bias[3] = math.log(0.2)
            self.ego_loc_head[-1].bias[4] = math.log(0.5)
        self.ego_kin_head = nn.Sequential(nn.LayerNorm(D + 25), nn.Linear(D + 25, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, 12))
        nn.init.zeros_(self.ego_kin_head[-1].weight)
        nn.init.zeros_(self.ego_kin_head[-1].bias)
        self.nbr_hist_head = nn.Sequential(nn.LayerNorm(D + 16), nn.Linear(D + 16, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, HIST * 3))
        nn.init.zeros_(self.nbr_hist_head[-1].weight)
        nn.init.zeros_(self.nbr_hist_head[-1].bias)
        self.obs_head = nn.Sequential(nn.LayerNorm(D + 8), nn.Linear(D + 8, D // 2), nn.SiLU(), nn.Linear(D // 2, 2))
        nn.init.zeros_(self.obs_head[-1].weight)
        nn.init.zeros_(self.obs_head[-1].bias)

    @staticmethod
    def _pair_geom9(pi, hi, pj, hj):
        d = pj.unsqueeze(1) - pi.unsqueeze(2)
        ci, si = (hi[..., 0:1].unsqueeze(2), hi[..., 1:2].unsqueeze(2))
        lx = d[..., 0:1] * ci + d[..., 1:2] * si
        ly = -d[..., 0:1] * si + d[..., 1:2] * ci
        dist = (lx * lx + ly * ly + 1e-06).sqrt()
        cos_d = (hi.unsqueeze(2) * hj.unsqueeze(1)).sum(-1, keepdim=True)
        sin_d = hi[..., 0:1].unsqueeze(2) * hj[..., 1:2].unsqueeze(1) - hi[..., 1:2].unsqueeze(2) * hj[..., 0:1].unsqueeze(1)
        return torch.cat([lx / 20.0, ly / 20.0, dist / 20.0, torch.log1p(dist) / 4.0, lx / dist.clamp(min=0.5), ly / dist.clamp(min=0.5), cos_d, sin_d, (dist < 15.0).float()], dim=-1)

    @staticmethod
    def _edge_types(LE):
        B, KL, _ = LE.shape
        et = torch.zeros((B, KL, KL), dtype=torch.long, device=LE.device)
        e0 = LE[:, :, 0].long()
        e1 = LE[:, :, 1].long()
        e2 = LE[:, :, 2].long()
        e3 = LE[:, :, 3].long()
        for code, col in ((1, e0), (2, e1), (3, e2), (4, e3)):
            ok = (col >= 0) & (col < KL)
            bi = torch.arange(B, device=LE.device)[:, None].expand(B, KL)
            li = torch.arange(KL, device=LE.device)[None, :].expand(B, KL)
            et[bi[ok], li[ok], col[ok]] = code
        return et

    def forward(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None):
        B, A = H5.shape[:2]
        KO, KL = (O.shape[1], Ln.shape[1])
        dev = H5.device
        has_me = ME is not None and ME.shape[1] > 0
        H_nh, st_nh, v_ag_vec, off2, s2_hat = self.denoiser(H5, AS)
        st_use = st_nh if st_nh is not None else state
        noise_lvl = torch.log1p(s2_hat / 0.05)
        gate_noise = torch.tanh((s2_hat / 0.04).clamp(min=0.0))
        has_noisy = bool((gate_noise > 0.0001).any())
        if not has_noisy:
            z2 = torch.zeros((B, 2), device=dev, dtype=torch.float32)
            return {'is_noisy': torch.zeros((B,), dtype=torch.bool, device=dev), 's2_hat': s2_hat, 'gate_noise': gate_noise, 'loc_hat': z2, 'H5_hat': H5, 'state_hat': state, 'O_hat': O, 'Ln_hat': Ln, 'ME_hat': ME, 'sig_s': torch.zeros((B,), device=dev), 'sig_d': torch.zeros((B,), device=dev), 'sig_v': torch.zeros((B,), device=dev), 'rho_sv': torch.zeros((B,), device=dev)}
        O_eb = O.clone()
        O_eb[..., :2] = torch.where(OM[..., None], O[..., :2] - off2[:, None, :], torch.zeros_like(O[..., :2]))
        Ln_eb = Ln.clone()
        Ln_eb[..., :2] = torch.where(LM[:, :, None, None], Ln[..., :2] - off2[:, None, None, :], torch.zeros_like(Ln[..., :2]))
        ME_eb = None
        if has_me:
            ME_eb = ME.clone()
            ME_eb[..., :2] = torch.where(MEM[:, :, None, None], ME[..., :2] - off2[:, None, None, :], torch.zeros_like(ME[..., :2]))
        h0 = ub.unit_heading(H_nh[:, 0, -1, 3:5].float())
        n0 = torch.stack([-h0[:, 1], h0[:, 0]], dim=-1)
        map_lm6 = ub.extract_static_map_landmarks6(ME_eb, MEF, MEM, LX, LM, h0)
        h_ag = ub.unit_heading(H_nh[:, :, -1, 3:5].float())
        n_ag = torch.stack([-h_ag[..., 1], h_ag[..., 0]], dim=-1)
        p_ag = H_nh[:, :, -1, :2].float()
        valid_ag = H_nh[:, :, -1, 2] > 0.5
        valid_ag[:, 0] = True
        ok_h = (H5[..., 2:3] > 0.5).float()
        rel_nh = (H_nh[..., :2].float() - p_ag.unsqueeze(2)) * ok_h
        nh_s = (rel_nh * h_ag.unsqueeze(2)).sum(-1, keepdim=True) / 10.0
        nh_d = (rel_nh * n_ag.unsqueeze(2)).sum(-1, keepdim=True) / 10.0
        nh_hs = (H_nh[..., 3:5].float() * h_ag.unsqueeze(2)).sum(-1, keepdim=True)
        nh_hd = (H_nh[..., 3:5].float() * n_ag.unsqueeze(2)).sum(-1, keepdim=True)
        h_nh_feat = torch.cat([nh_s, nh_d, ok_h, nh_hs, nh_hd], dim=-1).reshape(B, A, 25)
        raw_res_xy = (H5[..., :2].float() - (H_nh[..., :2].float() + off2[:, None, None, :])) * ok_h
        res_s = (raw_res_xy * h_ag.unsqueeze(2)).sum(-1).clamp(-4.0, 4.0) / 1.5
        res_d = (raw_res_xy * n_ag.unsqueeze(2)).sum(-1).clamp(-4.0, 4.0) / 1.5
        res_feat = torch.cat([res_s, res_d], dim=-1)
        v_loc_s = (v_ag_vec.float() * h_ag).sum(-1, keepdim=True) / 10.0
        v_loc_d = (v_ag_vec.float() * n_ag).sum(-1, keepdim=True) / 10.0
        v_loc = torch.cat([v_loc_s, v_loc_d], dim=-1)
        off2_fr = torch.cat([(off2 * h0).sum(-1, keepdim=True), (off2 * n0).sum(-1, keepdim=True)], dim=-1) / 1.5
        ego_ctx21 = torch.cat([st_use.float() / torch.tensor([10.0, 5.0, 0.3], device=dev), off2_fr, self.denoiser.last_fisher8.float(), map_lm6.float(), noise_lvl[:, None].float(), gate_noise[:, None].float()], dim=-1)
        ag_in = torch.cat([h_nh_feat, res_feat, AS.float() / torch.tensor([5.0, 3.0, 2.0], device=dev), v_loc, noise_lvl[:, None, None].expand(B, A, 1).float(), ego_ctx21[:, None, :].expand(B, A, 21)], dim=-1)
        dt = self.ag_in[0].weight.dtype
        x_ag = self.ag_in(ag_in.to(dt))
        LF_ext = torch.cat([LF, LX], dim=-1) if LX is not None else torch.cat([LF, torch.zeros((B, KL, 2), device=dev, dtype=LF.dtype)], dim=-1)
        x_ln, p_ln, h_ln = self.ln_enc(Ln_eb, LF_ext)
        ocl = F.one_hot((OC - 10).clamp(min=0, max=ub.N_OCLS - 1).long(), ub.N_OCLS).to(dt) * (OC[..., None] >= 0).to(dt)
        p_ob = O_eb[..., :2].float()
        h_ob = ub.unit_heading(O_eb[..., 2:4].float())
        nl_ob = noise_lvl[:, None, None].to(dt).expand(B, KO, 1)
        x_ob = self.ob_in(torch.cat([(O_eb[..., :2] / 20.0).to(dt), O_eb[..., 2:4].to(dt), (O_eb[..., 4:6] / 5.0).to(dt), nl_ob, ocl], dim=-1))
        ag_type = torch.cat([self.tok_type.weight[0:1], self.tok_type.weight[1:2].expand(A - 1, -1)], dim=0).unsqueeze(0)
        x_ag = x_ag + ag_type
        x_ob = x_ob + self.tok_type.weight[2].view(1, 1, self.D)
        x_ln = x_ln + self.tok_type.weight[3].view(1, 1, self.D)
        if has_me:
            x_me, p_me, h_me = self.me_enc(ME_eb, MEF)
            x_me = x_me + self.tok_type.weight[4].view(1, 1, self.D)
            x_tok = torch.cat([x_ag, x_ob, x_ln, x_me], dim=1)
            p_tok = torch.cat([p_ag, p_ob, p_ln, p_me], dim=1)
            h_tok = torch.cat([h_ag, h_ob, h_ln, h_me], dim=1)
            valid_tok = torch.cat([valid_ag, OM, LM, MEM], dim=1)
            KME = ME.shape[1]
        else:
            x_tok = torch.cat([x_ag, x_ob, x_ln], dim=1)
            p_tok = torch.cat([p_ag, p_ob, p_ln], dim=1)
            h_tok = torch.cat([h_ag, h_ob, h_ln], dim=1)
            valid_tok = torch.cat([valid_ag, OM, LM], dim=1)
            KME = 0
        rel9 = self._pair_geom9(p_tok, h_tok, p_tok, h_tok).to(dt)
        bias = self.pair_mlp(rel9).permute(0, 3, 1, 2)
        b_ag = bias[:, :, :A, :A].float().masked_fill(~valid_ag[:, None, None, :], -10000.0)
        P_ag = F.softmax(b_ag / 2.0, dim=-1) * valid_ag[:, None, :, None].float()
        mr_in = torch.cat([P_ag, torch.matmul(P_ag, P_ag.transpose(-1, -2)), torch.matmul(P_ag.transpose(-1, -2), P_ag)], dim=1).permute(0, 2, 3, 1).to(dt)
        bias = bias + F.pad(self.multirel_mlp(mr_in).permute(0, 3, 1, 2), (0, KO + KL + KME, 0, KO + KL + KME))
        eb = self.etype_emb(self._edge_types(LE)).permute(0, 3, 1, 2).to(dt)
        bias = bias + F.pad(eb, (A + KO, KME, A + KO, KME))
        for blk in self.enc:
            x_tok = blk(x_tok, x_tok, bias, valid_tok, same_kv=True)
        gn = gate_noise.float()
        x_e = x_tok[:, 0]
        ego_in = torch.cat([x_e.float(), ego_ctx21, self.denoiser.last_sigma_v[:, None].float(), st_use.float() / 10.0], dim=-1).to(dt)
        loc_raw = self.ego_loc_head(ego_in).float()
        dp_s = gn * torch.tanh(loc_raw[:, 0] / 2.2) * 2.2
        dp_d = gn * torch.tanh(loc_raw[:, 1] / 1.5) * 1.5
        dp_ego = dp_s[:, None] * h0 + dp_d[:, None] * n0
        loc_hat = off2 + dp_ego
        sig_s = F.softplus(loc_raw[:, 2]).clamp(0.08, 1.5) * gn
        sig_d = F.softplus(loc_raw[:, 3]).clamp(0.05, 1.0) * gn
        sig_v = F.softplus(loc_raw[:, 4]).clamp(0.08, 2.5) * gn
        rho_sv = 0.85 * torch.tanh(loc_raw[:, 5])
        kin_raw = self.ego_kin_head(ego_in).float()
        d_hist_fr = torch.tanh(kin_raw[:, :8].view(B, 4, 2) / 2.0) * 2.0 * gn[:, None, None]
        d_hist_xy = d_hist_fr[..., 0:1] * h0[:, None, :] + d_hist_fr[..., 1:2] * n0[:, None, :]
        ego_xy_base = H_nh[:, 0, :, :2].float() - dp_ego[:, None, :]
        ego_xy_past = ego_xy_base[:, :4, :] + d_hist_xy
        ego_xy_hat = torch.cat([ego_xy_past, torch.zeros((B, 1, 2), device=dev)], dim=1)
        v_ego_ok = H5[:, 0, :, 2:3] > 0.5
        ego_xy_hat = torch.where(v_ego_ok, ego_xy_hat, torch.zeros_like(ego_xy_hat))
        v0_hat = (st_use[:, 0].float() + gn * torch.tanh(kin_raw[:, 8] / 4.0) * 4.0).clamp(min=0.0)
        a0_hat = (st_use[:, 1].float() + gn * torch.tanh(kin_raw[:, 9] / 3.0) * 3.0).clamp(-6.0, 6.0)
        yr0_hat = (st_use[:, 2].float() + gn * torch.tanh(kin_raw[:, 10] / 0.5) * 0.5).clamp(-1.5, 1.5)
        state_hat = torch.stack([v0_hat, a0_hat, yr0_hat], dim=-1)
        dth_e = gn * torch.tanh(kin_raw[:, 11] / 0.35) * 0.35
        ce, se = (torch.cos(dth_e)[:, None], torch.sin(dth_e)[:, None])
        he_old = H_nh[:, 0, :, 3:5].float()
        he_new = torch.stack([ce * he_old[..., 0] - se * he_old[..., 1], se * he_old[..., 0] + ce * he_old[..., 1]], dim=-1)
        he_new = torch.where(v_ego_ok, he_new, torch.zeros_like(he_new))
        x_nb = x_tok[:, 1:A]
        nb_in = torch.cat([x_nb.float(), res_feat[:, 1:], v_loc[:, 1:], noise_lvl[:, None, None].expand(B, A - 1, 1).float(), gate_noise[:, None, None].expand(B, A - 1, 1).float(), (p_ag[:, 1:] / 30.0).clamp(-3.0, 3.0)], dim=-1).to(dt)
        nb_raw = self.nbr_hist_head(nb_in).float()
        dnb_fr = torch.tanh(nb_raw[..., :HIST * 2].view(B, A - 1, HIST, 2) / 2.2) * 2.2 * gn[:, None, None, None]
        dnb_xy = dnb_fr[..., 0:1] * h_ag[:, 1:, None, :] + dnb_fr[..., 1:2] * n_ag[:, 1:, None, :]
        nb_xy_hat = H_nh[:, 1:, :, :2].float() - dp_ego[:, None, None, :] + dnb_xy
        v_nb_ok = H5[:, 1:, :, 2:3] > 0.5
        nb_xy_hat = torch.where(v_nb_ok, nb_xy_hat, torch.zeros_like(nb_xy_hat))
        dth_nb = torch.tanh(nb_raw[..., HIST * 2:] / 0.35) * 0.35 * gn[:, None, None]
        cn, sn = (torch.cos(dth_nb), torch.sin(dth_nb))
        hnb_old = H_nh[:, 1:, :, 3:5].float()
        hnb_new = torch.stack([cn * hnb_old[..., 0] - sn * hnb_old[..., 1], sn * hnb_old[..., 0] + cn * hnb_old[..., 1]], dim=-1)
        hnb_new = torch.where(v_nb_ok, hnb_new, torch.zeros_like(hnb_new))
        H5_hat = H_nh.clone().float()
        H5_hat[:, 0, :, :2] = ego_xy_hat
        H5_hat[:, 0, :, 3:5] = he_new
        H5_hat[:, 1:, :, :2] = nb_xy_hat
        H5_hat[:, 1:, :, 3:5] = hnb_new
        is_n = gn > 0.0001
        H5_hat = torch.where(is_n[:, None, None, None], H5_hat, H5.float())
        state_hat = torch.where(is_n[:, None], state_hat, state.float())
        x_o = x_tok[:, A:A + KO]
        ob_in_h = torch.cat([x_o.float(), O_eb[..., :2].float() / 20.0, O_eb[..., 2:4].float(), noise_lvl[:, None, None].expand(B, KO, 1).float(), gate_noise[:, None, None].expand(B, KO, 1).float(), off2_fr[:, None, :].expand(B, KO, 2)], dim=-1).to(dt)
        do_fr = torch.tanh(self.obs_head(ob_in_h).float() / 1.8) * 1.8 * gn[:, None, None]
        do_xy = do_fr[..., 0:1] * h0[:, None, :] + do_fr[..., 1:2] * n0[:, None, :]
        O_hat = O_eb.clone().float()
        O_hat[..., :2] = torch.where(OM[..., None], O_eb[..., :2].float() - dp_ego[:, None, :] + do_xy, torch.zeros_like(O_eb[..., :2].float()))
        O_hat = torch.where(is_n[:, None, None], O_hat, O.float())
        Ln_hat = Ln.clone().float()
        Ln_hat[..., :2] = torch.where(LM[:, :, None, None], Ln[..., :2].float() - loc_hat[:, None, None, :], torch.zeros_like(Ln[..., :2].float()))
        Ln_hat = torch.where(is_n[:, None, None, None], Ln_hat, Ln.float())
        ME_hat = None
        if has_me:
            ME_hat = ME.clone().float()
            ME_hat[..., :2] = torch.where(MEM[:, :, None, None], ME[..., :2].float() - loc_hat[:, None, None, :], torch.zeros_like(ME[..., :2].float()))
            ME_hat = torch.where(is_n[:, None, None, None], ME_hat, ME.float())
        return {'is_noisy': is_n, 's2_hat': s2_hat, 'gate_noise': gate_noise, 'loc_hat': loc_hat, 'H5_hat': H5_hat, 'state_hat': state_hat, 'O_hat': O_hat, 'Ln_hat': Ln_hat, 'ME_hat': ME_hat, 'sig_s': sig_s, 'sig_d': sig_d, 'sig_v': sig_v, 'rho_sv': rho_sv, 'h0': h0, 'n0': n0}


def denoiser_loss(out, b_clean, b_noisy):
    dev = b_clean['H5'].device
    m = b_noisy['is_noisy']
    if not bool(m.any()):
        z = torch.zeros((), device=dev, requires_grad=True)
        return (z, {'tot': 0.0, 'loc': 0.0, 'v0': 0.0, 'ego_h': 0.0, 'nbr_h': 0.0, 'obs': 0.0, 'nll': 0.0})
    off_true = b_noisy['off_true'][m].float()
    loc_hat = out['loc_hat'][m].float()
    err_p = loc_hat + off_true
    l_loc = F.smooth_l1_loss(loc_hat, -off_true, beta=0.12)
    l_loc_l2 = (err_p.pow(2).sum(-1) + 0.0001).sqrt().mean()
    st_hat = out['state_hat'][m].float()
    st_gt = b_clean['state'][m].float()
    nf0 = (b_clean['H5'][m, 0, :, 2] > 0.5).float().sum(-1)
    w_nf = 1.0 + 0.6 * (nf0 <= 3.5).float() + 0.3 * ((nf0 > 3.5) & (nf0 <= 4.5)).float()
    l_v0 = (w_nf * F.smooth_l1_loss(st_hat[:, 0], st_gt[:, 0], beta=0.2, reduction='none')).mean()
    l_a0 = F.smooth_l1_loss(st_hat[:, 1], st_gt[:, 1], beta=0.35)
    l_yr = F.smooth_l1_loss(st_hat[:, 2], st_gt[:, 2], beta=0.05)
    h0 = out['h0'][m].detach()
    n0 = out['n0'][m].detach()
    dv_vec = (st_hat[:, 0] - st_gt[:, 0]).unsqueeze(-1) * h0
    l_lev = 0.0
    for tk, bk in ((0.5, 0.14), (1.5, 0.22), (2.5, 0.3), (3.5, 0.38), (4.5, 0.46), (6.0, 0.56)):
        l_lev = l_lev + F.smooth_l1_loss(err_p + tk * dv_vec, torch.zeros_like(err_p), beta=bk) / 6.0
    v_e = (b_clean['H5'][m, 0, :, 2] > 0.5).float()
    de_xy = F.smooth_l1_loss(out['H5_hat'][m, 0, :, :2], b_clean['H5'][m, 0, :, :2].float(), beta=0.15, reduction='none').sum(-1)
    l_ego_h = (de_xy * v_e).sum() / v_e.sum().clamp(min=1.0)
    de_hd = ((out['H5_hat'][m, 0, :, 3:5] - b_clean['H5'][m, 0, :, 3:5].float()).pow(2).sum(-1) * v_e).sum() / v_e.sum().clamp(min=1.0)
    v_nb = (b_clean['H5'][m, 1:, :, 2] > 0.5).float()
    dnb_xy = F.smooth_l1_loss(out['H5_hat'][m, 1:, :, :2], b_clean['H5'][m, 1:, :, :2].float(), beta=0.18, reduction='none').sum(-1)
    l_nbr_h = (dnb_xy * v_nb).sum() / v_nb.sum().clamp(min=1.0)
    dnb_hd = ((out['H5_hat'][m, 1:, :, 3:5] - b_clean['H5'][m, 1:, :, 3:5].float()).pow(2).sum(-1) * v_nb).sum() / v_nb.sum().clamp(min=1.0)
    om = b_clean['OM'][m].float()
    if bool(om.any()):
        do_xy = F.smooth_l1_loss(out['O_hat'][m, :, :2], b_clean['O'][m, :, :2].float(), beta=0.18, reduction='none').sum(-1)
        l_obs = (do_xy * om).sum() / om.sum().clamp(min=1.0)
    else:
        l_obs = torch.zeros((), device=dev)
    es = (err_p.detach() * h0).sum(-1)
    ed = (err_p.detach() * n0).sum(-1)
    ev = (st_hat[:, 0] - st_gt[:, 0]).detach()
    ss = out['sig_s'][m].clamp(min=0.08)
    sd = out['sig_d'][m].clamp(min=0.05)
    sv = out['sig_v'][m].clamp(min=0.08)
    rho = out['rho_sv'][m].clamp(-0.85, 0.85)
    omr2 = (1.0 - rho * rho).clamp(min=0.15)
    zs, zv = (es / ss, ev / sv)
    nll_sv = 0.5 * ((zs * zs - 2.0 * rho * zs * zv + zv * zv) / omr2 + 2.0 * (ss.log() + sv.log()) + omr2.log())
    nll_d = 0.5 * ((ed / sd) ** 2 + 2.0 * sd.log())
    l_nll = (nll_sv + nll_d).clamp(-5.0, 20.0).mean()
    tot = 2.6 * l_loc + 1.2 * l_loc_l2 + 1.6 * l_v0 + 0.45 * l_a0 + 0.35 * l_yr + 1.8 * l_lev + 1.2 * l_ego_h + 0.3 * de_hd + 1.1 * l_nbr_h + 0.25 * dnb_hd + 0.45 * l_obs + 0.18 * l_nll
    parts = {'tot': float(tot.item()), 'loc': float(l_loc_l2.item()), 'v0': float((st_hat[:, 0] - st_gt[:, 0]).abs().mean().item()), 'ego_h': float(l_ego_h.item()), 'nbr_h': float(l_nbr_h.item()), 'obs': float(l_obs.item()), 'nll': float(l_nll.item())}
    return (tot, parts)
