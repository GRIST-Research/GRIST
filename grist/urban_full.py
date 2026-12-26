"""Full urban system: frozen backbone, frozen denoiser and gated adapters.

Extracted from the evaluated source. Comments and docstrings were removed and some class and
function names changed; parameter names are unchanged. See PROVENANCE.md.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import urban_backbone as ub


HIST, FUT, DT = (ub.HIST, ub.FUT, ub.DT)


class EgoCorrectionHead(nn.Module):

    def __init__(self, D=192, heads=4, drop=0.14):
        super().__init__()
        self.D = D
        self.q_in = nn.Sequential(nn.LayerNorm(D + 72), nn.Linear(D + 72, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, D))
        self.ln_in = nn.Sequential(nn.Linear(50, D), nn.SiLU(), nn.Linear(D, D))
        self.nb_in = nn.Sequential(nn.Linear(25, D), nn.SiLU(), nn.Linear(D, D))
        self.pr_in = nn.Sequential(nn.LayerNorm(D + 25), nn.Linear(D + 25, D), nn.SiLU(), nn.Linear(D, D))
        self.norm_q = nn.LayerNorm(D)
        self.norm_kv = nn.LayerNorm(D)
        self.cross = nn.MultiheadAttention(D, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D * 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(D * 2, D))
        self.out_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 4))
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(self, x_ego, H_use, st_use, Ln_use, LF, LM, P_all_cat, Q_all_cat, z_all_cat, Y5_fin, h_tgt, fisher8, map_lm6, noise_lvl, gate_noise, post4):
        B, A, T, _ = H_use.shape
        dev = H_use.device
        dt = self.q_in[1].weight.dtype
        gn = gate_noise.float()
        if not bool((gn > 0.0001).any()):
            z2 = torch.zeros((B, 2), device=dev, dtype=torch.float32)
            return (z2, z2, z2, z2)
        n_tgt = torch.stack([-h_tgt[:, 1], h_tgt[:, 0]], dim=-1)
        h0_xy = H_use[:, 0, :, :2].float()
        h0_s = (h0_xy * h_tgt[:, None, :]).sum(-1, keepdim=True) / 10.0
        h0_d = (h0_xy * n_tgt[:, None, :]).sum(-1, keepdim=True) / 10.0
        h0_v = H_use[:, 0, :, 2:3].float()
        h0_hs = (H_use[:, 0, :, 3:5].float() * h_tgt[:, None, :]).sum(-1, keepdim=True)
        h0_hd = (H_use[:, 0, :, 3:5].float() * n_tgt[:, None, :]).sum(-1, keepdim=True)
        e_hist = torch.cat([h0_s, h0_d, h0_v, h0_hs, h0_hd], dim=-1).flatten(1)
        y0_s = (Y5_fin[:, 0].float() * h_tgt[:, None, :]).sum(-1) / 20.0
        y0_d = (Y5_fin[:, 0].float() * n_tgt[:, None, :]).sum(-1) / 10.0
        q_raw = torch.cat([x_ego.float(), e_hist, st_use.float() / torch.tensor([10.0, 5.0, 0.3], device=dev), fisher8.float(), map_lm6.float(), noise_lvl[:, None].float(), gn[:, None], post4.float(), y0_s, y0_d], dim=-1).to(dt)
        q = self.q_in(q_raw).unsqueeze(1)
        K_l = min(16, Ln_use.shape[1])
        d_l = torch.where(LM, (Ln_use[:, :, 4, :2].float().pow(2).sum(-1) + 0.0001).sqrt(), torch.full_like(LM, 1000000.0, dtype=torch.float32))
        _, il = d_l.topk(K_l, dim=1, largest=False)
        ln_k = Ln_use.gather(1, il[:, :, None, None].expand(B, K_l, 10, 4)).float()
        lf_k = LF.gather(1, il[:, :, None].expand(B, K_l, LF.shape[-1])).float()
        lm_k = LM.gather(1, il)
        ln_p_s = (ln_k[..., :2] * h_tgt[:, None, None, :]).sum(-1) / 20.0
        ln_p_d = (ln_k[..., :2] * n_tgt[:, None, None, :]).sum(-1) / 20.0
        ln_h_s = (ln_k[..., 2:4] * h_tgt[:, None, None, :]).sum(-1)
        ln_h_d = (ln_k[..., 2:4] * n_tgt[:, None, None, :]).sum(-1)
        ln_flat = torch.cat([ln_p_s, ln_p_d, ln_h_s, ln_h_d, lf_k[:, :, :10]], dim=-1).to(dt)
        k_ln = self.ln_in(ln_flat)
        K_n = min(12, A - 1)
        nb_p = H_use[:, 1:, -1, :2].float()
        nb_d = (nb_p.pow(2).sum(-1) + 0.0001).sqrt()
        d_n = torch.where(H_use[:, 1:, -1, 2] > 0.5, nb_d, torch.full_like(nb_d, 1000000.0))
        _, inb = d_n.topk(K_n, dim=1, largest=False)
        hn_k = H_use[:, 1:].gather(1, inb[:, :, None, None].expand(B, K_n, T, 5)).float()
        nm_k = hn_k[:, :, -1, 2] > 0.5
        hn_s = (hn_k[..., :2] * h_tgt[:, None, None, :]).sum(-1, keepdim=True) / 20.0
        hn_d = (hn_k[..., :2] * n_tgt[:, None, None, :]).sum(-1, keepdim=True) / 20.0
        hn_hs = (hn_k[..., 3:5] * h_tgt[:, None, None, :]).sum(-1, keepdim=True)
        hn_hd = (hn_k[..., 3:5] * n_tgt[:, None, None, :]).sum(-1, keepdim=True)
        nb_flat = torch.cat([hn_s, hn_d, hn_k[..., 2:3], hn_hs, hn_hd], dim=-1).reshape(B, K_n, 25).to(dt)
        k_nb = self.nb_in(nb_flat)
        K_p = min(16, P_all_cat.shape[1])
        p_all = F.softmax(z_all_cat.float(), dim=-1)
        _, ip = p_all.topk(K_p, dim=1, largest=True)
        pk = P_all_cat.gather(1, ip[:, :, None, None].expand(B, K_p, FUT, 2)).float()
        qk = Q_all_cat.gather(1, ip[:, :, None].expand(B, K_p, self.D)).float()
        wk = p_all.gather(1, ip).unsqueeze(-1)
        pk_s = (pk * h_tgt[:, None, None, :]).sum(-1) / 20.0
        pk_d = (pk * n_tgt[:, None, None, :]).sum(-1) / 10.0
        k_pr = self.pr_in(torch.cat([qk, pk_s, pk_d, wk], dim=-1).to(dt))
        pm_k = torch.ones((B, K_p), dtype=torch.bool, device=dev)
        kv = torch.cat([k_ln, k_nb, k_pr], dim=1)
        kv_valid = torch.cat([lm_k, nm_k, pm_k], dim=1)
        h_att, _ = self.cross(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), key_padding_mask=~kv_valid, need_weights=False)
        h = (q + h_att).squeeze(1)
        h = h + self.ff(h)
        out = self.out_head(h).float()
        ds = gn * torch.tanh(out[:, 0] / 1.5) * 1.5
        dd = gn * torch.tanh(out[:, 1] / 1.0) * 1.0
        dvs = gn * torch.tanh(out[:, 2] / 2.5) * 2.5
        dvd = gn * torch.tanh(out[:, 3] / 1.0) * 1.0
        dp_world = ds[:, None] * h_tgt + dd[:, None] * n_tgt
        dv_world = dvs[:, None] * h_tgt + dvd[:, None] * n_tgt
        dp_fr = torch.stack([ds, dd], dim=-1)
        dv_fr = torch.stack([dvs, dvd], dim=-1)
        return (dp_world, dv_world, dp_fr, dv_fr)


class ModeCorrectionHead(nn.Module):

    def __init__(self, D=192, heads=8, drop=0.14):
        super().__init__()
        self.D = D
        self.slot_emb = nn.Embedding(5, D)
        self.traj_in = nn.Sequential(nn.Linear(FUT * 2 + 20, D), nn.SiLU(), nn.Linear(D, D))
        self.atom_enc = nn.Sequential(nn.LayerNorm(D + FUT * 2 + 3), nn.Linear(D + FUT * 2 + 3, D), nn.SiLU(), nn.Linear(D, D))
        self.atom_q_norm = nn.LayerNorm(D)
        self.atom_kv_norm = nn.LayerNorm(D)
        self.cross_atoms = nn.MultiheadAttention(D, min(heads, 4), dropout=drop, batch_first=True)
        self.cross_scene_mid = ub.RelValueCrossBlock(D, heads, c_rel=9, drop=drop, drop_path=0.0)
        self.cross_scene_end = ub.RelValueCrossBlock(D, heads, c_rel=9, drop=drop, drop_path=0.0)
        self.pair5_mlp1 = nn.Sequential(nn.Linear(4, D // 2), nn.SiLU(), nn.Linear(D // 2, min(heads, 4)))
        self.self_modes1 = ub.GeoTransformerBlock(D, min(heads, 4), drop=drop, drop_path=0.0)
        self.pair5_mlp2 = nn.Sequential(nn.Linear(4, D // 2), nn.SiLU(), nn.Linear(D // 2, min(heads, 4)))
        self.self_modes2 = ub.GeoTransformerBlock(D, min(heads, 4), drop=drop, drop_path=0.0)
        for _blk in (self.self_modes1, self.self_modes2):
            if hasattr(_blk, 'nm'):
                for _p in _blk.nm.parameters():
                    _p.requires_grad_(False)
        self.anc0_kin = nn.Sequential(nn.LayerNorm(D + 20), nn.Linear(D + 20, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, 5))
        nn.init.zeros_(self.anc0_kin[-1].weight)
        nn.init.zeros_(self.anc0_kin[-1].bias)
        self.anc0_curve = nn.Sequential(nn.LayerNorm(D + 20), nn.Linear(D + 20, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, FUT * 2))
        nn.init.zeros_(self.anc0_curve[-1].weight)
        nn.init.zeros_(self.anc0_curve[-1].bias)
        self.sec4_kin = nn.Sequential(nn.LayerNorm(D * 2 + 22), nn.Linear(D * 2 + 22, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, 5))
        nn.init.zeros_(self.sec4_kin[-1].weight)
        nn.init.zeros_(self.sec4_kin[-1].bias)
        self.sec4_curve = nn.Sequential(nn.LayerNorm(D * 2 + 22), nn.Linear(D * 2 + 22, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, FUT * 2))
        nn.init.zeros_(self.sec4_curve[-1].weight)
        nn.init.zeros_(self.sec4_curve[-1].bias)
        self.dq_proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        nn.init.zeros_(self.dq_proj[-1].weight)
        nn.init.zeros_(self.dq_proj[-1].bias)
        self.logit_res = nn.Sequential(nn.LayerNorm(D + 18), nn.Linear(D + 18, D // 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(D // 2, 1))
        nn.init.zeros_(self.logit_res[-1].weight)
        nn.init.zeros_(self.logit_res[-1].bias)

    def forward(self, Y5_fin, Q5_fin, P_all_cat, Q_all_cat, z_all_cat, x_tok, p_tok, h_tok, valid_tok, h_tgt, noise_lvl, gate_noise, fisher8, dp_fr, dv_fr, post4, pair9_fn):
        B = Y5_fin.shape[0]
        dev = Y5_fin.device
        dt = Q5_fin.dtype
        gn = gate_noise.float()
        if not bool((gn > 0.0001).any()):
            return (Y5_fin, Q5_fin, torch.zeros((B, 5), device=dev, dtype=torch.float32))
        n_tgt = torch.stack([-h_tgt[:, 1], h_tgt[:, 0]], dim=-1)
        Y_lon = (Y5_fin.float() * h_tgt[:, None, None, :]).sum(-1) / 18.0
        Y_lat = (Y5_fin.float() * n_tgt[:, None, None, :]).sum(-1) / 10.0
        ctx18 = torch.cat([noise_lvl[:, None], gn[:, None], fisher8, dp_fr / 1.5, dv_fr / 2.5, post4], dim=-1)
        d_to0 = (Y5_fin.float() - Y5_fin[:, 0:1].float()).norm(dim=-1)
        rel_stat2 = torch.stack([d_to0.mean(-1) / 10.0, d_to0[..., -1] / 20.0], dim=-1)
        t_feat = torch.cat([Y_lon, Y_lat, ctx18[:, None, :].expand(B, 5, 18), rel_stat2], dim=-1).to(dt)
        q = Q5_fin + self.slot_emb(torch.arange(5, device=dev))[None, :, :] + self.traj_in(t_feat)
        P_lon = (P_all_cat.float() * h_tgt[:, None, None, :]).sum(-1) / 18.0
        P_lat = (P_all_cat.float() * n_tgt[:, None, None, :]).sum(-1) / 10.0
        p_all = F.softmax(z_all_cat.float(), dim=-1)
        d_a0 = (P_all_cat.float() - Y5_fin[:, 0:1].float()).norm(dim=-1)
        atom_in = torch.cat([Q_all_cat.float(), P_lon, P_lat, p_all.unsqueeze(-1), d_a0.mean(-1, keepdim=True) / 10.0, d_a0[..., -1:] / 20.0], dim=-1).to(dt)
        kv_at = self.atom_enc(atom_in)
        qa, _ = self.cross_atoms(self.atom_q_norm(q), self.atom_kv_norm(kv_at), self.atom_kv_norm(kv_at), need_weights=False)
        q = q + qa
        p_mid = Y5_fin[:, :, 4, :].float()
        d_mid = p_mid - Y5_fin[:, :, 2, :].float()
        dm_n = d_mid.norm(dim=-1, keepdim=True)
        h_mid = torch.where(dm_n > 0.2, d_mid / dm_n.clamp(min=1e-06), h_tgt[:, None, :].expand(B, 5, 2))
        rel9_mid = pair9_fn(p_mid, h_mid, p_tok, h_tok).to(dt)
        q = self.cross_scene_mid(q, x_tok, rel9_mid, valid_tok)
        p_end = Y5_fin[:, :, -1, :].float()
        d_end = p_end - Y5_fin[:, :, 9, :].float()
        de_n = d_end.norm(dim=-1, keepdim=True)
        h_end = torch.where(de_n > 0.2, d_end / de_n.clamp(min=1e-06), h_tgt[:, None, :].expand(B, 5, 2))
        rel9_end = pair9_fn(p_end, h_end, p_tok, h_tok).to(dt)
        q = self.cross_scene_end(q, x_tok, rel9_end, valid_tok)
        p_diff = (Y5_fin[:, :, None, :, :].float() - Y5_fin[:, None, :, :, :].float()).norm(dim=-1)
        pair4 = torch.cat([p_diff.mean(-1, keepdim=True) / 10.0, p_diff[..., 2:3] / 8.0, p_diff[..., 5:6] / 12.0, p_diff[..., -1:] / 20.0], dim=-1).to(dt)
        m5 = torch.ones((B, 5), dtype=torch.bool, device=dev)
        sb1 = self.pair5_mlp1(pair4).permute(0, 3, 1, 2)
        q = self.self_modes1(q, q, sb1, m5, same_kv=True)
        sb2 = self.pair5_mlp2(pair4).permute(0, 3, 1, 2)
        q = self.self_modes2(q, q, sb2, m5, same_kv=True)
        tt = (torch.arange(1, FUT + 1, device=dev, dtype=torch.float32) * DT).view(1, 1, FUT)
        t_eff = tt / (1.0 + 0.06 * tt)
        c0_in = torch.cat([q[:, 0], ctx18.to(dt), rel_stat2[:, 0].to(dt)], dim=-1)
        k0 = self.anc0_kin(c0_in).float()
        s0_kin = torch.tanh(k0[:, 0:1] / 1.5) * 1.5 + torch.tanh(k0[:, 2:3] / 2.2) * 2.2 * t_eff[:, 0] + 0.5 * (torch.tanh(k0[:, 4:5] / 0.8) * 0.8) * t_eff[:, 0] ** 2 * 0.35
        d0_kin = torch.tanh(k0[:, 1:2] / 1.0) * 1.0 + torch.tanh(k0[:, 3:4] / 0.8) * 0.8 * t_eff[:, 0]
        dy0_fr = torch.tanh(self.anc0_curve(c0_in).float().view(B, FUT, 2) / 2.8) * 2.8
        dy0 = gn[:, None, None] * ((s0_kin + dy0_fr[..., 0])[..., None] * h_tgt[:, None, :] + (d0_kin + dy0_fr[..., 1])[..., None] * n_tgt[:, None, :])
        q0_exp = q[:, 0:1].expand(B, 4, -1)
        c4_in = torch.cat([q[:, 1:], q0_exp, ctx18[:, None, :].expand(B, 4, 18).to(dt), rel_stat2[:, 1:].to(dt), torch.arange(1, 5, device=dev, dtype=dt).view(1, 4, 1).expand(B, 4, 1) / 4.0, (Y_lon[:, 1:, -1:] - Y_lon[:, 0:1, -1:]).to(dt)], dim=-1)
        kin5 = self.sec4_kin(c4_in).float()
        dp_lon = torch.tanh(kin5[..., 0] / 2.0) * 2.0
        dp_lat = torch.tanh(kin5[..., 1] / 1.2) * 1.2
        dv_lon = torch.tanh(kin5[..., 2] / 2.6) * 2.6
        dv_lat = torch.tanh(kin5[..., 3] / 1.0) * 1.0
        da_lon = torch.tanh(kin5[..., 4] / 0.9) * 0.9
        s_kin = dp_lon[..., None] + dv_lon[..., None] * t_eff + 0.5 * da_lon[..., None] * t_eff ** 2 * 0.35
        d_kin = dp_lat[..., None] + dv_lat[..., None] * t_eff
        dy4_fr = torch.tanh(self.sec4_curve(c4_in).float().view(B, 4, FUT, 2) / 2.4) * 2.4
        dy4 = gn[:, None, None, None] * ((s_kin + dy4_fr[..., 0])[..., None] * h_tgt[:, None, None, :] + (d_kin + dy4_fr[..., 1])[..., None] * n_tgt[:, None, None, :])
        dY5 = torch.cat([dy0.unsqueeze(1), dy4], dim=1)
        Y5_new = Y5_fin + dY5
        Q5_new = Q5_fin + gn.to(dt)[:, None, None] * self.dq_proj(q - Q5_fin)
        dz_in = torch.cat([q, ctx18[:, None, :].expand(B, 5, 18).to(dt)], dim=-1)
        dz_v62 = gn[:, None] * self.logit_res(dz_in).float().squeeze(-1)
        return (Y5_new, Q5_new, dz_v62)


class FullUrbanSystem(nn.Module):

    def __init__(self, denoiser_v62, pred_v60, D=192, heads=8, drop=0.14):
        super().__init__()
        self.D = D
        self.denoiser_v62 = denoiser_v62
        self.pred_v60 = pred_v60
        self.perms5 = pred_v60.perms5
        for p in self.denoiser_v62.parameters():
            p.requires_grad_(False)
        for p in self.pred_v60.parameters():
            p.requires_grad_(False)
        self.denoiser_v62.eval()
        self.pred_v60.eval()
        self.frenet5_ref_v62 = copy.deepcopy(pred_v60.frenet5_ref)
        self.map_bary_head_v62 = copy.deepcopy(pred_v60.map_bary_head)
        self.boltz_adapter_v62 = copy.deepcopy(pred_v60.boltz_adapter)
        for m in (self.frenet5_ref_v62, self.map_bary_head_v62, self.boltz_adapter_v62):
            for p in m.parameters():
                p.requires_grad_(True)
        if hasattr(self.map_bary_head_v62, 'rb_pv_logit'):
            self.map_bary_head_v62.rb_pv_logit.requires_grad_(False)
        self.log_s2_cone_scale = nn.Parameter(torch.tensor(-0.35))
        self.mix_s2_raw = nn.Parameter(torch.tensor(0.0))
        self.post_loc_v62 = EgoCorrectionHead(D=D, heads=4, drop=drop)
        self.cover_v62 = ModeCorrectionHead(D=D, heads=heads, drop=drop)

    def align_5modes_exact(self, Y_ref, Y_tgt, Q_tgt):
        return self.pred_v60.align_5modes_exact(Y_ref, Y_tgt, Q_tgt)

    def set_phase2_train_mode(self):
        self.eval()
        self.denoiser_v62.eval()
        self.pred_v60.eval()
        self.frenet5_ref_v62.train()
        self.map_bary_head_v62.train()
        self.boltz_adapter_v62.train()
        self.post_loc_v62.train()
        self.cover_v62.train()

    def param_groups(self, lr, wd):
        slow_mods = (self.frenet5_ref_v62, self.map_bary_head_v62, self.boltz_adapter_v62)
        slow_p = [p for m in slow_mods for p in m.parameters() if p.requires_grad]
        fast_p = [self.log_s2_cone_scale, self.mix_s2_raw] + [p for m in (self.post_loc_v62, self.cover_v62) for p in m.parameters() if p.requires_grad]
        return ([{'params': slow_p, 'lr': lr * 0.35, 'weight_decay': wd}, {'params': fast_p, 'lr': lr, 'weight_decay': wd}], slow_p + fast_p)

    @torch.no_grad()
    def _clean_neighbor_vel(self, H_use, AS):
        dn0 = self.pred_v60.denoiser
        o_tau, o_tls, o_tl3 = (dn0.tau, dn0.tau_ls, dn0.tau_lin3)
        dn0.tau = 1000000000.0
        dn0.tau_ls = 1000000000.0
        dn0.tau_lin3 = 1000000000.0
        try:
            _, _, v_ag_clean, _, _ = dn0(H_use, AS)
        finally:
            dn0.tau = o_tau
            dn0.tau_ls = o_tls
            dn0.tau_lin3 = o_tl3
        return v_ag_clean

    def forward_full(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None):
        B, A = H5.shape[:2]
        KO, KL = (O.shape[1], Ln.shape[1])
        has_me = ME is not None and ME.shape[1] > 0
        v60 = self.pred_v60
        with torch.no_grad():
            dn = self.denoiser_v62(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
            is_n = dn['is_noisy']
            if not bool(is_n.any()):
                return v60.forward_full(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
            H_use = dn['H5_hat']
            st_use = dn['state_hat']
            O_use = dn['O_hat']
            Ln_use = dn['Ln_hat']
            ME_use = dn['ME_hat']
            total_shift_base = dn['loc_hat']
            v_ag_use = self._clean_neighbor_vel(H_use, AS)
            h_ego0 = ub.unit_heading(H_use[:, 0, -1, 3:5].float())
            v_ag_use = v_ag_use.clone()
            v_ag_use[:, 0, :] = st_use[:, 0:1].float() * h_ego0
            s2_enc = dn['s2_hat'].float()
            noise_lvl_enc = torch.log1p(s2_enc / 0.05)
            gate_noise = dn['gate_noise'].float()
            fisher8 = self.denoiser_v62.denoiser.last_fisher8.float()
            sig_s = dn['sig_s'].float()
            sig_d = dn['sig_d'].float()
            sig_v = dn['sig_v'].float().clamp(min=0.08)
            rho_sv = dn['rho_sv'].float()
            post4 = torch.stack([sig_s, sig_d, sig_v / 2.0, rho_sv], dim=-1)
            valid_ag = H_use[:, :, -1, 2] > 0.5
            valid_ag[:, 0] = True
            x_ag, p_ag, h_ag = v60.agent_enc(H_use, AS, st_use, v_ag_use, noise_lvl_enc)
            LF_ext = torch.cat([LF, LX], dim=-1) if LX is not None else torch.cat([LF, torch.zeros((B, KL, 2), device=H5.device, dtype=LF.dtype)], dim=-1)
            x_ln, p_ln, h_ln = v60.lane_enc(Ln_use, LF_ext)
            dt = x_ag.dtype
            ocl = F.one_hot((OC - 10).clamp(min=0, max=ub.N_OCLS - 1).long(), ub.N_OCLS).to(dt) * (OC[..., None] >= 0).to(dt)
            p_ob = O_use[..., :2].float()
            h_ob = ub.unit_heading(O_use[..., 2:4])
            nl_ob = noise_lvl_enc[:, None, None].to(dt).expand(B, KO, 1)
            x_ob = v60.obs_enc(torch.cat([(O_use[..., :2] / 20.0).to(dt), O_use[..., 2:4].to(dt), (O_use[..., 4:6] / 5.0).to(dt), nl_ob, ocl], dim=-1))
            ag_type = torch.cat([v60.tok_type.weight[0:1], v60.tok_type.weight[1:2].expand(A - 1, -1)], dim=0).unsqueeze(0)
            x_ag = x_ag + ag_type
            x_ob = x_ob + v60.tok_type.weight[2].view(1, 1, self.D)
            x_ln = x_ln + v60.tok_type.weight[3].view(1, 1, self.D)
            if has_me:
                x_me, p_me, h_me = v60.me_enc(ME_use, MEF)
                x_me = x_me + v60.tok_type.weight[4].view(1, 1, self.D)
                x_tok = torch.cat([x_ag, x_ob, x_ln, x_me], dim=1)
                p_tok = torch.cat([p_ag, p_ob, p_ln, p_me], dim=1)
                h_tok = torch.cat([h_ag, h_ob, h_ln, h_me], dim=1)
                valid_tok = torch.cat([valid_ag, OM, LM, MEM], dim=1)
            else:
                x_tok = torch.cat([x_ag, x_ob, x_ln], dim=1)
                p_tok = torch.cat([p_ag, p_ob, p_ln], dim=1)
                h_tok = torch.cat([h_ag, h_ob, h_ln], dim=1)
                valid_tok = torch.cat([valid_ag, OM, LM], dim=1)
            KME = ME.shape[1] if has_me else 0
            rel9 = v60._pair_geom9(p_tok, h_tok, p_tok, h_tok).to(dt)
            bias = v60.pair_mlp(rel9).permute(0, 3, 1, 2)
            b_ag = bias[:, :, :A, :A].float().masked_fill(~valid_ag[:, None, None, :], -10000.0)
            P_ag = F.softmax(b_ag / 2.0, dim=-1) * valid_ag[:, None, :, None].float()
            M_infd = torch.matmul(P_ag, P_ag.transpose(-1, -2))
            M_infg = torch.matmul(P_ag.transpose(-1, -2), P_ag)
            mr_in = torch.cat([P_ag, M_infd, M_infg], dim=1).permute(0, 2, 3, 1).to(dt)
            mr_bias = v60.multirel_mlp(mr_in).permute(0, 3, 1, 2)
            bias = bias + F.pad(mr_bias, (0, KO + KL + KME, 0, KO + KL + KME))
            eb = v60.etype_emb(v60._edge_types(LE)).permute(0, 3, 1, 2).to(dt)
            bias = bias + F.pad(eb, (A + KO, KME, A + KO, KME))
            for blk in v60.enc:
                x_tok = blk(x_tok, x_tok, bias, valid_tok, same_kv=True)
            x_tok = x_tok + gate_noise[:, None, None].to(x_tok.dtype) * v60.tok_adapter(x_tok, bias, valid_tok)
            tt = (torch.arange(1, FUT + 1, device=H5.device, dtype=torch.float32) * DT).view(1, 1, FUT, 1)
            nbr_cv = p_ag.unsqueeze(2) + v_ag_use.unsqueeze(2) * tt
            nbr_loc = v60.nbr_fut_head(x_tok[:, :A]).float().view(B, A, FUT, 2)
            ca, sa = (h_ag[..., 0:1].unsqueeze(2), h_ag[..., 1:2].unsqueeze(2))
            nbr_rot = torch.cat([nbr_loc[..., 0:1] * ca - nbr_loc[..., 1:2] * sa, nbr_loc[..., 0:1] * sa + nbr_loc[..., 1:2] * ca], dim=-1)
            nbr_fut_scene = nbr_cv + nbr_rot
            h_tgt = h_ag[:, 0, :]
            map_lm6_cur = ub.extract_static_map_landmarks6(ME_use, MEF, MEM, LX, LM, h_tgt)
            v0_post = st_use[:, 0].float()
            a0_post = st_use[:, 1].float()
            st_post = st_use.float()
            H_use_post = H_use
            p_tgt_ctx = torch.zeros((B, 2), dtype=torch.float32, device=H5.device)
            v0_vec = v0_post.unsqueeze(-1) * h_tgt
            a0_vec = a0_post.unsqueeze(-1) * h_tgt
            t_acc = 0.5 * tt.clamp(max=2.5) ** 2
            cv_scene = v0_vec[:, None, None, :] * tt + 0.25 * a0_vec[:, None, None, :] * t_acc
            s1_rel9_base = v60._pair_geom9(p_tgt_ctx[:, None, :].expand(B, v60.M_sub, 2), h_tgt[:, None, :].expand(B, v60.M_sub, 2), p_tok, h_tok).to(dt)
            z_zero = torch.zeros((B, v60.h, v60.M_sub, v60.M_sub), device=H5.device, dtype=dt)
            m_sub_mask = torch.ones((B, v60.M_sub), dtype=torch.bool, device=H5.device)
            prim5_list, q5_list, all_props_list, all_q_list = ([], [], [], [])
            for b_idx, br in enumerate(v60.branches):
                q = br.prop_q.unsqueeze(0).expand(B, -1, -1) + x_tok[:, :1, :]
                q = br.s1_cross(q, x_tok, s1_rel9_base, valid_tok)
                q = br.s1_self(q, q, z_zero, m_sub_mask, same_kv=True)
                P_cur = cv_scene + br.s1_traj(q).float().view(B, v60.M_sub, FUT, 2)
                for r_idx in range(v60.L_ref):
                    vel_p = (P_cur[:, :, 1:, :] - P_cur[:, :, :-1, :]) / DT
                    wp_feat = torch.cat([P_cur.flatten(2) / 20.0, vel_p[:, :, 0, :] / 10.0, vel_p[:, :, 5, :] / 10.0, vel_p[:, :, -1, :] / 10.0], dim=-1).to(dt)
                    q = q + br.ref_wp_emb(wp_feat)
                    rel14 = v60._waypoint_rel_geom14(P_cur, h_tgt, p_tok, h_tok, nbr_fut_scene, Ln_use, O_use, ME=ME_use)
                    q = br.ref_cross[r_idx](q, x_tok, rel14, valid_tok)
                    p_diff = (P_cur[:, :, None, :, :] - P_cur[:, None, :, :, :]).norm(dim=-1)
                    sb = br.ref_self_pair[r_idx](torch.cat([p_diff.mean(-1, keepdim=True) / 10.0, p_diff[..., 5:6] / 12.0, p_diff[..., -1:] / 20.0], dim=-1).to(dt)).permute(0, 3, 1, 2)
                    q = br.ref_self[r_idx](q, q, sb, m_sub_mask, same_kv=True)
                    P_cur = P_cur + br.ref_dtraj[r_idx](q).float().view(B, v60.M_sub, FUT, 2)
                all_props_list.append(P_cur)
                all_q_list.append(q)
                P5_b, Q5_b = (P_cur[:, :5], q[:, :5])
                if b_idx == 0:
                    prim5_list.append(P5_b)
                    q5_list.append(Q5_b)
                else:
                    P5_al, Q5_al = v60.align_5modes_exact(prim5_list[0].detach(), P5_b, Q5_b)
                    prim5_list.append(P5_al)
                    q5_list.append(Q5_al)
            Y5_ens = torch.stack(prim5_list, dim=0).mean(dim=0)
            Q5_ens = torch.stack(q5_list, dim=0).mean(dim=0)
            P_all_cat = torch.cat(all_props_list, dim=1)
            Q_all_cat = torch.cat(all_q_list, dim=1)
            z_all_cat = v60.all_logit(Q_all_cat).float().squeeze(-1)
            z_prior = v60.boltz_head(Q5_ens, Y5_ens.detach(), h_tgt, x_tok, p_tok, h_tok, valid_tok, v60._pair_geom9)
            ord0 = z_prior.argsort(dim=1, descending=True)
            Y5_base = Y5_ens.gather(1, ord0[:, :, None, None].expand(B, 5, FUT, 2))
            Q5_base = Q5_ens.gather(1, ord0[:, :, None].expand(B, 5, self.D))
            p_base = F.softmax(z_prior.gather(1, ord0), dim=-1)
            oc_clean = None
            if not bool(is_n.all()):
                oc_clean = v60.forward_full(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
        s2_post = sig_s.pow(2) + sig_d.pow(2)
        s2_cone = (torch.exp(self.log_s2_cone_scale).clamp(0.25, 4.0) * s2_post + torch.sigmoid(self.mix_s2_raw) * s2_enc).clamp(min=0.0001) * is_n.float()
        nl_cone = torch.log1p(s2_cone / 0.05)
        dY5, dQ5 = self.frenet5_ref_v62(Y5_base, Q5_base, p_base.detach(), x_tok[:, 0], h_tgt, Ln_use.detach(), LM, nbr_fut_scene.detach(), valid_ag, nl_cone, gate_noise, P_all_cat=P_all_cat, z_all_cat=z_all_cat, Q_all_cat=Q_all_cat, fisher8=fisher8, sigma_v=sig_v)
        Y5_mid = Y5_base + dY5
        Q5_mid = Q5_base + dQ5.to(Q5_base.dtype)
        Y5_fin, Q5_fin, _, _ = self.map_bary_head_v62(Y5_mid, Q5_mid, x_tok[:, 0], h_tgt, Ln, LF, LM, total_shift_base, nl_cone, gate_noise)
        dz_boltz_base = gate_noise[:, None] * self.boltz_adapter_v62(Q5_fin, Y5_fin.detach(), nl_cone, gate_noise)
        dp_v62, dv_v62, dp_fr, dv_fr = self.post_loc_v62(x_tok[:, 0], H_use_post, st_post, Ln_use, LF, LM, P_all_cat, Q_all_cat, z_all_cat, Y5_fin, h_tgt, fisher8, map_lm6_cur, nl_cone, gate_noise, post4)
        total_shift = total_shift_base + dp_v62
        v0_used = (v0_post + dv_fr[:, 0]).clamp(min=0.0)
        Y5_new, Q5_new, dz_v62 = self.cover_v62(Y5_fin, Q5_fin, P_all_cat, Q_all_cat, z_all_cat, x_tok, p_tok, h_tok, valid_tok, h_tgt, nl_cone, gate_noise, fisher8, dp_fr, dv_fr, post4, v60._pair_geom9)
        z_prim = v60.boltz_head(Q5_new, Y5_new.detach(), h_tgt, x_tok, p_tok, h_tok, valid_tok, v60._pair_geom9) + dz_boltz_base + dz_v62
        logp5 = F.log_softmax(z_prim, dim=-1)
        order = logp5.argsort(dim=1, descending=True)
        Y5_ord = Y5_new.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
        logits5 = logp5.gather(1, order)
        pi_all = F.softmax(z_all_cat, dim=-1)
        d5_all = (Y5_ord[:, :, None, :, :] - P_all_cat[:, None, :, :, :]).norm(dim=-1)
        mbr_r5 = ((d5_all.mean(-1) + 0.24 * d5_all[..., -1]) * pi_all[:, None, :]).sum(dim=-1)
        Y5_out = Y5_ord + total_shift[:, None, None, :]
        P_all_out = P_all_cat + total_shift[:, None, None, :]
        Y5_unsorted_out = Y5_new + total_shift[:, None, None, :]
        if oc_clean is not None:
            Y5_out = torch.where(is_n[:, None, None, None], Y5_out, oc_clean['pred'].float())
            logits5 = torch.where(is_n[:, None], logits5, oc_clean['logit'].float())
            mbr_r5 = torch.where(is_n[:, None], mbr_r5, oc_clean['mbr_r5'].float())
            P_all_out = torch.where(is_n[:, None, None, None], P_all_out, oc_clean['P_all'].float())
            z_all_cat = torch.where(is_n[:, None], z_all_cat, oc_clean['z_all'].float())
            Y5_unsorted_out = torch.where(is_n[:, None, None, None], Y5_unsorted_out, oc_clean['pred'].float())
            z_prim = torch.where(is_n[:, None], z_prim, oc_clean['logit'].float())
            total_shift = torch.where(is_n[:, None], total_shift, torch.zeros_like(total_shift))
        return {'pred': Y5_out, 'logit': logits5, 'mbr_r5': mbr_r5, 'Y5_unsorted': Y5_unsorted_out, 'z_prim_unsorted': z_prim, 'P_all': P_all_out, 'z_all': z_all_cat, 'total_shift': total_shift, 'loc_est': total_shift, 'v0_used': v0_used, 'h_tgt': h_tgt}


def adapter_loss(model, out, b, teacher_out, boltz_tau=0.2, lam_loc=2.0, lam_cons=1.0):
    Y = b['Y'].float()
    B = Y.shape[0]
    ar = torch.arange(B, device=Y.device)
    Y5_u = out['Y5_unsorted'].float()
    logp5 = F.log_softmax(out['z_prim_unsorted'].float(), dim=-1)
    p5 = logp5.exp()
    diff_u = (Y5_u - Y[:, None, :, :]).norm(dim=-1)
    ade_u = diff_u.mean(-1)
    fde_u = diff_u[..., -1]
    k_star = (ade_u + 0.22 * fde_u).argmin(dim=1)
    y_best = Y5_u[ar, k_star]
    d_best = ((y_best - Y).pow(2).sum(-1) + 0.0001).sqrt()
    l_cover5 = d_best.mean() + 0.18 * d_best[:, -1].mean()
    Y_top1 = out['pred'][:, 0].float()
    d_top1 = ((Y_top1 - Y).pow(2).sum(-1) + 0.0001).sqrt()
    l_top1 = d_top1.mean() + 0.15 * d_top1[:, -1].mean()
    d_a0 = ((Y5_u[:, 0] - Y).pow(2).sum(-1) + 0.0001).sqrt()
    l_anchor0 = d_a0.mean() + 0.14 * d_a0[:, -1].mean()
    err_det = (ade_u + 0.25 * fde_u).detach()
    l_prob = (p5 * err_det + boltz_tau * p5 * logp5).sum(dim=-1).mean() + 0.16 * F.nll_loss(logp5, k_star)
    d44 = ((Y5_u[:, 1:, None] - Y5_u[:, None, 1:]).pow(2).sum(-1) + 0.0001).sqrt().mean(-1)
    eye4 = torch.eye(4, device=Y.device, dtype=torch.bool).unsqueeze(0)
    l_rep = F.relu(1.15 - d44).masked_fill(eye4, 0.0).sum((1, 2)).mean() / 12.0
    l_loc = torch.tensor(0.0, device=Y.device)
    if 'off_true' in b and b['off_true'] is not None:
        l_loc = 1.15 * F.smooth_l1_loss(out['total_shift'].float(), -b['off_true'].float(), beta=0.15)
        if 'v0_clean' in b:
            nf_l0 = (b['H5'][:, 0, :, 2] > 0.5).float().sum(-1)
            w_nf = 1.0 + 0.7 * (nf_l0 <= 3.5).float() + 0.35 * ((nf_l0 > 3.5) & (nf_l0 <= 4.5)).float()
            l_v0 = F.smooth_l1_loss(out['v0_used'].float(), b['v0_clean'].float(), beta=0.22, reduction='none')
            l_loc = l_loc + 0.8 * (w_nf * l_v0).mean()
            h_l0 = out['h_tgt'].detach().float()
            err_p = out['total_shift'].float() + b['off_true'].float()
            dv_vec = (out['v0_used'].float() - b['v0_clean'].float()).unsqueeze(-1) * h_l0
            lev_acc = 0.0
            for _tk, _bk in ((0.5, 0.16), (1.5, 0.24), (2.5, 0.34), (3.5, 0.42), (4.5, 0.5), (6.0, 0.58)):
                lev_acc = lev_acc + F.smooth_l1_loss(err_p + _tk * dv_vec, torch.zeros_like(err_p), beta=_bk, reduction='none').mean(-1) / 6.0
            l_loc = l_loc + 0.6 * (w_nf * lev_acc).mean()
    l_cons = torch.tensor(0.0, device=Y.device)
    y5_kl_v, t1_kl_v = (0.0, 0.0)
    if teacher_out is not None and lam_cons > 0:
        ni = teacher_out['noisy_idx']
        off_n = teacher_out['off_noisy']
        Yt_5 = teacher_out['Y5_clean'] - off_n[:, None, None, :]
        pt_5 = teacher_out['p5_clean']
        Ys_5 = Y5_u[ni]
        ps_log = logp5[ni]
        Bn = Yt_5.shape[0]
        diff_ts = (Yt_5[:, :, None, :, :] - Ys_5[:, None, :, :, :]).norm(dim=-1)
        C_ts = diff_ts.mean(-1) + 0.2 * diff_ts[..., -1]
        lin_idx = (torch.arange(5, device=Y.device).view(1, 5) * 5 + model.perms5).view(1, 120, 5).expand(Bn, 120, 5)
        perm = model.perms5[C_ts.reshape(Bn, 25).gather(1, lin_idx.reshape(Bn, 600)).view(Bn, 120, 5).sum(-1).argmin(1)]
        Ys_al = Ys_5.gather(1, perm[:, :, None, None].expand(Bn, 5, FUT, 2))
        y5_distill = (((Ys_al - Yt_5.detach()).pow(2).sum(-1) + 0.01).sqrt().mean(-1) * pt_5.detach()).sum(-1).mean()
        ps_log_al = ps_log.gather(1, perm)
        prob_kl = F.kl_div(ps_log_al, pt_5.detach(), reduction='batchmean')
        yt0 = teacher_out['Y_top1_clean'] - off_n[:, None, :]
        t1_distill = ((out['pred'][ni, 0].float() - yt0.detach()).pow(2).sum(-1) + 0.01).sqrt().mean()
        l_cons = 0.55 * y5_distill + 0.7 * t1_distill + 0.25 * prob_kl
        y5_kl_v, t1_kl_v = (float(y5_distill.item()), float(t1_distill.item()))
    tot = 4.2 * l_cover5 + 2.0 * l_top1 + 0.5 * l_anchor0 + 0.95 * l_prob + 0.15 * l_rep + lam_loc * l_loc + lam_cons * l_cons
    parts = {'tot': float(tot.item()), 'set5': float(l_cover5.item()), 'top1': float(l_top1.item()), 'prob': float(l_prob.item()), 'loc': float(l_loc.item()), 'y5_kl': y5_kl_v, 't1_kl': t1_kl_v}
    return (tot, parts)
