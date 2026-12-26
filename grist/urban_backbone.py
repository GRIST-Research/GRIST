"""Urban gate, smoother, forecaster, view averaging, augmentation and loss.

Extracted from the evaluated source. Comments and docstrings were removed and some class and
function names changed; parameter names are unchanged. See PROVENANCE.md.
"""
import contextlib
import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HIST, FUT, DT = (5, 12, 0.5)


N_ACLS, N_OCLS = (6, 5)


TT_NP = (np.arange(HIST, dtype=np.float64) - (HIST - 1)) * DT


PHI_NP = np.stack([np.ones_like(TT_NP), TT_NP, TT_NP ** 2], axis=1)


PERMS5_NP = np.array(list(itertools.permutations(range(5))), dtype=np.int64)


def amp_ctx(device, enabled=True):
    if not enabled:
        return contextlib.nullcontext()
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    return torch.amp.autocast(dev_type, dtype=torch.bfloat16)


def ols_resid_np(H):
    v = H[..., 2] > 0
    full = v.sum(-1) >= 4
    W = v.astype(np.float64)[..., None]
    PhW = PHI_NP[None, None] * W
    G = np.einsum('naki,kj->naij', PhW, PHI_NP) + 1e-09 * np.eye(3)
    rss = np.zeros(H.shape[:2], dtype=np.float64)
    for ax in range(2):
        y = H[..., ax].astype(np.float64) * v
        b = np.einsum('naki,nak->nai', PhW, y)
        c = np.linalg.solve(G, b[..., None])[..., 0]
        r = (y - np.einsum('ki,nai->nak', PHI_NP, c)) * v
        rss += (r ** 2).sum(-1)
    dof = np.where(full, 2 * (v.sum(-1) - 3), 0)
    rss = np.where(full, rss, 0.0)
    D = dof.sum(1)
    S = np.where(D > 0, rss.sum(1) / np.maximum(D, 1), 0.0)
    return (S, D)


def lat_slip_resid_np(H_clean, AS_clean=None):
    v = H_clean[..., 2] > 0.5
    ok_p = v[:, :, 1:] & v[:, :, :-1]
    cs1 = H_clean[:, :, 1:, 3:5].astype(np.float64)
    cs0 = H_clean[:, :, :-1, 3:5].astype(np.float64)
    n1 = np.linalg.norm(cs1, axis=-1, keepdims=True)
    n0 = np.linalg.norm(cs0, axis=-1, keepdims=True)
    def1 = np.zeros_like(cs1)
    def1[..., 0] = 1.0
    def0 = np.zeros_like(cs0)
    def0[..., 0] = 1.0
    u1 = np.where(n1 > 0.25, cs1 / np.maximum(n1, 1e-08), def1)
    u0 = np.where(n0 > 0.25, cs0 / np.maximum(n0, 1e-08), def0)
    smooth = (u1 * u0).sum(-1) > 0.8
    if AS_clean is not None:
        is_veh = (AS_clean[..., 1] > 1.5)[..., None]
    else:
        is_veh = np.ones_like(smooth, dtype=bool)
    valid = ok_p & smooth & is_veh
    um = u1 + u0
    um = um / np.maximum(np.linalg.norm(um, axis=-1, keepdims=True), 1e-08)
    nm = np.stack([-um[..., 1], um[..., 0]], axis=-1)
    dxy = H_clean[:, :, 1:, :2].astype(np.float64) - H_clean[:, :, :-1, :2].astype(np.float64)
    lat = (dxy * nm).sum(-1)
    nd = valid.sum(axis=(1, 2))
    sl = np.where(nd > 0, np.where(valid, lat ** 2 / 2.0, 0.0).sum(axis=(1, 2)) / np.maximum(nd, 1), 0.0)
    return (sl, nd)


def fit_urban_gate(H_clean, state_clean, AS_clean=None):
    S, D = ols_resid_np(H_clean)
    v_ok = D > 0
    tau = float(np.quantile(S[v_ok], 0.99))
    q0 = float(S[v_ok].mean())
    va = float(np.mean(state_clean[:, 1].astype(np.float64) ** 2))
    vv = float(np.mean(state_clean[:, 0].astype(np.float64) ** 2))
    mu_v = float(np.mean(state_clean[:, 0].astype(np.float64)))
    var_v = float(np.var(state_clean[:, 0].astype(np.float64)))
    sl, nd = lat_slip_resid_np(H_clean, AS_clean)
    ls_ok = nd > 0
    tau_ls = float(np.quantile(sl[ls_ok], 0.998)) if bool(ls_ok.any()) else 0.085
    q0_ls = float(sl[ls_ok].mean()) if bool(ls_ok.any()) else 0.004
    v3 = H_clean[..., 2] > 0.5
    ok3 = v3[:, :, 4] & v3[:, :, 3] & v3[:, :, 2]
    cs4 = H_clean[:, :, 4, 3:5].astype(np.float64)
    cs2 = H_clean[:, :, 2, 3:5].astype(np.float64)
    n4 = np.maximum(np.linalg.norm(cs4, axis=-1, keepdims=True), 1e-08)
    n2 = np.maximum(np.linalg.norm(cs2, axis=-1, keepdims=True), 1e-08)
    u4, u2 = (cs4 / n4, cs2 / n2)
    sm3 = (u4 * u2).sum(-1) > 0.88
    is_v3 = AS_clean[..., 1] > 1.5 if AS_clean is not None else np.ones(H_clean.shape[:2], dtype=bool)
    val3 = ok3 & sm3 & is_v3
    um3 = (u4 + u2) / np.maximum(np.linalg.norm(u4 + u2, axis=-1, keepdims=True), 1e-08)
    xyc = H_clean[..., :2].astype(np.float64)
    d2_lon = ((xyc[:, :, 4] - 2.0 * xyc[:, :, 3] + xyc[:, :, 2]) * um3).sum(-1)
    nd3 = val3.sum(axis=1)
    s3 = np.where(nd3 > 0, np.where(val3, d2_lon ** 2 / 6.0, 0.0).sum(axis=1) / np.maximum(nd3, 1), 0.0)
    ok_s3 = nd3 > 0
    tau_lin3 = float(np.quantile(s3[ok_s3], 0.9995)) if bool(ok_s3.any()) else 0.3
    q0_lin3 = float(s3[ok_s3].mean()) if bool(ok_s3.any()) else 0.02
    return {'tau': tau, 'q0': max(q0, 1e-05), 'Va': max(va, 0.25), 'Vv': max(vv, 10.0), 'mu_v': max(mu_v, 1.0), 'var_v': max(var_v, 4.0), 'tau_ls': max(tau_ls, 0.04), 'q0_ls': max(q0_ls, 1e-05), 'tau_lin3': max(tau_lin3, 0.22), 'q0_lin3': max(q0_lin3, 0.0001)}


def compute_state_gpu(H5):
    h = H5[:, 0, :, :2].float()
    m = H5[:, 0, :, 2] > 0.5
    ok1 = m[:, 4] & m[:, 3]
    d1 = (h[:, 4] - h[:, 3]) / DT
    v1 = torch.where(ok1, torch.hypot(d1[:, 0], d1[:, 1]), torch.zeros_like(h[:, 0, 0]))
    ok2 = ok1 & m[:, 2]
    d0 = (h[:, 3] - h[:, 2]) / DT
    v0 = torch.hypot(d0[:, 0], d0[:, 1])
    a = torch.where(ok2, (v1 - v0) / DT, torch.zeros_like(v1))
    cross = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
    dot = (d0 * d1).sum(-1)
    dth = torch.atan2(cross, dot)
    k = torch.where(ok2 & (v1 > 0.5), dth / (v1 * DT).clamp(min=0.001), torch.zeros_like(v1))
    return torch.stack([v1, a, k], dim=-1)


def ols5_velocity_gpu(H5_flat):
    xy = H5_flat[..., :2].float()
    w = (H5_flat[..., 2] > 0.5).float()
    tt = torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0], device=xy.device, dtype=torch.float32).view(1, 5)
    w_sum = w.sum(dim=1, keepdim=True).clamp(min=1.0)
    t_bar = (w * tt).sum(dim=1, keepdim=True) / w_sum
    dt_c = (tt - t_bar) * w
    denom = (dt_c ** 2).sum(dim=1, keepdim=True)
    num = (dt_c.unsqueeze(-1) * xy).sum(dim=1)
    return torch.where(denom > 0.001, num / denom.clamp(min=0.001), torch.zeros_like(num))


class GatedHeadingSmoother(nn.Module):

    def __init__(self, hp):
        super().__init__()
        self.tau = float(hp['tau'])
        self.q0 = float(hp['q0'])
        self.tau_ls = float(hp.get('tau_ls', 0.085))
        self.q0_ls = float(hp.get('q0_ls', 0.004))
        self.tau_lin3 = float(hp.get('tau_lin3', 0.3))
        self.q0_lin3 = float(hp.get('q0_lin3', 0.02))
        self.mu_v = float(hp.get('mu_v', 5.66))
        self.var_v = float(hp.get('var_v', 14.2))
        self.va_reg = float(hp['Va']) * 0.16
        self.vv_nb_reg = 30.0
        self.register_buffer('PHI', torch.tensor(PHI_NP, dtype=torch.float64))
        self.register_buffer('TT', torch.tensor(TT_NP, dtype=torch.float64))
        self.register_buffer('eye3', torch.eye(3, dtype=torch.float64))
        self.register_buffer('P_tgt', torch.diag(torch.tensor([1e-06, 1e-06, 0.0001, 1.0 / max(self.va_reg, 0.05)], dtype=torch.float64)))
        self.register_buffer('P_nbr', torch.diag(torch.tensor([1e-06, 1e-06, 1.0 / self.vv_nb_reg, 1.0 / max(self.va_reg, 0.05)], dtype=torch.float64)))

    @torch.no_grad()
    def forward(self, H5, AS=None):
        B, A, T, _ = H5.shape
        v = H5[..., 2] > 0.5
        full = v.sum(-1) >= 4
        W = v.double().unsqueeze(-1)
        PhW = self.PHI[None, None] * W
        G_ols = torch.einsum('baki,kj->baij', PhW, self.PHI) + 1e-09 * self.eye3
        rss = torch.zeros((B, A), dtype=torch.float64, device=H5.device)
        for ax in range(2):
            y = H5[..., ax].double() * v.double()
            rhs0 = torch.einsum('baki,bak->bai', PhW, y)
            c = torch.linalg.solve(G_ols, rhs0.unsqueeze(-1)).squeeze(-1)
            res = (y - torch.einsum('ki,bai->bak', self.PHI, c)) * v.double()
            rss = rss + (res ** 2).sum(-1)
        dof = torch.where(full, 2 * (v.sum(-1) - 3), torch.zeros_like(v.sum(-1)))
        rss = torch.where(full, rss, torch.zeros_like(rss))
        D_tot = dof.sum(1)
        S_pool = torch.where(D_tot > 0, rss.sum(1) / D_tot.clamp(min=1).double(), torch.zeros_like(rss[:, 0]))
        S_ego = torch.where(dof[:, 0] > 0, rss[:, 0] / dof[:, 0].clamp(min=1).double(), torch.zeros_like(S_pool))
        u_all = H5[..., 3:5].double()
        un_all = u_all.norm(dim=-1, keepdim=True)
        def_u = torch.zeros_like(u_all)
        def_u[..., 0] = 1.0
        u = torch.where(un_all > 0.25, u_all / un_all.clamp(min=1e-08), def_u)
        ok_p = v[:, :, 1:] & v[:, :, :-1]
        u1, u0 = (u[:, :, 1:], u[:, :, :-1])
        is_veh = (AS[..., 1] > 1.5).unsqueeze(-1) if AS is not None else torch.ones((B, A, 1), dtype=torch.bool, device=H5.device)
        val_ls = ok_p & ((u1 * u0).sum(-1) > 0.8) & is_veh
        um = u1 + u0
        um = um / um.norm(dim=-1, keepdim=True).clamp(min=1e-08)
        nm = torch.stack([-um[..., 1], um[..., 0]], dim=-1)
        lat = ((H5[:, :, 1:, :2] - H5[:, :, :-1, :2]).double() * nm).sum(-1)
        nd_ls = val_ls.sum((1, 2))
        S_ls = torch.where(nd_ls > 0, torch.where(val_ls, lat ** 2 / 2.0, 0.0).sum((1, 2)) / nd_ls.clamp(min=1).double(), torch.zeros_like(S_pool))
        ok3 = v[:, :, 4] & v[:, :, 3] & v[:, :, 2]
        is_veh2 = AS[..., 1] > 1.5 if AS is not None else torch.ones((B, A), dtype=torch.bool, device=H5.device)
        val_l3 = ok3 & ((u[:, :, 4] * u[:, :, 2]).sum(-1) > 0.88) & is_veh2
        um3 = u[:, :, 4] + u[:, :, 2]
        um3 = um3 / um3.norm(dim=-1, keepdim=True).clamp(min=1e-08)
        d2_lon = ((H5[:, :, 4, :2].double() - 2.0 * H5[:, :, 3, :2].double() + H5[:, :, 2, :2].double()) * um3).sum(-1)
        nd_l3 = val_l3.sum(1)
        S_l3 = torch.where(nd_l3 > 0, torch.where(val_l3, d2_lon ** 2 / 6.0, 0.0).sum(1) / nd_l3.clamp(min=1).double(), torch.zeros_like(S_pool))
        act_ols = (S_pool > self.tau) & (D_tot > 0) | (S_ego > 2.2 * self.tau) & (dof[:, 0] > 0)
        act_ls = (S_ls > self.tau_ls) & (nd_ls > 0)
        act_l3 = (D_tot == 0) & (S_l3 > self.tau_lin3) & (nd_l3 > 0)
        active = act_ols | act_ls | act_l3
        s2_ols = (torch.where(S_pool > self.tau, S_pool, S_ego) - self.q0).clamp(min=0.0)
        s2_ls = (S_ls - self.q0_ls).clamp(min=0.0)
        s2_l3 = (S_l3 - self.q0_lin3).clamp(min=0.0)
        w_ols = D_tot.double()
        w_ls = nd_ls.double()
        s2_comb = torch.where(w_ols + w_ls > 0, (w_ols * s2_ols + w_ls * s2_ls) / (w_ols + w_ls).clamp(min=1.0), s2_l3)
        s2_comb = torch.where(s2_comb > 0, s2_comb, s2_l3)
        s2 = torch.where(active, torch.where(act_ols & (D_tot >= 8), s2_ols, s2_comb), torch.zeros_like(S_pool))
        if not bool((s2 > 0).any()):
            v_clean = ols5_velocity_gpu(H5.reshape(B * A, T, 5)).reshape(B, A, 2)
            ok1 = v[:, :, 4] & v[:, :, 3]
            v_bd = (H5[:, :, 4, :2].float() - H5[:, :, 3, :2].float()) / DT
            v_ag = torch.where(ok1.unsqueeze(-1), 0.65 * v_bd + 0.35 * v_clean, v_clean)
            self.last_beta_pv = torch.zeros((B, 2), dtype=torch.float32, device=H5.device)
            self.last_v0_nh = torch.zeros((B,), dtype=torch.float32, device=H5.device)
            self.last_fisher8 = torch.zeros((B, 8), dtype=torch.float32, device=H5.device)
            self.last_sigma_v = torch.zeros((B,), dtype=torch.float32, device=H5.device)
            return (H5, None, v_ag, torch.zeros((B, 2), dtype=torch.float32, device=H5.device), s2.float())
        Phi_v = torch.zeros((B, A, 5, 2), dtype=torch.float64, device=H5.device)
        Phi_a = torch.zeros((B, A, 5, 2), dtype=torch.float64, device=H5.device)
        for k in range(3, -1, -1):
            oks = (v[:, :, k] & v[:, :, k + 1]).double().unsqueeze(-1)
            Phi_v[:, :, k] = Phi_v[:, :, k + 1] - 0.5 * DT * (u[:, :, k + 1] + u[:, :, k]) * oks
            Phi_a[:, :, k] = Phi_a[:, :, k + 1] - 0.5 * DT * (self.TT[k + 1] * u[:, :, k + 1] + self.TT[k] * u[:, :, k]) * oks
        M = torch.zeros((B, A, 5, 2, 4), dtype=torch.float64, device=H5.device)
        M[:, :, :, 0, 0] = 1.0
        M[:, :, :, 1, 1] = 1.0
        M[:, :, :, :, 2] = Phi_v
        M[:, :, :, :, 3] = Phi_a
        M = M * v[:, :, :, None, None].double()
        Mf = M.reshape(B, A, 10, 4)
        yf = (H5[..., :2].double() * v.unsqueeze(-1).double()).reshape(B, A, 10)
        r = (self.q0 + s2).clamp(min=0.0001)
        n_val = v.sum(-1)
        few = (n_val < 2).double()
        short_hist = (n_val <= 3).double()
        eye4 = torch.eye(4, dtype=torch.float64, device=H5.device).view(1, 1, 4, 4)
        G_lik = torch.einsum('baki,bakj->baij', Mf, Mf) / r[:, None, None, None]
        rhs = torch.einsum('baki,bak->bai', Mf, yf) / r[:, None, None]
        v_ols_pre = ols5_velocity_gpu(H5.reshape(B * A, T, 5)).reshape(B, A, 2).double()
        u4_pre = u[:, :, 4, :]
        v_ols_par_pre = (v_ols_pre * u4_pre).sum(-1).clamp(min=0.0)
        h0_pre = u[:, 0, 4, :]
        p_nb_pre = H5[:, 1:, 4, :2].double()
        ok_nb_pre = v[:, 1:, 4] & (v[:, 1:, :].sum(-1) >= 4)
        cos_nb_pre = (h0_pre[:, None, :] * u[:, 1:, 4, :]).sum(-1)
        lon_nb_pre = (p_nb_pre * h0_pre[:, None, :]).sum(-1)
        lat_nb_pre = (-p_nb_pre[..., 0] * h0_pre[:, None, 1] + p_nb_pre[..., 1] * h0_pre[:, None, 0]).abs()
        same_pl_pre = ok_nb_pre & (cos_nb_pre > 0.85) & (lat_nb_pre < 2.8) & (lon_nb_pre > -18.0) & (lon_nb_pre < 24.0)
        w_pl_pre = same_pl_pre.double() * torch.exp(-((lon_nb_pre / 16.0) ** 2 + (lat_nb_pre / 2.2) ** 2))
        w_pl_sum_pre = w_pl_pre.sum(dim=1)
        has_pl_pre = w_pl_sum_pre > 0.15
        v_pl_pre = torch.where(has_pl_pre, (w_pl_pre * v_ols_par_pre[:, 1:]).sum(dim=1) / w_pl_sum_pre.clamp(min=1e-06), torch.full((B,), self.mu_v, dtype=torch.float64, device=H5.device))
        g_pl_pre = torch.where(has_pl_pre, (w_pl_sum_pre / (w_pl_sum_pre + 0.45)).clamp(0.0, 0.85), torch.zeros_like(w_pl_sum_pre))
        mu_v_eb = g_pl_pre * v_pl_pre + (1.0 - g_pl_pre) * self.mu_v
        var_v_eb = g_pl_pre * 5.2 + (1.0 - g_pl_pre) * self.var_v
        pv_ego = torch.where(n_val[:, 0] <= 3, 1.0 / var_v_eb.clamp(min=2.0), torch.full((B,), 1.0 / (self.var_v + self.mu_v ** 2), dtype=torch.float64, device=H5.device))
        rhs_prior = torch.zeros_like(rhs)
        rhs_prior[:, 0, 2] = torch.where(n_val[:, 0] <= 3, pv_ego * mu_v_eb, torch.zeros_like(pv_ego))
        th_bws, gcv_bws = ([], [])
        G = None
        for va_cur in (0.2, 0.49, 1.05):
            P_b = self.P_nbr.view(1, 1, 4, 4).expand(B, A, 4, 4).clone()
            P_b[:, 0] = self.P_tgt
            P_b[:, 0, 2, 2] = pv_ego
            P_b[:, :, 3, 3] = 1.0 / va_cur + short_hist * 100000.0
            A_mat = G_lik + P_b + few[:, :, None, None] * eye4
            if va_cur == 0.49:
                G = A_mat
            th_b = torch.linalg.solve(A_mat, (rhs + rhs_prior).unsqueeze(-1)).squeeze(-1)
            pred_b = torch.einsum('baki,bai->bak', Mf, th_b)
            rss_b = ((yf - pred_b) ** 2).sum(dim=-1)
            A_inv = torch.linalg.inv(A_mat)
            df_b = torch.einsum('baij,baji->ba', A_inv, G_lik)
            gcv_b = rss_b + 2.0 * r[:, None] * df_b
            th_bws.append(th_b)
            gcv_bws.append(gcv_b)
        gcv_stack = torch.stack(gcv_bws, dim=-1)
        gcv_min = gcv_stack.min(dim=-1, keepdim=True).values
        w_bw = torch.softmax(-(gcv_stack - gcv_min) / (0.3 * r[:, None, None]).clamp(min=0.001), dim=-1)
        th = (torch.stack(th_bws, dim=-1) * w_bw.unsqueeze(-2)).sum(dim=-1)
        G_inv = torch.linalg.inv(G)
        var_v = G_inv[:, :, 2, 2].clamp(min=0.0)
        v_raw = th[:, :, 2]
        sh_nb = (1.0 - var_v / (v_raw ** 2 + var_v + 1e-06)).clamp(min=0.0)
        sh_tg_w = torch.where(n_val[:, 0] <= 3, torch.full_like(var_v[:, 0], 0.25), torch.full_like(var_v[:, 0], 0.08))
        sh_tg = (1.0 - sh_tg_w * var_v[:, 0] / (v_raw[:, 0] ** 2 + var_v[:, 0] + 1e-06)).clamp(min=0.0)
        shrink = sh_nb.clone()
        shrink[:, 0] = sh_tg
        v_par = torch.where(n_val >= 2, v_raw * shrink, torch.zeros_like(v_raw))
        a_par = torch.where(n_val >= 4, th[:, :, 3] * shrink, torch.zeros_like(v_raw))
        p0_nh = torch.where((n_val >= 2).unsqueeze(-1), th[:, :, :2], H5[:, :, 4, :2].double())
        xy_recon = p0_nh.unsqueeze(2) + v_par[:, :, None, None] * Phi_v + a_par[:, :, None, None] * Phi_a
        lam = (self.q0 / r)[:, None, None, None]
        xy_smooth = torch.where(v.unsqueeze(-1), xy_recon + lam * (H5[..., :2].double() - xy_recon), 0.0)
        out_xy = torch.where(active[:, None, None, None], xy_smooth, H5[..., :2].double()).float()
        off2 = torch.where(active[:, None], out_xy[:, 0, -1, :2], torch.zeros((B, 2), dtype=torch.float32, device=H5.device))
        out_xy = torch.where(v.unsqueeze(-1), out_xy - off2[:, None, None, :], torch.zeros_like(out_xy))
        H_out = H5.clone()
        H_out[..., :2] = out_xy
        st_base = compute_state_gpu(H_out)
        dyaw = torch.atan2(u[:, 0, 4, 1] * u[:, 0, 2, 0] - u[:, 0, 4, 0] * u[:, 0, 2, 1], u[:, 0, 4, 0] * u[:, 0, 2, 0] + u[:, 0, 4, 1] * u[:, 0, 2, 1]).float()
        v_ols = ols5_velocity_gpu(H5.reshape(B * A, T, 5)).reshape(B, A, 2)
        u4_f = u[:, :, 4, :].float()
        v_ols_par = (v_ols * u4_f).sum(-1).clamp(min=0.0)
        tt_f = self.TT.float().view(1, 1, 5)
        vm_f = v.float()
        nf_ag = vm_f.sum(-1)
        tbar_ag = (vm_f * tt_f).sum(-1) / nf_ag.clamp(min=1.0)
        Stt_ag = ((tt_f - tbar_ag.unsqueeze(-1)) ** 2 * vm_f).sum(-1).clamp(min=0.08)
        s2_f = s2.float().clamp(min=0.0)
        sig_v_ego = torch.sqrt(s2_f / Stt_ag[:, 0])
        sig_p_ego = torch.sqrt(s2_f * (1.0 / nf_ag[:, 0].clamp(min=1.0) + tbar_ag[:, 0] ** 2 / Stt_ag[:, 0]))
        rho_pv_ego = -tbar_ag[:, 0] / torch.sqrt(Stt_ag[:, 0] / nf_ag[:, 0].clamp(min=1.0) + tbar_ag[:, 0] ** 2)
        h0_f = u4_f[:, 0, :]
        n0_f = torch.stack([-h0_f[:, 1], h0_f[:, 0]], dim=-1)
        dp_nb = out_xy[:, 1:, -1, :2]
        dx_nb = (dp_nb * h0_f[:, None, :]).sum(-1)
        dy_nb = (dp_nb * n0_f[:, None, :]).sum(-1)
        al_nb = (u4_f[:, 1:, :] * h0_f[:, None, :]).sum(-1)
        ok_pl = v[:, 1:, 4] & is_veh2[:, 1:] & (nf_ag[:, 1:] >= 3) & (dy_nb.abs() < 2.25) & (dx_nb > -18.0) & (dx_nb < 24.0) & (al_nb > 0.9)
        var_nb_eff = s2_f[:, None] / Stt_ag[:, 1:] + 2.2 + 0.14 * dx_nb.abs()
        prec_nb = torch.where(ok_pl, 1.0 / var_nb_eff.clamp(min=0.25), torch.zeros_like(var_nb_eff))
        prec_pl = prec_nb.sum(dim=1)
        v_pl = (prec_nb * v_ols_par[:, 1:]).sum(dim=1) / prec_pl.clamp(min=1e-06)
        g_plat = prec_pl / (prec_pl + 0.45)
        v0_ego_nh_raw = v_par[:, 0].clamp(min=0.0).float()
        w_ols_blend = torch.where(nf_ag[:, 0] <= 3.5, torch.full_like(s2_f, 0.45), torch.full_like(s2_f, 0.3))
        v0_mix = (1.0 - w_ols_blend) * v0_ego_nh_raw + w_ols_blend * v_ols_par[:, 0]
        prec_ego_v = 1.0 / (1.15 * s2_f / Stt_ag[:, 0]).clamp(min=0.04)
        pl_coup = torch.where(nf_ag[:, 0] <= 3.5, torch.full_like(s2_f, 0.55), torch.where(nf_ag[:, 0] <= 4.5, torch.full_like(s2_f, 0.35), torch.full_like(s2_f, 0.18)))
        w_pl = pl_coup * prec_pl / (prec_ego_v + pl_coup * prec_pl + 1e-06)
        v0_ego_nh = ((1.0 - w_pl) * v0_mix + w_pl * v_pl).clamp(min=0.0)
        a0_ego_nh = a_par[:, 0].clamp(-6.0, 6.0).float()
        k0_ego_nh = torch.where(v[:, 0, 4] & v[:, 0, 2] & (v0_ego_nh > 0.8), (dyaw / (2.0 * DT * v0_ego_nh).clamp(min=0.5)).clamp(-0.35, 0.35), torch.zeros_like(v0_ego_nh))
        st_nh = torch.stack([v0_ego_nh, a0_ego_nh, k0_ego_nh], dim=-1)
        st_out = torch.where(active[:, None], st_nh, st_base)
        v_nh_vec = (v_par.unsqueeze(-1) * u[:, :, 4, :]).float()
        v_nh_vec[:, 0, :] = v0_ego_nh.unsqueeze(-1) * h0_f
        ok1 = v[:, :, 4] & v[:, :, 3]
        v_bd = (H5[:, :, 4, :2].float() - H5[:, :, 3, :2].float()) / DT
        v_clean_vec = torch.where(ok1.unsqueeze(-1), 0.65 * v_bd + 0.35 * v_ols, v_ols)
        v_ag_out = torch.where(active[:, None, None], v_nh_vec, v_clean_vec)
        cov_pv = G_inv[:, 0, 0:2, 2]
        var_v0 = G_inv[:, 0, 2, 2:3].clamp(min=1e-06)
        beta_pv = (cov_pv / var_v0).clamp(-1.25, 1.25).float()
        self.last_beta_pv = torch.where(active[:, None], beta_pv, torch.zeros_like(beta_pv))
        self.last_v0_nh = torch.where(active, v0_ego_nh, st_base[:, 0])
        f8 = torch.stack([nf_ag[:, 0] / 5.0, torch.log1p(Stt_ag[:, 0]) / 1.3, (sig_p_ego / 0.8).clamp(max=3.0), (sig_v_ego / 1.2).clamp(max=3.5), rho_pv_ego, ((v_ols_par[:, 0] - v0_ego_nh_raw) / 4.0).clamp(-3.0, 3.0), ((v_pl - v0_ego_nh) / 5.0).clamp(-3.0, 3.0) * g_plat, g_plat], dim=-1).float()
        self.last_fisher8 = torch.where(active[:, None], f8, torch.zeros_like(f8))
        self.last_sigma_v = torch.where(active, sig_v_ego, torch.zeros_like(sig_v_ego))
        return (H_out, st_out, v_ag_out, off2, s2.float())


def mlp(d_in, d_hid, d_out, drop=0.0):
    if drop > 0:
        return nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(d_hid, d_out))
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Linear(d_hid, d_out))


class DropPath(nn.Module):

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device, dtype=x.dtype) < keep
        return x * mask / keep


class SwiGLU(nn.Module):

    def __init__(self, d, mult=2.5, drop=0.0):
        super().__init__()
        h = int(round(d * mult / 8) * 8)
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class GeoTransformerBlock(nn.Module):

    def __init__(self, d, heads, drop=0.0, drop_path=0.0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.n1 = nn.LayerNorm(d)
        self.nm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = SwiGLU(d, drop=drop)
        self.dp = DropPath(drop_path)

    def forward(self, x, mem, bias, kmask, same_kv=False):
        B, Q, D = x.shape
        K = mem.shape[1]
        xn = self.n1(x)
        mn = xn if same_kv else self.nm(mem)
        q = self.q(xn).view(B, Q, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(mn).view(B, K, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        am = bias.to(q.dtype).masked_fill(~kmask[:, None, None, :], -10000.0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(B, Q, D)
        x = x + self.dp(self.o(y))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


class RelValueCrossBlock(nn.Module):

    def __init__(self, d, heads, c_rel, drop=0.0, drop_path=0.0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.scale = self.dh ** (-0.5)
        self.n1 = nn.LayerNorm(d)
        self.nm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.bias_mlp = nn.Sequential(nn.Linear(c_rel, 48), nn.SiLU(), nn.Linear(48, heads))
        self.rel_v_proj = nn.Sequential(nn.Linear(heads * c_rel, d), nn.SiLU(), nn.Linear(d, d))
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = SwiGLU(d, drop=drop)
        self.dp = DropPath(drop_path)

    def forward(self, x, mem, rel_geom, kmask):
        B, Q, D = x.shape
        K = mem.shape[1]
        xn = self.n1(x)
        mn = self.nm(mem)
        rg = rel_geom.to(xn.dtype)
        q = self.q(xn).view(B, Q, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(mn).view(B, K, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        b_logit = self.bias_mlp(rg).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + b_logit
        scores = scores.masked_fill(~kmask[:, None, None, :], -10000.0)
        attn = F.softmax(scores.float(), dim=-1).to(xn.dtype)
        y_sem = torch.matmul(attn, v).transpose(1, 2).reshape(B, Q, D)
        y_rel = torch.einsum('bhqk,bqkc->bqhc', attn, rg).reshape(B, Q, -1)
        x = x + self.dp(self.o(y_sem) + self.rel_v_proj(y_rel))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


def unit_heading(cs):
    cs_f = cs.float()
    n = cs_f.norm(dim=-1, keepdim=True)
    default = torch.zeros_like(cs_f)
    default[..., 0] = 1.0
    return torch.where(n > 0.25, cs_f / n.clamp(min=1e-06), default)


def se2_rel_features(p_q, h_q, p_k, h_k):
    dp = p_k[:, None, :, :].float() - p_q[:, :, None, :].float()
    cq, sq = (h_q[..., 0:1].float().unsqueeze(2), h_q[..., 1:2].float().unsqueeze(2))
    dx_loc = dp[..., 0:1] * cq + dp[..., 1:2] * sq
    dy_loc = -dp[..., 0:1] * sq + dp[..., 1:2] * cq
    dist = (dp.pow(2).sum(dim=-1, keepdim=True) + 1e-08).sqrt()
    ck, sk = (h_k[..., 0:1].float().unsqueeze(1), h_k[..., 1:2].float().unsqueeze(1))
    cos_dth = cq * ck + sq * sk
    sin_dth = cq * sk - sq * ck
    return torch.cat([dx_loc / 15.0, dy_loc / 15.0, dist / 15.0, torch.log1p(dist) / 3.0, cos_dth, sin_dth], dim=-1)


ETYPE_VEC = [1, 1, 1, 2, 2, 2, 3, 4]


def extract_static_map_landmarks6(ME, MEF, MEM, LX, LM, h0):
    B = h0.shape[0]
    dev = h0.device
    if ME is None or ME.shape[1] == 0:
        return torch.zeros((B, 6), device=dev, dtype=torch.float32)
    pts = ME[..., :2].float()
    n0 = torch.stack([-h0[:, 1], h0[:, 0]], dim=-1)
    lon = pts[..., 0] * h0[:, None, None, 0] + pts[..., 1] * h0[:, None, None, 1]
    lat = pts[..., 0] * n0[:, None, None, 0] + pts[..., 1] * n0[:, None, None, 1]
    ok = MEM[:, :, None].expand_as(lon)
    is_stop = ok & (MEF[:, :, 4:5] > 0.5) & (lon > -3.0) & (lon < 26.0) & (lat.abs() < 4.5)
    d_stop = torch.where(is_stop, lon + 3.0, torch.full_like(lon, 10000.0)).amin(dim=(1, 2))
    stop_prox = torch.where(d_stop < 1000.0, torch.exp(-(d_stop - 3.0).clamp(min=0.0) / 9.0), torch.zeros_like(d_stop))
    is_ped = ok & (MEF[:, :, 3:4] > 0.5) & (lon > -3.0) & (lon < 26.0) & (lat.abs() < 5.0)
    d_ped = torch.where(is_ped, lon + 3.0, torch.full_like(lon, 10000.0)).amin(dim=(1, 2))
    ped_prox = torch.where(d_ped < 1000.0, torch.exp(-(d_ped - 3.0).clamp(min=0.0) / 9.0), torch.zeros_like(d_ped))
    is_bnd = ok & (MEF[:, :, 2:3] > 0.5) & (lon > -4.0) & (lon < 12.0)
    d_left = torch.where(is_bnd & (lat > 0.0), lat, torch.full_like(lat, 12.0)).amin(dim=(1, 2)).clamp(0.0, 12.0) / 6.0
    d_right = torch.where(is_bnd & (lat < 0.0), -lat, torch.full_like(lat, 12.0)).amin(dim=(1, 2)).clamp(0.0, 12.0) / 6.0
    curb_min = torch.minimum(d_left, d_right)
    curb_max = torch.maximum(d_left, d_right)
    is_div = ok & ((MEF[:, :, 0:1] > 0.5) | (MEF[:, :, 1:2] > 0.5)) & (lon > -4.0) & (lon < 12.0)
    d_div = torch.where(is_div, lat.abs(), torch.full_like(lat, 10.0)).amin(dim=(1, 2))
    div_prox = torch.exp(-d_div / 2.5)
    if LX is not None:
        w_ok = LM & (LX[..., 1] > 0.5)
        ego_w = torch.where(w_ok[:, 0], LX[:, 0, 0].float(), torch.full((B,), 0.95, device=dev)).clamp(0.0, 3.0)
    else:
        ego_w = torch.full((B,), 0.95, device=dev)
    return torch.stack([stop_prox, ped_prox, curb_min, curb_max, ego_w, div_prox], dim=-1)


class HybridLaneEncoder(nn.Module):

    def __init__(self, n_flags, d):
        super().__init__()
        self.pt_mlp = nn.Sequential(nn.Linear(8, d // 2), nn.SiLU(), nn.Linear(d // 2, d // 2))
        self.out = nn.Sequential(nn.Linear(d + n_flags + 14, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, Ln, LF):
        p_start = Ln[:, :, 0, :2].float()
        p_mid = Ln[:, :, 4, :2].float()
        p_end = Ln[:, :, 9, :2].float()
        h_mid = unit_heading(Ln[:, :, 4, 2:4])
        c, s = (h_mid[..., 0:1].unsqueeze(2), h_mid[..., 1:2].unsqueeze(2))
        dp = Ln[..., :2].float() - p_mid.unsqueeze(2)
        lx = dp[..., 0:1] * c + dp[..., 1:2] * s
        ly = -dp[..., 0:1] * s + dp[..., 1:2] * c
        tx, ty = (Ln[..., 2:3].float(), Ln[..., 3:4].float())
        ltx = tx * c + ty * s
        lty = -tx * s + ty * c
        pts = torch.cat([lx / 10.0, ly / 4.0, ltx, lty, Ln[..., 0:1].float() / 25.0, Ln[..., 1:2].float() / 25.0, tx, ty], dim=-1)
        dt = self.out[0].weight.dtype
        h = self.pt_mlp(pts.to(dt))
        h_pool = torch.cat([h.max(dim=2).values, h.mean(dim=2)], dim=-1)
        scene_geom = torch.cat([p_start / 20.0, p_mid / 20.0, p_end / 20.0, Ln[:, :, 0, 2:4].float(), h_mid, Ln[:, :, 9, 2:4].float(), p_mid.norm(dim=-1, keepdim=True) / 25.0, (p_end - p_start).norm(dim=-1, keepdim=True) / 20.0], dim=-1).to(dt)
        return (self.out(torch.cat([h_pool, LF.to(dt), scene_geom], dim=-1)), p_mid, h_mid)


class HybridAgentEncoder(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(HIST * 11 + 2 + 3 + 2 + N_ACLS + 2, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, H5, AS, state, v_ag_vec, noise_lvl):
        B, A, T, _ = H5.shape
        p0 = H5[:, :, -1, :2].float()
        h0 = unit_heading(H5[:, :, -1, 3:5])
        v = (H5[..., 2] > 0.5).float()
        xy = H5[..., :2].float()
        c, s = (H5[..., 3].float(), H5[..., 4].float())
        vk = v[:, :, 1:] * v[:, :, :-1]
        vel = (xy[:, :, 1:, :] - xy[:, :, :-1, :]) / DT * vk.unsqueeze(-1)
        vel = torch.cat([vel[:, :, :1, :], vel], dim=2)
        yaw = torch.atan2(s, c)
        dy = yaw[:, :, 1:] - yaw[:, :, :-1]
        yr = torch.atan2(torch.sin(dy), torch.cos(dy)) / DT * vk
        yr = torch.cat([yr[:, :, :1], yr], dim=2)
        vv = torch.cat([vk[:, :, :1], vk], dim=2)
        dp_self = (xy - p0.unsqueeze(2)) * v.unsqueeze(-1)
        seq = torch.cat([xy / 20.0, dp_self / 10.0, v.unsqueeze(-1), c.unsqueeze(-1), s.unsqueeze(-1), vel / 8.0, yr.unsqueeze(-1), vv.unsqueeze(-1)], dim=-1)
        dt = self.proj[0].weight.dtype
        is_t = torch.zeros((B, A, 1), device=H5.device, dtype=dt)
        is_t[:, 0, 0] = 1.0
        cl = F.one_hot(AS[..., 2].clamp(min=0).long(), N_ACLS).to(dt) * (AS[..., 2:3] >= 0).to(dt)
        st = state[:, None, :].to(dt).expand(B, A, 3) * is_t
        nl = noise_lvl[:, None, None].to(dt).expand(B, A, 1)
        inp = torch.cat([seq.flatten(2).to(dt), (v_ag_vec / 10.0).to(dt), st, (AS[..., :2] / 5.0).to(dt), cl, is_t, nl], dim=-1)
        return (self.proj(inp), p0, h0)


class RefinementBranch(nn.Module):

    def __init__(self, D, M_sub, L_ref, heads, drop, drop_path):
        super().__init__()
        self.M_sub = M_sub
        self.L_ref = L_ref
        self.h = heads
        self.prop_q = nn.Parameter(torch.randn(M_sub, D) * 0.1)
        self.s1_cross = RelValueCrossBlock(D, heads, c_rel=9, drop=drop, drop_path=drop_path * 0.6)
        self.s1_self = GeoTransformerBlock(D, heads, drop=drop, drop_path=drop_path * 0.6)
        self.s1_traj = nn.Sequential(nn.Linear(D, 2 * D), nn.SiLU(), nn.Linear(2 * D, FUT * 2))
        self.s1_logit = mlp(D, D, 1)
        self.ref_wp_emb = mlp(FUT * 2 + 6, D, D)
        self.ref_cross = nn.ModuleList([RelValueCrossBlock(D, heads, c_rel=14, drop=drop, drop_path=drop_path * 0.8) for _ in range(L_ref)])
        self.ref_self_pair = nn.ModuleList([nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, heads)) for _ in range(L_ref)])
        self.ref_self = nn.ModuleList([GeoTransformerBlock(D, heads, drop=drop, drop_path=drop_path * 0.8) for _ in range(L_ref)])
        self.ref_dtraj = nn.ModuleList([nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, FUT * 2)) for _ in range(L_ref)])
        for m in self.ref_dtraj:
            nn.init.normal_(m[-1].weight, std=0.0001)
            nn.init.zeros_(m[-1].bias)


class DensePolylineCurveLocalizer(nn.Module):

    def __init__(self, D, heads=4, drop=0.05):
        super().__init__()
        self.pt_enc = nn.Sequential(nn.Linear(14, D), nn.SiLU(), nn.Linear(D, D))
        self.q_proj = nn.Sequential(nn.Linear(D + HIST * 5 + 6 + 8 + 6, D), nn.SiLU(), nn.Linear(D, D))
        self.cross = RelValueCrossBlock(D, heads, c_rel=10, drop=drop, drop_path=0.05)
        self.head = nn.Sequential(nn.Linear(2 * D + 4 + 8 + 6, D), nn.SiLU(), nn.Linear(D, 4))
        nn.init.normal_(self.head[-1].weight, std=0.0001)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x_ego, H_ego, st_cur, v_ego_vec, Ln_cur, LF_cur, LM_cur, noise_lvl, gate_noise, fisher8=None, map_lm6=None):
        B, KL, P, _ = Ln_cur.shape
        dev = Ln_cur.device
        dt = self.pt_enc[0].weight.dtype
        K_loc = min(12, KL)
        d_mid = Ln_cur[:, :, 4, :2].float().norm(dim=-1)
        d_mid = torch.where(LM_cur, d_mid, torch.full_like(d_mid, 1000000.0))
        _, idx_l = d_mid.topk(K_loc, dim=1, largest=False)
        lm_k = LM_cur.gather(1, idx_l)
        Ln_k = Ln_cur.gather(1, idx_l[:, :, None, None].expand(B, K_loc, P, 4)).float()
        LF_k = LF_cur.gather(1, idx_l[:, :, None].expand(B, K_loc, LF_cur.shape[-1])).float()
        tx, ty = (Ln_k[..., 2], Ln_k[..., 3])
        dth = torch.atan2(tx[:, :, 1:] * ty[:, :, :-1] - ty[:, :, 1:] * tx[:, :, :-1], tx[:, :, 1:] * tx[:, :, :-1] + ty[:, :, 1:] * ty[:, :, :-1])
        ds = ((Ln_k[:, :, 1:, :2] - Ln_k[:, :, :-1, :2]).pow(2).sum(dim=-1) + 1e-06).sqrt().clamp(min=0.25)
        kap = (dth / ds).clamp(-0.5, 0.5)
        kap = torch.cat([kap[:, :, :1], kap], dim=2)
        u_ego = unit_heading(H_ego[..., 3:5])
        h0 = u_ego[:, -1, :]
        v_h = H_ego[..., 2] > 0.5
        ok_yr = v_h[:, 4] & v_h[:, 2]
        dyaw2 = torch.atan2(u_ego[:, 4, 1] * u_ego[:, 2, 0] - u_ego[:, 4, 0] * u_ego[:, 2, 1], u_ego[:, 4, 0] * u_ego[:, 2, 0] + u_ego[:, 4, 1] * u_ego[:, 2, 1])
        yr_clean = torch.where(ok_yr, dyaw2 / (2.0 * DT), torch.zeros_like(dyaw2))
        px, py = (Ln_k[..., 0], Ln_k[..., 1])
        d_lon = -px * tx - py * ty
        d_lat = px * ty - py * tx
        cos_a = h0[:, 0:1, None] * tx + h0[:, 1:2, None] * ty
        sin_a = h0[:, 0:1, None] * ty - h0[:, 1:2, None] * tx
        dist_p = (px * px + py * py + 1e-08).sqrt()
        same_turn = (yr_clean[:, None, None] * -kap > 0.001).float()
        v_curv = (yr_clean[:, None, None].abs() / kap.abs().clamp(min=0.03)).clamp(max=22.0) * same_turn
        pt_mask = lm_k.unsqueeze(-1).expand(B, K_loc, P).reshape(B, K_loc * P).clone()
        pt_mask[:, 0] = True
        pt_in = torch.cat([(px / 15.0).unsqueeze(-1), (py / 15.0).unsqueeze(-1), tx.unsqueeze(-1), ty.unsqueeze(-1), (d_lon / 10.0).clamp(-3.0, 3.0).unsqueeze(-1), (d_lat / 3.5).clamp(-4.0, 4.0).unsqueeze(-1), cos_a.unsqueeze(-1), sin_a.unsqueeze(-1), (dist_p / 15.0).unsqueeze(-1), kap.unsqueeze(-1) * 4.0, (v_curv / 10.0).unsqueeze(-1), LF_k[:, :, :3].unsqueeze(2).expand(B, K_loc, P, 3) if LF_k.shape[-1] >= 3 else torch.zeros((B, K_loc, P, 3), device=dev)], dim=-1).reshape(B, K_loc * P, 14).to(dt)
        kv_pts = self.pt_enc(pt_in)
        rel10 = torch.cat([(px / 12.0).unsqueeze(-1), (py / 12.0).unsqueeze(-1), (d_lon / 8.0).clamp(-3.0, 3.0).unsqueeze(-1), (d_lat / 3.0).clamp(-4.0, 4.0).unsqueeze(-1), cos_a.unsqueeze(-1), sin_a.unsqueeze(-1), (dist_p / 12.0).unsqueeze(-1), (torch.log1p(dist_p) / 2.8).unsqueeze(-1), kap.unsqueeze(-1) * 4.0, (v_curv / 10.0).unsqueeze(-1)], dim=-1).reshape(B, 1, K_loc * P, 10).to(dt)
        f8_c = fisher8.float() if fisher8 is not None else torch.zeros((B, 8), device=dev, dtype=torch.float32)
        lm6_c = map_lm6.float() if map_lm6 is not None else torch.zeros((B, 6), device=dev, dtype=torch.float32)
        q_in = torch.cat([x_ego.float(), (H_ego.float() / torch.tensor([10.0, 10.0, 1.0, 1.0, 1.0], device=dev)).flatten(1), st_cur.float() / torch.tensor([10.0, 5.0, 0.3], device=dev), v_ego_vec.float() / 10.0, yr_clean.unsqueeze(-1).float(), f8_c, lm6_c], dim=-1).to(dt)
        q = self.q_proj(q_in).unsqueeze(1)
        q_loc = self.cross(q, kv_pts, rel10, pt_mask).squeeze(1)
        h_in = torch.cat([q_loc.float(), x_ego.float(), st_cur[:, 0:1].float() / 10.0, st_cur[:, 1:2].float() / 5.0, noise_lvl[:, None].float(), gate_noise[:, None].float(), f8_c, lm6_c], dim=-1).to(dt)
        out = self.head(h_in).float()
        n0_c = torch.stack([-h0[:, 1], h0[:, 0]], dim=-1)
        dp_lon_c = torch.tanh(out[:, 0:1] / 1.5) * 1.5
        dp_lat_c = torch.tanh(out[:, 1:2] / 1.2) * 1.2
        dp_ctx = gate_noise[:, None].float() * (dp_lon_c * h0 + dp_lat_c * n0_c)
        dv_ctx = gate_noise.float() * torch.tanh(out[:, 2] / 3.5) * 3.5
        da_ctx = gate_noise.float() * torch.tanh(out[:, 3] / 2.5) * 2.5
        return (dp_ctx, dv_ctx, da_ctx)


class CrossModeBoltzHead(nn.Module):

    def __init__(self, D, heads=4, drop=0.05):
        super().__init__()
        self.h = heads
        self.geom_emb = nn.Sequential(nn.Linear(FUT * 2 + 6, D), nn.SiLU(), nn.Linear(D, D))
        self.pair_mlp = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, heads))
        self.self_blk = GeoTransformerBlock(D, heads, drop=drop, drop_path=0.05)
        self.scene_cross = RelValueCrossBlock(D, heads, c_rel=9, drop=drop, drop_path=0.05)
        self.out = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 1))

    def forward(self, q5, Y5, h_tgt, x_tok, p_tok, h_tok, valid_tok, pair9_fn):
        B = Y5.shape[0]
        dt = q5.dtype
        p_diff = (Y5[:, :, None, :, :] - Y5[:, None, :, :, :]).norm(dim=-1)
        ade_m = p_diff.mean(-1)
        fde_m = p_diff[..., -1]
        eye5 = torch.eye(5, device=Y5.device, dtype=torch.bool).unsqueeze(0)
        mean_d = ade_m.sum(-1, keepdim=True) / 4.0
        min_d = ade_m.masked_fill(eye5, 10000.0).min(-1, keepdim=True).values
        d_end = Y5[:, :, -1, :] - Y5[:, :, -3, :]
        dn = d_end.norm(dim=-1, keepdim=True)
        h_end = torch.where(dn > 0.2, d_end / dn.clamp(min=1e-06), h_tgt[:, None, :].expand(B, 5, 2))
        end_spd = dn / (2.0 * DT * 10.0)
        end_rad = Y5[:, :, -1, :].norm(dim=-1, keepdim=True) / 30.0
        g_in = torch.cat([Y5.flatten(2) / 20.0, h_end, end_spd, end_rad, mean_d / 10.0, min_d / 5.0], dim=-1).to(dt)
        x = q5 + self.geom_emb(g_in)
        rel9 = pair9_fn(Y5[:, :, -1, :], h_end, p_tok, h_tok)
        x = self.scene_cross(x, x_tok, rel9, valid_tok)
        pb = self.pair_mlp(torch.cat([ade_m.unsqueeze(-1) / 8.0, p_diff[..., 5:6] / 10.0, fde_m.unsqueeze(-1) / 16.0], dim=-1).to(dt)).permute(0, 3, 1, 2)
        m5 = torch.ones((B, 5), device=Y5.device, dtype=torch.bool)
        x = self.self_blk(x, x, pb, m5, same_kv=True)
        return self.out(x).float().squeeze(-1)


class PreEncoderPlatoonMapObsLocalizer(nn.Module):

    def __init__(self, D, heads=4, drop=0.05):
        super().__init__()
        self.pt_enc = nn.Sequential(nn.Linear(14, D), nn.SiLU(), nn.Linear(D, D))
        self.nb_enc = nn.Sequential(nn.Linear(12, D), nn.SiLU(), nn.Linear(D, D))
        self.q_proj = nn.Sequential(nn.Linear(HIST * 5 + 3 + 2 + 3 + 6, D), nn.SiLU(), nn.Linear(D, D))
        self.cross = RelValueCrossBlock(D, heads, c_rel=10, drop=drop, drop_path=0.05)
        self.head = nn.Sequential(nn.Linear(D + 5 + 6, D), nn.SiLU(), nn.Linear(D, 4))
        nn.init.normal_(self.head[-1].weight, std=0.0001)
        nn.init.zeros_(self.head[-1].bias)
        self.obs_mlp = nn.Sequential(nn.Linear(13 + N_OCLS, D), nn.SiLU(), nn.Linear(D, 2))
        nn.init.normal_(self.obs_mlp[-1].weight, std=0.0001)
        nn.init.zeros_(self.obs_mlp[-1].bias)

    def forward(self, H_nh, AS, st_cur, v_ag_vec, O_cur, OC, OM, Ln_cur, LF_cur, LM_cur, noise_lvl, gate_noise):
        B, A, _, _ = H_nh.shape
        KL, P, _ = (Ln_cur.shape[1], Ln_cur.shape[2], Ln_cur.shape[3])
        KO = O_cur.shape[1]
        dev = Ln_cur.device
        dt = self.pt_enc[0].weight.dtype
        K_loc = min(18, KL)
        d_mid = torch.where(LM_cur, Ln_cur[:, :, 4, :2].float().norm(dim=-1), torch.full_like(LM_cur, 1000000.0, dtype=torch.float32))
        _, idx_l = d_mid.topk(K_loc, dim=1, largest=False)
        lm_k = LM_cur.gather(1, idx_l)
        Ln_k = Ln_cur.gather(1, idx_l[:, :, None, None].expand(B, K_loc, P, 4)).float()
        LF_k = LF_cur.gather(1, idx_l[:, :, None].expand(B, K_loc, LF_cur.shape[-1])).float()
        tx, ty = (Ln_k[..., 2], Ln_k[..., 3])
        dth = torch.atan2(tx[:, :, 1:] * ty[:, :, :-1] - ty[:, :, 1:] * tx[:, :, :-1], tx[:, :, 1:] * tx[:, :, :-1] + ty[:, :, 1:] * ty[:, :, :-1])
        ds = ((Ln_k[:, :, 1:, :2] - Ln_k[:, :, :-1, :2]).pow(2).sum(dim=-1) + 1e-06).sqrt().clamp(min=0.25)
        kap = (dth / ds).clamp(-0.5, 0.5)
        kap = torch.cat([kap[:, :, :1], kap], dim=2)
        H_ego = H_nh[:, 0]
        u_ego = unit_heading(H_ego[..., 3:5])
        h0 = u_ego[:, -1, :]
        v_h = H_ego[..., 2] > 0.5
        n_val_ego = v_h.float().sum(dim=-1, keepdim=True) / 5.0
        ok_yr = v_h[:, 4] & v_h[:, 2]
        dyaw2 = torch.atan2(u_ego[:, 4, 1] * u_ego[:, 2, 0] - u_ego[:, 4, 0] * u_ego[:, 2, 1], u_ego[:, 4, 0] * u_ego[:, 2, 0] + u_ego[:, 4, 1] * u_ego[:, 2, 1])
        yr_clean = torch.where(ok_yr, dyaw2 / (2.0 * DT), torch.zeros_like(dyaw2))
        px, py = (Ln_k[..., 0], Ln_k[..., 1])
        d_lon = -px * tx - py * ty
        d_lat = px * ty - py * tx
        cos_a = h0[:, 0:1, None] * tx + h0[:, 1:2, None] * ty
        sin_a = h0[:, 0:1, None] * ty - h0[:, 1:2, None] * tx
        dist_p = (px * px + py * py + 1e-08).sqrt()
        same_turn = (yr_clean[:, None, None] * -kap > 0.001).float()
        v_curv = (yr_clean[:, None, None].abs() / kap.abs().clamp(min=0.03)).clamp(max=22.0) * same_turn
        pt_in = torch.cat([(px / 15.0).unsqueeze(-1), (py / 15.0).unsqueeze(-1), tx.unsqueeze(-1), ty.unsqueeze(-1), (d_lon / 10.0).clamp(-3.0, 3.0).unsqueeze(-1), (d_lat / 3.5).clamp(-4.0, 4.0).unsqueeze(-1), cos_a.unsqueeze(-1), sin_a.unsqueeze(-1), (dist_p / 15.0).unsqueeze(-1), kap.unsqueeze(-1) * 4.0, (v_curv / 10.0).unsqueeze(-1), LF_k[:, :, :3].unsqueeze(2).expand(B, K_loc, P, 3) if LF_k.shape[-1] >= 3 else torch.zeros((B, K_loc, P, 3), device=dev)], dim=-1).reshape(B, K_loc * P, 14).to(dt)
        kv_pts = self.pt_enc(pt_in)
        rel_pts = torch.cat([(px / 12.0).unsqueeze(-1), (py / 12.0).unsqueeze(-1), (d_lon / 8.0).clamp(-3.0, 3.0).unsqueeze(-1), (d_lat / 3.0).clamp(-4.0, 4.0).unsqueeze(-1), cos_a.unsqueeze(-1), sin_a.unsqueeze(-1), (dist_p / 12.0).unsqueeze(-1), (torch.log1p(dist_p) / 2.8).unsqueeze(-1), kap.unsqueeze(-1) * 4.0, (v_curv / 10.0).unsqueeze(-1)], dim=-1).reshape(B, 1, K_loc * P, 10).to(dt)
        pt_mask = lm_k.unsqueeze(-1).expand(B, K_loc, P).reshape(B, K_loc * P)
        K_nb = min(16, A - 1)
        nb_valid = H_nh[:, 1:, -1, 2] > 0.5
        nb_p0 = H_nh[:, 1:, -1, :2].float()
        nb_d = torch.where(nb_valid, (nb_p0.pow(2).sum(-1) + 1e-06).sqrt(), torch.full_like(nb_valid, 1000000.0, dtype=torch.float32))
        _, idx_n = nb_d.topk(K_nb, dim=1, largest=False)
        nb_m = nb_valid.gather(1, idx_n)
        p_nb = nb_p0.gather(1, idx_n[:, :, None].expand(B, K_nb, 2))
        h_nb = unit_heading(H_nh[:, 1:, -1, 3:5]).gather(1, idx_n[:, :, None].expand(B, K_nb, 2))
        v_nb = v_ag_vec[:, 1:, :].float().gather(1, idx_n[:, :, None].expand(B, K_nb, 2))
        as_nb = AS[:, 1:, :2].float().gather(1, idx_n[:, :, None].expand(B, K_nb, 2))
        nval_nb = (H_nh[:, 1:, :, 2] > 0.5).float().sum(-1, keepdim=True).gather(1, idx_n.unsqueeze(-1)) / 5.0
        spd_nb = (v_nb.pow(2).sum(-1, keepdim=True) + 1e-08).sqrt()
        cos_nb = (h0[:, 0:1] * h_nb[..., 0] + h0[:, 1:2] * h_nb[..., 1]).unsqueeze(-1)
        sin_nb = (h0[:, 0:1] * h_nb[..., 1] - h0[:, 1:2] * h_nb[..., 0]).unsqueeze(-1)
        dn_nb = (p_nb.pow(2).sum(-1, keepdim=True) + 1e-08).sqrt()
        lon_nb = p_nb[..., 0:1] * h0[:, None, 0:1] + p_nb[..., 1:2] * h0[:, None, 1:2]
        lat_nb = -p_nb[..., 0:1] * h0[:, None, 1:2] + p_nb[..., 1:2] * h0[:, None, 0:1]
        nb_in = torch.cat([p_nb / 20.0, h_nb, v_nb / 10.0, spd_nb / 10.0, as_nb / 5.0, cos_nb, sin_nb, nval_nb], dim=-1).to(dt)
        kv_nb = self.nb_enc(nb_in)
        rel_nb = torch.cat([p_nb / 15.0, (lon_nb / 15.0).clamp(-3.0, 3.0), (lat_nb / 4.0).clamp(-4.0, 4.0), cos_nb, sin_nb, dn_nb / 15.0, torch.log1p(dn_nb) / 3.0, torch.zeros_like(dn_nb), spd_nb / 10.0], dim=-1).unsqueeze(1).to(dt)
        kv_all = torch.cat([kv_pts, kv_nb], dim=1)
        rel_all = torch.cat([rel_pts, rel_nb], dim=2)
        mask_all = torch.cat([pt_mask, nb_m], dim=1).clone()
        mask_all[:, 0] = True
        lon_spd_nb = (v_nb[..., 0:1] * h0[:, None, 0:1] + v_nb[..., 1:2] * h0[:, None, 1:2]).squeeze(-1)
        same_corr_m = nb_m & (cos_nb.squeeze(-1) > 0.84) & (lat_nb.squeeze(-1).abs() < 2.3) & (lon_nb.squeeze(-1) > -24.0) & (lon_nb.squeeze(-1) < 36.0)
        ahead_m = same_corr_m & (lon_nb.squeeze(-1) > 1.0)
        has_lead = ahead_m.any(dim=1, keepdim=True).float()
        lead_d = torch.where(ahead_m, lon_nb.squeeze(-1), torch.full_like(lon_nb.squeeze(-1), 100000.0))
        min_ld, idx_ld = lead_d.min(dim=1, keepdim=True)
        gap_lead = (torch.where(has_lead > 0.5, min_ld, torch.full_like(min_ld, 36.0)) / 25.0).clamp(0.0, 2.0)
        v_lead = (lon_spd_nb.gather(1, idx_ld) * has_lead / 10.0).clamp(-0.5, 2.5)
        sc_f = same_corr_m.float()
        sc_n = sc_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        v_corr_mean = ((lon_spd_nb * sc_f).sum(dim=1, keepdim=True) / sc_n / 10.0).clamp(-0.5, 2.5)
        corr_stop_frac = ((spd_nb.squeeze(-1) < 0.45).float() * sc_f).sum(dim=1, keepdim=True) / sc_n
        ego_chord2s = ((H_ego[:, -1, :2].float() - H_ego[:, 0, :2].float()).norm(dim=-1, keepdim=True) / 15.0).clamp(0.0, 2.5) * (v_h[:, 0:1] & v_h[:, 4:5]).float()
        platoon6 = torch.cat([has_lead, gap_lead, v_lead, v_corr_mean, corr_stop_frac, ego_chord2s], dim=-1)
        q_in = torch.cat([(H_ego.float() / torch.tensor([10.0, 10.0, 1.0, 1.0, 1.0], device=dev)).flatten(1), st_cur.float() / torch.tensor([10.0, 5.0, 0.3], device=dev), v_ag_vec[:, 0].float() / 10.0, yr_clean.unsqueeze(-1).float(), n_val_ego.float(), noise_lvl[:, None].float(), platoon6.float()], dim=-1).to(dt)
        q = self.q_proj(q_in).unsqueeze(1)
        q_ctx = self.cross(q, kv_all, rel_all, mask_all).squeeze(1)
        out = self.head(torch.cat([q_ctx.float(), st_cur[:, 0:1].float() / 10.0, st_cur[:, 1:2].float() / 5.0, n_val_ego.float(), noise_lvl[:, None].float(), gate_noise[:, None].float(), platoon6.float()], dim=-1).to(dt)).float()
        n0_p = torch.stack([-h0[:, 1], h0[:, 0]], dim=-1)
        dp_lon_p = torch.tanh(out[:, 0:1] / 1.5) * 1.5
        dp_lat_p = torch.tanh(out[:, 1:2] / 1.2) * 1.2
        dp_pre = gate_noise[:, None].float() * (dp_lon_p * h0 + dp_lat_p * n0_p)
        dv_pre = gate_noise.float() * torch.tanh(out[:, 2] / 3.5) * 3.5
        da_pre = gate_noise.float() * torch.tanh(out[:, 3] / 2.5) * 2.5
        dp_d = dp_pre.detach()
        O_sh = O_cur[..., :2].float() - dp_d[:, None, :]
        pts_sh = Ln_k[..., :2].reshape(B, K_loc * P, 2) - dp_d[:, None, :]
        pts_t = Ln_k[..., 2:4].reshape(B, K_loc * P, 2)
        diff_ol = O_sh[:, :, None, :] - pts_sh[:, None, :, :]
        dist_ol = (diff_ol.pow(2).sum(-1) + 1e-06).sqrt()
        dist_ol = torch.where(pt_mask[:, None, :], dist_ol, torch.full_like(dist_ol, 100000.0))
        min_dol, idx_ol = dist_ol.min(dim=-1)
        has_l = pt_mask.any(dim=1, keepdim=True).float().unsqueeze(-1)
        near_lxy = pts_sh.gather(1, idx_ol.unsqueeze(-1).expand(B, KO, 2))
        near_lt = pts_t.gather(1, idx_ol.unsqueeze(-1).expand(B, KO, 2))
        rel_ol = (O_sh - near_lxy).clamp(-15.0, 15.0) * has_l
        ocl = F.one_hot((OC - 10).clamp(min=0, max=N_OCLS - 1).long(), N_OCLS).to(dt) * (OC[..., None] >= 0).to(dt)
        ob_in = torch.cat([(O_sh / 20.0).to(dt), O_cur[..., 2:4].to(dt), (O_cur[..., 4:6] / 5.0).to(dt), (rel_ol / 5.0).to(dt), (near_lt * has_l).to(dt), (min_dol.clamp(max=20.0).unsqueeze(-1) / 10.0 * has_l).to(dt), noise_lvl[:, None, None].expand(B, KO, 1).to(dt), gate_noise[:, None, None].expand(B, KO, 1).to(dt), ocl], dim=-1)
        dO_xy = gate_noise[:, None, None].float() * torch.tanh(self.obs_mlp(ob_in).float() / 0.85) * 0.85
        return (dp_pre, dv_pre, da_pre, dO_xy)


class NoisySceneTokenAdapter(nn.Module):

    def __init__(self, D, heads=8, drop=0.05):
        super().__init__()
        self.blk = GeoTransformerBlock(D, heads, drop=drop, drop_path=0.05)
        self.out_proj = nn.Linear(D, D)
        nn.init.normal_(self.out_proj.weight, std=0.0001)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_tok, bias, valid_tok):
        h = self.blk(x_tok, x_tok, bias, valid_tok, same_kv=True)
        return self.out_proj(h - x_tok)


class PreBoltzPointAnchoredCoverHead(nn.Module):

    def __init__(self, D, drop=0.05):
        super().__init__()
        self.corr_logit = nn.Parameter(torch.tensor(0.35))
        self.inf_lon_raw = nn.Parameter(torch.tensor(-1.38))
        self.inf_lat_raw = nn.Parameter(torch.tensor(-1.9))
        self.anc_wp_proj = nn.Linear(2 * D, D // 2)
        self.anc_conv = nn.Sequential(nn.Conv1d(D // 2 + 15, D, kernel_size=3, padding=1), nn.SiLU(), nn.Conv1d(D, D, kernel_size=3, padding=1), nn.SiLU(), nn.Dropout(drop) if drop > 0 else nn.Identity(), nn.Conv1d(D, 2, kernel_size=1))
        nn.init.normal_(self.anc_conv[-1].weight, std=0.0001)
        nn.init.zeros_(self.anc_conv[-1].bias)
        self.strat_emb = nn.Embedding(4, 32)
        self.strat_mlp = nn.Sequential(nn.Linear(2 * D + 32 + FUT * 2 + 2 + 8, D), nn.SiLU(), nn.Linear(D, 4))
        nn.init.normal_(self.strat_mlp[-1].weight, std=0.001)
        nn.init.zeros_(self.strat_mlp[-1].bias)
        self.sec_wp_proj = nn.Linear(2 * D, D // 2)
        self.sec_conv = nn.Sequential(nn.Conv1d(D // 2 + 13, D // 2, kernel_size=3, padding=1), nn.SiLU(), nn.Conv1d(D // 2, 2, kernel_size=1))
        nn.init.normal_(self.sec_conv[-1].weight, std=0.0001)
        nn.init.zeros_(self.sec_conv[-1].bias)
        self.atom_q_norm = nn.LayerNorm(D)
        self.atom_kv_norm = nn.LayerNorm(D)
        self.atom_attn = nn.MultiheadAttention(D, num_heads=4, dropout=drop, batch_first=True)
        self.atom_out = nn.Linear(D, D)
        nn.init.normal_(self.atom_out.weight, std=0.0001)
        nn.init.zeros_(self.atom_out.bias)
        self.q_adapt = nn.Sequential(nn.Linear(2 * D + FUT * 2 + 3, D), nn.SiLU(), nn.Linear(D, D))
        nn.init.normal_(self.q_adapt[-1].weight, std=0.0001)
        nn.init.zeros_(self.q_adapt[-1].bias)

    def _frenet_feats(self, Y_m, x_ego_m, Q_m, proj_layer, h_tgt, pts_xy, pts_t, pts_ok, has_any_l, nbr_fut_scene, valid_ag, noise_lvl):
        B, M, _, _ = Y_m.shape
        dt = proj_layer.weight.dtype
        yf = Y_m.reshape(B, M * FUT, 2)
        dist_lp = ((yf[:, :, None, :] - pts_xy[:, None, :, :]).pow(2).sum(-1) + 1e-06).sqrt()
        dist_lp_m = torch.where(pts_ok[:, None, :], dist_lp, torch.full_like(dist_lp, 100000.0))
        min_d_lp, best_lp = dist_lp_m.min(dim=-1)
        near_xy = pts_xy.gather(1, best_lp.unsqueeze(-1).expand(B, M * FUT, 2)).view(B, M, FUT, 2)
        near_t = pts_t.gather(1, best_lp.unsqueeze(-1).expand(B, M * FUT, 2)).view(B, M, FUT, 2)
        min_d_lp = min_d_lp.view(B, M, FUT, 1)
        rel_lp = (Y_m - near_xy).clamp(-10.0, 10.0) * has_any_l
        v_wp = torch.cat([Y_m[:, :, :1], Y_m[:, :, 1:] - Y_m[:, :, :-1]], dim=2) / DT
        v_norm = (v_wp.pow(2).sum(-1, keepdim=True) + 1e-06).sqrt()
        v_dir = torch.where(v_norm > 0.3, v_wp / v_norm, h_tgt[:, None, None, :].expand(B, M, FUT, 2))
        cos_al = (v_dir[..., 0:1] * near_t[..., 0:1] + v_dir[..., 1:2] * near_t[..., 1:2]) * has_any_l
        sin_al = (v_dir[..., 0:1] * near_t[..., 1:2] - v_dir[..., 1:2] * near_t[..., 0:1]) * has_any_l
        nb_ok = valid_ag[:, 1:]
        dist_nb = ((Y_m[:, :, None, :, :] - nbr_fut_scene[:, None, 1:, :, :]).pow(2).sum(-1) + 1e-06).sqrt()
        dist_nb = torch.where(nb_ok[:, None, :, None], dist_nb, torch.full_like(dist_nb, 30.0))
        min_d_nb = dist_nb.min(dim=2).values.clamp(max=30.0).unsqueeze(-1)
        q_ctx = proj_layer(torch.cat([x_ego_m.to(dt), Q_m.to(dt)], dim=-1)).unsqueeze(2).expand(B, M, FUT, -1)
        nl_wp = noise_lvl[:, None, None, None].expand(B, M, FUT, 1)
        return torch.cat([q_ctx, (Y_m / 25.0).to(dt), (v_wp / 12.0).to(dt), (rel_lp / 4.0).to(dt), (min_d_lp.clamp(max=15.0) / 8.0 * has_any_l).to(dt), (near_t * has_any_l).to(dt), cos_al.to(dt), sin_al.to(dt), (min_d_nb / 15.0).to(dt), nl_wp.to(dt)], dim=-1)

    def forward(self, Y5_base, Q5_base, p_base, x_ego, h_tgt, Ln_use, LM, nbr_fut_scene, valid_ag, noise_lvl, gate_noise, P_all_cat=None, z_all_cat=None, Q_all_cat=None, fisher8=None, sigma_v=None):
        B, M5, _, _ = Y5_base.shape
        dev = Y5_base.device
        dt = self.anc_wp_proj.weight.dtype
        n_tgt = torch.stack([-h_tgt[:, 1], h_tgt[:, 0]], dim=-1)
        K_l = min(16, Ln_use.shape[1])
        d_lmid = torch.where(LM, (Ln_use[:, :, 4, :2].float().pow(2).sum(-1) + 1e-06).sqrt(), torch.full_like(LM, 1000000.0, dtype=torch.float32))
        _, idx_l = d_lmid.topk(K_l, dim=1, largest=False)
        lm_k = LM.gather(1, idx_l)
        Ln_k = Ln_use.gather(1, idx_l[:, :, None, None].expand(B, K_l, Ln_use.shape[2], 4)).float()
        pts_xy = Ln_k[..., :2].reshape(B, K_l * 10, 2)
        pts_t = Ln_k[..., 2:4].reshape(B, K_l * 10, 2)
        pts_ok = lm_k.unsqueeze(-1).expand(B, K_l, 10).reshape(B, K_l * 10)
        has_any_l = pts_ok.any(dim=1).float().view(B, 1, 1, 1)
        y0_raw = Y5_base[:, 0]
        if P_all_cat is not None and z_all_cat is not None:
            pts_w = P_all_cat.float().detach()
            w_w = F.softmax(z_all_cat.float().detach() / 0.95, dim=-1)[:, :, None, None]
        else:
            pts_w = Y5_base.float().detach()
            w_w = (p_base.float() / p_base.float().sum(-1, keepdim=True).clamp(min=1e-06))[:, :, None, None]
        y_mean48 = (pts_w * w_w).sum(dim=1)
        y_weisz = y_mean48
        for _ in range(12):
            dist_w = ((pts_w - y_weisz.unsqueeze(1)).pow(2).sum(-1, keepdim=True) + 0.0001).sqrt()
            inv_dw = w_w / dist_w
            y_weisz = (pts_w * inv_dw).sum(dim=1) / inv_dw.sum(dim=1).clamp(min=1e-06)
        dy_corr = 0.65 * (y_weisz - y0_raw) + 0.35 * (y_mean48 - y0_raw)
        if Q_all_cat is not None:
            qa_in = self.atom_q_norm(Q5_base.to(dt))
            kva_in = self.atom_kv_norm(Q_all_cat.to(dt))
            qa_pool, _ = self.atom_attn(qa_in, kva_in, kva_in, need_weights=False)
            Q5_enriched = Q5_base + self.atom_out(qa_pool)
        else:
            Q5_enriched = Q5_base
        wp0_base = self._frenet_feats((y0_raw + 0.75 * dy_corr).unsqueeze(1), x_ego.unsqueeze(1), Q5_enriched[:, 0:1], self.anc_wp_proj, h_tgt, pts_xy, pts_t, pts_ok, has_any_l, nbr_fut_scene, valid_ag, noise_lvl).squeeze(1)
        wp0_in = torch.cat([wp0_base, (dy_corr / 3.0).to(dt)], dim=-1).permute(0, 2, 1)
        dy0_loc = torch.tanh(self.anc_conv(wp0_in).permute(0, 2, 1).float() / 3.2) * 3.2
        dy0_fren = dy0_loc[..., 0:1] * h_tgt[:, None, :] + dy0_loc[..., 1:2] * n_tgt[:, None, :]
        dy0 = (torch.sigmoid(self.corr_logit) * dy_corr + dy0_fren).unsqueeze(1)
        cone_scale = 0.12 + 0.88 * gate_noise[:, None, None, None].float()
        diff_sec = Y5_base[:, 1:] - y0_raw.unsqueeze(1)
        diff_lon = (diff_sec * h_tgt[:, None, None, :]).sum(-1, keepdim=True)
        diff_lat = (diff_sec * n_tgt[:, None, None, :]).sum(-1, keepdim=True)
        d_inf_lon = F.softplus(self.inf_lon_raw).clamp(max=0.5) * diff_lon
        d_inf_lat = F.softplus(self.inf_lat_raw).clamp(max=0.38) * diff_lat
        dy_inflate = d_inf_lon * h_tgt[:, None, None, :] + d_inf_lat * n_tgt[:, None, None, :]
        q_sec = Q5_enriched[:, 1:]
        q_top = Q5_base[:, 0:1].expand(B, 4, -1)
        s_id = self.strat_emb(torch.arange(4, device=dev)).unsqueeze(0).expand(B, 4, -1)
        rel_y_sec = (Y5_base[:, 1:] + dy_inflate - (y0_raw + dy0.detach().squeeze(1)).unsqueeze(1)).flatten(2) / 15.0
        f8_s = (fisher8.float() if fisher8 is not None else torch.zeros((B, 8), device=dev, dtype=torch.float32)).unsqueeze(1).expand(B, 4, 8)
        sigv_s = (sigma_v.float() if sigma_v is not None else torch.zeros((B,), device=dev, dtype=torch.float32)).clamp(0.0, 2.2).unsqueeze(1)
        dv_cap = 1.35 + 0.9 * sigv_s
        nl_4 = torch.stack([noise_lvl, gate_noise], dim=-1).unsqueeze(1).expand(B, 4, 2)
        st_raw = self.strat_mlp(torch.cat([q_sec.to(dt), q_top.to(dt), s_id.to(dt), rel_y_sec.to(dt), nl_4.to(dt), f8_s.to(dt)], dim=-1)).float()
        dp_lon = torch.tanh(st_raw[..., 0] / 1.55) * 1.55
        dp_lat = torch.tanh(st_raw[..., 1] / 0.85) * 0.85
        dv_lon = torch.tanh(st_raw[..., 2] / dv_cap) * dv_cap
        dv_lat = torch.tanh(st_raw[..., 3] / 0.6) * 0.6
        tt = (torch.arange(1, FUT + 1, device=dev, dtype=torch.float32) * DT).view(1, 1, FUT)
        t_eff = tt / (1.0 + 0.08 * tt)
        dlon_t = dp_lon.unsqueeze(-1) + dv_lon.unsqueeze(-1) * t_eff
        dlat_t = dp_lat.unsqueeze(-1) + dv_lat.unsqueeze(-1) * t_eff
        dy_strat = dy_inflate + dlon_t.unsqueeze(-1) * h_tgt[:, None, None, :] + dlat_t.unsqueeze(-1) * n_tgt[:, None, None, :]
        y_sec_mid = Y5_base[:, 1:] + cone_scale * dy_strat
        wps_in = self._frenet_feats(y_sec_mid, x_ego.unsqueeze(1).expand(B, 4, -1), q_sec, self.sec_wp_proj, h_tgt, pts_xy, pts_t, pts_ok, has_any_l, nbr_fut_scene, valid_ag, noise_lvl)
        dys_fren = torch.tanh(self.sec_conv(wps_in.reshape(B * 4, FUT, -1).permute(0, 2, 1)).permute(0, 2, 1).float() / 1.05) * 1.05
        dy_sec = cone_scale * dy_strat + dys_fren.view(B, 4, FUT, 2)
        dY = torch.cat([dy0, dy_sec], dim=1)
        is_anc_flag = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=dev, dtype=dt).view(1, 5, 1).expand(B, 5, 1)
        nl_m = torch.stack([noise_lvl, gate_noise], dim=-1).unsqueeze(1).expand(B, M5, 2)
        xe5 = x_ego.unsqueeze(1).expand(B, M5, -1)
        dQ = Q5_enriched - Q5_base + self.q_adapt(torch.cat([Q5_enriched.to(dt), xe5.to(dt), (dY.flatten(2) / 2.0).to(dt), nl_m.to(dt), is_anc_flag], dim=-1))
        return (dY, dQ)


class _SingleGroupMapBaryBlock(nn.Module):

    def __init__(self, D, M_grp, D_b=64, heads_b=4, drop=0.05):
        super().__init__()
        self.M_grp = M_grp
        self.D_b = D_b
        self.heads_b = heads_b
        self.dh = D_b // heads_b
        self.t_emb = nn.Embedding(FUT, 16)
        self.q_proj = nn.Sequential(nn.Linear(2 * D + 16 + 4 + 2, D), nn.SiLU(), nn.Linear(D, D_b))
        self.k_proj = nn.Sequential(nn.Linear(16, D_b), nn.SiLU(), nn.Linear(D_b, D_b))
        self.geom_bias = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, heads_b))
        self.fren_conv = nn.Sequential(nn.Conv1d(2 * D_b + 2, D_b, kernel_size=3, padding=1), nn.SiLU(), nn.Dropout(drop) if drop > 0 else nn.Identity(), nn.Conv1d(D_b, 2, kernel_size=1))
        nn.init.normal_(self.fren_conv[-1].weight, std=0.0001)
        nn.init.zeros_(self.fren_conv[-1].bias)
        self.gate_mlp = nn.Sequential(nn.Linear(2 * D_b + 3, D_b), nn.SiLU(), nn.Linear(D_b, 1))
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.001)
        nn.init.constant_(self.gate_mlp[-1].bias, -0.35)
        self.q_upd = nn.Sequential(nn.Linear(D + D_b + FUT * 2, D), nn.SiLU(), nn.Linear(D, D))
        nn.init.normal_(self.q_upd[-1].weight, std=0.0001)
        nn.init.zeros_(self.q_upd[-1].bias)

    def forward(self, Y_grp, Q_grp, x_ego, h_tgt, P_xy, T_xy, K_intr, pts_ok, has_map, noise_lvl, gate_noise):
        B, M, _, _ = Y_grp.shape
        J = P_xy.shape[1]
        dev = Y_grp.device
        dt = self.q_proj[0].weight.dtype
        v_wp = torch.cat([Y_grp[:, :, :1], Y_grp[:, :, 1:] - Y_grp[:, :, :-1]], dim=2) / DT
        v_norm = (v_wp.pow(2).sum(-1, keepdim=True) + 1e-06).sqrt()
        v_dir = torch.where(v_norm > 0.3, v_wp / v_norm, h_tgt[:, None, None, :].expand(B, M, FUT, 2))
        te = self.t_emb(torch.arange(FUT, device=dev)).view(1, 1, FUT, 16).expand(B, M, FUT, 16)
        xe = x_ego.view(B, 1, 1, -1).expand(B, M, FUT, -1)
        qm = Q_grp.unsqueeze(2).expand(B, M, FUT, -1)
        nl2 = torch.stack([noise_lvl, gate_noise], dim=-1).view(B, 1, 1, 2).expand(B, M, FUT, 2)
        q_mt = self.q_proj(torch.cat([qm.to(dt), xe.to(dt), te.to(dt), (Y_grp / 25.0).to(dt), (v_wp / 12.0).to(dt), nl2.to(dt)], dim=-1))
        k_j = self.k_proj(K_intr.to(dt))
        Q_len = M * FUT
        q_h = q_mt.reshape(B, Q_len, self.heads_b, self.dh).permute(0, 2, 1, 3)
        k_h = k_j.reshape(B, J, self.heads_b, self.dh).permute(0, 2, 1, 3)
        att_sem = torch.matmul(q_h.float(), k_h.float().transpose(-1, -2)) / self.dh ** 0.5
        yf = Y_grp.float().reshape(B, Q_len, 2)
        vf = v_dir.float().reshape(B, Q_len, 2)
        dp = yf[:, :, None, :] - P_xy[:, None, :, :]
        dist_mj = (dp.pow(2).sum(-1) + 1e-06).sqrt()
        d_lon = dp[..., 0] * T_xy[:, None, :, 0] + dp[..., 1] * T_xy[:, None, :, 1]
        d_lat = -dp[..., 0] * T_xy[:, None, :, 1] + dp[..., 1] * T_xy[:, None, :, 0]
        cos_v = vf[:, :, None, 0] * T_xy[:, None, :, 0] + vf[:, :, None, 1] * T_xy[:, None, :, 1]
        sin_v = vf[:, :, None, 0] * T_xy[:, None, :, 1] - vf[:, :, None, 1] * T_xy[:, None, :, 0]
        gn_qj = gate_noise.float().view(B, 1, 1, 1).expand(B, Q_len, J, 1)
        g_in = torch.cat([(d_lon / 10.0).clamp(-3.5, 3.5).unsqueeze(-1), (d_lat / 3.0).clamp(-4.0, 4.0).unsqueeze(-1), (dist_mj / 12.0).clamp(max=4.0).unsqueeze(-1), (torch.log1p(dist_mj) / 2.8).unsqueeze(-1), cos_v.unsqueeze(-1), sin_v.unsqueeze(-1), gn_qj], dim=-1).to(dt)
        att_geom = self.geom_bias(g_in).permute(0, 3, 1, 2).float()
        ok_safe = pts_ok.clone()
        ok_safe[:, 0] = True
        logits_att = (att_sem + att_geom).masked_fill(~ok_safe[:, None, None, :], -10000.0)
        A = F.softmax(logits_att, dim=-1).mean(dim=1).view(B, M, FUT, J)
        P_bary = torch.einsum('bmtj,bjc->bmtc', A, P_xy)
        T_bary = unit_heading(torch.einsum('bmtj,bjc->bmtc', A, T_xy))
        N_bary = torch.stack([-T_bary[..., 1], T_bary[..., 0]], dim=-1)
        K_bar = torch.einsum('bmtj,bjd->bmtd', A.to(dt), k_j)
        rel_b = Y_grp.float() - P_bary
        rel_lon = ((rel_b * T_bary).sum(-1, keepdim=True).clamp(-15.0, 15.0) / 5.0).to(dt)
        rel_lat = ((rel_b * N_bary).sum(-1, keepdim=True).clamp(-10.0, 10.0) / 2.5).to(dt)
        c_in = torch.cat([q_mt, K_bar, rel_lon, rel_lat], dim=-1).reshape(B * M, FUT, -1).permute(0, 2, 1)
        df_raw = self.fren_conv(c_in).permute(0, 2, 1).float().view(B, M, FUT, 2)
        d_fren = torch.tanh(df_raw[..., 0:1] / 2.4) * 2.4 * T_bary + torch.tanh(df_raw[..., 1:2] / 1.5) * 1.5 * N_bary
        Y_bary = P_bary + d_fren
        dist_ok = torch.where(pts_ok[:, None, :], dist_mj, torch.full_like(dist_mj, 100000.0))
        min_d = dist_ok.min(dim=-1).values.view(B, M, FUT, 1)
        prox_w = torch.sigmoid((7.5 - min_d) / 1.5)
        has_f = has_map.float().view(B, 1, 1, 1)
        g_raw = self.gate_mlp(torch.cat([q_mt, K_bar, (min_d.clamp(max=15.0) / 8.0).to(dt), nl2.to(dt)], dim=-1)).float()
        g_ceil = 0.28 + 0.57 * gate_noise.float().view(B, 1, 1, 1)
        g = has_f * prox_w * g_ceil * torch.sigmoid(g_raw)
        Y_new = Y_grp.float() + g * (Y_bary - Y_grp.float())
        dQ_grp = self.q_upd(torch.cat([Q_grp.to(dt), K_bar.mean(dim=2), ((Y_new - Y_grp.float()).flatten(2) / 2.0).to(dt)], dim=-1))
        return (Y_new, dQ_grp, Y_bary, min_d)


class AffineEquivariantMapBarycenterHead(nn.Module):

    def __init__(self, D, drop=0.05):
        super().__init__()
        self.rb_pv_logit = nn.Parameter(torch.tensor(-0.2))
        self.anc_blk = _SingleGroupMapBaryBlock(D, M_grp=1, D_b=64, heads_b=4, drop=drop)
        self.sec_blk = _SingleGroupMapBaryBlock(D, M_grp=4, D_b=64, heads_b=4, drop=drop)

    def forward(self, Y5_mid, Q5_mid, x_ego, h_tgt, Ln_raw, LF, LM, total_shift, noise_lvl, gate_noise):
        B, KL, P, _ = Ln_raw.shape
        dev = Y5_mid.device
        Ln_live_xy = Ln_raw[..., :2].float() - total_shift[:, None, None, :]
        d_mid = torch.where(LM, (Ln_live_xy[:, :, 4, :].detach().pow(2).sum(-1) + 1e-06).sqrt(), torch.full_like(LM, 1000000.0, dtype=torch.float32))
        K_m = min(24, KL)
        _, idx_m = d_mid.topk(K_m, dim=1, largest=False)
        lm_m = LM.gather(1, idx_m)
        P_k = Ln_live_xy.gather(1, idx_m[:, :, None, None].expand(B, K_m, P, 2))
        T_k = unit_heading(Ln_raw[..., 2:4].float().gather(1, idx_m[:, :, None, None].expand(B, K_m, P, 2)))
        LF_k = LF.float().gather(1, idx_m[:, :, None].expand(B, K_m, LF.shape[-1]))
        if LF_k.shape[-1] < 10:
            LF_k = F.pad(LF_k, (0, 10 - LF_k.shape[-1]))
        else:
            LF_k = LF_k[..., :10]
        s_prog = torch.linspace(0.0, 1.0, P, device=dev, dtype=torch.float32).view(1, 1, P, 1).expand(B, K_m, P, 1)
        t_prev = torch.cat([T_k[:, :, :1], T_k[:, :, :-1]], dim=2)
        t_next = torch.cat([T_k[:, :, 1:], T_k[:, :, -1:]], dim=2)
        kap = (t_prev[..., 0] * t_next[..., 1] - t_prev[..., 1] * t_next[..., 0]).unsqueeze(-1) * 4.0
        cos_h = (T_k[..., 0] * h_tgt[:, None, None, 0] + T_k[..., 1] * h_tgt[:, None, None, 1]).unsqueeze(-1)
        sin_h = (T_k[..., 0] * h_tgt[:, None, None, 1] - T_k[..., 1] * h_tgt[:, None, None, 0]).unsqueeze(-1)
        l_len = ((P_k[:, :, -1, :] - P_k[:, :, 0, :]).norm(dim=-1, keepdim=True).unsqueeze(2).expand(B, K_m, P, 1) / 20.0).clamp(max=3.0)
        lf_exp = LF_k.unsqueeze(2).expand(B, K_m, P, 10)
        K_intr = torch.cat([s_prog, kap, kap.abs(), cos_h, sin_h, l_len, lf_exp], dim=-1).reshape(B, K_m * P, 16)
        P_xy = P_k.reshape(B, K_m * P, 2)
        T_xy = T_k.reshape(B, K_m * P, 2)
        pts_ok = lm_m.unsqueeze(-1).expand(B, K_m, P).reshape(B, K_m * P)
        has_map = pts_ok.any(dim=1)
        Y0, dQ0, Y_bary0, min_d0 = self.anc_blk(Y5_mid[:, 0:1], Q5_mid[:, 0:1], x_ego, h_tgt, P_xy, T_xy, K_intr, pts_ok, has_map, noise_lvl, gate_noise)
        Ys, dQs, _, _ = self.sec_blk(Y5_mid[:, 1:5], Q5_mid[:, 1:5], x_ego, h_tgt, P_xy, T_xy, K_intr, pts_ok, has_map, noise_lvl, gate_noise)
        Y5_fin = torch.cat([Y0, Ys], dim=1)
        Q5_fin = Q5_mid + torch.cat([dQ0, dQs], dim=1).to(Q5_mid.dtype)
        bary0_valid = (has_map[:, None] & (min_d0.squeeze(1).squeeze(-1) < 5.5)).float()
        return (Y5_fin, Q5_fin, Y_bary0.squeeze(1), bary0_valid)


class NoisyBoltzLogitAdapter(nn.Module):

    def __init__(self, D):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D + FUT * 2 + 2, D), nn.SiLU(), nn.Linear(D, 1))
        nn.init.normal_(self.net[-1].weight, std=0.0001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, Q5_fin, Y5_fin, noise_lvl, gate_noise):
        B, M5, _ = Q5_fin.shape
        dt = self.net[0].weight.dtype
        nl = torch.stack([noise_lvl, gate_noise], dim=-1).unsqueeze(1).expand(B, M5, 2)
        inp = torch.cat([Q5_fin.to(dt), (Y5_fin.flatten(2) / 20.0).to(dt), nl.to(dt)], dim=-1)
        return self.net(inp).float().squeeze(-1)


class GatedBackbone(nn.Module):

    def __init__(self, hp, D=160, L_enc=3, M_sub=8, L_ref=2, n_subheads=6, heads=8, drop=0.06, drop_path=0.16, prob_loss='boltzmann'):
        super().__init__()
        self.D = D
        self.M_sub = M_sub
        self.L_ref = L_ref
        self.n_subheads = n_subheads
        self.h = heads
        self.prob_loss = prob_loss
        self.register_buffer('etype_vec', torch.tensor(ETYPE_VEC, dtype=torch.long))
        self.register_buffer('perms5', torch.tensor(PERMS5_NP, dtype=torch.long))
        self.denoiser = GatedHeadingSmoother(hp)
        self.agent_enc = HybridAgentEncoder(D)
        self.lane_enc = HybridLaneEncoder(12, D)
        self.me_enc = HybridLaneEncoder(11, D)
        self.obs_enc = nn.Sequential(nn.Linear(7 + N_OCLS, 2 * D), nn.SiLU(), nn.Linear(2 * D, D))
        self.tok_type = nn.Embedding(5, D)
        self.bmkd_mlp = nn.Sequential(nn.Linear(HIST * 5 + 3 + 2 + 1 + 12 + 8 + 6, D), nn.SiLU(), nn.Linear(D, 4))
        nn.init.normal_(self.bmkd_mlp[-1].weight, std=0.0001)
        nn.init.zeros_(self.bmkd_mlp[-1].bias)
        self.pre_loc = PreEncoderPlatoonMapObsLocalizer(D, heads=min(heads, 4), drop=drop)
        self.pair_mlp = nn.Sequential(nn.Linear(9, 64), nn.SiLU(), nn.Linear(64, heads))
        self.multirel_mlp = nn.Sequential(nn.Linear(3 * heads, 2 * heads), nn.SiLU(), nn.Linear(2 * heads, heads))
        nn.init.zeros_(self.multirel_mlp[-1].weight)
        nn.init.zeros_(self.multirel_mlp[-1].bias)
        self.etype_emb = nn.Embedding(5, heads, padding_idx=0)
        nn.init.zeros_(self.etype_emb.weight)
        dpr = [drop_path * i / max(L_enc - 1, 1) for i in range(L_enc)]
        self.enc = nn.ModuleList([GeoTransformerBlock(D, heads, drop=drop, drop_path=dpr[i]) for i in range(L_enc)])
        self.tok_adapter = NoisySceneTokenAdapter(D, heads=heads, drop=drop)
        self.nbr_fut_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, FUT * 2))
        nn.init.normal_(self.nbr_fut_head[-1].weight, std=0.0001)
        nn.init.zeros_(self.nbr_fut_head[-1].bias)
        self.curve_loc = DensePolylineCurveLocalizer(D, heads=min(heads, 4), drop=drop)
        self.branches = nn.ModuleList([RefinementBranch(D, M_sub, L_ref, heads, drop=drop, drop_path=drop_path) for _ in range(n_subheads)])
        self.frenet5_ref = PreBoltzPointAnchoredCoverHead(D, drop=drop)
        self.map_bary_head = AffineEquivariantMapBarycenterHead(D, drop=drop)
        self.boltz_head = CrossModeBoltzHead(D, heads=min(heads, 4), drop=drop)
        self.boltz_adapter = NoisyBoltzLogitAdapter(D)
        self.all_logit = mlp(D, D, 1)

    def noisy_adapter_module_names(self):
        return ('bmkd_mlp', 'pre_loc', 'tok_adapter', 'curve_loc', 'frenet5_ref', 'map_bary_head', 'boltz_adapter')

    def _edge_types(self, LE):
        B, K, _ = LE.shape
        idx = LE.long().clone()
        idx[(idx < 0) | (idx >= K)] = K
        E = torch.zeros((B, K, K + 1), dtype=torch.long, device=LE.device)
        E.scatter_(2, idx, self.etype_vec.view(1, 1, 8).expand(B, K, 8))
        return E[..., :K]

    def _pair_geom9(self, p_q, h_q, p_k, h_k):
        rel6 = se2_rel_features(p_q, h_q, p_k, h_k)
        dp_scene = (p_k[:, None, :, :].float() - p_q[:, :, None, :].float()) / 20.0
        dot_h = h_q[..., 0:1].float().unsqueeze(2) * h_k[..., 0:1].float().unsqueeze(1) + h_q[..., 1:2].float().unsqueeze(2) * h_k[..., 1:2].float().unsqueeze(1)
        return torch.cat([rel6, dp_scene, dot_h], dim=-1)

    def _waypoint_rel_geom14(self, P_cur, h_tgt, p_tok, h_tok, nbr_fut_scene, Ln, O, ME=None):
        B, M, _, _ = P_cur.shape
        p2 = P_cur[:, :, 2, :].float()
        p6 = P_cur[:, :, 5, :].float()
        p12 = P_cur[:, :, 11, :].float()
        d_end = p12 - P_cur[:, :, 9, :].float()
        dn = d_end.norm(dim=-1, keepdim=True)
        h_end = torch.where(dn > 0.2, d_end / dn.clamp(min=1e-06), h_tgt[:, None, :].expand(B, M, 2))
        if ME is not None and ME.shape[1] > 0:
            tok_st = torch.cat([nbr_fut_scene[:, :, 2, :].float(), O[..., :2].float(), Ln[:, :, 0, :2].float(), ME[:, :, 0, :2].float()], dim=1)
            tok_mid = torch.cat([nbr_fut_scene[:, :, 5, :].float(), O[..., :2].float(), Ln[:, :, 4, :2].float(), ME[:, :, 4, :2].float()], dim=1)
            tok_end = torch.cat([nbr_fut_scene[:, :, 11, :].float(), O[..., :2].float(), Ln[:, :, 9, :2].float(), ME[:, :, 9, :2].float()], dim=1)
        else:
            tok_st = torch.cat([nbr_fut_scene[:, :, 2, :].float(), O[..., :2].float(), Ln[:, :, 0, :2].float()], dim=1)
            tok_mid = torch.cat([nbr_fut_scene[:, :, 5, :].float(), O[..., :2].float(), Ln[:, :, 4, :2].float()], dim=1)
            tok_end = torch.cat([nbr_fut_scene[:, :, 11, :].float(), O[..., :2].float(), Ln[:, :, 9, :2].float()], dim=1)
        dp_st = (tok_st[:, None, :, :] - p2[:, :, None, :]) / 12.0
        dp_mid = (tok_mid[:, None, :, :] - p6[:, :, None, :]) / 15.0
        dp_end = (tok_end[:, None, :, :] - p12[:, :, None, :]) / 18.0
        d_mid = (dp_mid.pow(2).sum(dim=-1, keepdim=True) + 1e-08).sqrt()
        d_end_n = (dp_end.pow(2).sum(dim=-1, keepdim=True) + 1e-08).sqrt()
        rel6 = se2_rel_features(p12, h_end, p_tok, h_tok)
        return torch.cat([rel6, dp_st, dp_mid, dp_end, d_mid, d_end_n], dim=-1)

    def align_5modes_exact(self, P_ref, P_other, Q_other=None):
        B = P_ref.shape[0]
        diff = (P_ref[:, :, None, :, :] - P_other[:, None, :, :, :]).norm(dim=-1)
        C = diff.mean(-1) + 0.2 * diff[..., -1]
        C_flat = C.reshape(B, 25)
        lin_idx = (torch.arange(5, device=P_ref.device).view(1, 5) * 5 + self.perms5).view(1, 120, 5).expand(B, 120, 5)
        costs = C_flat.gather(1, lin_idx.reshape(B, 600)).view(B, 120, 5).sum(dim=-1)
        best_p = costs.argmin(dim=1)
        perm = self.perms5[best_p]
        P_aligned = P_other.gather(1, perm[:, :, None, None].expand(B, 5, FUT, 2))
        if Q_other is None:
            return P_aligned
        Q_aligned = Q_other.gather(1, perm[:, :, None].expand(B, 5, Q_other.shape[-1]))
        return (P_aligned, Q_aligned)

    def forward_full(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None):
        B, A = H5.shape[:2]
        KO, KL = (O.shape[1], Ln.shape[1])
        has_me = ME is not None and ME.shape[1] > 0
        KME = ME.shape[1] if has_me else 0
        H_nh, st_nh, v_ag_vec, off2, s2_hat = self.denoiser(H5, AS)
        st_use = st_nh if st_nh is not None else state
        O_eb = O.clone()
        O_eb[..., :2] = torch.where(OM[..., None], O[..., :2] - off2[:, None, :], torch.zeros_like(O[..., :2]))
        Ln_eb = Ln.clone()
        Ln_eb[..., :2] = Ln[..., :2] - off2[:, None, None, :]
        ME_eb = None
        if has_me:
            ME_eb = ME.clone()
            ME_eb[..., :2] = torch.where(MEM[:, :, None, None], ME[..., :2] - off2[:, None, None, :], torch.zeros_like(ME[..., :2]))
        noise_lvl = torch.log1p(s2_hat / 0.05)
        gate_noise = torch.tanh((s2_hat / 0.04).clamp(min=0.0))
        has_noisy = bool((gate_noise > 0.0001).any())
        if has_noisy:
            dt_b = self.bmkd_mlp[0].weight.dtype
            h0_bm = unit_heading(H_nh[:, 0, -1, 3:5])
            n0_bm = torch.stack([-h0_bm[:, 1], h0_bm[:, 0]], dim=-1)
            off2_fren = torch.cat([(off2 * h0_bm).sum(-1, keepdim=True), (off2 * n0_bm).sum(-1, keepdim=True)], dim=-1) / 1.5
            v5_ego = (H5[:, 0, :, 2:3] > 0.5).float()
            raw_res_xy = (H5[:, 0, :, :2].float() - (H_nh[:, 0, :, :2].float() + off2[:, None, :])) * v5_ego
            raw_res_fren = torch.cat([(raw_res_xy * h0_bm[:, None, :]).sum(-1), (raw_res_xy * n0_bm[:, None, :]).sum(-1)], dim=-1).clamp(-4.0, 4.0) / 1.5
            bmkd_in = torch.cat([(H_nh[:, 0].float() / torch.tensor([10.0, 10.0, 1.0, 1.0, 1.0], device=H5.device)).flatten(1), st_use.float() / torch.tensor([10.0, 5.0, 0.3], device=H5.device), v_ag_vec[:, 0].float() / 10.0, noise_lvl[:, None].float(), off2_fren, raw_res_fren, self.denoiser.last_fisher8.float(), extract_static_map_landmarks6(ME_eb, MEF, MEM, LX, LM, h0_bm)], dim=-1).to(dt_b)
            raw_loc = self.bmkd_mlp(bmkd_in).float()
            v_bmkd_cap = 2.5 + 1.15 * self.denoiser.last_sigma_v.float().clamp(max=2.0)
            p0_hat = gate_noise[:, None] * (torch.tanh(raw_loc[:, 0:1] / 1.5) * 1.5 * h0_bm + torch.tanh(raw_loc[:, 1:2] / 1.2) * 1.2 * n0_bm)
            v0_bmkd = (st_use[:, 0] + gate_noise * torch.tanh(raw_loc[:, 2] / v_bmkd_cap) * v_bmkd_cap).clamp(min=0.0)
            a0_bmkd = (st_use[:, 1] + gate_noise * torch.tanh(raw_loc[:, 3] / 2.0) * 2.0).clamp(-6.0, 6.0)
            st_bmkd = torch.stack([v0_bmkd, a0_bmkd, st_use[:, 2]], dim=-1)
            p0_d = p0_hat.detach()
            H_b = H_nh.clone()
            v_all = H_b[..., 2:3] > 0.5
            H_b[..., :2] = torch.where(v_all, H_b[..., :2] - p0_d[:, None, None, :], torch.zeros_like(H_b[..., :2]))
            O_b = O_eb.clone()
            O_b[..., :2] = torch.where(OM[..., None], O_eb[..., :2] - p0_d[:, None, :], torch.zeros_like(O_eb[..., :2]))
            Ln_b = Ln_eb.clone()
            Ln_b[..., :2] = torch.where(LM[:, :, None, None], Ln_eb[..., :2] - p0_d[:, None, None, :], torch.zeros_like(Ln_eb[..., :2]))
            dp_pre, dv_pre, da_pre, dO_xy = self.pre_loc(H_b, AS, st_bmkd, v_ag_vec, O_b, OC, OM, Ln_b, LF, LM, noise_lvl, gate_noise)
            st_use = torch.stack([(st_bmkd[:, 0] + dv_pre).clamp(min=0.0), (st_bmkd[:, 1] + da_pre).clamp(-6.0, 6.0), st_bmkd[:, 2]], dim=-1)
            h_ego0 = unit_heading(H_b[:, 0, -1, 3:5])
            v_ag_use = v_ag_vec.clone()
            v_ag_use[:, 0, :] = st_use[:, 0:1] * h_ego0
            dp_pre_d = dp_pre.detach()
            H_use = H_b.clone()
            H_use[..., :2] = torch.where(v_all, H_b[..., :2] - dp_pre_d[:, None, None, :], torch.zeros_like(H_b[..., :2]))
            O_denoised_world = O_b[..., :2].float() - dp_pre_d[:, None, :] + dO_xy
            O_use = O_b.clone()
            O_use[..., :2] = torch.where(OM[..., None], O_denoised_world, torch.zeros_like(O_denoised_world))
            Ln_use = Ln_b.clone()
            Ln_use[..., :2] = torch.where(LM[:, :, None, None], Ln_b[..., :2] - dp_pre_d[:, None, None, :], torch.zeros_like(Ln_b[..., :2]))
            ME_use = None
            if has_me:
                ME_use = ME_eb.clone()
                ME_use[..., :2] = torch.where(MEM[:, :, None, None], ME_eb[..., :2] - (p0_d + dp_pre_d)[:, None, None, :], torch.zeros_like(ME_eb[..., :2]))
            pre_shift = off2 + p0_hat + dp_pre
            O_pred_noisy_frame = torch.where(OM[..., None], O_denoised_world + pre_shift.detach()[:, None, :], torch.zeros_like(O_denoised_world))
        else:
            H_use, O_use, Ln_use, ME_use = (H_nh, O_eb, Ln_eb, ME_eb)
            v_ag_use = v_ag_vec
            pre_shift = off2
            O_pred_noisy_frame = O[..., :2].float()
        valid_ag = H_use[:, :, -1, 2] > 0.5
        valid_ag[:, 0] = True
        x_ag, p_ag, h_ag = self.agent_enc(H_use, AS, st_use, v_ag_use, noise_lvl)
        LF_ext = torch.cat([LF, LX], dim=-1) if LX is not None else torch.cat([LF, torch.zeros((B, KL, 2), device=H5.device, dtype=LF.dtype)], dim=-1)
        x_ln, p_ln, h_ln = self.lane_enc(Ln_use, LF_ext)
        dt = x_ag.dtype
        ocl = F.one_hot((OC - 10).clamp(min=0, max=N_OCLS - 1).long(), N_OCLS).to(dt) * (OC[..., None] >= 0).to(dt)
        p_ob = O_use[..., :2].float()
        h_ob = unit_heading(O_use[..., 2:4])
        nl_ob = noise_lvl[:, None, None].to(dt).expand(B, KO, 1)
        x_ob = self.obs_enc(torch.cat([(O_use[..., :2] / 20.0).to(dt), O_use[..., 2:4].to(dt), (O_use[..., 4:6] / 5.0).to(dt), nl_ob, ocl], dim=-1))
        ag_type = torch.cat([self.tok_type.weight[0:1], self.tok_type.weight[1:2].expand(A - 1, -1)], dim=0).unsqueeze(0)
        x_ag = x_ag + ag_type
        x_ob = x_ob + self.tok_type.weight[2].view(1, 1, self.D)
        x_ln = x_ln + self.tok_type.weight[3].view(1, 1, self.D)
        if has_me:
            x_me, p_me, h_me = self.me_enc(ME_use, MEF)
            x_me = x_me + self.tok_type.weight[4].view(1, 1, self.D)
            x_tok = torch.cat([x_ag, x_ob, x_ln, x_me], dim=1)
            p_tok = torch.cat([p_ag, p_ob, p_ln, p_me], dim=1)
            h_tok = torch.cat([h_ag, h_ob, h_ln, h_me], dim=1)
            valid_tok = torch.cat([valid_ag, OM, LM, MEM], dim=1)
        else:
            x_tok = torch.cat([x_ag, x_ob, x_ln], dim=1)
            p_tok = torch.cat([p_ag, p_ob, p_ln], dim=1)
            h_tok = torch.cat([h_ag, h_ob, h_ln], dim=1)
            valid_tok = torch.cat([valid_ag, OM, LM], dim=1)
        rel9 = self._pair_geom9(p_tok, h_tok, p_tok, h_tok).to(dt)
        bias = self.pair_mlp(rel9).permute(0, 3, 1, 2)
        b_ag = bias[:, :, :A, :A].float().masked_fill(~valid_ag[:, None, None, :], -10000.0)
        P_ag = F.softmax(b_ag / 2.0, dim=-1) * valid_ag[:, None, :, None].float()
        M_infd = torch.matmul(P_ag, P_ag.transpose(-1, -2))
        M_infg = torch.matmul(P_ag.transpose(-1, -2), P_ag)
        mr_in = torch.cat([P_ag, M_infd, M_infg], dim=1).permute(0, 2, 3, 1).to(dt)
        mr_bias = self.multirel_mlp(mr_in).permute(0, 3, 1, 2)
        bias = bias + F.pad(mr_bias, (0, KO + KL + KME, 0, KO + KL + KME))
        eb = self.etype_emb(self._edge_types(LE)).permute(0, 3, 1, 2).to(dt)
        bias = bias + F.pad(eb, (A + KO, KME, A + KO, KME))
        for blk in self.enc:
            x_tok = blk(x_tok, x_tok, bias, valid_tok, same_kv=True)
        if has_noisy:
            x_tok = x_tok + gate_noise[:, None, None].to(x_tok.dtype) * self.tok_adapter(x_tok, bias, valid_tok)
        tt = (torch.arange(1, FUT + 1, device=H5.device, dtype=torch.float32) * DT).view(1, 1, FUT, 1)
        nbr_cv = p_ag.unsqueeze(2) + v_ag_use.unsqueeze(2) * tt
        nbr_loc = self.nbr_fut_head(x_tok[:, :A]).float().view(B, A, FUT, 2)
        ca, sa = (h_ag[..., 0:1].unsqueeze(2), h_ag[..., 1:2].unsqueeze(2))
        nbr_rot = torch.cat([nbr_loc[..., 0:1] * ca - nbr_loc[..., 1:2] * sa, nbr_loc[..., 0:1] * sa + nbr_loc[..., 1:2] * ca], dim=-1)
        nbr_fut_scene = nbr_cv + nbr_rot
        h_tgt = h_ag[:, 0, :]
        if has_noisy:
            dp_ctx, dv_ctx, da_ctx = self.curve_loc(x_tok[:, 0], H_use[:, 0].detach(), st_use.detach(), v_ag_use[:, 0].detach(), Ln_use.detach(), LF, LM, noise_lvl, gate_noise, fisher8=self.denoiser.last_fisher8, map_lm6=extract_static_map_landmarks6(ME_use, MEF, MEM, LX, LM, h_tgt))
            v0_post = (st_use[:, 0].float() + dv_ctx).clamp(min=0.0)
            a0_post = (st_use[:, 1].float() + da_ctx).clamp(-6.0, 6.0)
            dv_rb = (v0_post - self.denoiser.last_v0_nh.float()).clamp(-6.0, 6.0)
            dp_rb = gate_noise[:, None].float() * torch.sigmoid(self.map_bary_head.rb_pv_logit) * self.denoiser.last_beta_pv.float() * dv_rb[:, None]
            dp_post = dp_ctx + dp_rb
            dp_d = dp_post.detach()
            p_tok = p_tok - dp_d[:, None, :]
            nbr_fut_scene = nbr_fut_scene - dp_d[:, None, None, :]
            Ln_use = Ln_use.clone()
            Ln_use[..., :2] = torch.where(LM[:, :, None, None], Ln_use[..., :2] - dp_d[:, None, None, :], torch.zeros_like(Ln_use[..., :2]))
            O_use = O_use.clone()
            O_use[..., :2] = torch.where(OM[..., None], O_use[..., :2] - dp_d[:, None, :], torch.zeros_like(O_use[..., :2]))
            if has_me:
                ME_use = ME_use.clone()
                ME_use[..., :2] = torch.where(MEM[:, :, None, None], ME_use[..., :2] - dp_d[:, None, None, :], torch.zeros_like(ME_use[..., :2]))
        else:
            dp_post = torch.zeros((B, 2), dtype=torch.float32, device=H5.device)
            v0_post = st_use[:, 0].float()
            a0_post = st_use[:, 1].float()
        total_shift = pre_shift + dp_post
        loc_est = total_shift
        p_tgt_ctx = torch.zeros((B, 2), dtype=torch.float32, device=H5.device)
        v0_vec = v0_post.unsqueeze(-1) * h_tgt
        a0_vec = a0_post.unsqueeze(-1) * h_tgt
        t_acc = 0.5 * tt.clamp(max=2.5) ** 2
        cv_scene = v0_vec[:, None, None, :] * tt + 0.25 * a0_vec[:, None, None, :] * t_acc
        s1_rel9_base = self._pair_geom9(p_tgt_ctx[:, None, :].expand(B, self.M_sub, 2), h_tgt[:, None, :].expand(B, self.M_sub, 2), p_tok, h_tok)
        z_zero = torch.zeros((B, self.h, self.M_sub, self.M_sub), device=H5.device, dtype=dt)
        m_sub_mask = torch.ones((B, self.M_sub), device=H5.device, dtype=torch.bool)
        branch_stages, branch_s1_logits, prim5_list, q5_list, all_props_list, all_q_list = ([], [], [], [], [], [])
        for b_idx, br in enumerate(self.branches):
            q = br.prop_q.unsqueeze(0).expand(B, -1, -1) + x_tok[:, :1, :]
            q = br.s1_cross(q, x_tok, s1_rel9_base, valid_tok)
            q = br.s1_self(q, q, z_zero, m_sub_mask, same_kv=True)
            P_cur = cv_scene + br.s1_traj(q).float().view(B, self.M_sub, FUT, 2)
            z1_b = br.s1_logit(q).float().squeeze(-1)
            stages_b = [P_cur]
            for r_idx in range(self.L_ref):
                vel_p = (P_cur[:, :, 1:, :] - P_cur[:, :, :-1, :]) / DT
                wp_feat = torch.cat([P_cur.flatten(2) / 20.0, vel_p[:, :, 0, :] / 10.0, vel_p[:, :, 5, :] / 10.0, vel_p[:, :, -1, :] / 10.0], dim=-1).to(dt)
                q = q + br.ref_wp_emb(wp_feat)
                rel14 = self._waypoint_rel_geom14(P_cur, h_tgt, p_tok, h_tok, nbr_fut_scene, Ln_use, O_use, ME=ME_use)
                q = br.ref_cross[r_idx](q, x_tok, rel14, valid_tok)
                p_diff = (P_cur[:, :, None, :, :] - P_cur[:, None, :, :, :]).norm(dim=-1)
                sb = br.ref_self_pair[r_idx](torch.cat([p_diff.mean(-1, keepdim=True) / 10.0, p_diff[..., 5:6] / 12.0, p_diff[..., -1:] / 20.0], dim=-1).to(dt)).permute(0, 3, 1, 2)
                q = br.ref_self[r_idx](q, q, sb, m_sub_mask, same_kv=True)
                P_cur = P_cur + br.ref_dtraj[r_idx](q).float().view(B, self.M_sub, FUT, 2)
                stages_b.append(P_cur)
            branch_stages.append([Ps + total_shift[:, None, None, :] for Ps in stages_b])
            branch_s1_logits.append(z1_b)
            all_props_list.append(P_cur)
            all_q_list.append(q)
            P5_b = P_cur[:, :5]
            Q5_b = q[:, :5]
            if b_idx == 0:
                prim5_list.append(P5_b)
                q5_list.append(Q5_b)
            else:
                P5_al, Q5_al = self.align_5modes_exact(prim5_list[0].detach(), P5_b, Q5_b)
                prim5_list.append(P5_al)
                q5_list.append(Q5_al)
        Y5_ens = torch.stack(prim5_list, dim=0).mean(dim=0)
        Q5_ens = torch.stack(q5_list, dim=0).mean(dim=0)
        P_all_cat = torch.cat(all_props_list, dim=1)
        Q_all_cat = torch.cat(all_q_list, dim=1)
        z_all_cat = self.all_logit(Q_all_cat).float().squeeze(-1)
        z_prior = self.boltz_head(Q5_ens, Y5_ens.detach(), h_tgt, x_tok, p_tok, h_tok, valid_tok, self._pair_geom9)
        ord0 = z_prior.argsort(dim=1, descending=True)
        Y5_base = Y5_ens.gather(1, ord0[:, :, None, None].expand(B, 5, FUT, 2))
        Q5_base = Q5_ens.gather(1, ord0[:, :, None].expand(B, 5, self.D))
        p_base = F.softmax(z_prior.gather(1, ord0), dim=-1)
        dY5, dQ5 = self.frenet5_ref(Y5_base, Q5_base, p_base.detach(), x_tok[:, 0], h_tgt, Ln_use.detach(), LM, nbr_fut_scene.detach(), valid_ag, noise_lvl, gate_noise, P_all_cat=P_all_cat, z_all_cat=z_all_cat, Q_all_cat=Q_all_cat, fisher8=self.denoiser.last_fisher8, sigma_v=self.denoiser.last_sigma_v)
        Y5_mid = Y5_base + dY5
        Q5_mid = Q5_base + dQ5.to(Q5_base.dtype)
        Y5_fin, Q5_fin, Y_bary0, bary0_valid = self.map_bary_head(Y5_mid, Q5_mid, x_tok[:, 0], h_tgt, Ln, LF, LM, total_shift, noise_lvl, gate_noise)
        gn = gate_noise.float()
        dz_boltz = gn[:, None] * self.boltz_adapter(Q5_fin, Y5_fin.detach(), noise_lvl, gate_noise)
        z_prim = self.boltz_head(Q5_fin, Y5_fin.detach(), h_tgt, x_tok, p_tok, h_tok, valid_tok, self._pair_geom9) + dz_boltz
        logp5 = F.log_softmax(z_prim, dim=-1)
        order = logp5.argsort(dim=1, descending=True)
        Y5_ord = Y5_fin.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
        logits5 = logp5.gather(1, order)
        pi_all = F.softmax(z_all_cat, dim=-1)
        d5_all = (Y5_ord[:, :, None, :, :] - P_all_cat[:, None, :, :, :]).norm(dim=-1)
        mbr_r5 = ((d5_all.mean(-1) + 0.24 * d5_all[..., -1]) * pi_all[:, None, :]).sum(dim=-1)
        Y5_out = Y5_ord + total_shift[:, None, None, :]
        P_all_out = P_all_cat + total_shift[:, None, None, :]
        nbr_fut_out = nbr_fut_scene + total_shift[:, None, None, :]
        return {'pred': Y5_out, 'logit': logits5, 'mbr_r5': mbr_r5, 'Y5_unsorted': Y5_fin + total_shift[:, None, None, :], 'Y5_ens_world': Y5_base + total_shift[:, None, None, :], 'z_prim_unsorted': z_prim, 'branch_stages': branch_stages, 'branch_s1_logits': branch_s1_logits, 'P_all': P_all_out, 'z_all': z_all_cat, 'nbr_fut': nbr_fut_out, 'total_shift': total_shift, 'loc_est': loc_est, 'v0_used': v0_post, 'x_ego': x_tok[:, 0], 'x_tok': x_tok, 'valid_tok': valid_tok, 'O_pred_noisy_frame': O_pred_noisy_frame, 'Y_bary0_world': Y_bary0 + total_shift[:, None, :], 'bary0_valid': bary0_valid}

    def forward(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None):
        out = self.forward_full(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
        return (out['pred'], out['logit'])


MK = ('H5', 'AS', 'state', 'O', 'OC', 'OM', 'L', 'LF', 'LM', 'LE', 'ME', 'MEF', 'MEM', 'LX')


def mirror_batch(b, fl):
    sg = 1.0 - 2.0 * fl.float()
    out = dict(b)
    H5 = b['H5'].clone()
    H5[..., 1] *= sg[:, None, None]
    H5[..., 4] *= sg[:, None, None]
    out['H5'] = H5
    S = b['state'].clone()
    S[:, 2] *= sg
    out['state'] = S
    L = b['L'].clone()
    L[..., 1] *= sg[:, None, None]
    L[..., 3] *= sg[:, None, None]
    out['L'] = L
    if 'ME' in b and b['ME'] is not None:
        ME = b['ME'].clone()
        ME[..., 1] *= sg[:, None, None]
        ME[..., 3] *= sg[:, None, None]
        out['ME'] = ME
    O = b['O'].clone()
    O[..., 1] *= sg[:, None]
    O[..., 3] *= sg[:, None]
    out['O'] = O
    LE = b['LE'].clone()
    fm = fl[:, None]
    l6, l7 = (LE[..., 6].clone(), LE[..., 7].clone())
    LE[..., 6] = torch.where(fm, l7, l6)
    LE[..., 7] = torch.where(fm, l6, l7)
    out['LE'] = LE
    if 'Y' in b:
        Y = b['Y'].clone()
        Y[..., 1] *= sg[:, None]
        out['Y'] = Y
    if 'YN' in b and b['YN'] is not None:
        YN = b['YN'].clone()
        YN[..., 1] *= sg[:, None, None]
        out['YN'] = YN
    if 'off_true' in b and b['off_true'] is not None:
        ot = b['off_true'].clone()
        ot[:, 1] *= sg
        out['off_true'] = ot
    return out


def rotate_batch(b, phi):
    c, s = (torch.cos(phi), torch.sin(phi))
    out = dict(b)

    def R(v, sh):
        c_, s_ = (c.view(*sh), s.view(*sh))
        return torch.stack([c_ * v[..., 0] - s_ * v[..., 1], s_ * v[..., 0] + c_ * v[..., 1]], dim=-1)
    H = b['H5'].clone()
    H[..., :2] = R(H[..., :2], (-1, 1, 1))
    H[..., 3:5] = R(H[..., 3:5], (-1, 1, 1))
    out['H5'] = H
    O = b['O'].clone()
    O[..., :2] = R(O[..., :2], (-1, 1))
    O[..., 2:4] = R(O[..., 2:4], (-1, 1))
    out['O'] = O
    L = b['L'].clone()
    L[..., :2] = R(L[..., :2], (-1, 1, 1))
    L[..., 2:4] = R(L[..., 2:4], (-1, 1, 1))
    out['L'] = L
    if 'ME' in b and b['ME'] is not None:
        ME = b['ME'].clone()
        ME[..., :2] = R(ME[..., :2], (-1, 1, 1))
        ME[..., 2:4] = R(ME[..., 2:4], (-1, 1, 1))
        out['ME'] = ME
    if 'Y' in b:
        out['Y'] = R(b['Y'], (-1, 1))
    if 'YN' in b and b['YN'] is not None:
        out['YN'] = R(b['YN'], (-1, 1, 1))
    if 'off_true' in b and b['off_true'] is not None:
        out['off_true'] = R(b['off_true'], (-1,))
    return out


def context_dropout_batch(b, p_drop, gen):
    if p_drop <= 0.0:
        return b
    out = dict(b)
    dev = b['H5'].device
    B = b['H5'].shape[0]
    L_mid = b['L'][:, :, 4, :2].float().norm(dim=-1)
    far_l = (L_mid > 16.0) & b['LM']
    keep_l = ~(far_l & (torch.rand(far_l.shape, device=dev, generator=gen) < p_drop))
    LM_new = b['LM'] & keep_l
    none_left = b['LM'].any(1) & ~LM_new.any(1)
    LM_new = torch.where(none_left.unsqueeze(1), b['LM'], LM_new)
    out['LM'] = LM_new
    H5 = b['H5'].clone()
    d_nb = H5[:, 1:, -1, :2].float().norm(dim=-1)
    drop_nb = (d_nb > 18.0) & (torch.rand(d_nb.shape, device=dev, generator=gen) < p_drop)
    H5[:, 1:, :, :] = H5[:, 1:, :, :] * (~drop_nb[:, :, None, None]).to(H5.dtype)
    out['H5'] = H5
    return out


def recenter_batch(b, p, gen, max_dist=30.0, cover_m=3.0, min_disp=2.0):
    if 'YN' not in b or b.get('YM') is None or p <= 0:
        return b
    H5, AS, YN, YM = (b['H5'], b['AS'], b['YN'].float(), b['YM'].bool())
    B, A = H5.shape[:2]
    dev = H5.device
    full_h = (H5[:, 1:, :, 2] > 0.5).all(-1)
    full_f = YM[:, 1:].all(-1)
    veh = (AS[:, 1:, 2] == 0) | (AS[:, 1:, 2] == 1)
    p_last = H5[:, 1:, -1, :2].float()
    fut_end = YN[:, 1:, -1, :]
    moving = (fut_end - p_last).norm(dim=-1) >= min_disp
    near = p_last.norm(dim=-1) < max_dist
    Lp = b['L'][..., :2].float().reshape(B, -1, 2)
    Lv = b['LM'][:, :, None].expand(B, b['LM'].shape[1], b['L'].shape[2]).reshape(B, -1)
    dmin = torch.cdist(fut_end, Lp).masked_fill(~Lv[:, None, :], 1000000000.0).min(-1).values
    elig = full_h & full_f & veh & moving & near & (dmin < cover_m)
    has = elig.any(1)
    use = has & (torch.rand(B, device=dev, generator=gen) < p)
    if not bool(use.any()):
        return b
    j = (torch.rand((B, A - 1), device=dev, generator=gen) * elig.float()).argmax(1) + 1
    ar = torch.arange(B, device=dev)
    o = H5[ar, j, -1, :2].float()
    hd = unit_heading(H5[ar, j, -1, 3:5])
    c, s = (hd[:, 0], hd[:, 1])
    um = use.float()
    o = o * um[:, None]
    c = torch.where(use, c, torch.ones_like(c))
    s = torch.where(use, s, torch.zeros_like(s))

    def Tp(xy, sh):
        cc, ss = (c.view(sh), s.view(sh))
        d0, d1 = (xy[..., 0] - o[:, 0].view(sh), xy[..., 1] - o[:, 1].view(sh))
        return torch.stack([cc * d0 + ss * d1, -ss * d0 + cc * d1], -1)

    def Tv(v, sh):
        cc, ss = (c.view(sh), s.view(sh))
        return torch.stack([cc * v[..., 0] + ss * v[..., 1], -ss * v[..., 0] + cc * v[..., 1]], -1)
    out = dict(b)
    H = H5.clone()
    hv = (H[..., 2:3] > 0.5).float()
    H[..., :2] = Tp(H[..., :2].float(), (-1, 1, 1)) * hv
    H[..., 3:5] = Tv(H[..., 3:5].float(), (-1, 1, 1))
    O = b['O'].clone()
    om = b['OM'][..., None].float()
    O[..., :2] = Tp(O[..., :2].float(), (-1, 1)) * om
    O[..., 2:4] = Tv(O[..., 2:4].float(), (-1, 1)) * om
    L = b['L'].clone()
    lm = b['LM'][..., None, None].float()
    L[..., :2] = Tp(L[..., :2].float(), (-1, 1, 1)) * lm
    L[..., 2:4] = Tv(L[..., 2:4].float(), (-1, 1, 1)) * lm
    if 'ME' in b and b['ME'] is not None:
        ME = b['ME'].clone()
        mem_f = b['MEM'][..., None, None].float()
        ME[..., :2] = Tp(ME[..., :2].float(), (-1, 1, 1)) * mem_f
        ME[..., 2:4] = Tv(ME[..., 2:4].float(), (-1, 1, 1)) * mem_f
        out['ME'] = ME
    Yo = Tp(b['Y'].float(), (-1, 1))
    YNt = Tp(YN, (-1, 1, 1)) * YM[..., None].float()
    Ynew = YNt[ar, j]
    idx = torch.arange(A, device=dev)[None].expand(B, A).clone()
    idx[ar, j] = torch.where(use, torch.zeros_like(j), j)
    idx[:, 0] = torch.where(use, j, torch.zeros_like(j))
    H = H.gather(1, idx[:, :, None, None].expand_as(H))
    AS2 = b['AS'].gather(1, idx[:, :, None].expand_as(b['AS']))
    YN2 = YNt.gather(1, idx[:, :, None, None].expand_as(YNt))
    YM2 = YM.gather(1, idx[:, :, None].expand_as(YM))
    YN2[ar, j] = torch.where(use[:, None, None], Yo, YN2[ar, j])
    YM2[ar, j] = torch.where(use[:, None], torch.ones_like(YM2[ar, j]), YM2[ar, j])
    out.update(H5=H, AS=AS2, O=O, L=L, YN=YN2, YM=YM2, Y=torch.where(use[:, None, None], Ynew, b['Y'].float()), state=torch.where(use[:, None], compute_state_gpu(H), b['state']))
    return out


def add_training_noise(b, p_noise, sig_max, gen, sig_dist='focus', p_crop_hist=0.0):
    B = b['H5'].shape[0]
    dev = b['H5'].device
    v0_clean = b['state'][:, 0].clone()
    use = torch.rand(B, device=dev, generator=gen) < p_noise
    if not bool(use.any()):
        out = dict(b)
        out['off_true'] = torch.zeros((B, 2), device=dev, dtype=torch.float32)
        out['v0_clean'] = v0_clean
        out['is_noisy'] = use
        out['O_clean_shifted'] = b['O'][..., :2].clone()
        return out
    sig = 0.05 + (sig_max - 0.05) * torch.rand(B, device=dev, generator=gen)
    if sig_dist == 'focus':
        lvl = torch.where(torch.rand(B, device=dev, generator=gen) < 0.35, 0.3, 0.6)
        foc = lvl * (0.9 + 0.2 * torch.rand(B, device=dev, generator=gen))
        sig = torch.where(torch.rand(B, device=dev, generator=gen) < 0.85, foc, sig)
    elif sig_dist == 'rho6_sharp':
        lvl = torch.where(torch.rand(B, device=dev, generator=gen) < 0.2, 0.35, 0.6)
        foc = lvl * (0.88 + 0.24 * torch.rand(B, device=dev, generator=gen))
        sig = torch.where(torch.rand(B, device=dev, generator=gen) < 0.9, foc, sig)
    sig = sig * use.float()
    H = b['H5'].clone()
    v = H[..., 2] > 0.5
    eps_H = torch.randn(H[..., :2].shape, device=dev, generator=gen) * sig[:, None, None, None]
    H[..., :2] = torch.where(v[..., None], H[..., :2] + eps_H, torch.zeros_like(H[..., :2]))
    off = H[:, 0, -1, :2].clone()
    H[..., :2] = torch.where(v[..., None], H[..., :2] - off[:, None, None, :], torch.zeros_like(H[..., :2]))
    if p_crop_hist > 0.0:
        nf0 = (H[:, 0, :, 2] > 0.5).sum(-1)
        do_crop = use & (nf0 == 5) & (torch.rand(B, device=dev, generator=gen) < p_crop_hist)
        if bool(do_crop.any()):
            k_cut = torch.randint(1, 4, (B,), device=dev, generator=gen)
            t_idx = torch.arange(HIST, device=dev).view(1, HIST)
            drop_m = do_crop[:, None] & (t_idx < k_cut[:, None])
            H[:, 0, :, :] = torch.where(drop_m[:, :, None], torch.zeros_like(H[:, 0, :, :]), H[:, 0, :, :])
    st_new = compute_state_gpu(H)
    st = torch.where(use[:, None], st_new, b['state'])
    O_clean_sh = torch.where(b['OM'][..., None], b['O'][..., :2].float() - off[:, None, :], torch.zeros_like(b['O'][..., :2].float()))
    O = b['O'].clone()
    eps_O = torch.randn(O[..., :2].shape, device=dev, generator=gen) * sig[:, None, None]
    O_xy = O[..., :2] + eps_O - off[:, None, :]
    O[..., :2] = torch.where(b['OM'][..., None], O_xy, torch.zeros_like(O_xy))
    L = b['L'].clone()
    L[..., :2] = L[..., :2] - off[:, None, None, :]
    out = dict(b, H5=H, state=st, O=O, L=L)
    if 'ME' in b and b['ME'] is not None:
        ME = b['ME'].clone()
        ME[..., :2] = torch.where(b['MEM'][..., None, None], ME[..., :2] - off[:, None, None, :], torch.zeros_like(ME[..., :2]))
        out['ME'] = ME
    if 'Y' in b:
        out['Y'] = b['Y'] - off[:, None, :]
    if 'YN' in b and b['YN'] is not None:
        out['YN'] = b['YN'] - off[:, None, None, :]
    out['off_true'] = off
    out['v0_clean'] = v0_clean
    out['is_noisy'] = use
    out['O_clean_shifted'] = O_clean_sh
    return out


def backbone_loss(model, out, b, teacher_out=None, boltz_tau=0.24, lam_top1=0.04, lam_nbr=0.25, lam_loc=4.0, pair_consist=0.8, phase2_only=False):
    Y = b['Y'].float()
    B = Y.shape[0]
    ar = torch.arange(B, device=Y.device)
    loss_br = torch.tensor(0.0, device=Y.device)
    loss_s1_ce = torch.tensor(0.0, device=Y.device)
    if not phase2_only:
        n_br = len(out['branch_stages'])
        for stages_b, z1_b in zip(out['branch_stages'], out['branch_s1_logits']):
            w_st = [0.35, 0.65, 1.0][:len(stages_b)]
            for ws, Ps in zip(w_st, stages_b):
                err = (Ps.float() - Y[:, None, :, :]).norm(dim=-1)
                ade, fde = (err.mean(-1), err[..., -1])
                k5 = (ade[:, :5] + 0.16 * fde[:, :5]).argmin(dim=1)
                loss_br = loss_br + ws / n_br * (ade[ar, k5].mean() + 0.16 * fde[ar, k5].mean())
                km = (ade + 0.16 * fde).argmin(dim=1)
                loss_br = loss_br + 0.35 * ws / n_br * (ade[ar, km].mean() + 0.16 * fde[ar, km].mean())
            err_last = (stages_b[-1].float() - Y[:, None, :, :]).norm(dim=-1).mean(-1)
            loss_s1_ce = loss_s1_ce + 1.0 / n_br * F.cross_entropy(z1_b.float(), err_last.argmin(dim=1), label_smoothing=0.05)
    err_all = (out['P_all'].float() - Y[:, None, :, :]).norm(dim=-1)
    cost_all = err_all.mean(-1) + 0.22 * err_all[..., -1]
    q_all = F.softmax(-cost_all.detach() / 0.85, dim=-1)
    loss_ce_all = -(q_all * F.log_softmax(out['z_all'].float(), dim=-1)).sum(-1).mean() if not phase2_only else torch.tensor(0.0, device=Y.device)
    Y5_ens_w = out['Y5_ens_world'].float()
    err5_e = (Y5_ens_w - Y[:, None, :, :]).norm(dim=-1)
    ade5_e, fde5_e = (err5_e.mean(-1), err5_e[..., -1])
    ke_best = (ade5_e + 0.16 * fde5_e).argmin(dim=1)
    loss_set5_ens = ade5_e[ar, ke_best].mean() + 0.16 * fde5_e[ar, ke_best].mean()
    Y5_u = out['Y5_unsorted'].float()
    z5_u = out['z_prim_unsorted'].float()
    err5_u = (Y5_u - Y[:, None, :, :]).norm(dim=-1)
    ade5_u, fde5_u = (err5_u.mean(-1), err5_u[..., -1])
    cost5_u = ade5_u + 0.14 * fde5_u
    ade5_cov = torch.cat([ade5_u[:, 0:1].detach(), ade5_u[:, 1:]], dim=1)
    fde5_cov = torch.cat([fde5_u[:, 0:1].detach(), fde5_u[:, 1:]], dim=1)
    k5_best = (ade5_cov + 0.12 * fde5_cov).argmin(dim=1)
    k4_sec = (ade5_u[:, 1:] + 0.12 * fde5_u[:, 1:]).argmin(dim=1) + 1
    not_anc = (k5_best != 0).float()
    loss_cover5 = ade5_cov[ar, k5_best].mean() + 0.12 * fde5_cov[ar, k5_best].mean() + ((0.1 + 0.22 * not_anc) * (ade5_u[ar, k4_sec] + 0.08 * fde5_u[ar, k4_sec])).mean()
    loss_set5 = loss_cover5
    p5 = F.softmax(z5_u, dim=-1)
    logp5 = F.log_softmax(z5_u, dim=-1)
    if model.prob_loss == 'boltzmann':
        exp_risk = (p5 * cost5_u.detach()).sum(dim=-1).mean()
        neg_ent = (p5 * logp5).sum(dim=-1).mean()
        loss_prob = exp_risk + boltz_tau * neg_ent
    else:
        loss_prob = 0.7 * F.cross_entropy(z5_u, cost5_u.detach().argmin(dim=1), label_smoothing=0.04) - 0.3 * (F.softmax(-cost5_u.detach() / 0.85, dim=-1) * logp5).sum(-1).mean()
    loss_top1 = (p5[:, 1:].detach() * (ade5_u[:, 1:] + 0.12 * fde5_u[:, 1:])).sum(dim=-1).mean()
    loss_anchor0 = ade5_u[:, 0].mean() + 0.36 * err5_u[:, 0, :8].mean() + 0.08 * fde5_u[:, 0].mean()
    if 'Y_bary0_world' in out and 'bary0_valid' in out:
        bv0 = out['bary0_valid'].float()
        err_b0 = (out['Y_bary0_world'].float() - Y).norm(dim=-1)
        loss_bary0 = (err_b0 * bv0).sum() / bv0.sum().clamp(min=1.0)
        loss_anchor0 = loss_anchor0 + 0.22 * loss_bary0
    loss_repulse = torch.tensor(0.0, device=Y.device)
    if 'is_noisy' in b and bool(b['is_noisy'].any()):
        ni_r = torch.where(b['is_noisy'])[0]
        d_sec_anc = (Y5_u[ni_r, 1:] - Y5_u[ni_r, 0:1].detach()).norm(dim=-1).mean(-1)
        d_sorted = d_sec_anc.sort(dim=1).values
        r_strat = torch.tensor([1.15, 2.1, 3.05, 4.1], device=Y.device, dtype=d_sorted.dtype).view(1, 4)
        loss_repulse = F.relu(r_strat - d_sorted).mean()
    loss_nbr = torch.tensor(0.0, device=Y.device)
    if not phase2_only and 'YN' in b and (b['YN'] is not None) and ('YM' in b) and (b['YM'] is not None):
        ym = b['YM'][:, 1:].bool()
        if bool(ym.any()):
            yn_gt = b['YN'][:, 1:].float()
            yn_pr = out['nbr_fut'][:, 1:].float()
            loss_nbr = (F.smooth_l1_loss(yn_pr, yn_gt, beta=0.5, reduction='none').sum(-1) * ym.float()).sum() / ym.float().sum().clamp(min=1.0)
    loss_loc = torch.tensor(0.0, device=Y.device)
    if 'off_true' in b and b['off_true'] is not None:
        loss_loc = 0.65 * F.smooth_l1_loss(out['total_shift'].float(), -b['off_true'].float(), beta=0.15) + 0.75 * F.smooth_l1_loss(out['loc_est'].float(), -b['off_true'].float(), beta=0.15)
        if 'v0_clean' in b:
            nf_l0 = (b['H5'][:, 0, :, 2] > 0.5).float().sum(-1)
            w_nf = 1.0 + 0.85 * (nf_l0 <= 3.5).float() + 0.4 * ((nf_l0 > 3.5) & (nf_l0 <= 4.5)).float()
            l_v0_raw = F.smooth_l1_loss(out['v0_used'].float(), b['v0_clean'].float(), beta=0.25, reduction='none')
            loss_loc = loss_loc + 0.78 * (w_nf * l_v0_raw).mean()
            h_l0 = unit_heading(b['H5'][:, 0, -1, 3:5].float())
            err_p_vec = out['total_shift'].float() + b['off_true'].float()
            dv_vec = (out['v0_used'].float() - b['v0_clean'].float()).unsqueeze(-1) * h_l0
            lev_acc = 0.0
            for _tk, _bk in ((0.5, 0.18), (1.5, 0.25), (2.5, 0.35), (3.5, 0.42), (4.5, 0.5), (6.0, 0.6)):
                lev_acc = lev_acc + F.smooth_l1_loss(err_p_vec + _tk * dv_vec, torch.zeros_like(err_p_vec), beta=_bk, reduction='none').mean(-1) / 6.0
            loss_loc = loss_loc + 0.58 * (w_nf * lev_acc).mean()
        if 'O_clean_shifted' in b and 'OM' in b and bool(b['OM'].any()):
            om = b['OM'].float().unsqueeze(-1)
            loss_obs = (F.smooth_l1_loss(out['O_pred_noisy_frame'].float(), b['O_clean_shifted'].float(), beta=0.2, reduction='none') * om).sum() / om.sum().clamp(min=1.0)
            loss_loc = loss_loc + 0.35 * loss_obs
    loss_cons = torch.tensor(0.0, device=Y.device)
    if teacher_out is not None and pair_consist > 0:
        off_n = teacher_out['off_noisy']
        Yt_5 = teacher_out['Y5_clean'] - off_n[:, None, None, :]
        pt_5 = teacher_out['p5_clean']
        ni = teacher_out['noisy_idx']
        Ys_5 = Y5_u[ni]
        ps_log = logp5[ni]
        Bn = Yt_5.shape[0]
        diff_ts = (Yt_5[:, :, None, :, :] - Ys_5[:, None, :, :, :]).norm(dim=-1)
        C_ts = diff_ts.mean(-1) + 0.2 * diff_ts[..., -1]
        lin_idx = (torch.arange(5, device=Y.device).view(1, 5) * 5 + model.perms5).view(1, 120, 5).expand(Bn, 120, 5)
        perm = model.perms5[C_ts.reshape(Bn, 25).gather(1, lin_idx.reshape(Bn, 600)).view(Bn, 120, 5).sum(-1).argmin(1)]
        Ys_al = Ys_5.gather(1, perm[:, :, None, None].expand(Bn, 5, FUT, 2))
        ps_log_al = ps_log.gather(1, perm)
        traj_kl = F.smooth_l1_loss(Ys_al, Yt_5.detach(), beta=0.25)
        prob_kl = F.kl_div(ps_log_al, pt_5.detach(), reduction='batchmean')
        if teacher_out['x_tok_clean'].shape[-1] == model.D:
            L_t = min(out['x_tok'].shape[1], teacher_out['x_tok_clean'].shape[1])
            vt = out['valid_tok'][ni, :L_t].float().unsqueeze(-1)
            xt_s = F.layer_norm(out['x_tok'][ni, :L_t].float(), (model.D,))
            xt_t = F.layer_norm(teacher_out['x_tok_clean'][:, :L_t], (model.D,))
            tok_kl = (F.smooth_l1_loss(xt_s, xt_t.detach(), beta=0.25, reduction='none') * vt).sum() / (vt.sum() * model.D).clamp(min=1.0)
            ego_kl = F.smooth_l1_loss(F.layer_norm(out['x_ego'][ni].float(), (model.D,)), F.layer_norm(teacher_out['x_ego_clean'], (model.D,)), beta=0.25)
        else:
            tok_kl = torch.tensor(0.0, device=Y.device)
            ego_kl = torch.tensor(0.0, device=Y.device)
        yt_top1 = teacher_out['Y_top1_clean']
        if 'Y_med48_clean' in teacher_out:
            yt0 = 0.35 * yt_top1 + 0.65 * teacher_out['Y_med48_clean'] - off_n[:, None, :]
        else:
            yt0 = yt_top1 - off_n[:, None, :]
        top1_kl = ((Y5_u[ni, 0] - yt0.detach()).pow(2).sum(-1) + 0.01).sqrt().mean()
        loss_cons = 0.22 * prob_kl + 0.72 * tok_kl + 0.52 * ego_kl + 0.88 * top1_kl
    if phase2_only:
        total = 1.1 * loss_cover5 + 0.85 * loss_prob + lam_top1 * loss_top1 + 0.56 * loss_anchor0 + 0.22 * loss_repulse + lam_loc * loss_loc + pair_consist * loss_cons
    else:
        total = 0.85 * loss_br + 0.2 * loss_s1_ce + 0.4 * loss_ce_all + 0.42 * loss_set5_ens + 0.85 * loss_cover5 + 0.85 * loss_prob + lam_top1 * loss_top1 + 1.82 * loss_anchor0 + 0.25 * loss_repulse + lam_nbr * loss_nbr + lam_loc * loss_loc + pair_consist * loss_cons
    return (total, {'tot': float(total.item()), 'set5': float(loss_set5.item()), 'prob': float(loss_prob.item()), 'top1': float(loss_top1.item()), 'nbr': float(loss_nbr.item()), 'loc': float(loss_loc.item()), 'cons': float(loss_cons.item())})


def slice_batch(d, idx):
    b = {k: d[k][idx] for k in d if isinstance(d[k], torch.Tensor)}
    kmax = max(int(b['LM'].sum(1).max().item()), 1)
    for k in ('L', 'LF', 'LM', 'LE', 'LX'):
        if k in b:
            b[k] = b[k][:, :kmax]
    if 'MEM' in b:
        kme = min(48, max(int(b['MEM'].sum(1).max().item()), 1))
        for k in ('ME', 'MEF', 'MEM'):
            b[k] = b[k][:, :kme]
    return b


@torch.no_grad()
def predict_multiview(model, b, n_views=2, use_bf16=True):
    B = b['H5'].shape[0]
    dev = b['H5'].device
    ctx = amp_ctx(dev, use_bf16)
    views = [('id', 0.0, False), ('mir', 0.0, True)]
    if n_views >= 4:
        ang = 10.0 * math.pi / 180.0
        views.extend([('rot_p', ang, False), ('rot_m', -ang, False)])
    Y_views, P_views, mbr_atoms, mbr_w = ([], [], [], [])
    for v_idx, (_, ang, is_mir) in enumerate(views):
        bv = b
        if is_mir:
            bv = mirror_batch(bv, torch.ones(B, dtype=torch.bool, device=dev))
        if abs(ang) > 1e-06:
            bv = rotate_batch(bv, torch.full((B,), ang, device=dev, dtype=torch.float32))
        with ctx:
            ov = model.forward_full(*[bv[k] for k in MK])
        Yv = ov['pred'].float().clone()
        pv = ov['logit'].float().exp()
        Pa = ov['P_all'].float().clone()
        wa = F.softmax(ov['z_all'].float(), dim=-1) / len(views)
        if abs(ang) > 1e-06:
            c, s = (math.cos(-ang), math.sin(-ang))
            Yv = torch.stack([c * Yv[..., 0] - s * Yv[..., 1], s * Yv[..., 0] + c * Yv[..., 1]], dim=-1)
            Pa = torch.stack([c * Pa[..., 0] - s * Pa[..., 1], s * Pa[..., 0] + c * Pa[..., 1]], dim=-1)
        if is_mir:
            Yv[..., 1] = -Yv[..., 1]
            Pa[..., 1] = -Pa[..., 1]
        if v_idx == 0:
            Y_views.append(Yv)
            P_views.append(pv)
        else:
            Yv_al, pv_al = model.align_5modes_exact(Y_views[0], Yv, pv.unsqueeze(-1))
            Y_views.append(Yv_al)
            P_views.append(pv_al.squeeze(-1))
        mbr_atoms.append(Pa)
        mbr_w.append(wa)
    Y_stack = torch.stack(Y_views, dim=0)
    Y5 = Y_stack.mean(dim=0)
    if len(Y_views) > 1:
        r_pre = ((Y_stack[:, :, 1:] - Y_stack[:, :, 0:1]).pow(2).sum(-1) + 1e-06).sqrt().mean(dim=0, keepdim=False)
        diff_avg = Y5[:, 1:] - Y5[:, 0:1]
        r_avg = (diff_avg.pow(2).sum(-1) + 1e-06).sqrt()
        scale_v = (r_pre / r_avg.clamp(min=0.2)).clamp(1.0, 1.26).unsqueeze(-1)
        Y5 = torch.cat([Y5[:, 0:1], Y5[:, 0:1] + scale_v * diff_avg], dim=1)
    Pa_cat = torch.cat(mbr_atoms, dim=1)
    wa_cat = torch.cat(mbr_w, dim=1)
    if len(Y_views) > 1:
        yw = torch.einsum('bm,bmtc->btc', wa_cat, Pa_cat)
        for _ in range(8):
            d_st = ((Pa_cat - yw.unsqueeze(1)).pow(2).sum(-1) + 0.04).sqrt()
            ww = wa_cat.unsqueeze(-1) / d_st
            ww = ww / ww.sum(1, keepdim=True).clamp(min=1e-08)
            yw = (ww.unsqueeze(-1) * Pa_cat).sum(1)
        y0_blend = 0.55 * Y5[:, 0] + 0.45 * yw
        Y5 = torch.cat([y0_blend.unsqueeze(1), Y5[:, 1:]], dim=1)
    p5_avg = torch.stack(P_views, dim=0).mean(dim=0)
    p5_avg = p5_avg / p5_avg.sum(dim=-1, keepdim=True).clamp(min=1e-08)
    logp5 = torch.log(p5_avg.clamp(min=1e-08))
    order = logp5.argsort(dim=1, descending=True)
    Y5 = Y5.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
    logits5 = logp5.gather(1, order)
    d5_a = (Y5[:, :, None, :, :] - Pa_cat[:, None, :, :, :]).norm(dim=-1)
    mbr_r5 = ((d5_a.mean(-1) + 0.24 * d5_a[..., -1]) * wa_cat[:, None, :]).sum(dim=-1)
    return (Y5, logits5, mbr_r5)


def add_test_noise(ddv_np, dv_gpu, mask_np, rho=6, seed=0):
    ri = np.where(mask_np)[0]
    rng = np.random.RandomState(seed)
    H = ddv_np['H5'][ri].copy()
    v = H[..., 2] > 0
    H[..., :2] += (rng.normal(0.0, 0.1 * rho, H[..., :2].shape) * v[..., None]).astype(np.float32)
    off = H[:, 0, -1, :2].copy()
    H[..., :2] = np.where(v[..., None], H[..., :2] - off[:, None, None, :], 0.0)
    O = ddv_np['O'][ri].copy()
    O[..., :2] += rng.normal(0.0, 0.1 * rho, O[..., :2].shape).astype(np.float32)
    O[..., :2] -= off[:, None, :]
    O = np.where(ddv_np['OM'][ri][..., None], O, 0.0).astype(np.float32)
    dev = dv_gpu['Y'].device
    rit = torch.as_tensor(ri, device=dev)
    Ht = torch.as_tensor(H, device=dev)
    St = compute_state_gpu(Ht)
    Ot = torch.as_tensor(off, device=dev)
    d = {k: dv_gpu[k][rit] for k in MK + ('Y',)}
    d['H5'] = Ht
    d['state'] = St
    d['O'] = torch.as_tensor(O, device=dev)
    d['L'] = d['L'].clone()
    d['L'][..., :2] -= Ot[:, None, None, :]
    if 'ME' in d:
        d['ME'] = d['ME'].clone()
        d['ME'][..., :2] = torch.where(d['MEM'][..., None, None], d['ME'][..., :2] - Ot[:, None, None, :], torch.zeros_like(d['ME'][..., :2]))
    d['Ytrue'] = d['Y']
    return (d, Ot)
