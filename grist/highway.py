"""Highway forecaster, input construction and loss.

Extracted from the evaluated source. Comments and docstrings were removed and some class and
function names changed; parameter names are unchanged. See PROVENANCE.md.
"""
import contextlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


TH, TF, DS, DT, DT10 = (30, 50, 2, 0.2, 0.1)


NH, NH10, NF = (16, 31, 25)


HZN = [4, 9, 14, 19, 24]


K_LOC, K_FAR = (24, 24)


K_TOT = K_LOC + K_FAR


N_EB72 = 72


N_SM80 = 112


SM_MIN = -16.0


C_SEAM = 12


C_NEWELL = 39


C_SURGE = 17


PREF_STEP = 20


N_YBIN_PREF = 768


N_BINS88 = 88


def sph_lane_isolated_1d(cnt_3n, vsum_3n, asum_3n, n_bins, bin_w, v_prior_ego):
    B = cnt_3n.shape[0]
    dev = cnt_3n.device
    c = cnt_3n.view(B * 3, 1, n_bins)
    vs = vsum_3n.view(B * 3, 1, n_bins)
    as_ = asum_3n.view(B * 3, 1, n_bins)
    d1 = torch.arange(-4, 5, device=dev, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (d1 / 1.6) ** 2)
    k1 = (k1 / k1.sum()).view(1, 1, 9)
    d2 = torch.arange(-11, 12, device=dev, dtype=torch.float32)
    k2 = torch.exp(-0.5 * (d2 / 5.5) ** 2)
    k2 = (k2 / k2.sum()).view(1, 1, 23)
    c_loc = F.conv1d(c, k1, padding=4)
    v_loc = F.conv1d(vs, k1, padding=4)
    a_loc = F.conv1d(as_, k1, padding=4)
    c_far = F.conv1d(c, k2, padding=11)
    v_far = F.conv1d(vs, k2, padding=11)
    a_far = F.conv1d(as_, k2, padding=11)
    vp_ego = v_prior_ego.clamp(0.0, 38.0).view(B, 1, 1).expand(B, 3, 1).reshape(B * 3, 1, 1)
    corr_tot_c = c.sum(dim=-1, keepdim=True)
    corr_mean_v = torch.where(corr_tot_c > 0.5, vs.sum(dim=-1, keepdim=True) / corr_tot_c.clamp(min=1.0), vp_ego)
    v_cont = (v_far + 0.04 * corr_mean_v) / (c_far + 0.04)
    v_sph = (v_loc + 0.08 * v_cont) / (c_loc + 0.08)
    a_cont = a_far / (c_far + 0.12)
    a_sph = (a_loc + 0.1 * a_cont) / (c_loc + 0.1)
    oc_sph = torch.log1p(c_loc * 3.0) / 1.8
    return (v_sph.view(B, 3 * n_bins), a_sph.view(B, 3 * n_bins), oc_sph.view(B, 3 * n_bins))


PUBLISHED_REFERENCE_RMSE = {'mixed': [0.34, 0.8, 1.23, 1.98, 2.75], 'i80_to_us101': [0.36, 0.92, 1.4, 2.24, 3.21], 'us101_to_i80': [0.35, 0.93, 1.37, 2.21, 3.18]}


def amp_ctx(device, enabled=True):
    if not enabled:
        return contextlib.nullcontext()
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    return torch.amp.autocast(dev_type, dtype=torch.bfloat16)


class HighwayWindows:

    def __init__(self, data_dir, device, regime='mixed'):
        p = Path(data_dir)
        pos = [np.load(p / f'sess{i}_pos.npy') for i in range(6)]
        lane = [np.load(p / f'sess{i}_lane.npy') for i in range(6)]
        veh = [np.load(p / f'sess{i}_veh.npy') for i in range(6)]
        self.Fm = max((x.shape[0] for x in pos))
        self.Vm = max((x.shape[1] for x in pos))
        s_pos = np.full((6, self.Fm, self.Vm, 2), np.nan, dtype=np.float32)
        s_lane = np.zeros((6, self.Fm, self.Vm), dtype=np.int8)
        s_veh = np.zeros((6, self.Vm, 2), dtype=np.float32)
        for i in range(6):
            f, v = pos[i].shape[:2]
            s_pos[i, :f, :v] = pos[i]
            s_lane[i, :f, :v] = lane[i]
            s_veh[i, :v] = veh[i][:, 1:3]
        self.device = device
        self.s_pos = torch.from_numpy(s_pos).to(device)
        self.s_lane = torch.from_numpy(s_lane).to(device)
        self.s_veh = torch.from_numpy(s_veh).to(device)
        self.idx = {}
        for s in ('train', 'dev'):
            A = np.load(p / f'index_{s}.npy')
            if regime == 'i80_to_us101':
                keep = np.isin(A[:, 0], [0, 1, 2] if s == 'train' else [3, 4, 5])
                A = A[keep]
            elif regime == 'us101_to_i80':
                keep = np.isin(A[:, 0], [3, 4, 5] if s == 'train' else [0, 1, 2])
                A = A[keep]
            gid = A[:, 0].astype(np.int32) * 100000 + A[:, 2].astype(np.int32)
            self.idx[s] = (torch.from_numpy(A[:, 0].astype(np.int64)).to(device), torch.from_numpy(A[:, 1].astype(np.int64)).to(device), torch.from_numpy(A[:, 2].astype(np.int64)).to(device), gid)
        self.ar_h5 = torch.arange(-TH, 1, DS, device=device)
        self.ar_h10 = torch.arange(-TH, 1, 1, device=device)
        self.ar_f = torch.arange(DS, TF + 1, DS, device=device)
        dv_gid = self.idx['dev'][3]
        uv = np.unique(dv_gid)
        sel_v = np.random.RandomState(7).permutation(uv)[:max(1, len(uv) // 5)]
        msel = np.isin(dv_gid, sel_v)
        self.dev_sel = torch.as_tensor(np.where(msel)[0], device=device)
        self.dev_rest = torch.as_tensor(np.where(~msel)[0], device=device)
        n_bkt = self.Fm // PREF_STEP + 2
        pref = torch.zeros((6, n_bkt, N_YBIN_PREF, 5), dtype=torch.float32, device=device)
        with torch.no_grad():
            f_abs = (torch.arange(6, self.Fm, device=device, dtype=torch.long) // PREF_STEP + 1).clamp(1, n_bkt - 1)
            for si in range(6):
                ys = self.s_pos[si, :, :, 1]
                pc, p1, p6 = (ys[6:], ys[5:-1], ys[:-6])
                okp = ~torch.isnan(pc) & ~torch.isnan(p1) & ~torch.isnan(p6)
                ybi = torch.floor(torch.nan_to_num(pc, nan=-1.0)).long()
                val_m = okp & (ybi >= 0) & (ybi < N_YBIN_PREF)
                if bool(val_m.any()):
                    b_grid = f_abs.unsqueeze(1).expand_as(pc)
                    flat_idx = b_grid[val_m] * N_YBIN_PREF + ybi[val_m]
                    dv_v = ((pc[val_m] - p1[val_m]) / 0.1 - (pc[val_m] - p6[val_m]) / 0.6).clamp(-14.0, 14.0)
                    vals5 = torch.stack([torch.ones_like(dv_v), dv_v, dv_v.abs(), (dv_v < -1.6).float(), (dv_v > 1.6).float()], dim=-1)
                    delta_tbl = torch.zeros((n_bkt * N_YBIN_PREF, 5), dtype=torch.float32, device=device)
                    delta_tbl.index_add_(0, flat_idx, vals5)
                    pref[si] = torch.cumsum(delta_tbl.view(n_bkt, N_YBIN_PREF, 5), dim=0)
        self.pref_seam = pref
        self.n_pref_bkt = n_bkt

    def n(self, split):
        return int(self.idx[split][0].shape[0])

    @torch.no_grad()
    def get(self, split, ids, with_nbr_fut=False):
        sess_arr, t_arr, tgt_arr, _ = self.idx[split]
        sb, tb, tg = (sess_arr[ids], t_arr[ids], tgt_arr[ids])
        B = sb.shape[0]
        dev = self.device
        ar_b = torch.arange(B, device=dev)
        pos_all0 = self.s_pos[sb, tb]
        lane_all0 = self.s_lane[sb, tb].long()
        ok_all0 = ~torch.isnan(pos_all0[..., 0])
        p_ego0 = pos_all0[ar_b, tg]
        l_ego0 = lane_all0[ar_b, tg]
        ok_nb0 = ok_all0.clone()
        ok_nb0[ar_b, tg] = False
        dp0 = torch.nan_to_num(pos_all0 - p_ego0[:, None, :], nan=0.0)
        dx0, ds0 = (dp0[..., 0], dp0[..., 1])
        iso_d = torch.hypot(dx0, ds0)
        d_loc, idx_loc = torch.where(ok_nb0 & (iso_d <= 100.0), iso_d, torch.full_like(iso_d, 1000000.0)).topk(K_LOC, dim=1, largest=False)
        ok_loc = d_loc < 100000.0
        rem_nb = ok_nb0.clone()
        rem_nb.scatter_(1, idx_loc, False)
        has_l0 = (l_ego0[:, None] > 0) & (lane_all0 > 0)
        dl0 = torch.where(has_l0, lane_all0 - l_ego0[:, None], torch.round(dx0 / 3.7).long())
        aniso_d = torch.hypot(torch.where(ds0 >= 0.0, ds0 / 3.0, -ds0 / 0.9), dx0.abs() / 1.7 + dl0.abs().float() * 2.2)
        in_far = rem_nb & (ds0 >= -45.0) & (ds0 <= 175.0) & (dx0.abs() <= 16.0)
        d_far, idx_far = torch.where(in_far, aniso_d, torch.full_like(aniso_d, 1000000.0)).topk(K_FAR, dim=1, largest=False)
        ok_far = d_far < 100000.0
        ag = torch.cat([tg.unsqueeze(1), idx_loc, idx_far], dim=1)
        ag_ok = torch.cat([torch.ones((B, 1), device=dev, dtype=torch.bool), ok_loc, ok_far], dim=1)
        t_h10 = tb[:, None] + self.ar_h10[None, :]
        H10_raw = self.s_pos[sb[:, None, None], t_h10[:, :, None], ag[:, None, :]]
        v_all10 = ~torch.isnan(H10_raw[..., 0]) & ag_ok[:, None, :]
        H_all10_rel = torch.nan_to_num(H10_raw - p_ego0[:, None, None, :], nan=0.0) * v_all10.unsqueeze(-1).float()
        H = torch.nan_to_num(H10_raw[:, ::2], nan=0.0) * v_all10[:, ::2].unsqueeze(-1).float()
        valid = v_all10[:, ::2]
        t_h5 = tb[:, None] + self.ar_h5[None, :]
        hlane = self.s_lane[sb[:, None, None], t_h5[:, :, None], ag[:, None, :]].long().clamp(0, 9) * valid.long()
        vmeta = self.s_veh[sb[:, None], ag] * ag_ok.unsqueeze(-1).float()
        site = (sb >= 3).float()
        vmeta = torch.cat([vmeta, site[:, None, None].expand(-1, K_TOT + 1, 1)], dim=-1)
        ok_ve0 = v_all10[:, 30, 0] & v_all10[:, 24, 0]
        v_ego0_prior = torch.where(ok_ve0, (H_all10_rel[:, 30, 0, 1] - H_all10_rel[:, 24, 0, 1]) / 0.6, torch.zeros((B,), device=dev))
        SCALE_E = 65536.0
        euler_slices = []
        sm_cnt_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_sig_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_abs_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_stl_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_all_cnt = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_all_vsum = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_stop_cnt = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_ego_cnt = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_ego_vsum = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_ego_stop = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        for lag in (30, 25, 20, 15, 10, 5, 0):
            tc = (tb - lag).clamp(min=6)
            tc_m1 = (tc - 1).clamp(min=0)
            tc_m6 = (tc - 6).clamp(min=0)
            p_c = self.s_pos[sb, tc]
            p_1 = self.s_pos[sb, tc_m1]
            p_6 = self.s_pos[sb, tc_m6]
            l_c = self.s_lane[sb, tc].long()
            ok6 = ~torch.isnan(p_c[..., 0]) & ~torch.isnan(p_1[..., 0]) & ~torch.isnan(p_6[..., 0])
            v01 = torch.where(ok6, (p_c[..., 1] - p_1[..., 1]) / 0.1, torch.zeros_like(p_c[..., 1]))
            v06 = torch.where(ok6, (p_c[..., 1] - p_6[..., 1]) / 0.6, torch.zeros_like(p_c[..., 1]))
            v_prev5 = torch.where(ok6, (p_1[..., 1] - p_6[..., 1]) / 0.5, v06)
            acc_e = ((v01 - v_prev5) / 0.3).clamp(-12.0, 10.0)
            dv_sm = (v01 - v06).clamp(-14.0, 14.0)
            dp_c = torch.nan_to_num(p_c - p_ego0[:, None, :], nan=0.0)
            dlc = torch.where((l_ego0[:, None] > 0) & (l_c > 0), l_c - l_ego0[:, None], torch.round(dp_c[..., 0] / 3.7).long())
            sb_idx = torch.floor(dp_c[..., 1] - SM_MIN).long()
            in_any = ok6 & (sb_idx >= 0) & (sb_idx < N_SM80)
            sbc = sb_idx.clamp(0, N_SM80 - 1)
            w_any = in_any.long()
            v06_q = torch.round(v06.clamp(-1.0, 38.0) * SCALE_E).long()
            sm_all_cnt.scatter_add_(1, sbc, w_any)
            sm_all_vsum.scatter_add_(1, sbc, w_any * v06_q)
            sm_stop_cnt.scatter_add_(1, sbc, (in_any & (v06 < 0.45)).long())
            in_ego_c = in_any & (dlc == 0)
            w_ego_c = in_ego_c.long()
            sm_ego_cnt.scatter_add_(1, sbc, w_ego_c)
            sm_ego_vsum.scatter_add_(1, sbc, w_ego_c * v06_q)
            sm_ego_stop.scatter_add_(1, sbc, (in_ego_c & (v06 < 0.45)).long())
            in_sm = in_any & (v06 > 1.5)
            w_sm = in_sm.long()
            is_stall = (in_sm & (v01 < 0.25 * v06) & (v06 > 2.0)).long()
            sm_cnt_acc.scatter_add_(1, sbc, w_sm)
            sm_sig_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm * SCALE_E).long())
            sm_abs_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm.abs() * SCALE_E).long())
            sm_stl_acc.scatter_add_(1, sbc, is_stall)
            b_idx = torch.floor((dp_c[..., 1] + 15.0) / 2.5).long()
            in_b = ok6 & (b_idx >= 0) & (b_idx < N_EB72)
            bc = b_idx.clamp(0, N_EB72 - 1)
            ws_i = (in_b & (v06 > 1.0)).long()
            sc_cnt = torch.zeros((B, N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, bc, ws_i).float()
            sc_sum = torch.zeros((B, N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, bc, ws_i * torch.round(dv_sm * SCALE_E).long()).float() / SCALE_E
            sm_ch = (torch.where(sc_cnt > 0, sc_sum / sc_cnt.clamp(min=1.0), torch.zeros_like(sc_cnt)) / 3.0).clamp(-3.0, 3.0).unsqueeze(-1)
            in3 = in_b & (dlc.abs() <= 1)
            flat3 = (dlc + 1).clamp(0, 2) * N_EB72 + bc
            w3_i = in3.long()
            c3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3, w3_i).float()
            vs3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3, w3_i * torch.round(v06.clamp(-2.0, 38.0) * SCALE_E).long()).float() / SCALE_E
            as3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3, w3_i * torch.round(acc_e * SCALE_E).long()).float() / SCALE_E
            vm3_raw, am3_raw, oc3 = sph_lane_isolated_1d(c3, vs3, as3, N_EB72, 2.5, v_ego0_prior)
            vm3 = (vm3_raw / 20.0).clamp(-0.2, 2.0)
            am3 = (am3_raw / 8.0).clamp(-2.0, 2.0)
            corr9 = torch.stack([vm3, am3, oc3], dim=-1).view(B, 3, N_EB72, 3).permute(0, 2, 1, 3).reshape(B, N_EB72, 9)
            euler_slices.append(torch.cat([corr9, sm_ch], dim=-1))
        for lag_s in (27, 18, 8):
            tc = (tb - lag_s).clamp(min=6)
            p_c = self.s_pos[sb, tc]
            p_1 = self.s_pos[sb, (tc - 1).clamp(min=0)]
            p_6 = self.s_pos[sb, (tc - 6).clamp(min=0)]
            l_cs = self.s_lane[sb, tc].long()
            ok6 = ~torch.isnan(p_c[..., 0]) & ~torch.isnan(p_1[..., 0]) & ~torch.isnan(p_6[..., 0])
            v01 = torch.where(ok6, (p_c[..., 1] - p_1[..., 1]) / 0.1, torch.zeros_like(p_c[..., 1]))
            v06 = torch.where(ok6, (p_c[..., 1] - p_6[..., 1]) / 0.6, torch.zeros_like(p_c[..., 1]))
            dv_sm = (v01 - v06).clamp(-14.0, 14.0)
            dp_cs = torch.nan_to_num(p_c - p_ego0[:, None, :], nan=-999.0)
            dlcs = torch.where((l_ego0[:, None] > 0) & (l_cs > 0), l_cs - l_ego0[:, None], torch.round(dp_cs[..., 0] / 3.7).long())
            sb_idx = torch.floor(dp_cs[..., 1] - SM_MIN).long()
            in_any = ok6 & (sb_idx >= 0) & (sb_idx < N_SM80)
            sbc = sb_idx.clamp(0, N_SM80 - 1)
            w_any = in_any.long()
            v06_qs = torch.round(v06.clamp(-1.0, 38.0) * SCALE_E).long()
            sm_all_cnt.scatter_add_(1, sbc, w_any)
            sm_all_vsum.scatter_add_(1, sbc, w_any * v06_qs)
            sm_stop_cnt.scatter_add_(1, sbc, (in_any & (v06 < 0.45)).long())
            in_ego_cs = in_any & (dlcs == 0)
            w_ego_cs = in_ego_cs.long()
            sm_ego_cnt.scatter_add_(1, sbc, w_ego_cs)
            sm_ego_vsum.scatter_add_(1, sbc, w_ego_cs * v06_qs)
            sm_ego_stop.scatter_add_(1, sbc, (in_ego_cs & (v06 < 0.45)).long())
            in_sm = in_any & (v06 > 1.5)
            w_sm = in_sm.long()
            is_stall = (in_sm & (v01 < 0.25 * v06) & (v06 > 2.0)).long()
            sm_cnt_acc.scatter_add_(1, sbc, w_sm)
            sm_sig_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm * SCALE_E).long())
            sm_abs_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm.abs() * SCALE_E).long())
            sm_stl_acc.scatter_add_(1, sbc, is_stall)
        sm_cnt_f = sm_cnt_acc.float()
        sm_all_cf = sm_all_cnt.float()
        sm_all_vf = sm_all_vsum.float() / SCALE_E
        sm_ego_cf = sm_ego_cnt.float()
        sm_ego_vf = sm_ego_vsum.float() / SCALE_E
        d_sp = torch.arange(-18, 19, device=dev, dtype=torch.float32)
        k_sp = torch.exp(-0.5 * (d_sp / 7.5) ** 2)
        k_sp = (k_sp / k_sp.sum()).view(1, 1, 37)
        c_bg_all = F.conv1d(sm_all_cf.unsqueeze(1), k_sp, padding=18).squeeze(1)
        v_bg_all = F.conv1d(sm_all_vf.unsqueeze(1), k_sp, padding=18).squeeze(1) / c_bg_all.clamp(min=1.0)
        v_1m_all = torch.where(sm_all_cf > 0, sm_all_vf / sm_all_cf.clamp(min=1.0), v_bg_all)
        stop_q_all = torch.where(sm_all_cf > 0, sm_stop_cnt.float() / sm_all_cf.clamp(min=1.0), torch.zeros_like(sm_all_cf))
        c_bg_ego = F.conv1d(sm_ego_cf.unsqueeze(1), k_sp, padding=18).squeeze(1)
        vp_col = v_ego0_prior.clamp(0.0, 38.0).unsqueeze(1).expand_as(c_bg_ego)
        v_bg_ego = torch.where(c_bg_ego > 0.25, F.conv1d(sm_ego_vf.unsqueeze(1), k_sp, padding=18).squeeze(1) / c_bg_ego.clamp(min=0.25), vp_col)
        d_loc = torch.arange(-4, 5, device=dev, dtype=torch.float32)
        k_loc = torch.exp(-0.5 * (d_loc / 1.8) ** 2)
        k_loc = (k_loc / k_loc.sum()).view(1, 1, 9)
        c_loc_ego = F.conv1d(sm_ego_cf.unsqueeze(1), k_loc, padding=4).squeeze(1)
        v_loc_ego = F.conv1d(sm_ego_vf.unsqueeze(1), k_loc, padding=4).squeeze(1)
        s_loc_ego = F.conv1d(sm_ego_stop.float().unsqueeze(1), k_loc, padding=4).squeeze(1)
        v_1m_ego = torch.where(c_loc_ego > 0.15, v_loc_ego / c_loc_ego.clamp(min=0.15), v_bg_ego)
        sp_vdip_ego = torch.where(c_loc_ego > 0.15, (v_1m_ego - v_bg_ego) / 3.0, torch.zeros_like(v_1m_ego)).clamp(-3.5, 3.5)
        stop_q_ego = torch.where(c_loc_ego > 0.15, s_loc_ego / c_loc_ego.clamp(min=0.15), torch.zeros_like(c_loc_ego)).clamp(0.0, 1.0)
        has_both = (c_loc_ego > 0.15) & (c_bg_all > 0.5)
        corr_shear_1m = torch.where(has_both, (v_1m_ego - v_1m_all) / 8.0, torch.zeros_like(v_1m_ego)).clamp(-3.0, 3.0)
        adj_stop_diff = torch.where(has_both, stop_q_ego - stop_q_all, torch.zeros_like(stop_q_ego)).clamp(-1.0, 1.0)
        b_q = (tb // PREF_STEP).clamp(0, self.n_pref_bkt - 1)
        pref_row = self.pref_seam[sb, b_q]
        yb_off = torch.arange(N_SM80, device=dev, dtype=torch.long).view(1, N_SM80) + int(SM_MIN)
        yb_q = torch.floor(p_ego0[:, 1:2]).long() + yb_off
        yb_valid = ((yb_q >= 0) & (yb_q < N_YBIN_PREF)).float()
        yb_qc = yb_q.clamp(0, N_YBIN_PREF - 1)
        pf_g = pref_row.gather(1, yb_qc.unsqueeze(-1).expand(B, N_SM80, 5))
        pf_cnt = pf_g[..., 0] * yb_valid
        pf_conf = pf_cnt / (pf_cnt + 25.0)
        pf_den = pf_cnt.clamp(min=1.0)
        pf_dv = (pf_g[..., 1] / pf_den / 1.5).clamp(-3.5, 3.5) * pf_conf
        pf_abs = (pf_g[..., 2] / pf_den / 1.5).clamp(0.0, 4.0) * pf_conf
        pf_dip = (pf_g[..., 3] / pf_den * 5.0).clamp(0.0, 4.0) * pf_conf
        pf_srg = (pf_g[..., 4] / pf_den * 5.0).clamp(0.0, 4.0) * pf_conf
        seam80 = torch.stack([(torch.where(sm_cnt_f > 0, sm_sig_acc.float() / SCALE_E / sm_cnt_f.clamp(min=1.0), torch.zeros_like(sm_cnt_f)) / 3.0).clamp(-3.5, 3.5), (torch.where(sm_cnt_f > 0, sm_abs_acc.float() / SCALE_E / sm_cnt_f.clamp(min=1.0), torch.zeros_like(sm_cnt_f)) / 3.0).clamp(0.0, 4.0), torch.where(sm_cnt_f > 0, sm_stl_acc.float() / sm_cnt_f.clamp(min=1.0), torch.zeros_like(sm_cnt_f)), torch.log1p(sm_all_cf) / 3.0, sp_vdip_ego, stop_q_ego, pf_dv, pf_abs, pf_dip, pf_srg, corr_shear_1m, adj_stop_diff], dim=-1)
        macro_feat = torch.stack(euler_slices, dim=1)
        t_f = tb[:, None] + self.ar_f[None, :]
        Y = self.s_pos[sb[:, None], t_f, tg[:, None]]
        Y_nbr, M_nbr, V_euler_gt, M_euler_gt = (None, None, None, None)
        if with_nbr_fut:
            Yn = self.s_pos[sb[:, None, None], t_f[:, :, None], ag[:, None, 1:]]
            Mn = ~torch.isnan(Yn[..., 0]) & ag_ok[:, None, 1:]
            Y_nbr = torch.nan_to_num(Yn, nan=0.0).permute(0, 2, 1, 3)
            M_nbr = Mn.permute(0, 2, 1)
            d_gt = torch.arange(-3, 4, device=dev, dtype=torch.float32)
            k_gt = torch.exp(-0.5 * (d_gt / 1.4) ** 2)
            k_gt = (k_gt / k_gt.sum()).view(1, 1, 7)
            vf_list, mf_list = ([], [])
            for f_off in (10, 20, 30, 40, 50):
                tf_c = (tb + f_off).clamp(max=self.Fm - 1)
                tf_m4 = (tf_c - 4).clamp(min=0)
                pf_c = self.s_pos[sb, tf_c]
                pf_4 = self.s_pos[sb, tf_m4]
                lf_c = self.s_lane[sb, tf_c].long()
                ok_f = ~torch.isnan(pf_c[..., 0]) & ~torch.isnan(pf_4[..., 0]) & (tf_c > tf_m4)[:, None]
                vf = torch.where(ok_f, (pf_c[..., 1] - pf_4[..., 1]) / 0.4, torch.zeros_like(pf_c[..., 1])).clamp(-2.0, 38.0)
                dp_f = torch.nan_to_num(pf_c - p_ego0[:, None, :], nan=0.0)
                dlf = torch.where((l_ego0[:, None] > 0) & (lf_c > 0), lf_c - l_ego0[:, None], torch.round(dp_f[..., 0] / 3.7).long())
                bf_idx = torch.floor((dp_f[..., 1] + 15.0) / 2.5).long()
                in_3f = ok_f & (bf_idx >= 0) & (bf_idx < N_EB72) & (dlf.abs() <= 1)
                flat3f = (dlf + 1).clamp(0, 2) * N_EB72 + bf_idx.clamp(0, N_EB72 - 1)
                w3f = in_3f.long()
                cf3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3f, w3f).float()
                vsf3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3f, w3f * torch.round(vf * SCALE_E).long()).float() / SCALE_E
                cf_sm = F.conv1d(cf3.view(B * 3, 1, N_EB72), k_gt, padding=3).view(B, 3, N_EB72)
                vs_sm = F.conv1d(vsf3.view(B * 3, 1, N_EB72), k_gt, padding=3).view(B, 3, N_EB72)
                vmf3 = torch.where(cf_sm > 0.05, vs_sm / cf_sm.clamp(min=0.05), torch.zeros_like(cf_sm)).permute(0, 2, 1)
                mkf3 = (cf_sm / (cf_sm + 0.2)).permute(0, 2, 1) * (cf_sm.permute(0, 2, 1) > 0.05).float()
                vf_list.append(vmf3)
                mf_list.append(mkf3)
            V_euler_gt = torch.stack(vf_list, dim=1)
            M_euler_gt = torch.stack(mf_list, dim=1)
        return (H, valid, hlane, vmeta, H_all10_rel, v_all10, macro_feat, seam80, Y, Y_nbr, M_nbr, V_euler_gt, M_euler_gt)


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


class SelfAttnBlock(nn.Module):

    def __init__(self, d, heads, drop=0.0, drop_path=0.0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = SwiGLU(d, drop=drop)
        self.dp = DropPath(drop_path)

    def forward(self, x):
        B, N, D = x.shape
        xn = self.n1(x)
        q, k, v = self.qkv(xn).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.dp(self.o(y))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


class RelValueCrossBlock(nn.Module):

    def __init__(self, d, heads, c_rel, drop=0.0, drop_path=0.0, self_mode=False):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.scale = self.dh ** (-0.5)
        self.self_mode = self_mode
        self.n1 = nn.LayerNorm(d)
        self.nm = None if self_mode else nn.LayerNorm(d)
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
        mn = xn if self.self_mode else self.nm(mem)
        rg = rel_geom.to(xn.dtype)
        q = self.q(xn).view(B, Q, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(mn).view(B, K, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        b_logit = self.bias_mlp(rg).permute(0, 3, 1, 2)
        scores = (torch.matmul(q, k.transpose(-2, -1)) * self.scale + b_logit).masked_fill(~kmask[:, None, None, :], -10000.0)
        attn = F.softmax(scores.float(), dim=-1).to(xn.dtype)
        y_sem = torch.matmul(attn, v).transpose(1, 2).reshape(B, Q, D)
        y_rel = torch.einsum('bhqk,bqkc->bqhc', attn, rg).reshape(B, Q, -1)
        x = x + self.dp(self.o(y_sem) + self.rel_v_proj(y_rel))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


class ResDilatedConv1d(nn.Module):

    def __init__(self, d, dilation=1, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(d, d, kernel_size=3, padding=dilation, dilation=dilation), nn.SiLU(), nn.Dropout(drop) if drop > 0 else nn.Identity(), nn.Conv1d(d, d, kernel_size=3, padding=1))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


def dealiased_all_agent_10hz_kin(H10_rel, v10, macro_feat=None):
    p30 = H10_rel[:, 30]

    def sv(hi, lo):
        ok = (v10[:, hi] & v10[:, lo]).unsqueeze(-1)
        return (torch.where(ok, (H10_rel[:, hi] - H10_rel[:, lo]) / ((hi - lo) * DT10), torch.zeros_like(p30)), ok)
    v01, ok01 = sv(30, 29)
    u0, oku0 = sv(30, 28)
    u1, oku1 = sv(28, 26)
    u2, oku2 = sv(26, 24)
    u3, oku3 = sv(24, 22)
    u4, oku4 = sv(22, 20)
    v04, ok04 = sv(30, 26)
    v08, ok08 = sv(30, 22)
    v16, ok16 = sv(30, 14)
    u1_f = torch.where(oku1, u1, u0)
    u2_f = torch.where(oku2, u2, u1_f)
    u3_f = torch.where(oku3, u3, u2_f)
    u4_f = torch.where(oku4, u4, u3_f)
    v_med5 = torch.stack([u0, u1_f, u2_f, u3_f, u4_f], dim=-1).median(dim=-1).values
    v_raw = torch.where(ok01 & ok04, 0.22 * v01 + 0.43 * u0 + 0.35 * v04, torch.where(ok01, 0.4 * v01 + 0.6 * u0, torch.where(oku0, u0, v04)))
    seam_imp = v_raw - v_med5
    lo_bnd = torch.tensor([-1.8, -3.6], device=H10_rel.device, dtype=v_raw.dtype)
    hi_bnd = torch.tensor([+1.8, +2.25], device=H10_rel.device, dtype=v_raw.dtype)
    v_clean = v_med5 + torch.minimum(torch.maximum(seam_imp, lo_bnd), hi_bnd)
    ok_c4 = (v10[:, 30] & v10[:, 26]).unsqueeze(-1)
    cum_surge04 = torch.where(ok_c4, H10_rel[:, 30] - H10_rel[:, 26] - 0.4 * v_med5, torch.zeros_like(p30))
    dv01_surge = torch.where(ok01, v01 - v_med5, torch.zeros_like(p30))
    uprev, okup = sv(27, 25)
    a_raw = torch.where(oku0 & okup, (v_clean - uprev) / 0.3, (v04 - v08) / 0.4)
    a_lo = torch.tensor([-4.0, -8.8], device=H10_rel.device, dtype=v_raw.dtype)
    a_hi = torch.tensor([+4.0, +4.2], device=H10_rel.device, dtype=v_raw.dtype)
    a_clean = torch.minimum(torch.maximum(a_raw, a_lo), a_hi)
    a_med = torch.where(ok04 & ok16, (v_med5 - v16) / 0.8, torch.zeros_like(a_clean)).clamp(-7.0, 5.0)
    ms_kin = torch.cat([v_clean, v_med5, v04, v08, v16, a_clean, a_med, seam_imp.clamp(-10.0, 10.0), dv01_surge.clamp(-12.0, 12.0), cum_surge04.clamp(-4.0, 4.0)], dim=-1)
    dv10_ego = (H10_rel[:, 1:, 0, 1] - H10_rel[:, :-1, 0, 1]) / DT10
    ok10_ego = v10[:, 1:, 0] & v10[:, :-1, 0]
    last12 = dv10_ego[:, -12:]
    ok12_e = ok10_ego[:, -12:].float()
    n12 = ok12_e.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu12 = (last12 * ok12_e).sum(dim=1, keepdim=True) / n12
    std12 = (((last12 - mu12) ** 2 * ok12_e).sum(dim=1, keepdim=True) / n12 + 1e-06).sqrt()
    cv_lock = torch.exp(-std12 / 0.1) * (n12 >= 8.0).float()
    ddv11 = (last12[:, 1:] - last12[:, :-1]).abs()
    quant_lock = ((ddv11 < 0.025).float() * ok12_e[:, 1:]).sum(dim=1, keepdim=True) / (n12 - 1.0).clamp(min=1.0)
    ok30_f = ok10_ego.float()
    stop_dwell = ((dv10_ego.abs() < 0.18).float() * ok30_f).sum(dim=1, keepdim=True) / ok30_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    nb_ok0 = v10[:, -1, 1:]
    nb_dx0 = H10_rel[:, -1, 1:, 0].abs()
    nb_dy0 = H10_rel[:, -1, 1:, 1].abs()
    nb_dv0 = (v_clean[:, 0:1, 1] - v_clean[:, 1:, 1]).abs()
    overlap_bypass = (nb_ok0 & (nb_dx0 < 2.2) & (nb_dy0 < 3.4) & (nb_dv0 > 1.8) & (v_clean[:, 0:1, 1] > 1.5)).any(dim=1, keepdim=True).float()
    last6 = dv10_ego[:, -6:]
    ok6_e = ok10_ego[:, -6:].float()
    n6 = ok6_e.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu6 = (last6 * ok6_e).sum(dim=1, keepdim=True) / n6
    std6 = (((last6 - mu6) ** 2 * ok6_e).sum(dim=1, keepdim=True) / n6 + 1e-06).sqrt()
    cv_lock6 = torch.exp(-std6 / 0.055) * (n6 >= 5.0).float() * (v_clean[:, 0, 1:2] > 0.35).float()
    flat_any = torch.maximum(cv_lock, cv_lock6)
    if macro_feat is not None:
        v_dn_bins = macro_feat[:, -1, 9:24, 3].float() * 20.0
        occ_dn_bins = (macro_feat[:, -1, 9:24, 5].float() > 0.05).float()
        occ_dn_sum = occ_dn_bins.sum(dim=1, keepdim=True)
        has_dn = (occ_dn_sum > 0.5).float()
        v_down_ego = torch.where(occ_dn_sum > 0.5, (v_dn_bins * occ_dn_bins).sum(dim=1, keepdim=True) / occ_dn_sum.clamp(min=1.0), v_clean[:, 0, 1:2])
    else:
        has_dn = torch.zeros_like(cv_lock)
        v_down_ego = v_clean[:, 0, 1:2]
    dv_down_ego = ((v_down_ego - v_clean[:, 0, 1:2]) / 8.0).clamp(-3.0, 3.0) * has_dn
    flat_snap_up = F.relu(dv_down_ego) * flat_any
    flat_snap_stop = F.relu(-dv_down_ego) * flat_any
    standstill_hold = (v_clean[:, 0, 1:2] < 0.28).float() * (stop_dwell > 0.65).float() * torch.sigmoid((4.5 - v_down_ego) / 1.2)
    es_dv = dv01_surge[:, 0, 1:2].clamp(-18.0, 18.0)
    es_cm = cum_surge04[:, 0, 1:2].clamp(-6.0, 6.0)
    ego_surge8 = torch.cat([torch.tanh(es_dv / 1.45), torch.tanh(es_cm / 0.45), torch.log1p(F.relu(es_dv - 1.55)) / 1.8, torch.log1p(F.relu(-es_dv - 1.85)) / 1.8, torch.log1p(F.relu(es_cm - 0.48)) / 1.2, torch.log1p(F.relu(-es_cm - 0.55)) / 1.2, torch.tanh(dv01_surge[:, 0, 0:1] / 1.2), torch.tanh(cum_surge04[:, 0, 0:1] / 0.4), cv_lock, quant_lock, stop_dwell, overlap_bypass, cv_lock6, dv_down_ego, flat_snap_up, flat_snap_stop, standstill_hold], dim=-1)
    return (v_clean, a_clean, ms_kin, ego_surge8)


def causal_deglitch_h10(H10, v10):
    orig_shape = H10.shape
    H_f = H10.reshape(-1, NH10, 2).float()
    v_f = v10.reshape(-1, NH10)
    ok = v_f[:, 1:] & v_f[:, :-1]
    dv_raw = torch.where(ok.unsqueeze(-1), (H_f[:, 1:] - H_f[:, :-1]) / DT10, torch.zeros_like(H_f[:, 1:]))
    ok_26 = v_f[:, 28] & v_f[:, 24]
    ok_tail = ok[:, -8:].float().unsqueeze(-1)
    v_tail = (dv_raw[:, -8:] * ok_tail).sum(dim=1) / ok_tail.sum(dim=1).clamp(min=1.0)
    v_fb = torch.where(ok_26.unsqueeze(-1), (H_f[:, 28] - H_f[:, 24]) / (4.0 * DT10), v_tail)
    dv_filled = torch.where(ok.unsqueeze(-1), dv_raw, v_fb.unsqueeze(1))
    dv_pad = F.pad(dv_filled.permute(0, 2, 1), (4, 4), mode='replicate').permute(0, 2, 1)
    win9 = torch.stack([dv_pad[:, i:i + 30] for i in range(9)], dim=-1)
    dv_med = win9.median(dim=-1).values
    lo = torch.tensor([-1.8, -3.6], device=H10.device, dtype=torch.float32)
    hi = torch.tensor([+1.8, +2.35], device=H10.device, dtype=torch.float32)
    dv_clean = dv_med + torch.minimum(torch.maximum(dv_filled - dv_med, lo), hi)
    rev_cum = torch.cumsum(torch.flip(dv_clean * DT10, dims=[1]), dim=1)
    past30 = H_f[:, 30:31, :] - torch.flip(rev_cum, dims=[1])
    H_smooth = torch.cat([past30, H_f[:, 30:31, :]], dim=1)
    seam_res = (H_f - H_smooth) * v_f.unsqueeze(-1).float()
    return (H_smooth.view(orig_shape), seam_res.view(orig_shape))


def build_causal_road_profile88_10hz(H10_rel, v10, dlane0):
    B, T, A, _ = H10_rel.shape
    dev = H10_rel.device
    ok01 = v10[:, 6:, 1:] & v10[:, 5:-1, 1:]
    ok06 = ok01 & v10[:, :-6, 1:]
    p_nb = H10_rel[:, 6:, 1:, :]
    v01 = torch.where(ok01, (H10_rel[:, 6:, 1:, 1] - H10_rel[:, 5:-1, 1:, 1]) / 0.1, torch.zeros_like(p_nb[..., 1]))
    v06 = torch.where(ok06, (H10_rel[:, 6:, 1:, 1] - H10_rel[:, :-6, 1:, 1]) / 0.6, v01)
    v_prev = torch.where(v10[:, 4:-2, 1:] & v10[:, :-6, 1:], (H10_rel[:, 4:-2, 1:, 1] - H10_rel[:, :-6, 1:, 1]) / 0.4, v06)
    acc = ((v01 - v_prev) / 0.3).clamp(-12.0, 10.0)
    dv_seam = (v01 - v06).clamp(-10.0, 10.0)
    dl = dlane0[:, None, 1:].expand(B, 25, A - 1)
    b_idx = torch.floor((p_nb[..., 1] + 16.0) / 2.0).long()
    in_b = ok06 & (b_idx >= 0) & (b_idx < N_BINS88)
    b_c = b_idx.clamp(0, N_BINS88 - 1)
    SCALE = 1048576.0
    ws_i = (in_b & (v06 > 1.0)).long().reshape(B, -1)
    bf = b_c.reshape(B, -1)
    s_cnt_i = torch.zeros((B, N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, bf, ws_i)
    s_dvs_i = torch.zeros((B, N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, bf, ws_i * torch.round(dv_seam.reshape(B, -1) * SCALE).long())
    s_cnt = s_cnt_i.float()
    s_dvs = s_dvs_i.float() / SCALE
    seam_ch = torch.stack([(torch.where(s_cnt > 0, s_dvs / s_cnt.clamp(min=1.0), torch.zeros_like(s_cnt)) / 3.0).clamp(-3.0, 3.0), torch.log1p(s_cnt) / 3.0, (s_cnt > 0).float()], dim=-1)
    in_3 = in_b & (dl.abs() <= 1)
    flat3 = ((dl + 1).clamp(0, 2) * N_BINS88 + b_c).reshape(B, -1)
    w3_i = in_3.long().reshape(B, -1)
    vf_i = torch.round(v06.clamp(-2.0, 38.0).reshape(B, -1) * SCALE).long() * w3_i
    af_i = torch.round(acc.reshape(B, -1) * SCALE).long() * w3_i
    c3 = torch.zeros((B, 3 * N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, flat3, w3_i).float()
    vs3 = torch.zeros((B, 3 * N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, flat3, vf_i).float() / SCALE
    as3 = torch.zeros((B, 3 * N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, flat3, af_i).float() / SCALE
    ok_e6 = v10[:, 30, 0] & v10[:, 24, 0]
    vp_e = torch.where(ok_e6, (H10_rel[:, 30, 0, 1] - H10_rel[:, 24, 0, 1]) / 0.6, torch.zeros((B,), device=dev))
    vm3_r, am3_r, oc3_r = sph_lane_isolated_1d(c3, vs3, as3, N_BINS88, 2.0, vp_e)
    vm3 = (vm3_r / 20.0).clamp(-0.2, 2.0)
    am3 = (am3_r / 8.0).clamp(-2.0, 2.0)
    corr9 = torch.stack([vm3, am3, oc3_r], dim=-1).view(B, 3, N_BINS88, 3).permute(0, 2, 1, 3).reshape(B, N_BINS88, 9)
    return torch.cat([corr9, seam_ch], dim=-1)


def query_grid_1d(field, s_pos, s_min, bin_w, n_bins):
    u = ((s_pos - s_min) / bin_w).clamp(0.0, float(n_bins - 1) - 0.0001)
    i0 = torch.floor(u).long().clamp(0, n_bins - 2)
    i1 = i0 + 1
    al = (u - i0.float()).unsqueeze(-1)
    if field.ndim == 3:
        B, _, C = field.shape
        f0 = field.gather(1, i0.unsqueeze(-1).expand(B, s_pos.shape[1], C))
        f1 = field.gather(1, i1.unsqueeze(-1).expand(B, s_pos.shape[1], C))
    else:
        B, T, _, C = field.shape
        f0 = field.gather(2, i0[:, :, None, None].expand(B, T, 1, C)).squeeze(2)
        f1 = field.gather(2, i1[:, :, None, None].expand(B, T, 1, C)).squeeze(2)
    return (1.0 - al) * f0 + al * f1


def extract_ordered_platoon13_10hz(H10_rel, v10, dlane0, vlen, is_moto=None):
    B, T, A, _ = H10_rel.shape
    ok_v = v10[:, 1:] & v10[:, :-1]
    vr = (H10_rel[:, 1:] - H10_rel[:, :-1]) / DT10 * ok_v.unsqueeze(-1).float()
    vel10 = torch.cat([vr[:, :1], vr], dim=1)
    ar = ((vel10[:, 1:] - vel10[:, :-1]) / DT10).clamp(-12.0, 10.0)
    acc10 = torch.cat([ar[:, :1], ar], dim=1)
    p0 = H10_rel[:, -1, 1:, :]
    ok0 = v10[:, -1, 1:]
    dl = dlane0[:, 1:]
    s0 = p0[..., 1]
    tie_off = torch.arange(A - 1, device=H10_rel.device, dtype=s0.dtype).unsqueeze(0)

    def pick_k(mask, dist_val, k):
        d = torch.where(mask & ok0, dist_val, torch.full_like(dist_val, 1000000.0) + tie_off)
        vals, idx = d.topk(k, dim=1, largest=False)
        return (idx, vals < 100000.0)
    len_nb0 = vlen[:, 1:, 0].float()
    len_ego0 = vlen[:, 0:1, 0].float()
    if is_moto is not None:
        lat_thr = torch.where(is_moto.view(B, 1) > 0.5, torch.full((B, 1), 1.08, device=H10_rel.device), torch.full((B, 1), 1.98, device=H10_rel.device))
    else:
        lat_thr = 1.98
    lat_block = (dl == 0) & (p0[..., 0].abs() < lat_thr)
    ahead_bumper = (s0 > 1.15) & (s0 - len_nb0 > -0.45)
    behind_bumper = (s0 < -1.15) & (-s0 - len_ego0 > -0.45)
    i_sl, ok_sl = pick_k(lat_block & ahead_bumper, s0, 7)
    i_sf, ok_sf = pick_k(lat_block & behind_bumper, -s0, 2)
    i_ll, ok_ll = pick_k((dl == -1) & (s0 > -3.0), s0 + 3.0, 2)
    i_lf, ok_lf = pick_k((dl == -1) & (s0 <= -3.0), -(s0 + 3.0), 1)
    i_rl, ok_rl = pick_k((dl == 1) & (s0 > -3.0), s0 + 3.0, 2)
    i_rf, ok_rf = pick_k((dl == 1) & (s0 <= -3.0), -(s0 + 3.0), 1)
    i_far, ok_far = pick_k((dl == 0) & (s0 > 60.0), s0, 1)
    idx16 = torch.cat([i_sl, i_sf, i_ll, i_lf, i_rl, i_rf, i_far], dim=1)
    ok16 = torch.cat([ok_sl, ok_sf, ok_ll, ok_lf, ok_rl, ok_rf, ok_far], dim=1)
    ag16 = idx16 + 1
    p16 = H10_rel.gather(2, ag16[:, None, :, None].expand(B, T, 16, 2))
    v16 = vel10.gather(2, ag16[:, None, :, None].expand(B, T, 16, 2))
    a16 = acc10.gather(2, ag16[:, None, :, None].expand(B, T, 16, 2))
    m16 = (v10.gather(2, ag16[:, None, :].expand(B, T, 16)) & ok16[:, None, :]).float()
    ego_v = vel10[:, :, 0:1, :]
    v_ego_ref0 = vel10[:, -1:, 0:1, :]
    t_p31 = (torch.arange(-T + 1, 1, device=H10_rel.device, dtype=torch.float32) * DT10).view(1, T, 1)
    dv16 = (v16 - ego_v) * m16.unsqueeze(-1)
    dv16_ref0 = (v16[..., 1:2] - v_ego_ref0[..., 1:2]) * m16.unsqueeze(-1)
    slot_feats = torch.cat([p16[..., 0:1] / 4.0 * m16.unsqueeze(-1), ((p16[..., 1:2] - v_ego_ref0[..., 1:2] * t_p31.unsqueeze(-1)) / 40.0).clamp(-4.0, 4.0) * m16.unsqueeze(-1), (v16[..., 0:1] / 3.0).clamp(-4.0, 4.0) * m16.unsqueeze(-1), (dv16_ref0 / 10.0).clamp(-3.5, 3.5), (dv16[..., 1:2] / 10.0).clamp(-3.5, 3.5), (a16[..., 1:2] / 8.0).clamp(-3.5, 3.5) * m16.unsqueeze(-1), m16.unsqueeze(-1)], dim=-1).reshape(B, T, 16 * 7)
    ego_feats = torch.cat([H10_rel[:, :, 0, 0:1] / 4.0, ((H10_rel[:, :, 0, 1:2] - v_ego_ref0[:, :, 0, 1:2] * t_p31) / 10.0).clamp(-4.0, 4.0), (vel10[:, :, 0, 0:1] / 3.0).clamp(-4.0, 4.0), ((vel10[:, :, 0, 1:2] - v_ego_ref0[:, :, 0, 1:2]) / 8.0).clamp(-3.5, 3.5), (acc10[:, :, 0, 0:1] / 6.0).clamp(-4.0, 4.0), (acc10[:, :, 0, 1:2] / 8.0).clamp(-4.0, 4.0), v10[:, :, 0:1].float(), ((p16[:, :, 0, 1:2] - H10_rel[:, :, 0, 1:2]) / 30.0).clamp(-2.0, 4.0) * m16[:, :, 0:1], (dv16[:, :, 0, 1:2] / 8.0).clamp(-3.5, 3.5) * m16[:, :, 0:1], ((p16[:, :, 1, 1:2] - H10_rel[:, :, 0, 1:2]) / 45.0).clamp(-2.0, 4.0) * m16[:, :, 1:2], (dv16[:, :, 1, 1:2] / 8.0).clamp(-3.5, 3.5) * m16[:, :, 1:2], m16[:, :, 0:1], m16[:, :, 1:2]], dim=-1)
    lead9_idx = torch.cat([i_sl, i_ll[:, 0:1], i_rl[:, 0:1]], dim=1)
    lead9_ok = torch.cat([ok_sl, ok_ll[:, 0:1], ok_rl[:, 0:1]], dim=1)
    return (torch.cat([ego_feats, slot_feats], dim=-1).permute(0, 2, 1), (lead9_idx, lead9_ok), (idx16, ok16))


def build_newell_characteristic_bank(H10_rel, v10, nbr_fut, lead9_info, y_ego_ref):
    B = H10_rel.shape[0]
    dev = H10_rel.device
    lead9_idx, lead9_ok = lead9_info
    ag9 = lead9_idx + 1
    s_past31 = H10_rel[..., 1].gather(2, ag9[:, None, :].expand(B, 31, 9)).permute(0, 2, 1)
    ok_past31 = v10.gather(2, ag9[:, None, :].expand(B, 31, 9)).permute(0, 2, 1)
    s0_9 = s_past31[:, :, -1:]
    s_fut25 = nbr_fut[..., 1].gather(1, lead9_idx[:, :, None].expand(B, 9, NF))
    v0_9 = (s_fut25[:, :, :1] - s0_9) / DT
    t_past = torch.arange(-30, 1, device=dev, dtype=torch.float32).view(1, 1, 31) * DT10
    s_past_clean = torch.where(ok_past31, s_past31, s0_9 + v0_9 * t_past)
    t_pre12 = torch.arange(-42, -30, device=dev, dtype=torch.float32).view(1, 1, 12) * DT10
    v_early = (s_past_clean[:, :, 4:5] - s_past_clean[:, :, 0:1]) / (4.0 * DT10)
    s_pre12 = s_past_clean[:, :, 0:1] + v_early * (t_pre12 - -3.0)
    s_prev25 = torch.cat([s0_9, s_fut25[:, :, :-1]], dim=2)
    s_half = 0.5 * (s_prev25 + s_fut25)
    s_fut50 = torch.stack([s_half, s_fut25], dim=-1).reshape(B, 9, 50)
    S93 = torch.cat([s_pre12, s_past_clean, s_fut50], dim=2)
    k_idx = torch.arange(1, NF + 1, device=dev, dtype=torch.long).view(NF, 1) * 2 + 42
    lags = torch.tensor([6, 10, 14, 18, 24, 30, 36, 42], device=dev, dtype=torch.long).view(1, 8)
    end_idx = k_idx - lags
    st_idx = (42 - lags).expand(NF, 8)
    y_ref_s = y_ego_ref[..., 1:2]
    S_L1 = S93[:, 0, :]
    ok_1 = lead9_ok[:, 0].float().view(B, 1, 1)
    ds_L1_lags = (S_L1[:, end_idx[:, :6]] - S_L1[:, st_idx[:, :6]]) * ok_1
    ok_6 = lead9_ok[:, :6].float().unsqueeze(1)
    gap_L1_lags = (s_fut25[:, :6, :].permute(0, 2, 1) - y_ref_s).clamp(-20.0, 180.0) * ok_6
    wave_diff_L1 = ((ds_L1_lags - y_ref_s) * ok_1).clamp(-35.0, 35.0) / 15.0
    ok_2 = lead9_ok[:, 1].float().view(B, 1, 1)
    ds_L2 = ((S93[:, 1, :][:, end_idx[:, [2, 4, 5]]] - S93[:, 1, :][:, st_idx[:, [2, 4, 5]]] - y_ref_s) * ok_2 / 18.0).clamp(-3.0, 3.0)
    ok_3 = lead9_ok[:, 2].float().view(B, 1, 1)
    ds_L3 = ((S93[:, 2, :][:, end_idx[:, [4, 5, 6]]] - S93[:, 2, :][:, st_idx[:, [4, 5, 6]]] - y_ref_s) * ok_3 / 20.0).clamp(-3.0, 3.0)
    ok_4 = lead9_ok[:, 3].float().view(B, 1, 1)
    ds_L4 = ((S93[:, 3, :][:, end_idx[:, [5, 6, 7]]] - S93[:, 3, :][:, st_idx[:, [5, 6, 7]]] - y_ref_s) * ok_4 / 22.0).clamp(-3.0, 3.0)
    ok_5 = lead9_ok[:, 4].float().view(B, 1, 1)
    ds_L5 = ((S93[:, 4, :][:, end_idx[:, [6, 7]]] - S93[:, 4, :][:, st_idx[:, [6, 7]]] - y_ref_s) * ok_5 / 24.0).clamp(-3.0, 3.0)
    ok_6 = lead9_ok[:, 5].float().view(B, 1, 1)
    ds_L6 = ((S93[:, 5, :][:, end_idx[:, [6, 7]]] - S93[:, 5, :][:, st_idx[:, [6, 7]]] - y_ref_s) * ok_6 / 25.0).clamp(-3.0, 3.0)
    ok_7 = lead9_ok[:, 6].float().view(B, 1, 1)
    ds_L7 = ((S93[:, 6, :][:, end_idx[:, [6, 7]]] - S93[:, 6, :][:, st_idx[:, [6, 7]]] - y_ref_s) * ok_7 / 26.0).clamp(-3.0, 3.0)
    ok_ll = lead9_ok[:, 7].float().view(B, 1, 1)
    ds_LL = ((S93[:, 7, :][:, end_idx[:, 1:2]] - S93[:, 7, :][:, st_idx[:, 1:2]] - y_ref_s) * ok_ll / 18.0).clamp(-3.0, 3.0)
    ok_rl = lead9_ok[:, 8].float().view(B, 1, 1)
    ds_RL = ((S93[:, 8, :][:, end_idx[:, 1:2]] - S93[:, 8, :][:, st_idx[:, 1:2]] - y_ref_s) * ok_rl / 18.0).clamp(-3.0, 3.0)
    ok_flags = lead9_ok.float().unsqueeze(1).expand(B, NF, 9)
    k_step = torch.arange(1, NF + 1, device=dev, dtype=torch.float32).view(1, NF, 1)
    y_ref_comov = (y_ref_s - y_ref_s[:, :1, :] * k_step).clamp(-25.0, 25.0) / 10.0
    return torch.cat([wave_diff_L1, gap_L1_lags / 35.0, ds_L2, ds_L3, ds_L4, ds_L5, ds_L6, ds_L7, ds_LL, ds_RL, ok_flags, y_ref_comov], dim=-1)


class CausalLeaderChainRefiner(nn.Module):

    def __init__(self, d, drop=0.04):
        super().__init__()
        self.tok_pair = nn.Sequential(nn.Linear(2 * d, d // 2), nn.SiLU())
        self.wave_conv = nn.Sequential(nn.Conv1d(d // 2 + 8, d // 2, kernel_size=5, padding=2), nn.SiLU(), ResDilatedConv1d(d // 2, dilation=2, drop=drop), nn.Conv1d(d // 2, 1, kernel_size=1))
        nn.init.normal_(self.wave_conv[-1].weight, std=0.0001)
        nn.init.zeros_(self.wave_conv[-1].bias)

    def forward(self, nbr_fut, tok_nb, H10_rel, v10, v_inst_nb, vlen_nb, lead9_info):
        B = nbr_fut.shape[0]
        dev = nbr_fut.device
        dt = self.tok_pair[0].weight.dtype
        i_sl = lead9_info[0][:, :7]
        ok_sl = lead9_info[1][:, :7]
        ag7 = i_sl + 1
        s_past31 = H10_rel[..., 1].gather(2, ag7[:, None, :].expand(B, 31, 7)).permute(0, 2, 1).float()
        ok_p31 = v10.gather(2, ag7[:, None, :].expand(B, 31, 7)).permute(0, 2, 1)
        s0_7 = s_past31[:, :, -1:]
        v0_7 = v_inst_nb[..., 1].gather(1, i_sl).float().unsqueeze(-1)
        len_7 = vlen_nb[..., 0].gather(1, i_sl).float().unsqueeze(-1)
        tok_7 = tok_nb.gather(1, i_sl[:, :, None].expand(B, 7, tok_nb.shape[-1]))
        t_past = torch.arange(-30, 1, device=dev, dtype=torch.float32).view(1, 1, 31) * DT10
        s_past_clean = torch.where(ok_p31, s_past31, s0_7 + v0_7 * t_past)
        t_fut = (torch.arange(1, NF + 1, device=dev, dtype=torch.float32) * DT).view(1, NF)
        k_idx = torch.arange(1, NF + 1, device=dev, dtype=torch.long).view(NF, 1) * 2 + 30
        lags3 = torch.tensor([6, 10, 15], device=dev, dtype=torch.long).view(1, 3)
        end3 = k_idx - lags3
        st3 = (30 - lags3).expand(NF, 3)
        s_init = nbr_fut[..., 1].gather(1, i_sl[:, :, None].expand(B, 7, NF)).float()
        s_list = [s_init[:, m, :] for m in range(7)]
        for m in range(5, -1, -1):
            s_dn = s_list[m + 1]
            s_up = s_list[m]
            s0_dn, v0_dn, len_dn = (s0_7[:, m + 1, :], v0_7[:, m + 1, :], len_7[:, m + 1, :])
            s0_up, v0_up = (s0_7[:, m, :], v0_7[:, m, :])
            s_dn_prev = torch.cat([s0_dn, s_dn[:, :-1]], dim=1)
            s_dn_50 = torch.stack([0.5 * (s_dn_prev + s_dn), s_dn], dim=-1).reshape(B, 50)
            S81_dn = torch.cat([s_past_clean[:, m + 1, :], s_dn_50], dim=1)
            ds_dn_lags = S81_dn[:, end3] - S81_dn[:, st3]
            ds_up = (s_up - s0_up).unsqueeze(-1)
            newell_res3 = ((ds_dn_lags - ds_up) / 12.0).clamp(-3.5, 3.5)
            v_dn = torch.cat([(s_dn[:, :1] - s0_dn) / DT, (s_dn[:, 1:] - s_dn[:, :-1]) / DT], dim=1)
            v_up = torch.cat([(s_up[:, :1] - s0_up) / DT, (s_up[:, 1:] - s_up[:, :-1]) / DT], dim=1)
            gap_t = (s_dn - s_up - len_dn).clamp(-8.0, 140.0)
            dv_t = (v_up - v_dn).clamp(-20.0, 25.0)
            ttc_t = (F.relu(dv_t) / gap_t.clamp(min=0.6)).clamp(max=3.0)
            comov_dn = ((s_dn - (s0_dn + v0_dn * t_fut)) / 12.0).clamp(-3.5, 3.5)
            comov_up = ((s_up - (s0_up + v0_up * t_fut)) / 12.0).clamp(-3.5, 3.5)
            tp = self.tok_pair(torch.cat([tok_7[:, m, :], tok_7[:, m + 1, :]], dim=-1).to(dt)).unsqueeze(-1).expand(B, -1, NF)
            kin8 = torch.cat([newell_res3, (gap_t / 30.0).unsqueeze(-1), (dv_t / 10.0).unsqueeze(-1), ttc_t.unsqueeze(-1), comov_dn.unsqueeze(-1), comov_up.unsqueeze(-1)], dim=-1).permute(0, 2, 1).to(dt)
            pair_ok = (ok_sl[:, m] & ok_sl[:, m + 1]).float().unsqueeze(-1)
            ds_corr = self.wave_conv(torch.cat([tp, kin8], dim=1)).float().squeeze(1).clamp(-18.0, 18.0)
            s_up_new = s_up + pair_ok * ds_corr
            s_up_new = s_up_new - pair_ok * F.softplus((s_up_new - (s_dn - len_dn - 1.15)) / 0.5) * 0.5
            s_list[m] = s_up_new
        s_ref7 = torch.stack(s_list, dim=1).to(nbr_fut.dtype)
        nbr_lon_ref = nbr_fut[..., 1].scatter(1, i_sl[:, :, None].expand(B, 7, NF), s_ref7)
        return torch.cat([nbr_fut[..., 0:1], nbr_lon_ref.unsqueeze(-1)], dim=-1)


class LaneSpeedForecaster(nn.Module):

    def __init__(self, d, c_fut=20, drop=0.05):
        super().__init__()
        self.c_fut = c_fut
        self.conv2d = nn.Sequential(nn.Conv2d(10, 48, kernel_size=(3, 5), padding=(1, 2)), nn.SiLU(), nn.Conv2d(48, 64, kernel_size=(3, 5), padding=(1, 2)), nn.SiLU(), nn.Dropout2d(drop) if drop > 0 else nn.Identity(), nn.Conv2d(64, 64, kernel_size=(3, 5), padding=(1, 4), dilation=(1, 2)), nn.SiLU())
        self.space_conv = nn.Sequential(nn.Conv1d(7 * 64, d, kernel_size=3, padding=1), nn.SiLU(), ResDilatedConv1d(d, dilation=2, drop=drop), ResDilatedConv1d(d, dilation=4, drop=drop))
        self.fut_proj = nn.Conv1d(d, NF * c_fut, kernel_size=1)
        self.v_road_head = nn.Conv1d(d, NF * 3, kernel_size=1)
        nn.init.normal_(self.v_road_head.weight, std=0.001)
        nn.init.zeros_(self.v_road_head.bias)
        self.glob_proj = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.relax_mlp = nn.Sequential(nn.Linear(d + 2, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, euler_st, v0_ego_lon):
        B = euler_st.shape[0]
        dt = self.conv2d[0].weight.dtype
        x = euler_st.permute(0, 3, 1, 2).to(dt)
        h2 = self.conv2d(x).reshape(B, 7 * 64, N_EB72)
        hs = self.space_conv(h2)
        f_fut = self.fut_proj(hs).view(B, NF, self.c_fut, N_EB72).permute(0, 1, 3, 2)
        v0_corr = euler_st[:, -1, :, :][:, :, [0, 3, 6]].float() * 20.0
        occ0_ego = euler_st[:, -1, :, 5].float()
        dv_road = self.v_road_head(hs).float().view(B, NF, 3, N_EB72).permute(0, 1, 3, 2)
        v_road_fut = (v0_corr.unsqueeze(1) + dv_road).clamp(0.0, 38.0)
        hs_near = hs[:, :, 4:52]
        g = self.glob_proj(torch.cat([hs_near.mean(dim=-1), hs_near.max(dim=-1).values], dim=-1))
        rlx = torch.sigmoid(self.relax_mlp(torch.cat([g.float(), v0_ego_lon.unsqueeze(-1) / 15.0, occ0_ego[:, 6:18].mean(-1, keepdim=True)], dim=-1)))
        alpha_step = 0.08 + 0.38 * rlx[:, 0:1]
        w_adj = 0.25 * rlx[:, 1:2]
        s_cur = torch.zeros((B, 1), device=euler_st.device, dtype=torch.float32)
        v_cur = v0_ego_lon.unsqueeze(-1).clamp(0.0, 38.0)
        s_lwr_list, v_lwr_list = ([], [])
        occ3_0 = (euler_st[:, -1, :, :][:, :, [2, 5, 8]].float() > 0.05).float()
        for k in range(NF):
            vk_slice = v_road_fut[:, k, :, :]
            q_v = query_grid_1d(vk_slice, s_cur, -15.0, 2.5, N_EB72).squeeze(1)
            q_o3 = query_grid_1d(occ3_0, s_cur, -15.0, 2.5, N_EB72).squeeze(1)
            q_o = q_o3[:, 1:2]
            g_L = q_o3[:, 0:1] * torch.exp(-((q_v[:, 0:1] - q_v[:, 1:2]) / 4.5) ** 2)
            g_R = q_o3[:, 2:3] * torch.exp(-((q_v[:, 2:3] - q_v[:, 1:2]) / 4.5) ** 2)
            w_L1, w_R1 = (0.5 * w_adj * g_L, 0.5 * w_adj * g_R)
            v_macro1 = (1.0 - w_L1 - w_R1) * q_v[:, 1:2] + w_L1 * q_v[:, 0:1] + w_R1 * q_v[:, 2:3]
            eff_a = alpha_step * q_o
            v_mid = (1.0 - eff_a) * v_cur + eff_a * v_macro1
            s_mid = s_cur + v_mid * DT
            q_v2 = query_grid_1d(vk_slice, s_mid, -15.0, 2.5, N_EB72).squeeze(1)
            q_o3_2 = query_grid_1d(occ3_0, s_mid, -15.0, 2.5, N_EB72).squeeze(1)
            g_L2 = q_o3_2[:, 0:1] * torch.exp(-((q_v2[:, 0:1] - q_v2[:, 1:2]) / 4.5) ** 2)
            g_R2 = q_o3_2[:, 2:3] * torch.exp(-((q_v2[:, 2:3] - q_v2[:, 1:2]) / 4.5) ** 2)
            w_L2, w_R2 = (0.5 * w_adj * g_L2, 0.5 * w_adj * g_R2)
            v_macro2 = (1.0 - w_L2 - w_R2) * q_v2[:, 1:2] + w_L2 * q_v2[:, 0:1] + w_R2 * q_v2[:, 2:3]
            v_next = (1.0 - eff_a) * v_cur + eff_a * 0.5 * (v_macro1 + v_macro2)
            s_cur = s_cur + 0.5 * (v_cur + v_next) * DT
            v_cur = v_next
            s_lwr_list.append(s_cur)
            v_lwr_list.append(v_cur)
        s_lwr = torch.cat(s_lwr_list, dim=1)
        v_lwr = torch.cat(v_lwr_list, dim=1)
        return (g, f_fut, v_road_fut, s_lwr, v_lwr)


class CarFollowingRollout(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.driver_mlp = nn.Sequential(nn.Linear(d + 4 + C_SURGE + 1, 64), nn.SiLU(), nn.Linear(64, 6))

    def forward(self, ego_tok, v0_lon, a0_lon, nbr_fut, lead5_info, vlen, ego_surge12, is_moto, p_nb0_lon=None):
        B = ego_tok.shape[0]
        lead5_idx, lead5_ok = lead5_info
        l1_idx, l2_idx, l3_idx = (lead5_idx[:, 0], lead5_idx[:, 1], lead5_idx[:, 2])
        l1_ok_b, l2_ok_b, l3_ok_b = (lead5_ok[:, 0], lead5_ok[:, 1], lead5_ok[:, 2])
        s_l1 = nbr_fut[..., 1].gather(1, l1_idx[:, None, None].expand(B, 1, NF)).squeeze(1)
        s_l2 = nbr_fut[..., 1].gather(1, l2_idx[:, None, None].expand(B, 1, NF)).squeeze(1)
        s_l3 = nbr_fut[..., 1].gather(1, l3_idx[:, None, None].expand(B, 1, NF)).squeeze(1)
        len_l1 = vlen[:, 1:, 0].gather(1, l1_idx.unsqueeze(1))
        len_l2 = vlen[:, 1:, 0].gather(1, l2_idx.unsqueeze(1))
        len_l3 = vlen[:, 1:, 0].gather(1, l3_idx.unsqueeze(1))
        ok23 = (l2_ok_b & l3_ok_b).float().unsqueeze(-1)
        s_l2 = s_l2 - ok23 * F.softplus((s_l2 - (s_l3 - len_l3 - 1.2)) / 0.5) * 0.5
        ok12_c = (l1_ok_b & l2_ok_b).float().unsqueeze(-1)
        s_l1 = s_l1 - ok12_c * F.softplus((s_l1 - (s_l2 - len_l2 - 1.2)) / 0.5) * 0.5
        l1_ok = l1_ok_b.float().unsqueeze(-1)
        if p_nb0_lon is not None:
            s_l1_t0 = p_nb0_lon.gather(1, l1_idx.unsqueeze(1))
            v_l1 = torch.cat([(s_l1[:, :1] - s_l1_t0) / DT, (s_l1[:, 1:] - s_l1[:, :-1]) / DT], dim=1)
        else:
            v_l1 = torch.cat([(s_l1[:, 1:2] - s_l1[:, :1]) / DT, (s_l1[:, 1:] - s_l1[:, :-1]) / DT], dim=1)
        half_len = len_l1
        gap0 = (s_l1[:, 0:1] - half_len).clamp(-5.0, 150.0) * l1_ok + (1.0 - l1_ok) * 120.0
        dv0 = (v0_lon.unsqueeze(-1) - v_l1[:, 0:1]) * l1_ok
        raw_p = self.driver_mlp(torch.cat([ego_tok.float(), v0_lon.unsqueeze(-1) / 15.0, a0_lon.unsqueeze(-1) / 5.0, gap0 / 40.0, dv0 / 10.0, ego_surge12.float(), is_moto.float()], dim=-1))
        v_des = (v0_lon.unsqueeze(-1) + 6.0 * torch.sigmoid(raw_p[:, 0:1])).clamp(0.5, 36.0)
        T_hw = 0.65 + 1.35 * torch.sigmoid(raw_p[:, 1:2])
        s_min = 1.2 + 3.0 * torch.sigmoid(raw_p[:, 2:3])
        a_max = 0.8 + 2.4 * torch.sigmoid(raw_p[:, 3:4])
        b_comf = 1.2 + 3.2 * torch.sigmoid(raw_p[:, 4:5])
        l1_ok = l1_ok * torch.sigmoid(raw_p[:, 5:6] + 2.0 * (1.0 - is_moto.float() - ego_surge12[:, 11:12].float()))
        s_e = torch.zeros((B, 1), device=ego_tok.device, dtype=torch.float32)
        v_e = v0_lon.unsqueeze(-1).clamp(0.0, 38.0)
        s_cf_list, a_cf_list = ([], [])
        two_sqrt_ab = 2.0 * torch.sqrt(a_max * b_comf).clamp(min=1.0)
        for k in range(NF):
            s_lead_k = s_l1[:, k:k + 1]
            v_lead_k = v_l1[:, k:k + 1]
            gap_k = (s_lead_k - s_e - half_len).clamp(min=0.6, max=180.0)
            dv_k = (v_e - v_lead_k).clamp(-20.0, 25.0)
            s_star = s_min + (v_e * T_hw + v_e * dv_k / two_sqrt_ab).clamp(min=0.0)
            ratio_v = (v_e / v_des.clamp(min=1.0)).clamp(0.0, 2.5)
            ratio_s = (s_star / gap_k).clamp(0.0, 4.0)
            a_idm = a_max * (1.0 - ratio_v ** 4 - l1_ok * ratio_s ** 2)
            a_k = a_idm.clamp(-8.5, 4.0)
            v_next = (v_e + a_k * DT).clamp(0.0, 38.0)
            s_e = s_e + 0.5 * (v_e + v_next) * DT
            v_e = v_next
            s_cf_list.append(s_e)
            a_cf_list.append(a_k)
        return (torch.cat(s_cf_list, dim=1), torch.cat(a_cf_list, dim=1), s_l1, len_l1)


class Ego10HzEncoder(nn.Module):

    def __init__(self, d, drop=0.05):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(9, d // 2, kernel_size=3, padding=1), nn.SiLU(), nn.Conv1d(d // 2, d, kernel_size=5, padding=2), nn.SiLU(), ResDilatedConv1d(d, dilation=2, drop=drop), ResDilatedConv1d(d, dilation=4, drop=drop), ResDilatedConv1d(d, dilation=8, drop=drop))
        self.proj = nn.Sequential(nn.Linear(4 * d + C_SURGE, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.lin31 = nn.Linear(NH10 * 2, NF * 2, bias=False)
        nn.init.zeros_(self.lin31.weight)
        self.seam_payback = nn.Sequential(nn.Linear(C_SURGE, 48), nn.SiLU(), nn.Linear(48, NF * 2))
        nn.init.zeros_(self.seam_payback[-1].weight)
        nn.init.zeros_(self.seam_payback[-1].bias)

    def forward(self, H10, v10, v_ego_clean, ego_surge8):
        H10_sm, seam_res = causal_deglitch_h10(H10, v10)
        vel = torch.cat([(H10_sm[:, 1:2] - H10_sm[:, :1]) / DT10, (H10_sm[:, 1:] - H10_sm[:, :-1]) / DT10], dim=1)
        acc = torch.cat([(vel[:, 1:2] - vel[:, :1]) / DT10, (vel[:, 1:] - vel[:, :-1]) / DT10], dim=1)
        t_past10 = (torch.arange(-NH10 + 1, 1, device=H10.device, dtype=torch.float32) * DT10).view(1, NH10, 1)
        H10_comov = H10_sm - v_ego_clean.unsqueeze(1) * t_past10
        vel_comov = vel - v_ego_clean.unsqueeze(1)
        dt = self.conv[0].weight.dtype
        inp = torch.cat([(H10_comov / torch.tensor([2.5, 8.0], device=H10.device)).clamp(-4.5, 4.5), (vel_comov / torch.tensor([2.5, 6.0], device=H10.device)).clamp(-4.5, 4.5), (acc / 10.0).clamp(-4.0, 4.0), (seam_res / 2.0).clamp(-4.0, 4.0), v10.unsqueeze(-1).float()], dim=-1).permute(0, 2, 1).to(dt)
        h = self.conv(inp)
        vf10 = v10.float().unsqueeze(1).to(h.dtype)
        h_mean = (h * vf10).sum(dim=-1) / vf10.sum(dim=-1).clamp(min=1.0)
        emb = self.proj(torch.cat([h[:, :, -1], h[:, :, -3], h[:, :, -8], h_mean, ego_surge8.to(dt)], dim=-1))
        tt = (torch.arange(1, NF + 1, device=H10.device, dtype=torch.float32) * DT).view(1, NF, 1)
        payback = self.seam_payback(ego_surge8.to(dt)).float().view(-1, NF, 2)
        y_lin = v_ego_clean.unsqueeze(1) * tt + self.lin31((H10_comov.clamp(-24.0, 24.0) / 6.0).flatten(1).to(dt)).float().view(-1, NF, 2) + payback
        return (emb, y_lin, h.transpose(1, 2))


class JointPlatoonWaveEncoder13(nn.Module):

    def __init__(self, d, heads=8, drop=0.05, drop_path=0.1):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv1d(125, d, kernel_size=3, padding=1), nn.SiLU(), ResDilatedConv1d(d, dilation=2, drop=drop), ResDilatedConv1d(d, dilation=4, drop=drop))
        self.t_pos = nn.Parameter(torch.randn(1, NH10, d) * 0.04)
        self.t_attn = SelfAttnBlock(d, heads, drop=drop, drop_path=drop_path)
        self.out_proj = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, wave31):
        dt = self.in_conv[0].weight.dtype
        h = self.in_conv(wave31.to(dt)).transpose(1, 2)
        h = self.t_attn(h + self.t_pos.to(dt))
        return (self.out_proj(torch.cat([h[:, -1], h[:, -3], h[:, -8], h.mean(dim=1)], dim=-1)), h)


class BiGatedWaveScan1d(nn.Module):

    def __init__(self, d, drop=0.05):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * d)
        self.fwd_dw = nn.Conv1d(d, d, kernel_size=5, padding=4, groups=d)
        self.bwd_dw = nn.Conv1d(d, d, kernel_size=5, padding=4, groups=d)
        self.fwd_dil = nn.Conv1d(d, d, kernel_size=3, padding=4, dilation=2, groups=d)
        self.bwd_dil = nn.Conv1d(d, d, kernel_size=3, padding=4, dilation=2, groups=d)
        self.mix = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        T = x.shape[1]
        u, g = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        ut = u.transpose(1, 2)
        uf = F.silu(self.fwd_dw(ut)[..., :T] + self.fwd_dil(ut)[..., :T]).transpose(1, 2)
        ub_in = torch.flip(ut, dims=[-1])
        ub = torch.flip(F.silu(self.bwd_dw(ub_in)[..., :T] + self.bwd_dil(ub_in)[..., :T]), dims=[-1]).transpose(1, 2)
        y = self.mix(torch.cat([uf, ub], dim=-1)) * torch.sigmoid(g)
        return x + self.drop(y)


class FactorizedSTHistory17(nn.Module):

    def __init__(self, D, heads=4, n_layers=2, drop=0.06, drop_path=0.1):
        super().__init__()
        self.D_st = D // 2
        self.in_proj = nn.Sequential(nn.Linear(14, self.D_st), nn.SiLU(), nn.Linear(self.D_st, self.D_st))
        self.t_pos = nn.Parameter(torch.randn(1, NH, self.D_st) * 0.03)
        self.slot_emb = nn.Embedding(17, self.D_st)
        self.t_blks = nn.ModuleList([SelfAttnBlock(self.D_st, heads, drop=drop, drop_path=drop_path) for _ in range(n_layers)])
        self.s_blks = nn.ModuleList([RelValueCrossBlock(self.D_st, heads, c_rel=8, drop=drop, drop_path=drop_path, self_mode=True) for _ in range(n_layers)])
        self.out_proj = nn.Sequential(nn.Linear(3 * self.D_st, D), nn.SiLU(), nn.Linear(D, D))
        nn.init.normal_(self.out_proj[-1].weight, std=0.001)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, H10_raw, H10_sm, v10, dlane_seq, vlen, v_inst, plat12_info):
        B, _, A, _ = H10_sm.shape
        dev = H10_sm.device
        dt = self.in_proj[0].weight.dtype
        idx16, ok16 = plat12_info
        ag17 = torch.cat([torch.zeros((B, 1), device=dev, dtype=torch.long), idx16 + 1], dim=1)
        ok17 = torch.cat([torch.ones((B, 1), device=dev, dtype=torch.bool), ok16], dim=1)
        p5_raw = H10_raw[:, ::2].gather(2, ag17[:, None, :, None].expand(B, NH, 17, 2)).float()
        p5_sm = H10_sm[:, ::2].gather(2, ag17[:, None, :, None].expand(B, NH, 17, 2)).float()
        v5_ok = v10[:, ::2].gather(2, ag17[:, None, :].expand(B, NH, 17)) & ok17[:, None, :]
        idx_t = torch.arange(0, NH10, 2, device=dev)
        idx_tm1 = (idx_t - 1).clamp(min=0)
        p_hi = H10_raw[:, idx_t].gather(2, ag17[:, None, :, None].expand(B, NH, 17, 2)).float()
        p_lo = H10_raw[:, idx_tm1].gather(2, ag17[:, None, :, None].expand(B, NH, 17, 2)).float()
        v10_ok_hi = v10[:, idx_t].gather(2, ag17[:, None, :].expand(B, NH, 17))
        v10_ok_lo = v10[:, idx_tm1].gather(2, ag17[:, None, :].expand(B, NH, 17))
        vel5_raw = torch.where((v10_ok_hi & v10_ok_lo).unsqueeze(-1) & (idx_t.view(1, NH, 1, 1) > 0), (p_hi - p_lo) / DT10, torch.zeros_like(p_hi))
        vel5_raw[:, 0] = vel5_raw[:, 1]
        vel5_sm = torch.cat([(p5_sm[:, 1:2] - p5_sm[:, :1]) / DT, (p5_sm[:, 1:] - p5_sm[:, :-1]) / DT], dim=1)
        acc5_sm = torch.cat([(vel5_sm[:, 1:2] - vel5_sm[:, :1]) / DT, (vel5_sm[:, 1:] - vel5_sm[:, :-1]) / DT], dim=1)
        v17_0 = v_inst.gather(1, ag17[:, :, None].expand(B, 17, 2)).float()
        v_ego0 = v17_0[:, 0:1, :]
        len17 = vlen.gather(1, ag17[:, :, None].expand(B, 17, 1)).float()
        dl17 = dlane_seq.gather(2, ag17[:, None, :].expand(B, NH, 17)).float()
        t_p5 = (torch.arange(-NH + 1, 1, device=dev, dtype=torch.float32) * DT).view(1, NH, 1, 1)
        p_self_gal = (p5_sm - p5_sm[:, -1:, :, :] - v17_0[:, None, :, :] * t_p5) * v5_ok.unsqueeze(-1).float()
        vel_gal = (vel5_sm - v_ego0[:, None, :, :]) * v5_ok.unsqueeze(-1).float()
        vel_raw_diff = (vel5_raw - vel5_sm).clamp(-6.0, 6.0) * v5_ok.unsqueeze(-1).float()
        acc_g = acc5_sm.clamp(-10.0, 10.0) * v5_ok.unsqueeze(-1).float()
        p_res = (p5_raw - p5_sm).clamp(-3.0, 3.0) * v5_ok.unsqueeze(-1).float()
        feat14 = torch.cat([(p_self_gal / torch.tensor([2.5, 8.0], device=dev)).clamp(-4.5, 4.5), (vel_gal / torch.tensor([3.0, 10.0], device=dev)).clamp(-4.5, 4.5), (vel_raw_diff / torch.tensor([2.5, 5.0], device=dev)).clamp(-3.5, 3.5), (acc_g / 8.0).clamp(-3.5, 3.5), (p_res / 1.5).clamp(-3.0, 3.0), dl17.unsqueeze(-1) / 3.0, len17[:, None, :, :].expand(B, NH, 17, 1) / 15.0, v5_ok.unsqueeze(-1).float(), torch.arange(-NH + 1, 1, device=dev, dtype=torch.float32).view(1, NH, 1, 1).expand(B, NH, 17, 1) / 15.0], dim=-1)
        h = self.in_proj(feat14.to(dt)) + self.t_pos.unsqueeze(2).to(dt) + self.slot_emb.weight.view(1, 1, 17, self.D_st).to(dt)
        dp = p5_sm[:, :, None, :, :] - p5_sm[:, :, :, None, :]
        dv = vel5_sm[:, :, None, :, :] - vel5_sm[:, :, :, None, :]
        dx, ds = (dp[..., 0:1], dp[..., 1:2])
        dvx, dvs = (dv[..., 0:1], dv[..., 1:2])
        ll = torch.where(ds > 0.0, len17[:, None, None, :, :], len17[:, None, :, None, :])
        gap = (ds.abs() - ll).clamp(min=0.4)
        inv_ttc = (F.relu(-dvs * torch.sign(ds)) / gap).clamp(max=2.5)
        same_l = ((dl17[:, :, None, :] - dl17[:, :, :, None]).abs() < 0.5).float().unsqueeze(-1)
        rel8 = torch.cat([(dx / 4.0).clamp(-4.5, 4.5), (ds / 40.0).clamp(-4.5, 4.5), (gap * torch.sign(ds) / 30.0).clamp(-4.5, 4.5), (dvx / 3.0).clamp(-4.0, 4.0), (dvs / 10.0).clamp(-4.0, 4.0), same_l, (ds > 0.0).float(), inv_ttc], dim=-1).reshape(B * NH, 17, 17, 8).to(dt)
        smask = v5_ok.reshape(B * NH, 17).clone()
        smask[:, 0] = True
        for tb, sb in zip(self.t_blks, self.s_blks):
            ht = h.permute(0, 2, 1, 3).reshape(B * 17, NH, self.D_st)
            ht = tb(ht)
            h = ht.view(B, 17, NH, self.D_st).permute(0, 2, 1, 3)
            hs = h.reshape(B * NH, 17, self.D_st)
            hs = sb(hs, hs, rel8, smask)
            h = hs.view(B, NH, 17, self.D_st)
        vf = v5_ok.float().unsqueeze(-1).to(h.dtype)
        h_mean = (h * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        st_emb17 = self.out_proj(torch.cat([h[:, -1], h[:, -3], h_mean], dim=-1)) * ok17.unsqueeze(-1).to(dt)
        return (st_emb17, ag17, ok17)


class FactorizedSTFuture17CoEvolver(nn.Module):

    def __init__(self, D, heads=4, n_iters=2, drop=0.06, drop_path=0.1):
        super().__init__()
        self.D_st = D // 2
        self.n_iters = n_iters
        self.node_proj = nn.Linear(D, self.D_st)
        self.step_pos = nn.Parameter(torch.randn(1, 1, NF, self.D_st) * 0.03)
        self.slot_emb = nn.Embedding(17, self.D_st)
        self.iter_in = nn.ModuleList([nn.Sequential(nn.Linear(self.D_st + 8 + 3 + C_SEAM, self.D_st), nn.SiLU()) for _ in range(n_iters)])
        self.s_blks = nn.ModuleList([RelValueCrossBlock(self.D_st, heads, c_rel=8, drop=drop, drop_path=drop_path, self_mode=True) for _ in range(n_iters)])
        self.t_waves = nn.ModuleList([BiGatedWaveScan1d(self.D_st, drop=drop) for _ in range(n_iters)])
        self.t_blks = nn.ModuleList([SelfAttnBlock(self.D_st, heads, drop=drop, drop_path=drop_path) for _ in range(n_iters)])
        self.dy_heads = nn.ModuleList([nn.Sequential(nn.Linear(self.D_st, self.D_st), nn.SiLU(), nn.Linear(self.D_st, 2)) for _ in range(n_iters)])
        for hd in self.dy_heads:
            nn.init.normal_(hd[-1].weight, std=0.0001)
            nn.init.zeros_(hd[-1].bias)

    def forward(self, y_ego_init, nbr_fut_init, tok_up, p_ag0, v_inst, vlen, v_road72, seam80, ag17, ok17):
        B = y_ego_init.shape[0]
        dev = y_ego_init.device
        dt = self.node_proj.weight.dtype
        idx16 = ag17[:, 1:] - 1
        y16_init = nbr_fut_init.gather(1, idx16[:, :, None, None].expand(B, 16, NF, 2)).float()
        Y17 = torch.cat([y_ego_init.float().unsqueeze(1), y16_init], dim=1)
        p17_0 = p_ag0.gather(1, ag17[:, :, None].expand(B, 17, 2)).float()
        v17_0 = v_inst.gather(1, ag17[:, :, None].expand(B, 17, 2)).float()
        len17 = vlen.gather(1, ag17[:, :, None].expand(B, 17, 1)).float()
        tok17 = self.node_proj(tok_up.gather(1, ag17[:, :, None].expand(B, 17, tok_up.shape[-1])))
        tt = (torch.arange(1, NF + 1, device=dev, dtype=torch.float32) * DT).view(1, 1, NF, 1)
        t_norm = (tt / 5.0).expand(B, 17, NF, 1)
        t_rel_col = (tt / 5.0).view(1, NF, 1, 1, 1).expand(B, NF, 17, 17, 1)
        h = tok17.unsqueeze(2).expand(B, 17, NF, self.D_st) + self.step_pos.to(dt) + self.slot_emb.weight.view(1, 17, 1, self.D_st).to(dt)
        smask = ok17.unsqueeze(1).expand(B, NF, 17).reshape(B * NF, 17).clone()
        smask[:, 0] = True
        for r in range(self.n_iters):
            Y_prev = torch.cat([p17_0.unsqueeze(2), Y17[:, :, :-1, :]], dim=2)
            V17 = (Y17 - Y_prev) / DT
            y_gal = Y17 - p17_0.unsqueeze(2) - v17_0.unsqueeze(2) * tt
            v_gal = V17 - v17_0.unsqueeze(2)
            v_ego_diff = V17 - v17_0[:, 0:1, None, :]
            s17 = Y17[..., 1]
            vr_l, sm_l = ([], [])
            for tk in range(NF):
                vr_k = (query_grid_1d(v_road72[:, tk].float(), s17[:, :, tk], -15.0, 2.5, N_EB72) - v17_0[:, :, 1:2]).clamp(-20.0, 20.0) / 10.0
                vr_l.append(vr_k)
            vr17 = torch.stack(vr_l, dim=2)
            sm17 = query_grid_1d(seam80.float(), s17.reshape(B, 17 * NF), SM_MIN, 1.0, N_SM80).view(B, 17, NF, C_SEAM)
            step_f = torch.cat([h.float(), (y_gal / torch.tensor([3.0, 12.0], device=dev)).clamp(-4.5, 4.5), (v_gal / torch.tensor([3.0, 8.0], device=dev)).clamp(-4.5, 4.5), (v_ego_diff / torch.tensor([3.0, 10.0], device=dev)).clamp(-4.5, 4.5), len17.unsqueeze(2).expand(B, 17, NF, 1) / 15.0, t_norm, vr17, sm17], dim=-1).to(dt)
            h = h + self.iter_in[r](step_f)
            Y_t = Y17.permute(0, 2, 1, 3)
            V_t = V17.permute(0, 2, 1, 3)
            dp = Y_t[:, :, None, :, :] - Y_t[:, :, :, None, :]
            dv = V_t[:, :, None, :, :] - V_t[:, :, :, None, :]
            dx, ds = (dp[..., 0:1], dp[..., 1:2])
            dvx, dvs = (dv[..., 0:1], dv[..., 1:2])
            ll = torch.where(ds > 0.0, len17[:, None, None, :, :], len17[:, None, :, None, :])
            gap = (ds.abs() - ll).clamp(min=0.4)
            inv_ttc = (F.relu(-dvs * torch.sign(ds)) / gap).clamp(max=2.5)
            rel8 = torch.cat([(dx / 4.0).clamp(-4.5, 4.5), (ds / 45.0).clamp(-4.5, 4.5), (gap * torch.sign(ds) / 35.0).clamp(-4.5, 4.5), (dvx / 3.0).clamp(-4.0, 4.0), (dvs / 10.0).clamp(-4.0, 4.0), (dx.abs() < 1.85).float(), inv_ttc, t_rel_col], dim=-1).reshape(B * NF, 17, 17, 8).to(dt)
            hs = h.permute(0, 2, 1, 3).reshape(B * NF, 17, self.D_st)
            hs = self.s_blks[r](hs, hs, rel8, smask)
            h = hs.view(B, NF, 17, self.D_st).permute(0, 2, 1, 3)
            ht = h.reshape(B * 17, NF, self.D_st)
            ht = self.t_blks[r](self.t_waves[r](ht))
            h = ht.view(B, 17, NF, self.D_st)
            dY17 = self.dy_heads[r](h).float() * ok17[:, :, None, None].float()
            Y17 = Y17 + dY17
        oh16 = F.one_hot(idx16, nbr_fut_init.shape[1]).float() * ok17[:, 1:, None].float()
        cnt16 = oh16.sum(dim=1)
        ref_sum = torch.einsum('bka,bkfd->bafd', oh16, Y17[:, 1:])
        nbr_out = torch.where(cnt16[:, :, None, None] > 0.5, ref_sum / cnt16.clamp(min=1.0)[:, :, None, None], nbr_fut_init.float())
        return (Y17[:, 0], nbr_out, h[:, 0])


class HighwayDecoder(nn.Module):

    def __init__(self, D, M, heads, c_fut=20, use_loc=False, drop=0.05, drop_path=0.1):
        super().__init__()
        self.M = M
        self.use_loc = use_loc
        self.mode_q = nn.Parameter(torch.randn(M, D) * 0.05)
        self.dec_cross = RelValueCrossBlock(D, heads, c_rel=14, drop=drop, drop_path=drop_path)
        self.dec_self = SelfAttnBlock(D, heads, drop=drop, drop_path=drop_path * 0.5)
        self.mode_kin = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, NF * 4))
        nn.init.normal_(self.mode_kin[-1].weight, std=0.001)
        nn.init.zeros_(self.mode_kin[-1].bias)
        self.mode_logit = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 1))
        self.lane_corr_gain = nn.Parameter(torch.tensor(-0.45))
        self.s1_ode_logits = nn.Parameter(torch.full((1, 1, NF, 2), -2.2))
        self.step25_q = nn.Parameter(torch.randn(1, NF, D // 2) * 0.04)
        self.ego_to_s1 = nn.Linear(D, D // 2)
        self.plat_tok_proj = nn.Linear(D, D // 2)
        self.sync25_cross = RelValueCrossBlock(D // 2, max(heads // 2, 4), c_rel=10, drop=drop, drop_path=drop_path * 0.5)
        self.sync25_temporal = SelfAttnBlock(D // 2, max(heads // 2, 4), drop=drop, drop_path=drop_path * 0.5)
        self.s1_head = nn.Sequential(nn.Linear(D // 2, D // 2), nn.SiLU(), nn.Linear(D // 2, 2))
        nn.init.normal_(self.s1_head[-1].weight, std=0.0001)
        nn.init.zeros_(self.s1_head[-1].bias)
        c_step = D // 2 + D // 2 + D // 2 + 12 + 12 + 3 * C_SEAM + C_SURGE + c_fut + 3 + 50 + C_NEWELL + 6 + (24 if use_loc else 0)
        self.bi_wave = BiGatedWaveScan1d(D, drop=drop)
        self.ego_step_proj = nn.Linear(D, D // 2)
        self.step_in = nn.Sequential(nn.Linear(c_step, D), nn.SiLU())
        self.step_pos = nn.Parameter(torch.randn(1, NF, D) * 0.03)
        self.step_attn = SelfAttnBlock(D, heads, drop=drop, drop_path=drop_path * 0.5)
        self.step_conv_body = nn.Sequential(ResDilatedConv1d(D, dilation=1, drop=drop), ResDilatedConv1d(D, dilation=2, drop=drop), ResDilatedConv1d(D, dilation=4, drop=drop))
        self.step_attn2 = SelfAttnBlock(D, heads, drop=drop, drop_path=drop_path * 0.5)
        self.head_1s = nn.Conv1d(D, 2, kernel_size=1)
        self.head_2s3s = nn.Conv1d(D, 2, kernel_size=1)
        self.head_full = nn.Conv1d(D, 2, kernel_size=1)
        self.short16_in = nn.Sequential(nn.Linear(c_step, D), nn.SiLU())
        self.mem31_cross25 = RelValueCrossBlock(D, heads, c_rel=6, drop=drop * 0.5, drop_path=drop_path * 0.4, self_mode=False)
        self.short16_wave = BiGatedWaveScan1d(D, drop=drop * 0.5)
        self.short16_cross31 = RelValueCrossBlock(D, heads, c_rel=6, drop=drop * 0.4, drop_path=drop_path * 0.35, self_mode=False)
        self.short16_attn = SelfAttnBlock(D, heads, drop=drop * 0.5, drop_path=drop_path * 0.4)
        self.short16_head = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 2))
        nn.init.normal_(self.short16_head[-1].weight, std=0.0001)
        nn.init.zeros_(self.short16_head[-1].bias)
        self.logvar_head = nn.Conv1d(D, 1, kernel_size=1)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)
        self.bumper_env_head = nn.Conv1d(D, 2, kernel_size=1)
        nn.init.zeros_(self.bumper_env_head.weight)
        nn.init.zeros_(self.bumper_env_head.bias)
        for hd in (self.head_1s, self.head_2s3s, self.head_full):
            nn.init.normal_(hd.weight, std=0.0001)
            nn.init.zeros_(hd.bias)

    def forward(self, ego_tok, tok, tok_fut, ego_pair14, exist, y_lin, nbr_fut, vlen, prof88, seam80, ego_surge8, f_fut72, v_road72, euler0_72, s_lwr, v_lwr, s_cf, a_cf, H10_rel, v10, lead5_info, plat12_info, origin, site, seam_emb_fn, s_l1_casc=None, len_l1=None, is_moto=None, mem31=None, rel_lag25=None, mask31=None, y_coev=None, h_coev=None):
        B, A, D = tok.shape
        dt = ego_tok.dtype
        qm = self.mode_q.unsqueeze(0).expand(B, -1, -1).to(dt) + ego_tok.unsqueeze(1)
        qm = self.dec_cross(qm, tok, ego_pair14.expand(B, self.M, A, 14), exist)
        qm = self.dec_self(qm)
        kin = self.mode_kin(qm).float().view(B, self.M, NF, 4)
        da, dp_res = (kin[..., :2], kin[..., 2:])
        dv_seq = torch.cumsum(da * DT, dim=2)
        mu_modes0 = y_lin.unsqueeze(1) + torch.cumsum(dv_seq * DT, dim=2) + dp_res
        v_corr_lin = query_grid_1d(v_road72.float(), y_lin[..., 1].clamp(-14.0, 160.0), -15.0, 2.5, N_EB72)
        dx_m = mu_modes0[..., 0]
        w_thr = float(1.0 / (1.0 + 2.718281828 ** (1.55 / 0.6)))
        w_left = F.relu(torch.sigmoid((-dx_m - 1.55) / 0.6) - w_thr) / (1.0 - w_thr)
        w_right = F.relu(torch.sigmoid((dx_m - 1.55) / 0.6) - w_thr) / (1.0 - w_thr)
        dv_target = w_left * (v_corr_lin[:, None, :, 0] - v_corr_lin[:, None, :, 1]) + w_right * (v_corr_lin[:, None, :, 2] - v_corr_lin[:, None, :, 1])
        dy_corr = F.softplus(self.lane_corr_gain) * torch.cumsum(dv_target.clamp(-10.0, 10.0) * DT, dim=2)
        w_s1_ode = 0.35 * torch.sigmoid(self.s1_ode_logits)
        dy_s1_ode = w_s1_ode[..., 0] * (s_cf - y_lin[..., 1]).clamp(-25.0, 25.0).unsqueeze(1) + w_s1_ode[..., 1] * (s_lwr - y_lin[..., 1]).clamp(-25.0, 25.0).unsqueeze(1)
        mu_modes = torch.cat([mu_modes0[..., 0:1], mu_modes0[..., 1:2] + (dy_corr + dy_s1_ode).unsqueeze(-1)], dim=-1)
        logits_m = self.mode_logit(qm).float().squeeze(-1)
        pi_m = F.softmax(logits_m, dim=-1)
        y_bayes0 = torch.einsum('bm,bmtd->btd', pi_m, mu_modes)
        idx16, ok16 = plat12_info
        plat16_fut = nbr_fut.gather(1, idx16[:, :, None, None].expand(B, 16, NF, 2))
        plat16_p0 = H10_rel[:, -1, 1:, :].float().gather(1, idx16[:, :, None].expand(B, 16, 2))
        all13_fut = torch.cat([y_bayes0.unsqueeze(1), plat16_fut], dim=1).permute(0, 2, 1, 3)
        all13_prev = torch.cat([torch.cat([torch.zeros((B, 1, 2), device=tok.device), plat16_p0], dim=1).unsqueeze(1), all13_fut[:, :-1, :, :]], dim=1)
        all13_v = (all13_fut - all13_prev) / DT
        len13 = torch.cat([vlen[:, 0:1, 0], vlen[:, 1:, 0].gather(1, idx16)], dim=1)
        mask13 = torch.cat([torch.ones((B, 1), device=tok.device, dtype=torch.bool), ok16], dim=1)
        dp13 = all13_fut - all13_fut[:, :, 0:1, :]
        dv13 = all13_v - all13_v[:, :, 0:1, :]
        dist13 = (dp13.pow(2).sum(-1, keepdim=True) + 1e-08).sqrt()
        lead_len13 = torch.where(dp13[..., 1:2] > 0.0, len13[:, None, :, None], len13[:, None, 0:1, None])
        gap13 = (dp13[..., 1:2].abs() - lead_len13).clamp(-10.0, 150.0)
        closing13 = F.relu(-dv13[..., 1:2] * torch.sign(dp13[..., 1:2]))
        ttc13 = (closing13 / gap13.clamp(min=0.5)).clamp(max=3.0)
        rel10 = torch.cat([dp13[..., 0:1] / 4.0, dp13[..., 1:2] / 40.0, gap13 * torch.sign(dp13[..., 1:2]) / 30.0, dv13[..., 0:1] / 3.0, dv13[..., 1:2] / 10.0, dist13 / 40.0, (dp13[..., 0:1].abs() < 1.85).float(), (dp13[..., 1:2] > 0.0).float(), ttc13, torch.arange(1, NF + 1, device=tok.device, dtype=torch.float32).view(1, NF, 1, 1).expand(B, NF, 17, 1) * DT / 5.0], dim=-1)
        tok13 = torch.cat([tok_fut[:, 0:1, :], tok_fut[:, 1:, :].gather(1, idx16[:, :, None].expand(B, 16, D))], dim=1)
        mem13 = self.plat_tok_proj(tok13)
        q25 = self.step25_q.to(dt) + self.ego_to_s1(ego_tok).unsqueeze(1)
        h_sync = self.sync25_cross(q25, mem13, rel10.to(dt), mask13)
        h_sync = self.sync25_temporal(h_sync)
        y_s1 = y_bayes0 + self.s1_head(h_sync).float()
        s_hat = y_s1[..., 1]
        v_s1 = (y_s1 - torch.cat([torch.zeros((B, 1, 2), device=tok.device), y_s1[:, :-1, :]], dim=1)) / DT
        t_sec = (torch.arange(1, NF + 1, device=tok.device, dtype=torch.float32) * DT).view(1, NF)
        v_lin = (y_lin - torch.cat([torch.zeros((B, 1, 2), device=tok.device), y_lin[:, :-1, :]], dim=1)) / DT
        v_ego_ref = v_lin[:, 0:1, 1:2]
        prof88_gal = prof88.float().clone()
        for c_vi in (0, 3, 6):
            prof88_gal[..., c_vi] = ((prof88_gal[..., c_vi] * 20.0 - v_ego_ref.squeeze(-1)) / 10.0).clamp(-2.5, 2.5)
        prof_q = query_grid_1d(prof88_gal, s_hat, -16.0, 2.0, N_BINS88)
        seam_c = query_grid_1d(seam80, s_hat, SM_MIN, 1.0, N_SM80)
        seam_m = query_grid_1d(seam80, s_hat - 1.5, SM_MIN, 1.0, N_SM80)
        seam_p = query_grid_1d(seam80, s_hat + 1.5, SM_MIN, 1.0, N_SM80)
        seam_3pt = torch.cat([seam_m, seam_c, seam_p], dim=-1)
        ffut_q = query_grid_1d(f_fut72.float(), s_hat, -15.0, 2.5, N_EB72)
        vroad_q = (query_grid_1d(v_road72.float(), s_hat, -15.0, 2.5, N_EB72) - v_lin[..., 1:2]).clamp(-20.0, 20.0) / 10.0
        euler0_gal = euler0_72.float().clone()
        for c_vi in (0, 3, 6):
            euler0_gal[..., c_vi] = ((euler0_gal[..., c_vi] * 20.0 - v_ego_ref.squeeze(-1)) / 10.0).clamp(-2.5, 2.5)
        c_speeds = (-5.2, -3.8, -2.0, 0.0, 6.0)
        fan_list = [query_grid_1d(euler0_gal, s_hat - cw * t_sec, -15.0, 2.5, N_EB72) for cw in c_speeds]
        char_fan5 = torch.cat(fan_list, dim=-1)
        newell_q = build_newell_characteristic_bank(H10_rel, v10, nbr_fut, lead5_info, y_s1)
        kin_ode10 = torch.cat([y_s1[..., 0:1] / 4.0, (y_s1[..., 1:2] - y_lin[..., 1:2]).clamp(-20.0, 20.0) / 8.0, v_s1[..., 0:1] / 3.0, (v_s1[..., 1:2] - v_lin[..., 1:2]).clamp(-15.0, 15.0) / 6.0, (s_lwr.unsqueeze(-1) - y_s1[..., 1:2]).clamp(-25.0, 25.0) / 10.0, (v_lwr.unsqueeze(-1) - v_lin[..., 1:2]).clamp(-15.0, 15.0) / 6.0, (s_cf.unsqueeze(-1) - y_s1[..., 1:2]).clamp(-25.0, 25.0) / 10.0, a_cf.unsqueeze(-1) / 6.0, (s_lwr.unsqueeze(-1) - y_lin[..., 1:2]).clamp(-25.0, 25.0) / 10.0, (s_cf.unsqueeze(-1) - y_lin[..., 1:2]).clamp(-25.0, 25.0) / 10.0], dim=-1)
        mode_var = torch.einsum('bm,bmtd->btd', pi_m, (mu_modes - y_bayes0.unsqueeze(1)) ** 2)
        mode_std = ((mode_var + 1e-06).sqrt() / torch.tensor([1.5, 4.0], device=tok.device)).clamp(0.0, 4.0)
        mode_span = ((mu_modes.max(dim=1).values - mu_modes.min(dim=1).values) / torch.tensor([3.0, 10.0], device=tok.device)).clamp(0.0, 4.0)
        dx_nb_t = (nbr_fut[..., 0] - y_s1[:, None, :, 0]).abs()
        ds_clr_t = nbr_fut[..., 1] - vlen[:, 1:, 0:1] - y_s1[:, None, :, 1]
        in_fut_corr = exist[:, 1:, None] & (dx_nb_t < 1.8) & (ds_clr_t > -1.5)
        min_cutin_clr = torch.where(in_fut_corr, ds_clr_t, torch.full_like(ds_clr_t, 120.0)).min(dim=1).values
        has_cutin = in_fut_corr.any(dim=1).float()
        cutin_feat2 = torch.stack([min_cutin_clr.clamp(-2.0, 80.0) / 25.0 * has_cutin + (1.0 - has_cutin) * 3.2, has_cutin], dim=-1)
        extra_s2 = torch.cat([mode_std, mode_span, cutin_feat2], dim=-1)
        ego_step = self.ego_step_proj(ego_tok).unsqueeze(1).expand(B, NF, -1)
        surge_step = ego_surge8.unsqueeze(1).expand(B, NF, C_SURGE)
        if y_coev is not None and h_coev is not None:
            coev_diff = ((y_coev.float() - y_s1.float()) / torch.tensor([3.0, 10.0], device=tok.device)).clamp(-4.5, 4.5)
            h_coev_use = h_coev.to(dt)
        else:
            coev_diff = torch.zeros((B, NF, 2), device=tok.device, dtype=torch.float32)
            h_coev_use = torch.zeros((B, NF, ego_step.shape[-1]), device=tok.device, dtype=dt)
        parts = [h_sync, ego_step, h_coev_use, kin_ode10.to(dt), coev_diff.to(dt), prof_q.to(dt), seam_3pt.to(dt), surge_step.to(dt), ffut_q.to(dt), vroad_q.to(dt), char_fan5.to(dt), newell_q.to(dt), extra_s2.to(dt)]
        if self.use_loc and seam_emb_fn is not None:
            parts.append(seam_emb_fn(origin, y_s1, site).to(dt))
        cat_parts = torch.cat(parts, dim=-1)
        hs = self.step_in(cat_parts) + self.step_pos.to(dt)
        if mem31 is not None and rel_lag25 is not None and (mask31 is not None):
            hs = self.mem31_cross25(hs, mem31, rel_lag25, mask31)
        hs = self.bi_wave(self.step_attn(hs))
        hc = self.step_conv_body(hs.permute(0, 2, 1)).permute(0, 2, 1)
        hc = self.step_attn2(hc).permute(0, 2, 1)
        dy_full = self.head_full(hc).permute(0, 2, 1).float()
        dy_2s3s = self.head_2s3s(hc).permute(0, 2, 1).float()
        dy_1s = self.head_1s(hc).permute(0, 2, 1).float()
        t_col = t_sec.unsqueeze(-1)
        w_1s = torch.sigmoid((1.65 - t_col) / 0.28)
        w_2s3s = torch.sigmoid((t_col - 1.15) / 0.3) * torch.sigmoid((3.65 - t_col) / 0.35)
        y_long = y_s1 + dy_full + w_2s3s * dy_2s3s + w_1s * dy_1s
        cat16 = cat_parts[:, :16, :]
        h16 = self.short16_in(cat16) + self.step_pos[:, :16, :].to(dt)
        h16 = self.short16_wave(h16)
        if mem31 is not None and rel_lag25 is not None and (mask31 is not None):
            h16 = self.short16_cross31(h16, mem31, rel_lag25[:, :16, :, :], mask31)
        h16 = self.short16_attn(h16)
        dy_sh16 = self.short16_head(h16).float()
        y_short16 = y_long[:, :16, :] + dy_sh16
        g16 = torch.ones((1, 16, 1), device=cat_parts.device, dtype=torch.float32)
        g16[:, 15, :] = 0.45
        y_blend16 = g16 * y_short16 + (1.0 - g16) * y_long[:, :16, :]
        y_raw_out = torch.cat([y_blend16, y_long[:, 16:, :]], dim=1)
        if s_l1_casc is not None and len_l1 is not None:
            env_p = self.bumper_env_head(hc).permute(0, 2, 1).float()
            l1_idx0, l1_ok0 = (lead5_info[0][:, 0], lead5_info[1][:, 0].float().unsqueeze(-1))
            x_l1_fut = nbr_fut[..., 0].gather(1, l1_idx0[:, None, None].expand(B, 1, NF)).squeeze(1)
            same_corr_fut = torch.sigmoid((1.75 - (y_raw_out[..., 0] - x_l1_fut).abs()) / 0.35)
            not_moto_g = 1.0 - is_moto.float() if is_moto is not None else 1.0
            not_bypass = 1.0 - ego_surge8[:, 11:12].float()
            g_env = l1_ok0 * not_moto_g * not_bypass * same_corr_fut * torch.sigmoid(env_p[..., 0] + 1.4)
            s_buf = 0.85 + 3.2 * torch.sigmoid(env_p[..., 1] - 0.4)
            s_ceil = s_l1_casc - len_l1 - s_buf
            y_lon_safe = y_raw_out[..., 1] - g_env * F.softplus((y_raw_out[..., 1] - s_ceil) / 0.55) * 0.55
            y_out = torch.cat([y_raw_out[..., 0:1], y_lon_safe.unsqueeze(-1)], dim=-1)
        else:
            y_out = y_raw_out
        logvar25 = self.logvar_head(hc).permute(0, 2, 1).float().clamp(-3.5, 3.0)
        return (y_out, y_long, y_s1, mu_modes, logits_m, logvar25)


class HighwayForecaster(nn.Module):

    def __init__(self, D=256, L_enc=4, M=8, n_subheads=5, heads=8, drop=0.06, drop_path=0.12, use_loc=0):
        super().__init__()
        self.D = D
        self.M = M
        self.n_subheads = n_subheads
        self.use_loc = bool(use_loc)
        if self.use_loc:
            self.loc_mlp = nn.Sequential(nn.Linear(19, D), nn.SiLU(), nn.Dropout(0.1), nn.Linear(D, D))
            nn.init.normal_(self.loc_mlp[-1].weight, std=0.0001)
            nn.init.zeros_(self.loc_mlp[-1].bias)
            self.seam_y_emb = nn.Embedding(2 * 64, 16)
            self.seam_lane_emb = nn.Embedding(2 * 12, 8)
            self.seam_loc_drop = nn.Dropout(0.15)
            nn.init.normal_(self.seam_y_emb.weight, std=0.012)
            nn.init.normal_(self.seam_lane_emb.weight, std=0.012)
        self.rel_lane_emb = nn.Embedding(7, 8)
        self.vcls_emb = nn.Embedding(5, 8)
        self.tconv = nn.Sequential(nn.Conv1d(19, D // 2, kernel_size=3, padding=1), nn.SiLU(), nn.Conv1d(D // 2, D, kernel_size=3, padding=1), nn.SiLU(), ResDilatedConv1d(D, dilation=2, drop=drop), ResDilatedConv1d(D, dilation=4, drop=drop))
        self.ag_proj = nn.Sequential(nn.Linear(2 * D + 42, 2 * D), nn.SiLU(), nn.Dropout(drop) if drop > 0 else nn.Identity(), nn.Linear(2 * D, D))
        self.ego10_enc = Ego10HzEncoder(D, drop=drop)
        self.wave_enc = JointPlatoonWaveEncoder13(D, heads=heads, drop=drop, drop_path=drop_path * 0.8)
        self.euler2d = LaneSpeedForecaster(D, c_fut=20, drop=drop)
        self.seam_conv = nn.Sequential(nn.Conv1d(C_SEAM, 32, kernel_size=5, padding=2), nn.SiLU(), nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.SiLU())
        self.seam_glob = nn.Sequential(nn.Linear(128, D // 2), nn.SiLU(), nn.Linear(D // 2, D // 2))
        self.ego_fuse = nn.Sequential(nn.Linear(4 * D + D // 2, 2 * D), nn.SiLU(), nn.Linear(2 * D, D), nn.LayerNorm(D))
        self.mem31_norm = nn.LayerNorm(D)
        self.multirel_aff = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 4))
        self.multirel_proj = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 14))
        nn.init.zeros_(self.multirel_proj[-1].weight)
        nn.init.zeros_(self.multirel_proj[-1].bias)
        dpr = [drop_path * i / max(L_enc - 1, 1) for i in range(L_enc)]
        self.enc = nn.ModuleList([RelValueCrossBlock(D, heads, c_rel=14, drop=drop, drop_path=dpr[i], self_mode=True) for i in range(L_enc)])
        self.nbr10_conv = nn.Sequential(nn.Conv1d(9, 64, kernel_size=3, padding=1), nn.SiLU(), nn.Conv1d(64, 64, kernel_size=5, padding=4, dilation=2), nn.SiLU())
        self.nbr10_proj = nn.Sequential(nn.Linear(64 * 3, D), nn.SiLU(), nn.Linear(D, D))
        nn.init.normal_(self.nbr10_proj[-1].weight, std=0.001)
        nn.init.zeros_(self.nbr10_proj[-1].bias)
        self.st_hist17 = FactorizedSTHistory17(D, heads=max(heads // 2, 4), n_layers=2, drop=drop, drop_path=drop_path * 0.7)
        self.st_fut17 = FactorizedSTFuture17CoEvolver(D, heads=max(heads // 2, 4), n_iters=2, drop=drop, drop_path=drop_path * 0.7)
        self.leader_chain_ref = CausalLeaderChainRefiner(D, drop=drop * 0.6)
        self.nbr_lin31 = nn.Linear(NH10 * 2, NF * 2, bias=False)
        nn.init.zeros_(self.nbr_lin31.weight)
        self.nbr_up_blk = RelValueCrossBlock(D, heads, c_rel=14, drop=drop, drop_path=drop_path * 0.5, self_mode=True)
        self.nbr_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, NF * 2))
        nn.init.normal_(self.nbr_head[-1].weight, std=0.0001)
        nn.init.zeros_(self.nbr_head[-1].bias)
        self.nbr_pde_ref = nn.Sequential(nn.Linear(D + 5 * (3 + C_SEAM) + 4, D), nn.SiLU(), nn.Linear(D, NF * 2))
        nn.init.normal_(self.nbr_pde_ref[-1].weight, std=0.0001)
        nn.init.zeros_(self.nbr_pde_ref[-1].bias)
        self.nbr_fut_emb = nn.Sequential(nn.Linear(NF * 2, D), nn.SiLU(), nn.Linear(D, D))
        self.cf_rollout = CarFollowingRollout(D)
        self.subheads = nn.ModuleList([HighwayDecoder(D, M, heads, c_fut=20, use_loc=self.use_loc, drop=drop, drop_path=drop_path) for _ in range(n_subheads)])

    def _query_seam_emb(self, origin, y_rel_step, site, lat_sign=1.0):
        y_abs = (origin[:, 1:2] + y_rel_step[..., 1]).clamp(0.0, 740.0)
        x_abs = origin[:, 0:1] + lat_sign * y_rel_step[..., 0]
        st_l = site.long().clamp(0, 1).unsqueeze(1)
        yf = y_abs / 12.0
        y0b = torch.floor(yf).long().clamp(0, 62)
        wy = (yf - y0b.float()).clamp(0.0, 1.0).unsqueeze(-1)
        ey = (1.0 - wy) * self.seam_y_emb(y0b + st_l * 64) + wy * self.seam_y_emb((y0b + 1).clamp(0, 63) + st_l * 64)
        x_bin = torch.floor(x_abs / 3.5).long().clamp(0, 11) + st_l * 12
        return self.seam_loc_drop(torch.cat([ey, self.seam_lane_emb(x_bin)], dim=-1))

    def _pair_frenet14(self, p_cur, v_cur, a_cur, dlane_cur, vlen):
        dp = p_cur[:, None, :, :] - p_cur[:, :, None, :]
        dv = v_cur[:, None, :, :] - v_cur[:, :, None, :]
        da = a_cur[:, None, :, :] - a_cur[:, :, None, :]
        dx, ds = (dp[..., 0:1], dp[..., 1:2])
        dvx, dvs = (dv[..., 0:1], dv[..., 1:2])
        das = da[..., 1:2]
        dist = (dp.pow(2).sum(dim=-1, keepdim=True) + 1e-08).sqrt()
        dl_raw = (dlane_cur[:, None, :] - dlane_cur[:, :, None]).float().unsqueeze(-1)
        dlane = dl_raw.clamp(-3.0, 3.0) / 3.0
        same_lane = (dl_raw.abs() < 0.5).float()
        adj_lane = ((dl_raw.abs() >= 0.5) & (dl_raw.abs() <= 1.5)).float()
        ahead = (ds > 0.0).float()
        lead_len = torch.where(ds > 0.0, vlen[:, None, :, :], vlen[:, :, None, :])
        gap = (ds.abs() - lead_len).clamp(min=0.4)
        closing = F.relu(-dvs * torch.sign(ds))
        inv_ttc = (closing / gap).clamp(max=2.5)
        kl_len = vlen[:, None, :, :].expand_as(dx) / 15.0
        return torch.cat([dx / 4.0, ds / 45.0, (gap * torch.sign(ds)).clamp(-90.0, 155.0) / 35.0, dvx / 3.0, dvs / 10.0, das.clamp(-10.0, 10.0) / 8.0, dist / 45.0, torch.log1p(dist) / 3.8, dlane, same_lane, adj_lane, ahead, inv_ttc, kl_len], dim=-1)

    def forward_full(self, H, valid, hlane, vmeta, H10_all_rel, v10_all, macro_feat, seam80, lat_flip=False):
        B, T, A, _ = H.shape
        exist = valid[:, -1, :].clone()
        exist[:, 0] = True
        origin = H[:, -1, 0, :].float()
        site = vmeta[:, 0, 2].float()
        if lat_flip:
            H = H.clone()
            H[..., 0] = 2.0 * origin[:, None, None, 0] - H[..., 0]
            H10_all_rel = H10_all_rel.clone()
            H10_all_rel[..., 0] = -H10_all_rel[..., 0]
            macro_feat = torch.cat([macro_feat[..., 6:9], macro_feat[..., 3:6], macro_feat[..., 0:3], macro_feat[..., 9:10]], dim=-1)
        H10_sm_all, seam_res_all = causal_deglitch_h10(H10_all_rel.permute(0, 2, 1, 3), v10_all.permute(0, 2, 1))
        H10_sm_all = H10_sm_all.permute(0, 2, 1, 3)
        seam_res_all = seam_res_all.permute(0, 2, 1, 3)
        H10_clean_all = torch.where(v10_all.unsqueeze(-1), H10_all_rel.float(), H10_sm_all.float()) * exist[:, None, :, None].float()
        H10_all_rel = H10_clean_all
        H_raw5 = H10_clean_all[:, ::2, :, :].float()
        H_sm5 = H10_sm_all[:, ::2, :, :].float()
        sr5 = (H_raw5 - H_sm5).norm(dim=-1, keepdim=True)
        w_crisp = torch.exp(-sr5 / 0.35)
        H_rel = (w_crisp * H_raw5 + (1.0 - w_crisp) * H_sm5) * exist[:, None, :, None].float()
        is_moto = (vmeta[:, 0, 0:1].long() == 1).float()
        v_inst, a_inst, ms_kin10, ego_surge8 = dealiased_all_agent_10hz_kin(H10_clean_all, v10_all, macro_feat=macro_feat)
        e10_emb, y_lin, h_ego31 = self.ego10_enc(H10_clean_all[:, :, 0, :], v10_all[:, :, 0], v_inst[:, 0, :], ego_surge8)
        p_ag0 = H_rel[:, -1, :, :]
        h_local = (H_rel - p_ag0[:, None, :, :]) * exist[:, None, :, None].float()
        vel_raw = (H_rel[:, 1:, :, :] - H_rel[:, :-1, :, :]) / DT
        vel_s = torch.cat([vel_raw[:, :1], vel_raw], dim=1)
        acc_raw = (vel_raw[:, 1:, :, :] - vel_raw[:, :-1, :, :]) / DT
        acc_s = torch.cat([acc_raw[:, :2], acc_raw], dim=1)
        l_ego0 = hlane[:, -1:, 0:1]
        has_l = (l_ego0 > 0) & (hlane > 0)
        dlane_raw = torch.where(has_l, hlane - l_ego0, torch.round(H_rel[..., 0] / 3.7).long())
        if lat_flip:
            dlane_raw = -dlane_raw
        dlane_seq = dlane_raw.clamp(-3, 3)
        dlane0 = dlane_seq[:, -1, :]
        prof88 = build_causal_road_profile88_10hz(H10_all_rel.float(), v10_all, dlane0)
        e_glob, f_fut72, v_road72, s_lwr, v_lwr = self.euler2d(macro_feat.float(), v_inst[:, 0, 1])
        euler0_72 = macro_feat[:, -1, :, :].float()
        dt = self.ag_proj[0].weight.dtype
        sm_h = self.seam_conv(seam80.permute(0, 2, 1).to(dt))
        sm_near = sm_h[:, :, 12:84]
        e_seam = self.seam_glob(torch.cat([sm_near.mean(dim=-1), sm_near.max(dim=-1).values], dim=-1))
        vlen = vmeta[..., 1:2].float().clamp(1.5, 25.0)
        lemb = self.rel_lane_emb((dlane_seq + 3).clamp(0, 6))
        l_chg = (hlane != hlane[:, -1:, :]).float().unsqueeze(-1) * valid.unsqueeze(-1).float()
        dlane_t = (dlane_seq.float() / 3.0 * valid.float()).unsqueeze(-1)
        t_past5 = (torch.arange(-T + 1, 1, device=H.device, dtype=torch.float32) * DT).view(1, T, 1, 1)
        h_local_gal = ((h_local - v_inst[:, None, :, :] * t_past5) / torch.tensor([2.5, 8.0], device=H.device)).clamp(-4.0, 4.0)
        vel_s_gal = ((vel_s - v_inst[:, None, 0:1, :]) / torch.tensor([2.5, 8.0], device=H.device)).clamp(-4.0, 4.0)
        seq = torch.cat([h_local_gal.to(dt), ((H_rel - p_ag0[:, None, :, :]) / torch.tensor([6.0, 30.0], device=H.device)).clamp(-4.0, 4.0).to(dt), vel_s_gal.to(dt), (acc_s / 8.0).clamp(-3.5, 3.5).to(dt), valid.unsqueeze(-1).to(dt), lemb.to(dt), l_chg.to(dt), dlane_t.to(dt)], dim=-1)
        hc = self.tconv(seq.permute(0, 2, 3, 1).reshape(B * A, 19, T))
        vf5 = valid.permute(0, 2, 1).reshape(B * A, 1, T).to(hc.dtype)
        hc_mean = (hc * vf5).sum(dim=-1) / vf5.sum(dim=-1).clamp(min=1.0)
        h_pool = torch.cat([hc[:, :, -1], hc_mean], dim=-1).view(B, A, 2 * self.D)
        nb_ok, nb_dl, nb_vs = (exist[:, 1:], dlane0[:, 1:], v_inst[:, 1:, 1])
        has_l_corr = (nb_ok & (nb_dl <= -1)).any(1, keepdim=True).float()
        has_r_corr = (nb_ok & (nb_dl >= 1)).any(1, keepdim=True).float()
        wl, wr = ((nb_ok & (nb_dl == -1)).float(), (nb_ok & (nb_dl == 1)).float())
        vd_l = torch.where(wl.sum(1, keepdim=True) > 0, (nb_vs * wl).sum(1, keepdim=True) / wl.sum(1, keepdim=True).clamp(min=1.0) - v_inst[:, 0, 1:2], torch.zeros_like(has_l_corr)) / 10.0
        vd_r = torch.where(wr.sum(1, keepdim=True) > 0, (nb_vs * wr).sum(1, keepdim=True) / wr.sum(1, keepdim=True).clamp(min=1.0) - v_inst[:, 0, 1:2], torch.zeros_like(has_r_corr)) / 10.0
        corr4 = torch.cat([has_l_corr, has_r_corr, vd_l.clamp(-2.5, 2.5), vd_r.clamp(-2.5, 2.5)], dim=-1).unsqueeze(1).expand(B, A, 4)
        dv0_ego = (v_inst - v_inst[:, 0:1, :]) * exist.unsqueeze(-1).float()
        dist0 = (p_ag0.pow(2).sum(dim=-1, keepdim=True) + 1e-08).sqrt()
        lead_len0 = torch.where(p_ag0[..., 1:2] > 0.0, vlen, vlen[:, 0:1, :])
        gap0 = (p_ag0[..., 1:2].abs() - lead_len0).clamp(-5.0, 150.0)
        ttc0 = (F.relu(-dv0_ego[..., 1:2] * torch.sign(p_ag0[..., 1:2])) / gap0.clamp(min=0.5)).clamp(max=2.5)
        dl0 = dlane0.float().unsqueeze(-1) / 3.0
        ego_rel0 = torch.cat([p_ag0[..., 0:1] / 4.0, p_ag0[..., 1:2] / 50.0, gap0 * torch.sign(p_ag0[..., 1:2]) / 35.0, dv0_ego[..., 0:1] / 3.0, dv0_ego[..., 1:2] / 10.0, dist0 / 50.0, dl0, ttc0, corr4], dim=-1).clamp(-4.0, 4.0).to(dt)
        vcls = self.vcls_emb(vmeta[..., 0].long().clamp(0, 4)).to(dt)
        is_ego = torch.zeros((B, A, 1), device=H.device, dtype=dt)
        is_ego[:, 0, 0] = 1.0
        v_ref5 = v_inst[:, 0:1, :].repeat(1, 1, 5)
        ms_gal = ms_kin10.clone()
        ms_gal[..., :10] = ms_gal[..., :10] - v_ref5
        sc20 = torch.tensor([3.0, 8.0] * 5 + [5.0, 8.0, 5.0, 8.0, 4.0, 10.0, 4.0, 10.0, 1.5, 2.5], device=H.device)
        ms_scaled = (ms_gal / sc20).clamp(-5.0, 5.0).to(dt)
        tok = self.ag_proj(torch.cat([h_pool, ms_scaled, ego_rel0, (vlen / 10.0).to(dt), vcls, is_ego], dim=-1))
        wave31, lead5_info, plat12_info = extract_ordered_platoon13_10hz(H10_sm_all, v10_all, dlane0, vlen, is_moto=is_moto)
        w_ego, h_wave31 = self.wave_enc(wave31)
        mem31 = self.mem31_norm(h_ego31 + h_wave31)
        ego_fused = self.ego_fuse(torch.cat([tok[:, 0], e10_emb.to(dt), w_ego, e_glob.to(dt), e_seam.to(dt)], dim=-1))
        if self.use_loc:
            y0 = origin[:, 1:2]
            four = [f(2.0 * math.pi * y0 / L) for L in (24.0, 48.0, 96.0, 160.0, 256.0, 384.0, 512.0, 1024.0) for f in (torch.sin, torch.cos)]
            lf = torch.cat([origin[:, 0:1] / 25.0, y0 / 600.0, site.unsqueeze(1)] + four, dim=-1)
            ego_fused = ego_fused + self.loc_mlp(lf.to(dt))
        tok = torch.cat([ego_fused.unsqueeze(1), tok[:, 1:]], dim=1)
        st_emb17, ag17, ok17 = self.st_hist17(H10_clean_all, H10_sm_all, v10_all, dlane_seq, vlen, v_inst, plat12_info)
        oh17 = F.one_hot(ag17, A).to(tok.dtype) * ok17.unsqueeze(-1).to(tok.dtype)
        cnt17 = oh17.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        tok = tok + torch.einsum('bka,bkd->bad', oh17, st_emb17.to(tok.dtype)) / cnt17
        pair14_base = self._pair_frenet14(p_ag0, v_inst, a_inst, dlane0, vlen).to(dt)
        aff_logits = self.multirel_aff(pair14_base).permute(0, 3, 1, 2).float()
        aff_logits = aff_logits.masked_fill(~exist[:, None, None, :], -10000.0)
        P_mr = F.softmax(aff_logits / 1.5, dim=-1) * exist[:, None, :, None].float()
        M_infd = torch.matmul(P_mr, P_mr.transpose(-1, -2))
        M_infg = torch.matmul(P_mr.transpose(-1, -2), P_mr)
        mr12 = torch.cat([P_mr, M_infd, M_infg], dim=1).permute(0, 2, 3, 1).to(dt)
        pair14 = pair14_base + self.multirel_proj(mr12)
        t_p10_all = (torch.arange(-NH10 + 1, 1, device=H.device, dtype=torch.float32) * DT10).view(1, NH10, 1, 1)
        H10_nb_l0 = (H10_sm_all[:, :, 1:, :] - H10_sm_all[:, -1:, 1:, :]) * exist[:, None, 1:, None].float()
        H10_nb_g0 = (H10_nb_l0 - v_inst[:, None, 1:, :] * t_p10_all) * exist[:, None, 1:, None].float()
        vel10_nb = torch.cat([(H10_sm_all[:, 1:2, 1:, :] - H10_sm_all[:, :1, 1:, :]) / DT10, (H10_sm_all[:, 1:, 1:, :] - H10_sm_all[:, :-1, 1:, :]) / DT10], dim=1)
        vel10_nb_g0 = (vel10_nb - v_inst[:, None, 1:, :]) * exist[:, None, 1:, None].float()
        acc10_nb = torch.cat([(vel10_nb[:, 1:2] - vel10_nb[:, :1]) / DT10, (vel10_nb[:, 1:] - vel10_nb[:, :-1]) / DT10], dim=1) * exist[:, None, 1:, None].float()
        nb10_in = torch.cat([(H10_nb_g0 / torch.tensor([2.5, 8.0], device=H.device)).clamp(-4.5, 4.5), (vel10_nb_g0 / torch.tensor([2.5, 6.0], device=H.device)).clamp(-4.5, 4.5), (acc10_nb / 10.0).clamp(-4.0, 4.0), (seam_res_all[:, :, 1:, :] / 2.0).clamp(-4.0, 4.0), v10_all[:, :, 1:, None].float()], dim=-1).permute(0, 2, 3, 1).reshape(B * (A - 1), 9, NH10).to(dt)
        h_nb10 = self.nbr10_conv(nb10_in)
        vf_nb10 = v10_all[:, :, 1:].permute(0, 2, 1).reshape(B * (A - 1), 1, NH10).to(h_nb10.dtype)
        h_nb10_mean = (h_nb10 * vf_nb10).sum(dim=-1) / vf_nb10.sum(dim=-1).clamp(min=1.0)
        emb_nb10 = self.nbr10_proj(torch.cat([h_nb10[:, :, -1], h_nb10[:, :, -4], h_nb10_mean], dim=-1)).view(B, A - 1, self.D)
        emb_nb10 = emb_nb10 * exist[:, 1:, None].to(emb_nb10.dtype)
        tok = torch.cat([tok[:, :1, :], tok[:, 1:, :] + emb_nb10], dim=1)
        for blk in self.enc:
            tok = blk(tok, tok, pair14, exist)
        tok_up = self.nbr_up_blk(tok, tok, pair14, exist)
        tt = (torch.arange(1, NF + 1, device=H.device, dtype=torch.float32) * DT).view(1, 1, NF, 1)
        t_p10_nb = (torch.arange(-NH10 + 1, 1, device=H.device, dtype=torch.float32) * DT10).view(1, NH10, 1, 1)
        H10_nb_loc = (H10_sm_all[:, :, 1:, :] - H10_sm_all[:, -1:, 1:, :]) * exist[:, None, 1:, None].float()
        H10_nb_gal = (H10_nb_loc - v_inst[:, None, 1:, :] * t_p10_nb) * exist[:, None, 1:, None].float()
        nb_lin_res = self.nbr_lin31((H10_nb_gal.permute(0, 2, 1, 3) / 10.0).reshape(B * (A - 1), NH10 * 2).to(dt)).float().view(B, A - 1, NF, 2)
        nbr_cv = p_ag0[:, 1:, None, :] + v_inst[:, 1:, None, :] * tt + nb_lin_res
        nbr_fut0 = nbr_cv + self.nbr_head(tok_up[:, 1:]).float().view(B, A - 1, NF, 2)
        s_nb_hzn = nbr_fut0[:, :, HZN, 1]
        vr_nb_list, sm_nb_list = ([], [])
        for hi_k, hk_idx in enumerate(HZN):
            s_nh = s_nb_hzn[:, :, hi_k]
            vr_diff = (query_grid_1d(v_road72[:, hk_idx].float(), s_nh, -15.0, 2.5, N_EB72) - v_inst[:, 1:, 1:2]).clamp(-20.0, 20.0) / 10.0
            vr_nb_list.append(vr_diff)
            sm_nb_list.append(query_grid_1d(seam80.float(), s_nh, SM_MIN, 1.0, N_SM80))
        nb_field_q = torch.cat(vr_nb_list + sm_nb_list, dim=-1)
        nb_meta4 = torch.cat([p_ag0[:, 1:, 1:2] / 50.0, ((v_inst[:, 1:, 1:2] - v_inst[:, 0:1, 1:2]) / 10.0).clamp(-3.0, 3.0), dlane0[:, 1:].float().unsqueeze(-1) / 3.0, vlen[:, 1:] / 12.0], dim=-1)
        nbr_fut_pre = nbr_fut0 + self.nbr_pde_ref(torch.cat([tok_up[:, 1:], nb_field_q.to(dt), nb_meta4.to(dt)], dim=-1)).float().view(B, A - 1, NF, 2)
        y_ego_coev, nbr_fut_coev, h_ego_coev = self.st_fut17(y_lin, nbr_fut_pre, tok_up, p_ag0, v_inst, vlen, v_road72, seam80, ag17, ok17)
        nbr_fut = self.leader_chain_ref(nbr_fut_coev, tok_up[:, 1:], H10_sm_all, v10_all, v_inst[:, 1:], vlen[:, 1:], lead5_info)
        s_cf, a_cf, s_l1_casc, len_l1_c = self.cf_rollout(tok[:, 0], v_inst[:, 0, 1], a_inst[:, 0, 1], nbr_fut, lead5_info, vlen, ego_surge8, is_moto, p_nb0_lon=p_ag0[:, 1:, 1])
        all_fut_rel = torch.cat([y_lin.unsqueeze(1), nbr_fut - p_ag0[:, 1:, None, :]], dim=1)
        all_fut_gal = (all_fut_rel - v_inst[:, :, None, :] * tt) * exist[:, :, None, None].float()
        tok_fut = tok_up + self.nbr_fut_emb((all_fut_gal.flatten(2) / 15.0).to(dt))
        ego_pair14 = pair14[:, :1, :, :]
        lat_s = -1.0 if lat_flip else 1.0
        seam_fn = (lambda o, y, s: self._query_seam_emb(o, y, s, lat_s)) if self.use_loc else None
        tf_25 = (torch.arange(1, NF + 1, device=H.device, dtype=torch.float32) * DT).view(1, NF, 1)
        tp_31 = (torch.arange(-NH10 + 1, 1, device=H.device, dtype=torch.float32) * DT10).view(1, 1, NH10)
        dtau = tf_25 - tp_31
        l_idx9, l_ok9 = lead5_info
        s0_nb = p_ag0[:, 1:, 1]
        len_nb = vlen[:, 1:, 0]
        gap_l1_0 = (s0_nb.gather(1, l_idx9[:, 0:1]) - len_nb.gather(1, l_idx9[:, 0:1])).clamp(0.0, 120.0)
        gap_l2_0 = (s0_nb.gather(1, l_idx9[:, 1:2]) - len_nb.gather(1, l_idx9[:, 1:2])).clamp(0.0, 150.0)
        tau_w1 = (gap_l1_0 / 5.0).unsqueeze(-1)
        tau_w2 = (gap_l2_0 / 5.0).unsqueeze(-1)
        res_w1 = torch.exp(-0.5 * ((dtau - tau_w1) / 0.45) ** 2) * l_ok9[:, 0:1, None].float()
        res_w2 = torch.exp(-0.5 * ((dtau - tau_w2) / 0.65) ** 2) * l_ok9[:, 1:2, None].float()
        dtau_b = dtau.expand(B, NF, NH10)
        rel_lag25 = torch.stack([dtau_b / 4.0, torch.log1p(dtau_b) / 2.0, tf_25.expand(B, NF, NH10) / 5.0, (-tp_31).expand(B, NF, NH10) / 3.0, res_w1, res_w2], dim=-1).to(dt)
        mask31 = v10_all[:, :, 0].clone()
        mask31[:, -1] = True
        y_heads, ylong_heads, ys1_heads, mu_list, log_list, lv_list = ([], [], [], [], [], [])
        for sh in self.subheads:
            yh, ylg, ys1, mum, lgm, lvh = sh(tok[:, 0], tok_up, tok_fut, ego_pair14, exist, y_lin, nbr_fut, vlen, prof88, seam80, ego_surge8, f_fut72, v_road72, euler0_72, s_lwr, v_lwr, s_cf, a_cf, H10_sm_all, v10_all, lead5_info, plat12_info, origin, site, seam_fn, s_l1_casc=s_l1_casc, len_l1=len_l1_c, is_moto=is_moto, mem31=mem31, rel_lag25=rel_lag25, mask31=mask31, y_coev=y_ego_coev, h_coev=h_ego_coev)
            y_heads.append(yh)
            ylong_heads.append(ylg)
            ys1_heads.append(ys1)
            mu_list.append(mum)
            log_list.append(lgm)
            lv_list.append(lvh)
        if lat_flip:

            def _flip_x(t):
                return torch.cat([-t[..., 0:1], t[..., 1:2]], dim=-1)
            y_heads = [_flip_x(t) for t in y_heads]
            ylong_heads = [_flip_x(t) for t in ylong_heads]
            ys1_heads = [_flip_x(t) for t in ys1_heads]
            mu_list = [_flip_x(t) for t in mu_list]
            y_ego_coev = _flip_x(y_ego_coev)
            nbr_fut = _flip_x(nbr_fut)
            v_road72 = v_road72[..., [2, 1, 0]]
        lv_stack = torch.stack(lv_list, dim=0)
        w_prec = F.softmax(-0.65 * lv_stack, dim=0)
        pred_prec = (w_prec * torch.stack(y_heads, dim=0)).sum(dim=0)
        return {'pred_rel': pred_prec, 'y_long_ens': torch.stack(ylong_heads, dim=0).mean(dim=0), 'y_s1_ens': torch.stack(ys1_heads, dim=0).mean(dim=0), 'y_ego_coev': y_ego_coev, 'plat16_info': plat12_info, 'y_heads': y_heads, 'ylong_heads': ylong_heads, 'mu_list': mu_list, 'log_list': log_list, 'lv_list': lv_list, 'origin': origin, 'nbr_fut': nbr_fut, 'lead9_info': lead5_info, 'v_road72': v_road72, 's_lwr': s_lwr, 's_cf': s_cf}


@torch.no_grad()
def inject_highway_seam_eiv_gpu(H, valid, H10_all_rel, v10_all, g, p_eiv=0.14):
    if p_eiv <= 0.0:
        return (H, H10_all_rel)
    B = H.shape[0]
    dev = H.device
    u = torch.rand((B,), device=dev, generator=g)
    m_step = u < 0.55 * p_eiv
    m_frz = (u >= 0.55 * p_eiv) & (u < p_eiv)
    if not bool((m_step | m_frz).any()):
        return (H, H10_all_rel)
    d10 = torch.zeros((B, NH10, 2), device=dev, dtype=torch.float32)
    if bool(m_step.any()):
        e1 = -torch.log(torch.rand((B, 1), device=dev, generator=g).clamp(min=1e-06))
        e2 = -torch.log(torch.rand((B, 1), device=dev, generator=g).clamp(min=1e-06))
        dy = (0.52 * (e1 - e2)).clamp(-3.2, 3.2)
        dx = (0.08 * torch.randn((B, 1), device=dev, generator=g)).clamp(-0.35, 0.35)
        d0_step = torch.cat([dx, dy], dim=-1) * m_step.float().unsqueeze(-1)
        k_sel = torch.randint(1, 4, (B, 1), device=dev, generator=g)
        d10[:, 30, :] = d10[:, 30, :] + d0_step
        d10[:, 29, :] = d10[:, 29, :] + d0_step * torch.where(k_sel == 2, 0.55, torch.where(k_sel == 3, 0.65, 0.0))
        d10[:, 28, :] = d10[:, 28, :] + d0_step * torch.where(k_sel == 3, 0.3, 0.0)
    if bool(m_frz.any()):
        ok_f = m_frz & v10_all[:, 27, 0] & v10_all[:, 28, 0] & v10_all[:, 29, 0] & v10_all[:, 30, 0]
        if bool(ok_f.any()):
            two_f = (torch.rand((B, 1), device=dev, generator=g) < 0.45).float()
            f_m = ok_f.float().unsqueeze(-1)
            p27, p28, p29 = (H10_all_rel[:, 27, 0, :].float(), H10_all_rel[:, 28, 0, :].float(), H10_all_rel[:, 29, 0, :].float())
            d10[:, 28, :] = d10[:, 28, :] + f_m * two_f * (p27 - p28)
            d10[:, 29, :] = d10[:, 29, :] + f_m * (two_f * (p27 - p29) + (1.0 - two_f) * (p28 - p29))
            d0_frz = (0.24 * torch.randn((B, 2), device=dev, generator=g)).clamp(-1.1, 1.1)
            d0_frz[:, 0] = d0_frz[:, 0] * 0.25
            d10[:, 30, :] = d10[:, 30, :] + f_m * d0_frz
    d10 = d10 * v10_all[:, :, 0:1].float()
    delta0 = d10[:, 30, :]
    H_out = H.clone()
    H_out[:, :, 0, :] = H_out[:, :, 0, :] + (d10[:, ::2, :] * valid[:, :, 0:1].float()).to(H_out.dtype)
    H10_out = H10_all_rel.clone()
    H10_out[:, :, 0, :] = ((H10_out[:, :, 0, :].float() + d10 - delta0.unsqueeze(1)) * v10_all[:, :, 0:1].float()).to(H10_out.dtype)
    H10_out[:, :, 1:, :] = ((H10_out[:, :, 1:, :].float() - delta0[:, None, None, :]) * v10_all[:, :, 1:, None].float()).to(H10_out.dtype)
    return (H_out, H10_out)


def highway_loss(out, Y, Y_nbr, M_nbr, V_euler_gt=None, M_euler_gt=None, regime='mixed', lam_wta=0.14, lam_nbr=0.26, lam_pde=0.22):
    Y_rel = Y.float() - out['origin'].unsqueeze(1)
    pred = out['pred_rel'].float()
    ys1 = out['y_s1_ens'].float()
    t_scale = torch.linspace(0.12, 5.8, NF, device=Y.device).view(1, NF)
    ref_vec = PUBLISHED_REFERENCE_RMSE.get(regime, PUBLISHED_REFERENCE_RMSE['mixed'])
    hzn_w = torch.tensor([x * x for x in ref_vec], device=Y.device)
    ylong = out['y_long_ens'].float()
    t_sec25 = (torch.arange(1, NF + 1, device=Y.device, dtype=torch.float32) * DT).view(1, NF)
    thr_r = 22.0 + 6.0 * t_sec25
    thr_sq = thr_r ** 2

    def _guard_sq(sq_raw):
        return torch.where(sq_raw <= thr_sq, sq_raw, thr_sq + 2.0 * thr_r * (sq_raw.clamp(min=1e-08).sqrt() - thr_r))
    sq_ens_raw = ((pred - Y_rel) ** 2).sum(dim=-1)
    sq_ens = _guard_sq(sq_ens_raw)
    sq_long = _guard_sq(((ylong - Y_rel) ** 2).sum(dim=-1))
    sq_s1 = _guard_sq(((ys1 - Y_rel) ** 2).sum(dim=-1))
    ref_t = torch.tensor(ref_vec, device=Y.device, dtype=torch.float32)
    h_boost = torch.tensor([2.65, 2.6, 3.15, 1.15, 0.8], device=Y.device)
    batch_rmse_hzn = (sq_ens[:, HZN].mean(dim=0) + 1e-05).sqrt()
    batch_rmse_long = (sq_long[:, HZN].mean(dim=0) + 1e-05).sqrt()
    r_h = batch_rmse_hzn / ref_t
    w_pd = 0.55 * h_boost + 0.45 * (F.softmax(4.0 * (r_h.detach() - 1.0), dim=0) * 5.0 * h_boost.mean())
    loss_exact_rmse = 0.78 * (r_h * w_pd).mean() + 0.22 * (batch_rmse_long / ref_t * w_pd).mean()
    short_ref16 = torch.linspace(0.1, 1.38, 16, device=Y.device)
    loss_short16 = ((sq_ens[:, :16].mean(dim=0) + 1e-05).sqrt() / short_ref16).mean()
    loss_coev_ego = 0.26 * (_guard_sq(((out['y_ego_coev'].float() - Y_rel) ** 2).sum(dim=-1)) / t_scale).mean() if 'y_ego_coev' in out else 0.0
    loss_ens = 0.45 * (sq_ens / t_scale).mean() + 0.2 * (sq_long / t_scale).mean() + 2.05 * loss_exact_rmse + 0.82 * loss_short16 + 0.05 * sq_ens.mean() + 0.22 * (sq_s1 / t_scale).mean() + loss_coev_ego
    loss_sub, loss_wta = (0.0, 0.0)
    n_sh = len(out['y_heads'])
    ar = torch.arange(Y.shape[0], device=Y.device)
    lv_iter = out.get('lv_list', [None] * n_sh)
    for yh, ylg, mu, lg, lvh in zip(out['y_heads'], out['ylong_heads'], out['mu_list'], out['log_list'], lv_iter):
        sq_h = _guard_sq(((yh.float() - Y_rel) ** 2).sum(dim=-1))
        sq_lg = _guard_sq(((ylg.float() - Y_rel) ** 2).sum(dim=-1))
        b_rmse_h = (sq_h[:, HZN].mean(dim=0) + 1e-05).sqrt()
        nll_h = 0.05 * (torch.exp(-lvh.squeeze(-1)) * (sq_h.detach() / t_scale).clamp(max=15.0) + lvh.squeeze(-1)).mean() if lvh is not None else 0.0
        loss_sub = loss_sub + 1.0 / n_sh * (0.35 * (sq_h / t_scale).mean() + 0.18 * (sq_lg / t_scale).mean() + 1.15 * (b_rmse_h / ref_t * h_boost).mean() + nll_h)
        sq_m = ((mu.float() - Y_rel.unsqueeze(1)) ** 2).sum(dim=-1)
        w_m_cost = (sq_m / t_scale.unsqueeze(1)).mean(dim=-1)
        best_m = w_m_cost.argmin(dim=1)
        dist_m = (sq_m.detach() + 1e-08).sqrt().mean(dim=-1)
        q_soft = F.softmax(-dist_m / 0.55, dim=-1)
        loss_ce = -(q_soft * F.log_softmax(lg.float(), dim=-1)).sum(dim=-1).mean()
        loss_wta = loss_wta + 1.0 / n_sh * (w_m_cost[ar, best_m].mean() + 0.35 * loss_ce)
    loss_nbr = torch.tensor(0.0, device=Y.device)
    if Y_nbr is not None and M_nbr is not None and bool(M_nbr.any()):
        yn_rel = Y_nbr.float() - out['origin'][:, None, None, :]
        sq_n = ((out['nbr_fut'].float() - yn_rel) ** 2).sum(-1) / t_scale.unsqueeze(1)
        hub_n = F.smooth_l1_loss(out['nbr_fut'].float(), yn_rel, beta=0.6, reduction='none').sum(-1)
        l_n = 0.55 * sq_n.clamp(max=45.0) + 0.45 * hub_n
        loss_nbr_all = (l_n * M_nbr.float()).sum() / M_nbr.float().sum().clamp(min=1.0)
        if 'lead9_info' in out:
            l9_idx, l9_ok = out['lead9_info']
            B_l = l_n.shape[0]
            ln_9 = l_n.gather(1, l9_idx[:, :, None].expand(B_l, 9, NF))
            mn_9 = M_nbr.float().gather(1, l9_idx[:, :, None].expand(B_l, 9, NF)) * l9_ok.float().unsqueeze(-1)
            w_t9 = torch.ones((1, 1, NF), device=Y.device, dtype=torch.float32)
            w_t9[:, :, :16] = 1.85
            loss_lead9 = (ln_9 * mn_9 * w_t9).sum() / (mn_9 * w_t9).sum().clamp(min=1.0)
            loss_nbr = loss_nbr_all + 1.15 * loss_lead9
        if 'plat16_info' in out:
            p16_idx, p16_ok = out['plat16_info']
            B_p = l_n.shape[0]
            ln_16 = l_n.gather(1, p16_idx[:, :, None].expand(B_p, 16, NF))
            mn_16 = M_nbr.float().gather(1, p16_idx[:, :, None].expand(B_p, 16, NF)) * p16_ok.float().unsqueeze(-1)
            w_t16 = torch.ones((1, 1, NF), device=Y.device, dtype=torch.float32)
            w_t16[:, :, :16] = 2.0
            loss_nbr = loss_nbr + 0.65 * ((ln_16 * mn_16 * w_t16).sum() / (mn_16 * w_t16).sum().clamp(min=1.0))
        else:
            loss_nbr = loss_nbr_all
    loss_pde = torch.tensor(0.0, device=Y.device)
    if V_euler_gt is not None and M_euler_gt is not None and bool(M_euler_gt.any()):
        v_pred_hzn = out['v_road72'].float()[:, HZN, :, :]
        mk = M_euler_gt.float()
        l_v = F.smooth_l1_loss(v_pred_hzn, V_euler_gt.float(), beta=1.0, reduction='none')
        loss_pde = (l_v * mk).sum() / mk.sum().clamp(min=1.0)
    loss_ode = 0.04 * F.smooth_l1_loss(out['s_lwr'].float(), Y_rel[..., 1], beta=1.5) + 0.04 * F.smooth_l1_loss(out['s_cf'].float(), Y_rel[..., 1], beta=1.5)
    total = 0.72 * loss_ens + 0.38 * loss_sub + lam_wta * loss_wta + lam_nbr * loss_nbr + lam_pde * loss_pde + loss_ode
    return (total, {'tot': float(total.item()), 'rmse_1s_b': round(math.sqrt(max(float(sq_ens[:, 4].mean().item()), 0.0)), 4), 'rmse_2s_b': round(math.sqrt(max(float(sq_ens[:, 9].mean().item()), 0.0)), 4), 'rmse_5s_b': round(math.sqrt(max(float(sq_ens[:, 24].mean().item()), 0.0)), 4), 'wta': round(float(loss_wta.item()), 4), 'nbr': round(float(loss_nbr.item()), 4), 'pde': round(float(loss_pde.item()), 4)})
