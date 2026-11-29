"""Timestamp-only link transit profiler, surviving-set Querybank calibration, and join predicates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from schema import UnmaterializedVideoTable


@dataclass(frozen=True)
class CoMovementPredicateSpec:
    """Declarative specification for a k-camera relational co-movement join operator."""

    operator: str
    min_hops_k: int = 4
    delta_tau_max: float = 10.0
    tau_min_tailgate: float = 0.8
    tau_max_tailgate: float = 10.0
    prob_threshold: float = 0.52


def _derive_calibrated_thresholds_from_moments(
    mu_bg: float,
    sigma_bg: float,
    p75_top1: float,
    p90_top1: float,
    p90_cam_rate_per_min: float = 3.0,
) -> Dict[str, float]:
    """Derive shift- and scale-invariant cosine thresholds from unlabeled Querybank moments."""
    sig = max(0.04, float(sigma_bg))
    span = max(1.8 * sig, float(p75_top1 - mu_bg))
    snr = span / sig

    th_min = float(np.clip(0.21 + 0.030 * snr, 0.28, 0.49))
    th_null = float(np.clip(th_min + 0.11, 0.39, 0.60))

    delta_min = float(np.clip(th_min * span, 0.08, 0.41))
    delta_null = float(np.clip(th_null * span, delta_min + 0.04, 0.49))
    min_vis_sim = float(np.clip(mu_bg + delta_min, 0.15, 0.88))
    s_null_ev = mu_bg + sig * (1.15 + 0.80 * math.log(max(1.0, float(p90_cam_rate_per_min) / 8.0)))
    s_null = float(np.clip(max(mu_bg + delta_null, s_null_ev), min_vis_sim + 0.04, 0.92))
    path_mean_floor = float(np.clip(min_vis_sim + min(0.05, 0.04 * span), 0.17, 0.90))
    pair_path_mean_floor = float(np.clip(min_vis_sim + min(0.07, 0.06 * span), 0.19, 0.91))
    hop_pair_sum_floor = float(2.0 * min_vis_sim)
    anchor_clear_floor = float(np.clip(min_vis_sim + min(0.09, 0.08 * span), 0.21, 0.92))
    occ_vis_floor = float(np.clip(mu_bg + max(0.03, (th_min - 0.24)) * span, 0.03, max(0.05, min_vis_sim - 0.03)))
    tau_vis_scale = float(np.clip(0.130 / sig, 0.88, 1.35))
    dup_sim = float(np.clip(max(0.82, p90_top1 + 0.16), 0.80, 0.95))
    return {
        "mu_bg": round(mu_bg, 5),
        "sigma_bg": round(sigma_bg, 5),
        "p75_top1": round(p75_top1, 5),
        "snr_vis": round(snr, 4),
        "min_vis_sim": round(min_vis_sim, 4),
        "path_mean_floor": round(path_mean_floor, 4),
        "pair_path_mean_floor": round(pair_path_mean_floor, 4),
        "hop_pair_sum_floor": round(hop_pair_sum_floor, 4),
        "anchor_clear_floor": round(anchor_clear_floor, 4),
        "occ_vis_floor": round(occ_vis_floor, 4),
        "s_null": round(s_null, 4),
        "tau_vis_scale": round(tau_vis_scale, 4),
        "dup_sim_thresh": round(dup_sim, 4),
    }


def compute_surviving_querybank_stats(
    surv_feats: np.ndarray,
    surv_cams: np.ndarray,
    surv_timestamps: np.ndarray,
    probe_size: int = 256,
    k_nn: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float], int]:
    """
    Compute online Querybank reverse-kNN z-scores and unlabeled cross-camera
    similarity moments strictly over Stage-3 surviving snapshots.
    """
    n_surv = int(len(surv_feats))
    if n_surv < 4:
        default_cal = _derive_calibrated_thresholds_from_moments(0.0, 0.12, 0.60, 0.68, 2.0)
        return np.zeros(n_surv, dtype=np.float32), default_cal, 0

    q_sz = min(max(8, int(probe_size)), n_surv)
    eff_q_sz = min(q_sz, max(24, min(36, n_surv // 24)))
    k_eff = min(max(int(k_nn), n_surv // 11), n_surv - 1)
    rng = np.random.default_rng(int(seed))
    if q_sz == n_surv:
        q_idx = np.arange(n_surv, dtype=np.int32)
    else:
        q_idx = np.sort(rng.choice(n_surv, size=q_sz, replace=False).astype(np.int64))

    span_t = max(1.0, float(np.max(surv_timestamps) - np.min(surv_timestamps)))
    _, cnts_c = np.unique(surv_cams, return_counts=True)
    m60_rates = cnts_c.astype(np.float64) / span_t * 60.0
    p90_m60 = float(np.percentile(m60_rates, 90)) if len(m60_rates) > 0 else 2.5

    eff_q_idx = q_idx[np.linspace(0, len(q_idx) - 1, eff_q_sz, dtype=np.int64)] if eff_q_sz < len(q_idx) else q_idx
    cal_col_sz = min(n_surv, 224)
    cal_col_idx = (
        np.arange(n_surv, dtype=np.int64)
        if cal_col_sz == n_surv
        else np.linspace(0, n_surv - 1, cal_col_sz, dtype=np.int64)
    )
    ip_cnt = int(eff_q_sz * n_surv)

    q_f = surv_feats[eff_q_idx]
    sims_cpu = q_f @ surv_feats.T
    c_q = surv_cams[eff_q_idx]
    c_col = surv_cams[cal_col_idx]
    cal_sub = sims_cpu[:, cal_col_idx]
    diff_cal = c_q[:, None] != c_col[None, :]
    if not np.any(diff_cal):
        diff_cal = eff_q_idx[:, None] != cal_col_idx[None, :]
    bg_vals = cal_sub[diff_cal]
    mu_bg = float(np.median(bg_vals)) if len(bg_vals) > 0 else 0.0
    sigma_bg = max(0.05, 1.4826 * float(np.median(np.abs(bg_vals - mu_bg)))) if len(bg_vals) > 0 else 0.12
    row_top1 = np.max(np.where(diff_cal, cal_sub, -2.0), axis=1)
    valid_t1 = row_top1[row_top1 > -1.5]
    p75_t1 = float(np.percentile(valid_t1, 75)) if len(valid_t1) > 0 else (mu_bg + 2.5 * sigma_bg)
    p90_t1 = float(np.percentile(valid_t1, 90)) if len(valid_t1) > 0 else (mu_bg + 3.0 * sigma_bg)

    corridor_guard = min(300.0, 0.48 * span_t)
    excl_cpu = (c_q[:, None] == surv_cams[None, :]) | (
        np.abs(surv_timestamps[eff_q_idx][:, None] - surv_timestamps[None, :]) <= corridor_guard
    )
    if int(np.min(np.sum(~excl_cpu, axis=1))) >= k_eff:
        sims_cpu = np.where(excl_cpu, -1e9, sims_cpu)
    else:
        sims_cpu[np.arange(eff_q_sz), eff_q_idx] = -1e9
    part_k = np.argpartition(sims_cpu, -k_eff, axis=1)[:, -k_eff:]
    deg_c = np.bincount(part_k.ravel(), minlength=n_surv).astype(np.float32)
    raw_zc = ((deg_c - float(np.mean(deg_c))) / max(float(np.std(deg_c)), 1e-4)).astype(np.float32)
    z_hub = (np.where(deg_c <= 1.0, 0.0, raw_zc) if n_surv > 4096 else raw_zc).astype(np.float32)

    vis_cal = _derive_calibrated_thresholds_from_moments(mu_bg, sigma_bg, p75_t1, p90_t1, p90_m60)
    return z_hub, vis_cal, ip_cnt


def _parse_static_edge_dist_map(table: UnmaterializedVideoTable) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    meta = table.metadata if table.metadata is not None else {}
    raw_map = meta.get("edge_dist_m")
    if isinstance(raw_map, dict):
        for k, v in raw_map.items():
            if isinstance(k, tuple) and len(k) == 2:
                out[(int(k[0]), int(k[1]))] = float(v)
            elif isinstance(k, str) and "," in k:
                u_s, v_s = k.split(",", 1)
                out[(int(u_s), int(v_s))] = float(v)
    return out


class TimestampLinkProfiler:
    """
    Vision-free timestamp cross-correlogram and green-wave arrival-gap profiler.
    Estimates global link travel-time moments (mu_uv, sigma_uv) and local platoon
    arrival-gap spread sigma_uv^{loc} using arrival timestamps alone.
    """

    def __init__(
        self,
        phys_min_sec: float = 1.5,
        phys_max_sec: float = 180.0,
        platoon_win_sec: float = 6.0,
        eb_shrinkage_kappa: float = 5.0,
        default_speed_mps: float = 13.5,
    ) -> None:
        self.phys_min_sec = float(phys_min_sec)
        self.phys_max_sec = float(phys_max_sec)
        self.platoon_win_sec = float(platoon_win_sec)
        self.eb_shrinkage_kappa = float(eb_shrinkage_kappa)
        self.default_speed_mps = float(default_speed_mps)

    def profile(
        self,
        table: UnmaterializedVideoTable,
    ) -> Tuple[
        Dict[Tuple[int, int], float],
        Dict[Tuple[int, int], float],
        Dict[Tuple[int, int], float],
    ]:
        phys_min_sec = self.phys_min_sec
        phys_max_sec = self.phys_max_sec
        platoon_win_sec = self.platoon_win_sec
        eb_shrinkage_kappa = self.eb_shrinkage_kappa
        default_speed_mps = self.default_speed_mps

        edges: List[Tuple[int, int]] = [
            (int(u), int(v))
            for u, nbrs in table.cam_adj.items()
            for v in nbrs
            if int(u) != int(v)
        ]
        if not edges or table.num_snapshots == 0:
            table.transit_mean = {}
            table.transit_std = {}
            table.transit_local_std = {}
            return {}, {}, {}

        if not table.cam_to_snaps:
            table.rebuild_camera_index()

        edge_dist_m = _parse_static_edge_dist_map(table)
        active_cams = sorted({u for u, _ in edges} | {v for _, v in edges})

        cam_ts: Dict[int, np.ndarray] = {}
        t_min_all = float("inf")
        t_max_all = float("-inf")
        for c in active_cams:
            sids = table.cam_to_snaps.get(c, np.empty(0, dtype=np.int32))
            if len(sids) == 0:
                cam_ts[c] = np.empty(0, dtype=np.float64)
                continue
            ts = table.timestamps[sids]
            if len(ts) > 1:
                keep = np.empty(len(ts), dtype=bool)
                keep[0] = True
                keep[1:] = np.diff(ts) > 0.35
                ts = ts[keep]
            if len(ts) > 0:
                t_min_all = min(t_min_all, float(ts[0]))
                t_max_all = max(t_max_all, float(ts[-1]))
            cam_ts[c] = ts

        if not math.isfinite(t_min_all) or t_max_all <= t_min_all:
            transit_mean = {e: 20.0 for e in edges}
            transit_std = {e: 8.0 for e in edges}
            transit_local_std = {e: 1.85 for e in edges}
            table.transit_mean = transit_mean
            table.transit_std = transit_std
            table.transit_local_std = transit_local_std
            return transit_mean, transit_std, transit_local_std

        block_sec = 3600.0
        bin_dt = 1.0
        n_blocks = max(1, min(3, int(math.ceil((t_max_all - t_min_all + 1.0) / block_sec))))
        max_lag_bins = int(math.ceil(phys_max_sec / bin_dt)) + 2
        n_bins = int(min(block_sec, max(64.0, t_max_all - t_min_all + 2.0)) / bin_dt) + max_lag_bins + 4
        n_fft = 1 << (n_bins - 1).bit_length()

        cam_idx_map = {c: idx for idx, c in enumerate(active_cams)}
        block_rffts: List[np.ndarray] = []
        block_active: List[np.ndarray] = []
        win_ma = min(95, max(15, n_bins // 4))

        for b in range(n_blocks):
            b_lo = t_min_all + b * block_sec
            b_hi = b_lo + block_sec + max_lag_bins * bin_dt
            h_mat = np.zeros((len(active_cams), n_bins), dtype=np.float32)
            act = np.zeros(len(active_cams), dtype=bool)
            for ci, c in enumerate(active_cams):
                ts = cam_ts[c]
                if len(ts) == 0:
                    continue
                i0 = int(np.searchsorted(ts, b_lo, side="left"))
                i1 = int(np.searchsorted(ts, b_hi, side="right"))
                if i1 > i0:
                    bins = np.clip(((ts[i0:i1] - b_lo) / bin_dt).astype(np.int64), 0, n_bins - 1)
                    h_mat[ci] = np.bincount(bins, minlength=n_bins)
                    act[ci] = True
            if np.any(act):
                pad_l = win_ma // 2
                pad_r = win_ma - 1 - pad_l
                hp = np.pad(h_mat, ((0, 0), (pad_l, pad_r)), mode="edge")
                cs = np.cumsum(hp, axis=1, dtype=np.float32)
                bg = (
                    cs[:, win_ma - 1 :]
                    - np.concatenate([np.zeros((len(active_cams), 1), dtype=np.float32), cs[:, :-win_ma]], axis=1)
                ) / float(win_ma)
                hd = h_mat - bg
                block_rffts.append(np.fft.rfft(hd, n=n_fft, axis=1))
                block_active.append(act)

        valid_edges = [e for e in edges if len(cam_ts[e[0]]) > 0 and len(cam_ts[e[1]]) > 0]
        u_idxs = np.array([cam_idx_map[u] for u, _ in valid_edges], dtype=np.int32)
        v_idxs = np.array([cam_idx_map[v] for _, v in valid_edges], dtype=np.int32)

        acc_spec = np.zeros((len(valid_edges), n_fft // 2 + 1), dtype=np.complex64)
        for rfft_b, act_b in zip(block_rffts, block_active):
            both = act_b[u_idxs] & act_b[v_idxs]
            if np.any(both):
                acc_spec[both] += rfft_b[v_idxs[both]] * np.conj(rfft_b[u_idxs[both]])
        max_lag = int(math.ceil(phys_max_sec)) + 2
        acc_raw = (
            np.fft.irfft(acc_spec, n=n_fft, axis=1)[:, : max_lag + 1].astype(np.float64)
            if len(valid_edges) > 0
            else np.zeros((0, max_lag + 1), dtype=np.float64)
        )
        if len(valid_edges) > 0:
            kx_sm = np.arange(-6, 7, dtype=np.float64)
            kern_sm = np.exp(-0.5 * (kx_sm / 2.4) ** 2)
            kern_sm /= float(np.sum(kern_sm))
            ap_pad = np.pad(acc_raw, ((0, 0), (6, 6)), mode="edge")
            acc_all = np.zeros_like(acc_raw)
            for ki_s, kw_s in enumerate(kern_sm.tolist()):
                acc_all += kw_s * ap_pad[:, ki_s : ki_s + max_lag + 1]
        else:
            acc_all = acc_raw

        cam_platoons: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        cam_valid_dv: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for c in active_cams:
            tc = cam_ts[c]
            if len(tc) >= 3:
                dc = np.diff(tc)
                pl = np.flatnonzero((dc >= 0.45) & (dc <= float(platoon_win_sec)))
                if len(pl) > 96:
                    pl = pl[np.linspace(0, len(pl) - 1, 96, dtype=np.int64)]
                cam_platoons[c] = (tc[pl], dc[pl])
                vd = np.flatnonzero((dc >= 0.35) & (dc <= float(platoon_win_sec) + 3.5))
                cam_valid_dv[c] = (tc[vd], dc[vd])
            else:
                cam_platoons[c] = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
                cam_valid_dv[c] = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))

        p1_dists: List[float] = []
        p1_lags: List[float] = []
        eff_max_lag = min(max_lag, int(math.ceil(phys_max_sec)))
        for ei, (u, v) in enumerate(valid_edges):
            d_m = edge_dist_m.get((u, v))
            if d_m is None or d_m <= 8.0:
                continue
            lo_p1 = max(int(math.floor(phys_min_sec)), int(math.floor(max(3.0, d_m / 24.0))))
            hi_p1 = min(eff_max_lag, max(lo_p1 + 10, int(math.ceil(d_m / 5.8 + 26.0))))
            if hi_p1 <= lo_p1:
                continue
            seg_p1 = acc_all[ei, lo_p1 : hi_p1 + 1]
            med_p1 = float(np.median(seg_p1))
            mad_p1 = 1.4826 * float(np.median(np.abs(seg_p1 - med_p1))) + 1e-6
            pk_p1 = int(np.argmax(seg_p1))
            if (float(seg_p1[pk_p1]) - med_p1) / mad_p1 >= 1.85:
                p1_dists.append(float(d_m))
                p1_lags.append(float(lo_p1 + pk_p1))

        med_edge_d = float(np.median(list(edge_dist_m.values()))) if edge_dist_m else 200.0
        prior_dwell_floor = 16.0 if med_edge_d >= 450.0 else (4.5 if med_edge_d <= 95.0 else 2.0)

        if len(p1_dists) >= 4:
            d_arr_p1 = np.asarray(p1_dists, dtype=np.float64)
            t_arr_p1 = np.asarray(p1_lags, dtype=np.float64)
            raw_sp = d_arr_p1 / np.maximum(2.0, t_arr_p1 - prior_dwell_floor)
            v_init = float(np.clip(np.median(raw_sp), 10.0, 21.0))
            if float(np.percentile(d_arr_p1, 85) - np.percentile(d_arr_p1, 15)) >= 35.0 and len(d_arr_p1) >= 6:
                ord_d = np.argsort(d_arr_p1)
                k_h = len(ord_d) // 2
                d_lo_m = float(np.median(d_arr_p1[ord_d[:k_h]]))
                d_hi_m = float(np.median(d_arr_p1[ord_d[k_h:]]))
                t_lo_m = float(np.median(t_arr_p1[ord_d[:k_h]]))
                t_hi_m = float(np.median(t_arr_p1[ord_d[k_h:]]))
                if d_hi_m - d_lo_m >= 25.0 and t_hi_m > t_lo_m + 0.5:
                    v_slope = float(np.clip((d_hi_m - d_lo_m) / (t_hi_m - t_lo_m), 10.0, 21.0))
                    net_speed = 0.5 * v_init + 0.5 * v_slope
                else:
                    net_speed = v_init
            else:
                net_speed = v_init
            tau_dwell = float(np.clip(np.median(t_arr_p1 - d_arr_p1 / net_speed), prior_dwell_floor, 26.0))
        else:
            net_speed = float(np.clip(default_speed_mps, 10.5, 18.5))
            tau_dwell = prior_dwell_floor

        raw_mu: Dict[Tuple[int, int], float] = {}
        raw_sig: Dict[Tuple[int, int], float] = {}
        raw_loc: Dict[Tuple[int, int], Tuple[float, float]] = {}
        raw_n: Dict[Tuple[int, int], float] = {}
        raw_snr: Dict[Tuple[int, int], float] = {}

        for ei, (u, v) in enumerate(valid_edges):
            acc = acc_all[ei]
            d_m = edge_dist_m.get((u, v))
            if d_m is not None and d_m > 1.0:
                exp_mu = float(np.clip(tau_dwell + d_m / net_speed, phys_min_sec, phys_max_sec))
                lo_lag = max(int(math.floor(phys_min_sec)), int(math.floor(min(0.45 * exp_mu, d_m / 25.0))))
                hi_lag = min(
                    eff_max_lag,
                    max(
                        lo_lag + 10,
                        int(math.ceil(min(phys_max_sec, max(1.80 * exp_mu + 15.0, d_m / 6.0 + 22.0)))),
                    ),
                )
            else:
                exp_mu = 22.0
                lo_lag = max(1, int(math.floor(phys_min_sec)))
                hi_lag = min(eff_max_lag, min(95, int(math.ceil(phys_max_sec))))
            if hi_lag <= lo_lag:
                hi_lag = min(eff_max_lag, lo_lag + 6)

            sm_seg = acc[lo_lag : hi_lag + 1]
            seg_lags = np.arange(lo_lag, hi_lag + 1, dtype=np.float64)
            if d_m is not None and d_m > 1.0:
                prox_w = np.exp(-0.5 * ((seg_lags - exp_mu) / max(15.0, 0.55 * exp_mu)) ** 2)
            else:
                prox_w = np.exp(-seg_lags / 38.0)
            bg_ref = acc[2 : min(max_lag, max(130, int(math.ceil(phys_max_sec))))]
            med_bg_c = float(np.median(bg_ref)) if len(bg_ref) > 0 else 0.0
            noise_sd = 1.4826 * float(np.median(np.abs(bg_ref - med_bg_c))) + 1e-6 if len(bg_ref) > 0 else 1.0
            w_seg = np.maximum(0.0, sm_seg - med_bg_c) * prox_w
            pk_rel = int(np.argmax(w_seg)) if float(np.max(w_seg)) > 0.0 else int(np.argmax(sm_seg))
            pk_lag = float(lo_lag + pk_rel)
            snr = (float(sm_seg[pk_rel]) - med_bg_c) / noise_sd

            w_rad = max(3, int(round(0.16 * pk_lag + 2.0)))
            w0 = max(lo_lag, int(pk_lag) - w_rad)
            w1 = min(hi_lag, int(pk_lag) + w_rad)
            lags_w = np.arange(w0, w1 + 1, dtype=np.float64)
            pos_w = np.maximum(0.0, sm_seg[w0 - lo_lag : w1 - lo_lag + 1] - med_bg_c) * prox_w[w0 - lo_lag : w1 - lo_lag + 1]
            w_sum = float(np.sum(pos_w))

            if w_sum > 1e-6 and snr >= 2.15:
                mu_mode = float(np.sum(lags_w * pos_w) / w_sum)
                w_gis = max(0.06, 1.35 / (snr * snr))
                mu_hat = ((1.0 - w_gis) * mu_mode + w_gis * exp_mu) if (d_m is not None and d_m > 1.0) else mu_mode
                var_hat = float(np.sum(((lags_w - mu_mode) ** 2) * pos_w) / w_sum)
                sig_cap_h = float(np.clip(max(11.0, 0.34 * mu_hat + 5.2), 11.0, 26.0))
                sig_hat = float(
                    np.clip(
                        max(7.2, math.sqrt(max(6.0, var_hat)) * 1.28, 0.28 * mu_hat + 4.5),
                        7.2,
                        sig_cap_h,
                    )
                )
                eff_n = max(2.5, snr * snr * 1.8)
            else:
                mu_hat = exp_mu if (d_m is not None and d_m > 1.0) else float(np.clip(pk_lag, 8.0, 42.0))
                sig_cap_h = float(np.clip(max(11.0, 0.34 * mu_hat + 5.2), 11.0, 26.0))
                sig_hat = float(np.clip(0.29 * mu_hat + 4.8, 7.2, sig_cap_h))
                eff_n = 0.6

            t1_arr, du_arr = cam_platoons[u]
            tv_v, dv_v = cam_valid_dv[v]
            if len(t1_arr) >= 4 and len(tv_v) >= 2:
                half_w = max(5.0, 1.35 * sig_hat)
                j0 = np.searchsorted(tv_v, t1_arr + max(phys_min_sec, mu_hat - half_w), side="left")
                j1 = np.searchsorted(tv_v, t1_arr + mu_hat + half_w, side="right")
                res_list: List[float] = []
                for k_i in np.flatnonzero(j1 > j0):
                    br = float(np.min(np.abs(dv_v[j0[k_i] : j1[k_i]] - du_arr[k_i])))
                    if br <= max(4.5, 0.80 * sig_hat):
                        res_list.append(br)
                if len(res_list) >= 4:
                    arr_r = np.asarray(res_list, dtype=np.float64)
                    loc_hat = float(
                        np.clip(
                            max((1.4826 / math.sqrt(2.0)) * float(np.median(arr_r)) + 0.45, 0.22 * sig_hat),
                            1.45,
                            2.65,
                        )
                    )
                    n_loc = float(len(res_list))
                else:
                    loc_hat = float(np.clip(0.24 * min(9.5, sig_hat), 1.50, 2.55))
                    n_loc = 0.0
            else:
                loc_hat = float(np.clip(0.24 * min(9.5, sig_hat), 1.50, 2.55))
                n_loc = 0.0

            raw_mu[(u, v)] = mu_hat
            raw_sig[(u, v)] = sig_hat
            raw_loc[(u, v)] = (loc_hat, n_loc)
            raw_n[(u, v)] = eff_n
            raw_snr[(u, v)] = snr

        kappa = min(2.0, max(1.0, float(eb_shrinkage_kappa) * 0.35))
        good_mus = [raw_mu[e] for e in raw_mu if raw_snr[e] >= 2.15]
        med_mu = float(np.median(good_mus)) if good_mus else 22.0
        med_sig = float(np.median(list(raw_sig.values()))) if raw_sig else 7.6
        med_loc = float(np.median([v[0] for v in raw_loc.values()])) if raw_loc else 1.80

        transit_mean: Dict[Tuple[int, int], float] = {}
        transit_std: Dict[Tuple[int, int], float] = {}
        transit_local_std: Dict[Tuple[int, int], float] = {}

        loc_floor_net = 2.02 if table.num_snapshots < 5000 else 2.25
        for e in edges:
            d_m = edge_dist_m.get(e)
            prior_mu = (
                float(np.clip(tau_dwell + d_m / net_speed, phys_min_sec, phys_max_sec))
                if (d_m is not None and d_m > 1.0)
                else med_mu
            )
            if e in raw_mu:
                n_e = raw_n[e]
                mu_eb = (n_e * raw_mu[e] + kappa * prior_mu) / (n_e + kappa)
                sig_cap_e = float(np.clip(max(11.0, 0.34 * mu_eb + 5.2), 11.0, 26.0))
                prior_sig_e = float(np.clip(max(med_sig, 0.28 * mu_eb + 4.5), 7.2, sig_cap_e))
                epistemic_sd = math.sqrt(kappa / (n_e + kappa)) * min(2.6, max(1.2, 0.08 * prior_mu))
                base_sig = (n_e * raw_sig[e] + kappa * prior_sig_e) / (n_e + kappa)
                sig_eb = math.hypot(base_sig, epistemic_sd)
                lh, nl = raw_loc[e]
                loc_eb = max((nl * lh + kappa * med_loc) / (nl + kappa), 0.24 * min(11.0, sig_eb), loc_floor_net)
            else:
                mu_eb = prior_mu
                sig_cap_e = float(np.clip(max(11.0, 0.34 * mu_eb + 5.2), 11.0, 26.0))
                sig_eb = float(np.clip(max(med_sig, 0.29 * mu_eb + 4.8), 7.2, sig_cap_e))
                loc_eb = max(med_loc, 0.25 * min(11.0, sig_eb), loc_floor_net)

            transit_mean[e] = round(float(mu_eb), 4)
            transit_std[e] = round(float(np.clip(sig_eb, 7.2, sig_cap_e)), 4)
            transit_local_std[e] = round(float(np.clip(loc_eb, 1.55, 2.95)), 4)

        table.transit_mean = transit_mean
        table.transit_std = transit_std
        table.transit_local_std = transit_local_std
        return transit_mean, transit_std, transit_local_std


def estimate_link_priors_unlabeled(
    table: UnmaterializedVideoTable,
    phys_min_sec: float = 1.5,
    phys_max_sec: float = 180.0,
    platoon_win_sec: float = 6.0,
    eb_shrinkage_kappa: float = 5.0,
    default_speed_mps: float = 13.5,
) -> Tuple[
    Dict[Tuple[int, int], float],
    Dict[Tuple[int, int], float],
    Dict[Tuple[int, int], float],
]:
    """Self-calibrate per-link travel-time and local arrival-gap spread priors from timestamps."""
    return TimestampLinkProfiler(
        phys_min_sec=phys_min_sec,
        phys_max_sec=phys_max_sec,
        platoon_win_sec=platoon_win_sec,
        eb_shrinkage_kappa=eb_shrinkage_kappa,
        default_speed_mps=default_speed_mps,
    ).profile(table)


def compute_node_transition_log_potential(
    cos_sim: np.ndarray | float,
    dt_transit: np.ndarray | float,
    mu_uv: float,
    sigma_uv: float,
    z_hub: np.ndarray | float = 0.0,
    mu_bg: float = 0.0,
    sigma_bg: float = 0.13,
    tau_vis: float = 12.0,
    alpha_kin: float = 0.35,
    lambda_hub: float = 1.65,
    hub_z_threshold: float = 2.18,
    enable_hub_defense: bool = True,
    min_transit_floor_sec: float = 1.5,
    allow_signal_split: bool = False,
    red_phase_sec: float = 28.0,
    gamma_hop: float = 1.0,
    min_vis_sim: Optional[float] = None,
    s_anc: float = 0.44,
    pi_aux: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Compute unary node and longitudinal transition log-potential."""
    _ = mu_bg
    sim_arr = np.asarray(cos_sim, dtype=np.float64)
    dt_arr = np.asarray(dt_transit, dtype=np.float64)
    zh_arr = np.asarray(z_hub, dtype=np.float64)

    tau_eff = float(tau_vis) * float(np.clip(0.130 / max(0.04, float(sigma_bg)), 0.88, 1.35))
    vis_term = float(gamma_hop) * tau_eff * sim_arr

    if enable_hub_defense and float(lambda_hub) > 0.0:
        s_ref = max(0.62, float(s_anc) + 0.18)
        alpha_att = np.clip((s_ref - sim_arr) / 0.10, 0.12, 1.0)
        hub_pen = float(lambda_hub) * alpha_att * np.maximum(0.0, zh_arr - float(hub_z_threshold))
    else:
        hub_pen = np.zeros_like(sim_arr)

    hinge_term = (
        -5.5 * np.maximum(0.0, float(min_vis_sim) - sim_arr)
        if min_vis_sim is not None
        else 0.0
    )

    if allow_signal_split:
        err = np.minimum(
            np.abs(dt_arr - float(mu_uv)),
            np.abs(dt_arr - float(mu_uv) - float(red_phase_sec)),
        )
    else:
        err = np.abs(dt_arr - float(mu_uv))
    kin_term = -float(alpha_kin) * (err / (float(sigma_uv) + 1e-6)) ** 2

    total = np.where(
        dt_arr >= float(min_transit_floor_sec) - 1e-6,
        vis_term - hub_pen + kin_term + hinge_term + np.asarray(pi_aux, dtype=np.float64),
        -1e9,
    )
    if np.ndim(cos_sim) == 0 and np.ndim(dt_transit) == 0 and np.ndim(z_hub) == 0:
        return float(total)
    return total


def compute_coupling_log_potential(
    snap_a: np.ndarray | int,
    snap_b: np.ndarray | int,
    dt_cur: np.ndarray | float,
    dt_ref: np.ndarray | float,
    sigma_loc_eff: float,
    beta_cons: float = 1.40,
    beta_cons_out: float = -0.22,
    is_pre_merge: bool = False,
    is_turn: bool = False,
    enable_coupling: bool = True,
    allow_signal_split: bool = False,
    red_phase_sec: float = 28.0,
    anchor_gate: np.ndarray | float = 1.0,
) -> np.ndarray | float:
    """Compute bounded cross-vehicle arrival-gap synchronization log-potential."""
    sa_arr = np.asarray(snap_a)
    sb_arr = np.asarray(snap_b)
    dtc_arr = np.asarray(dt_cur, dtype=np.float64)
    dtr_arr = np.asarray(dt_ref, dtype=np.float64)
    gate_arr = np.clip(np.asarray(anchor_gate, dtype=np.float64), 0.0, 1.0)

    distinct = sa_arr != sb_arr
    if (not enable_coupling) or is_pre_merge:
        res0 = np.where(distinct, 0.0, -1e9)
        if np.ndim(snap_a) == 0 and np.ndim(snap_b) == 0 and np.ndim(dt_cur) == 0:
            return float(res0)
        return res0

    beta_neg = abs(float(beta_cons_out))
    beta_pos = float(beta_cons) + beta_neg
    sig_eff = min(4.20, max(0.95, float(sigma_loc_eff))) * (1.20 if is_turn else 1.0)

    raw_diff = np.abs(dtc_arr - dtr_arr)
    if allow_signal_split:
        sig_sp = max(2.40, sig_eff * 2.0)
        psi0 = beta_pos * np.exp(-0.5 * (raw_diff / sig_eff) ** 2) - beta_neg
        psi1 = beta_pos * np.exp(-0.5 * (np.abs(raw_diff - float(red_phase_sec)) / sig_sp) ** 2) - beta_neg - 0.20
        psi_raw = np.maximum(psi0, psi1)
    else:
        psi_raw = beta_pos * np.exp(-0.5 * (raw_diff / sig_eff) ** 2) - beta_neg

    psi = gate_arr * np.maximum(0.0, psi_raw) + np.minimum(0.0, psi_raw)
    res = np.where(distinct, psi, -1e9)
    if np.ndim(snap_a) == 0 and np.ndim(snap_b) == 0 and np.ndim(dt_cur) == 0:
        return float(res)
    return res


def check_convoy_predicate(
    table: UnmaterializedVideoTable,
    snap_seq_a: Sequence[int],
    snap_seq_b: Sequence[int],
    min_hops_k: int = 4,
    delta_tau_max: Optional[float] = None,
) -> bool:
    if len(snap_seq_a) < min_hops_k or len(snap_seq_a) != len(snap_seq_b):
        return False
    max_gap = float(
        delta_tau_max
        if delta_tau_max is not None
        else (table.metadata or {}).get("max_co_gap_sec", 10.0)
    )
    k = len(snap_seq_a)
    for h in range(k):
        sa, sb = int(snap_seq_a[h]), int(snap_seq_b[h])
        if sa == sb:
            return False
        ca = int(table.camera_ids[sa])
        cb = int(table.camera_ids[sb])
        if ca != cb:
            return False
        if abs(float(table.timestamps[sb]) - float(table.timestamps[sa])) > max_gap:
            return False
        if h + 1 < k:
            c_next = int(table.camera_ids[int(snap_seq_a[h + 1])])
            if table.is_turn_edge.get((ca, c_next), False):
                return False
    return True


def check_tailgate_predicate(
    table: UnmaterializedVideoTable,
    snap_seq_a: Sequence[int],
    snap_seq_b: Sequence[int],
    min_hops_k: int = 4,
    tau_min: Optional[float] = None,
    tau_max: Optional[float] = None,
    allow_signal_split: bool = False,
    red_phase_sec: float = 26.0,
) -> bool:
    if len(snap_seq_a) < min_hops_k or len(snap_seq_a) != len(snap_seq_b):
        return False
    meta = table.metadata or {}
    t_lo = float(tau_min if tau_min is not None else meta.get("min_tailgate_gap_sec", 0.8))
    t_hi = float(tau_max if tau_max is not None else meta.get("max_tailgate_gap_sec", 10.0))
    k = len(snap_seq_a)
    turn_count = 0
    for h in range(k):
        sa, sb = int(snap_seq_a[h]), int(snap_seq_b[h])
        if sa == sb:
            return False
        ca = int(table.camera_ids[sa])
        cb = int(table.camera_ids[sb])
        if ca != cb:
            return False
        dt = float(table.timestamps[sb]) - float(table.timestamps[sa])
        in_primary = t_lo <= dt <= t_hi
        in_split = allow_signal_split and (
            (t_lo + red_phase_sec - 4.0) <= dt <= (t_hi + red_phase_sec + 4.0)
        )
        if not (in_primary or in_split):
            return False
        if h + 1 < k:
            c_next = int(table.camera_ids[int(snap_seq_a[h + 1])])
            if table.is_turn_edge.get((ca, c_next), False):
                turn_count += 1
    return turn_count >= 1


def check_converge_predicate(
    table: UnmaterializedVideoTable,
    snap_seq_a: Sequence[int],
    snap_seq_b: Sequence[int],
    min_hops_k: int = 4,
    delta_tau_max: Optional[float] = None,
) -> bool:
    if len(snap_seq_a) < min_hops_k or len(snap_seq_a) != len(snap_seq_b):
        return False
    max_gap = float(
        delta_tau_max
        if delta_tau_max is not None
        else (table.metadata or {}).get("max_co_gap_sec", 10.0)
    )
    k = len(snap_seq_a)
    ca0 = int(table.camera_ids[int(snap_seq_a[0])])
    cb0 = int(table.camera_ids[int(snap_seq_b[0])])
    if ca0 == cb0:
        return False
    for h in range(1, k):
        sa, sb = int(snap_seq_a[h]), int(snap_seq_b[h])
        if sa == sb:
            return False
        if int(table.camera_ids[sa]) != int(table.camera_ids[sb]):
            return False
        if abs(float(table.timestamps[sb]) - float(table.timestamps[sa])) > max_gap:
            return False
    return True


__all__ = [
    "CoMovementPredicateSpec",
    "TimestampLinkProfiler",
    "estimate_link_priors_unlabeled",
    "compute_surviving_querybank_stats",
    "compute_node_transition_log_potential",
    "compute_coupling_log_potential",
    "check_convoy_predicate",
    "check_tailgate_predicate",
    "check_converge_predicate",
]
