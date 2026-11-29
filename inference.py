"""Risk-adaptive pool sizing, non-reverse coupled cavity BP, and trajectory decoding."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
import time
import tracemalloc
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple
import numpy as np
import yaml

from profiling import compute_surviving_querybank_stats, estimate_link_priors_unlabeled
from pushdown import CrossCamCandidateTransition, PushdownResult, ThreeStagePredicatePushdown
from schema import (
    CandidateTrajectoryPair,
    JoinExecutionResult,
    PushdownTelemetry,
    UnmaterializedVideoTable,
)


@dataclass
class AdaptiveSizingConfig:
    """Configuration for Unison risk-adaptive pool sizing and coupled cavity BP."""

    k_min: int = 1
    k_max: int = 8
    fixed_k: Optional[int] = None
    lambda_cost: float = 0.025
    inference_mode: str = "coupled_ladder_bp"
    num_bp_iters: int = 3
    bp_damping: float = 0.48
    bp_damping_schedule: Optional[Dict[int, float]] = None
    enable_coupling_potential: bool = True
    enable_hub_defense: bool = True
    tau_vis: float = 12.0
    alpha_kin: float = 0.35
    min_vis_sim: Optional[float] = None
    lambda_hub: float = 1.65
    hub_z_threshold: float = 2.18
    beta_quad: float = 0.55
    beta_cons: float = 1.40
    beta_cons_out: float = -0.22
    posterior_threshold: float = 0.52
    allow_signal_split: bool = False
    red_phase_sec: float = 28.0
    reid_gpu_ms_per_crop: Optional[float] = None
    querybank_seed: int = 42

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "AdaptiveSizingConfig":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        c = data.get("adaptive_cbo", data)
        sched_raw = c.get("bp_damping_schedule", None)
        sched = {int(k): float(v) for k, v in sched_raw.items()} if isinstance(sched_raw, dict) else None
        raw_min_vis = c.get("min_vis_sim", None)
        raw_reid_ms = c.get("reid_gpu_ms_per_crop", None)
        return cls(
            k_min=int(c.get("k_min", 1)),
            k_max=int(c.get("k_max", 8)),
            fixed_k=(int(c["fixed_k"]) if c.get("fixed_k") is not None else None),
            lambda_cost=float(c.get("lambda_cost", 0.025)),
            inference_mode=str(c.get("inference_mode", "coupled_ladder_bp")),
            num_bp_iters=int(c.get("num_bp_iters", 3)),
            bp_damping=float(c.get("bp_damping", 0.48)),
            bp_damping_schedule=sched,
            enable_coupling_potential=bool(c.get("enable_coupling_potential", True)),
            enable_hub_defense=bool(c.get("enable_hub_defense", True)),
            tau_vis=float(c.get("tau_vis", 12.0)),
            alpha_kin=float(c.get("alpha_kin", 0.35)),
            min_vis_sim=(float(raw_min_vis) if raw_min_vis is not None else None),
            lambda_hub=float(c.get("lambda_hub", 1.65)),
            hub_z_threshold=float(c.get("hub_z_threshold", 2.18)),
            beta_quad=float(c.get("beta_quad", 0.55)),
            beta_cons=float(c.get("beta_cons", 1.40)),
            beta_cons_out=float(c.get("beta_cons_out", -0.22)),
            posterior_threshold=float(c.get("posterior_threshold", 0.52)),
            allow_signal_split=bool(c.get("allow_signal_split", False)),
            red_phase_sec=float(c.get("red_phase_sec", 28.0)),
            reid_gpu_ms_per_crop=(float(raw_reid_ms) if raw_reid_ms is not None else None),
            querybank_seed=int(c.get("querybank_seed", 42)),
        )


@dataclass
class _HopLadderSlice:
    """Internal per-hop state for the 2 x k ladder factor graph."""

    cam_id: int
    is_turn: bool
    cands_a: np.ndarray
    cands_b: np.ndarray
    k_allocated: int
    phi_unary_a: np.ndarray
    phi_unary_b: np.ndarray
    psi_temp_a: np.ndarray
    psi_temp_b: np.ndarray
    sims_mat_a: np.ndarray
    sims_mat_b: np.ndarray
    valid_4d: np.ndarray
    mu_a: float
    sig_a: float
    mu_b: float
    sig_b: float
    loc_sig: float
    is_converge_merge: bool = False


def iter_time_partitions(
    timestamps: np.ndarray,
    partition_sec: float = 1500.0,
    overlap_sec: float = 240.0,
) -> Iterator[Tuple[int, int, int]]:
    """Yield (start, owned_stop, read_stop) half-open bounds over sorted timestamps."""
    n = len(timestamps)
    duration = max(60.0, float(partition_sec))
    overlap = max(0.0, float(overlap_sec))
    stride = max(30.0, duration - overlap)
    max_rows = 36000
    start = 0
    while start < n:
        first = float(timestamps[start])
        if n - start <= max_rows and float(timestamps[-1]) - first <= duration:
            yield start, n, n
            break
        owned_until = first + stride
        row_cap = min(n, start + max_rows)
        if np.searchsorted(timestamps, owned_until + overlap, side="right") > row_cap:
            last = float(timestamps[row_cap - 1])
            bounded_overlap = min(overlap, 0.46 * max(60.0, last - first))
            owned_until = max(first + 20.0, last - bounded_overlap)
        owned_stop = int(np.searchsorted(timestamps, owned_until, side="left"))
        if owned_stop <= start:
            owned_stop = min(n, start + 500)
            owned_until = float(timestamps[owned_stop - 1]) + 1e-6
        if owned_stop >= n and n - start <= max_rows:
            yield start, n, n
            break
        owned_stop = min(owned_stop, row_cap)
        read_stop = int(np.searchsorted(timestamps, owned_until + overlap, side="right"))
        yield start, owned_stop, max(owned_stop, min(read_stop, row_cap))
        start = owned_stop


class UnisonEngine:
    """
    Lazy feature materialization, risk-adaptive candidate pool sizing, and
    non-reverse coupled cavity belief propagation over Stage-3 surviving subgraphs.
    """

    def __init__(
        self,
        table: UnmaterializedVideoTable,
        config: Optional[AdaptiveSizingConfig] = None,
        _precomputed_vis_cal: Optional[Dict[str, float]] = None,
    ) -> None:
        if not table.cam_to_snaps:
            table.rebuild_camera_index()

        self.table = table
        self.config = config if config is not None else AdaptiveSizingConfig()
        if self.config.inference_mode != "coupled_ladder_bp":
            raise ValueError(f"Unsupported inference_mode: {self.config.inference_mode!r}")
        self._has_fixed_vis_cal = _precomputed_vis_cal is not None
        self._vis_cal_initialized = _precomputed_vis_cal is not None
        self._vis_cal: Dict[str, float] = (
            dict(_precomputed_vis_cal)
            if _precomputed_vis_cal is not None
            else {
                "mu_bg": 0.0,
                "sigma_bg": 0.14,
                "min_vis_sim": 0.34,
                "path_mean_floor": 0.36,
                "pair_path_mean_floor": 0.38,
                "hop_pair_sum_floor": 0.72,
                "anchor_clear_floor": 0.38,
                "occ_vis_floor": 0.14,
                "s_null": 0.40,
                "tau_vis_scale": 1.0,
                "dup_sim_thresh": 0.86,
            }
        )

    @property
    def _eff_min_vis_sim(self) -> float:
        if self.config.min_vis_sim is not None:
            return float(self.config.min_vis_sim)
        return float(self._vis_cal["min_vis_sim"])

    @property
    def _eff_path_mean_floor(self) -> float:
        if self.config.min_vis_sim is not None:
            return float(self.config.min_vis_sim)
        return float(self._vis_cal.get("path_mean_floor", self._vis_cal["min_vis_sim"]))

    @property
    def _eff_pair_path_mean_floor(self) -> float:
        if self.config.min_vis_sim is not None:
            return float(self.config.min_vis_sim) + 0.02
        return float(self._vis_cal.get("pair_path_mean_floor", self._eff_path_mean_floor))

    @property
    def _eff_hop_pair_sum_floor(self) -> float:
        if self.config.min_vis_sim is not None:
            return 2.0 * float(self.config.min_vis_sim)
        return float(self._vis_cal.get("hop_pair_sum_floor", 2.0 * self._eff_min_vis_sim + 0.04))

    @property
    def _eff_anchor_clear_floor(self) -> float:
        if self.config.min_vis_sim is not None:
            return float(self.config.min_vis_sim) + 0.03
        return float(self._vis_cal.get("anchor_clear_floor", self._vis_cal["min_vis_sim"] + 0.03))

    @property
    def _eff_occ_floor(self) -> float:
        if self.config.min_vis_sim is not None:
            return float(self.config.min_vis_sim) - 0.20
        return float(self._vis_cal["occ_vis_floor"])

    @property
    def _eff_s_null(self) -> float:
        if self.config.min_vis_sim is not None:
            return float(self.config.min_vis_sim) + 0.06
        return float(self._vis_cal["s_null"])

    @property
    def _eff_mu_bg(self) -> float:
        if self.config.min_vis_sim is not None:
            return 0.0
        return float(self._vis_cal.get("mu_bg", 0.0))

    @property
    def _eff_null_margin(self) -> float:
        return float(self._eff_s_null - self._eff_mu_bg)

    @property
    def _is_high_snr_manifold(self) -> bool:
        return bool(self._eff_null_margin >= 0.335)

    @staticmethod
    def _bp_sweep_weights(n_bp: int) -> Tuple[float, float]:
        if n_bp <= 0:
            return 0.0, 0.0
        it_sc = 1.0 - 0.44 * math.exp(-0.65 * float(n_bp - 1))
        bwd_w = 0.23 * (1.0 - math.exp(-0.85 * float(n_bp)))
        return float(it_sc), float(bwd_w)

    @property
    def _eff_dup_sim(self) -> float:
        return float(self._vis_cal["dup_sim_thresh"])

    @property
    def _eff_tau_vis(self) -> float:
        return float(self.config.tau_vis * self._vis_cal.get("tau_vis_scale", 1.0))

    @property
    def _eff_coup_scale(self) -> float:
        return 1.0

    @property
    def _eff_net_mult_null(self) -> float:
        n_e = sum(len(nbrs) for _, nbrs in self.table.cam_adj.items())
        return 0.50 * max(0.0, math.log(max(1.0, float(n_e) / 95.0)))

    def _stream_risk_components(
        self,
        sims: np.ndarray,
        hub_z: Optional[np.ndarray],
        dt_u: float,
    ) -> Tuple[float, np.ndarray]:
        n = len(sims)
        if n <= 1:
            return 0.0, np.ones(max(1, n), dtype=np.float64)

        tau_v = self._eff_tau_vis
        s_sorted = np.sort(sims)[::-1]
        s0 = float(s_sorted[0])
        margin = s0 - float(s_sorted[1])
        r_margin = 0.0 if margin >= 0.22 else (1.0 if margin <= 0.0 else (0.22 - margin) / 0.22)
        low_top_ref = float(self._eff_s_null) + 0.11
        r_low_top = max(0.0, min(1.0, (low_top_ref - s0) / 0.25)) if s0 >= self._eff_occ_floor else 0.0

        sc_vis = s_sorted * tau_v
        ex_vis = np.exp(sc_vis - float(sc_vis[0]))
        p_vis = ex_vis / float(ex_vis.sum())
        h_vis = float(-(p_vis * np.log(p_vis + 1e-12)).sum() / math.log(n))

        comp_floor = max(self._eff_min_vis_sim, s0 - 0.12)
        if not self.config.enable_hub_defense:
            max_z = 0.0
        elif hub_z is not None and len(hub_z) == n:
            comp_mask = sims >= comp_floor
            max_z = float(hub_z[comp_mask].max()) if comp_mask.any() else 0.0
        elif hub_z is not None and len(hub_z) > 0:
            max_z = float(hub_z.max())
        else:
            max_z = 0.0
        hb_fl_r = max(1.85, float(self.config.hub_z_threshold) - 0.25)
        r_hub = 0.0 if max_z <= hb_fl_r else (1.0 if max_z >= hb_fl_r + 3.0 else (max_z - hb_fl_r) / 3.0)

        clean_s0 = float(self._eff_s_null) + 0.11
        is_clean_top = (s0 >= clean_s0) and (margin >= 0.13) and (r_hub <= 0.05)
        if is_clean_top:
            risk_idx = 0.0
            eff_temp = max(28.0, 2.5 * tau_v)
        else:
            h_eff = h_vis * (0.35 + 0.65 * max(r_margin, r_low_top))
            vis_ambig = max(h_eff, r_margin, 0.95 * r_low_top)
            base_ambig = max(vis_ambig, r_hub)
            r_tight = max(0.0, min(1.0, 1.0 - abs(dt_u) / 10.0)) if base_ambig >= 0.08 else 0.0
            risk_idx = 0.50 * vis_ambig + 0.35 * r_hub + 0.15 * r_tight
            eff_temp = max(1.0, (tau_v * (1.18 - 0.90 * min(0.65, risk_idx))) / (1.0 + 3.8 * risk_idx))
        ex_rk = np.exp((s_sorted - s0) * eff_temp)
        rank_probs = ex_rk / float(ex_rk.sum())
        return risk_idx, rank_probs

    def _pack_stream_risk_profile(
        self,
        sims: np.ndarray,
        hub_z: Optional[np.ndarray] = None,
        top_s: Optional[float] = None,
    ) -> np.ndarray:
        if len(sims) <= 1:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        cfg = self.config
        eff_top = float(sims.max()) if top_s is None else float(top_s)
        r_0, probs_0 = self._stream_risk_components(sims, hub_z, 10.0)
        if cfg.enable_hub_defense and hub_z is not None and len(hub_z) == len(sims):
            cm = sims >= max(float(self._eff_min_vis_sim), eff_top - 0.12)
            mz = float(hub_z[cm].max()) if bool(cm.any()) else 0.0
        elif cfg.enable_hub_defense and hub_z is not None and len(hub_z) > 0:
            mz = float(hub_z.max())
        else:
            mz = 0.0
        return np.append(np.cumsum(probs_0), [r_0, mz])

    def _fast_alloc_k(
        self,
        n_a: int,
        n_b: int,
        pack_a: np.ndarray,
        pack_b: np.ndarray,
        dt_u_val: float,
        hz_a: Optional[np.ndarray] = None,
        hz_b: Optional[np.ndarray] = None,
        top_a: float = 1.0,
        top_b: float = 1.0,
    ) -> int:
        _ = (hz_a, hz_b)
        cfg = self.config
        n_av = max(n_a, n_b)
        if n_av <= 0:
            return cfg.k_min
        if cfg.fixed_k is not None:
            return max(1, min(int(cfg.fixed_k), n_av))
        k_lo = max(1, int(cfg.k_min))
        ext_hb_f = max(2.25, float(cfg.hub_z_threshold))
        has_hb_cpu = cfg.enable_hub_defense and (max(float(pack_a[-1]), float(pack_b[-1])) >= ext_hb_f)
        if max(top_a, top_b) < float(self._eff_min_vis_sim):
            return k_lo
        r_a0 = float(pack_a[-2])
        r_b0 = float(pack_b[-2])
        rt_add = 0.15 * max(0.0, min(1.0, 1.0 - abs(dt_u_val) / 10.0))
        ra = r_a0 + (rt_add if r_a0 >= 0.04 else 0.0)
        rb = r_b0 + (rt_add if r_b0 >= 0.04 else 0.0)
        rj = max(ra, rb)
        if (not has_hb_cpu) and (min(top_a, top_b) >= float(self._eff_min_vis_sim) + 0.10) and (rj < 0.21):
            return k_lo
        eff_k_max = int(cfg.k_max) if (has_hb_cpu or rj >= 0.62) else min(2, int(cfg.k_max))
        k_hi = max(k_lo, min(eff_k_max, n_av))
        if k_hi <= k_lo:
            return k_lo
        ca = pack_a[:-2]
        cb = pack_b[:-2]
        dec = max(0.25, 1.30 * (1.0 - 0.72 * min(1.0, rj)))
        eff_lc_f = 1.10 * float(cfg.lambda_cost)
        ka_arr = np.arange(k_lo, k_hi + 1, dtype=np.int64)
        cva = ca[np.minimum(ka_arr, len(ca)) - 1]
        cvb = cb[np.minimum(ka_arr, len(cb)) - 1]
        objs = (
            eff_lc_f * (ka_arr * ka_arr).astype(np.float64)
            + 0.65 * np.maximum(1.0 - cva, 1.0 - cvb)
            + 0.58 * rj * np.exp(-dec * (ka_arr - 1))
        )
        return int(ka_arr[int(np.argmin(objs))])

    def allocate_candidate_width(
        self,
        raw_sims_a: np.ndarray,
        raw_sims_b: np.ndarray,
        hub_z_b: np.ndarray,
        dt_u: float,
        hub_z_a: Optional[np.ndarray] = None,
    ) -> int:
        """Allocate per-hop candidate pool width K_h in [k_min, k_max] via cost-risk minimization."""
        cfg = self.config
        n_a = len(raw_sims_a)
        n_b = len(raw_sims_b)
        n_avail = max(n_a, n_b)
        if n_avail <= 0:
            return cfg.k_min
        if cfg.fixed_k is not None:
            return max(1, min(int(cfg.fixed_k), n_avail))
        top_a = float(raw_sims_a.max()) if n_a > 0 else -1.0
        top_b = float(raw_sims_b.max()) if n_b > 0 else -1.0
        pack_a = self._pack_stream_risk_profile(raw_sims_a, hub_z_a, top_s=top_a)
        pack_b = self._pack_stream_risk_profile(raw_sims_b, hub_z_b, top_s=top_b)
        return self._fast_alloc_k(
            n_a, n_b, pack_a, pack_b, dt_u, hz_a=hub_z_a, hz_b=hub_z_b, top_a=top_a, top_b=top_b
        )

    def _compute_kinematic_prior(
        self,
        dt_trans: np.ndarray,
        mu: np.ndarray | float,
        sig: np.ndarray | float,
        min_floor: float,
        allow_split: bool,
    ) -> np.ndarray:
        cfg = self.config
        if allow_split:
            err = np.minimum(np.abs(dt_trans - mu), np.abs(dt_trans - mu - cfg.red_phase_sec))
        else:
            err = np.abs(dt_trans - mu)
        kin = -cfg.alpha_kin * (err / (sig + 1e-6)) ** 2
        return np.where(dt_trans >= min_floor - 1e-6, kin, -1e9)

    def _compute_coupling_2d(
        self,
        cands_a: np.ndarray,
        cands_b: np.ndarray,
        ts_a: np.ndarray,
        ts_b: np.ndarray,
        dt_ref: float,
        loc_sig: float,
        q_type: str,
        is_turn: bool,
        co_gap: float,
        tg_min: float,
        tg_max: float,
        valid_mask_2d: np.ndarray,
        indep_merge_sig: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        dt_v = ts_b[None, :] - ts_a[:, None]
        distinct = cands_a[:, None] != cands_b[None, :]
        feas = distinct & valid_mask_2d

        raw_diff = np.abs(dt_v - dt_ref)
        if cfg.allow_signal_split:
            diff_err = np.minimum(raw_diff, np.abs(raw_diff - cfg.red_phase_sec))
        else:
            diff_err = raw_diff

        if q_type == "tailgate":
            if cfg.allow_signal_split:
                pred_ok = ((dt_v >= tg_min - 0.1) & (dt_v <= tg_max + 0.3)) | (
                    (dt_v >= tg_min + cfg.red_phase_sec - 6.5) & (dt_v <= tg_max + cfg.red_phase_sec + 6.5)
                )
            else:
                pred_ok = (dt_v >= tg_min - 0.1) & (dt_v <= tg_max + 0.3)
        else:
            if cfg.allow_signal_split:
                pred_ok = (np.abs(dt_v) <= co_gap + 0.2) | (
                    (np.abs(dt_v) >= max(co_gap + 0.2, cfg.red_phase_sec - co_gap - 6.5))
                    & (np.abs(dt_v) <= co_gap + cfg.red_phase_sec + 6.5)
                )
            else:
                pred_ok = np.abs(dt_v) <= co_gap + 0.2

        feas = feas & pred_ok
        if (not cfg.enable_coupling_potential) or (indep_merge_sig is not None):
            return np.where(feas, 0.0, -1e9), diff_err

        eff_loc = min(4.20, max(0.95, loc_sig)) * (1.20 if is_turn else 1.0)
        out_pen = abs(cfg.beta_cons_out)
        if cfg.allow_signal_split:
            eff_loc_0 = max(2.40, eff_loc * 2.0) if abs(dt_ref) > (co_gap + 1.0) else eff_loc
            eff_loc_sp = max(2.40, eff_loc * 2.0)
            psi0 = (cfg.beta_cons + out_pen) * np.exp(-0.50 * (raw_diff / eff_loc_0) ** 2) - out_pen
            psi1 = (cfg.beta_cons + out_pen) * np.exp(-0.50 * (np.abs(raw_diff - cfg.red_phase_sec) / eff_loc_sp) ** 2) - out_pen - 0.20
            log_psi = np.maximum(psi0, psi1)
        else:
            gauss_term = np.exp(-0.50 * (diff_err / eff_loc) ** 2)
            log_psi = (cfg.beta_cons + out_pen) * gauss_term - out_pen

        return np.where(feas, log_psi, -1e9), diff_err

    def execute_join(
        self,
        pushdown_res: PushdownResult,
        min_hops_k: int = 5,
    ) -> JoinExecutionResult:
        """Execute lazy feature extraction, adaptive pool sizing, and coupled cavity BP."""
        table = self.table
        cfg = self.config
        q_type = pushdown_res.query_type
        is_sym = q_type in ("convoy", "converge")

        tm_was_running = tracemalloc.is_tracing()
        if tm_was_running:
            tm_base, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
        else:
            tm_base = 0

        extra_cal_ms = 0.0
        if not table.transit_mean and table.num_snapshots > 0:
            t_c0 = time.perf_counter()
            estimate_link_priors_unlabeled(table)
            extra_cal_ms = (time.perf_counter() - t_c0) * 1000.0

        tv_init0 = time.perf_counter()
        surv_snaps = pushdown_res.surviving_snap_ids
        n_unique = int(len(surv_snaps))
        loc_of_snap = np.full(table.num_snapshots, -1, dtype=np.int32)
        extracted_loc_mask = np.ones(n_unique, dtype=bool)
        hz_by_snap = np.zeros(table.num_snapshots, dtype=np.float32)
        visual_ip_count = 0

        if n_unique > 0:
            loc_of_snap[surv_snaps] = np.arange(n_unique, dtype=np.int32)
            raw_f_all = np.asarray(table.features[surv_snaps], dtype=np.float32)
            nrm_all = np.linalg.norm(raw_f_all, axis=1, keepdims=True)
            surv_feats = (raw_f_all / np.maximum(nrm_all, 1e-12)).astype(np.float32)
            hz_surv_arr, vis_cal_surv, qb_ips = compute_surviving_querybank_stats(
                surv_feats,
                table.camera_ids[surv_snaps],
                table.timestamps[surv_snaps],
                probe_size=256,
                k_nn=15,
                seed=int(cfg.querybank_seed),
            )
            hz_by_snap[surv_snaps] = hz_surv_arr
            visual_ip_count += int(qb_ips)
            if not self._has_fixed_vis_cal:
                self._vis_cal = vis_cal_surv
                self._vis_cal_initialized = True
        else:
            surv_feats = np.empty((0, table.feat_dim), dtype=np.float32)

        self._active_hz_by_snap = hz_by_snap
        tau_v = self._eff_tau_vis

        use_dense_sim = 0 < n_unique <= 2500
        sim_mat = (
            np.full((n_unique, n_unique), -2.0, dtype=np.float32)
            if use_dense_sim
            else np.empty((0, 0), dtype=np.float32)
        )
        flat_keys = np.empty(0, dtype=np.int64)
        flat_sims = np.empty(0, dtype=np.float32)
        overflow_sims: Dict[int, float] = {}
        visual_time_sec = time.perf_counter() - tv_init0
        coupled_time_sec = 0.0
        allocated_k_list: List[int] = []
        peak_ladder_bytes = 0
        eff_hub_thresh = float(cfg.hub_z_threshold)

        def _eval_locs_pairs(u_locs: np.ndarray, v_locs: np.ndarray) -> np.ndarray:
            nonlocal visual_ip_count, visual_time_sec, flat_keys, flat_sims
            n_p = len(u_locs)
            if n_p == 0:
                return np.empty(0, dtype=np.float64)
            t0_v = time.perf_counter()

            if use_dense_sim:
                vals = sim_mat[u_locs, v_locs]
                if float(vals.min()) >= -1.5:
                    out_f = vals.astype(np.float64)
                    visual_time_sec += time.perf_counter() - t0_v
                    return out_f
                miss = vals < -1.5
                mu_l = u_locs[miss].astype(np.int64)
                mv_l = v_locs[miss].astype(np.int64)
                pk_m = (np.minimum(mu_l, mv_l) << 32) | np.maximum(mu_l, mv_l)
                uq_k = np.unique(pk_m)
                um_i = (uq_k >> 32).astype(np.int32)
                vm_i = (uq_k & 0xFFFFFFFF).astype(np.int32)
                dm_v = np.einsum("ij,ij->i", surv_feats[um_i], surv_feats[vm_i]).astype(np.float32)
                sim_mat[um_i, vm_i] = dm_v
                sim_mat[vm_i, um_i] = dm_v
                visual_ip_count += int(len(uq_k))
                out_f = sim_mat[u_locs, v_locs].astype(np.float64)
                visual_time_sec += time.perf_counter() - t0_v
                return out_f

            u64 = u_locs.astype(np.int64)
            v64 = v_locs.astype(np.int64)
            pk = (np.minimum(u64, v64) << 32) | np.maximum(u64, v64)
            n_fk = len(flat_keys)

            if n_p <= 512 and overflow_sims:
                ov_direct = [overflow_sims.get(int(k)) for k in pk.tolist()]
                if None not in ov_direct:
                    out_f = np.fromiter(ov_direct, dtype=np.float64, count=n_p)  # type: ignore[arg-type]
                    visual_time_sec += time.perf_counter() - t0_v
                    return out_f

            if n_fk > 0:
                pos = np.searchsorted(flat_keys, pk)
                hit = (pos < n_fk) & (flat_keys[np.minimum(pos, n_fk - 1)] == pk)
                if hit.all():
                    out_f = flat_sims[pos].astype(np.float64)
                    visual_time_sec += time.perf_counter() - t0_v
                    return out_f
            else:
                pos = np.empty(0, dtype=np.int64)
                hit = np.zeros(n_p, dtype=bool)

            out_f = np.empty(n_p, dtype=np.float64)
            if n_fk > 0:
                out_f[hit] = flat_sims[pos[hit]].astype(np.float64)

            miss_idx = np.flatnonzero(~hit)
            miss_pk = pk[miss_idx]

            if overflow_sims and len(miss_pk) < 4096:
                ov_vals = [overflow_sims.get(int(k)) for k in miss_pk.tolist()]
                if None not in ov_vals:
                    out_f[miss_idx] = np.fromiter(ov_vals, dtype=np.float64, count=len(miss_pk))  # type: ignore[arg-type]
                    visual_time_sec += time.perf_counter() - t0_v
                    return out_f
                rem_pos: List[int] = []
                rem_pks: List[int] = []
                for idx_m, v_ov in enumerate(ov_vals):
                    if v_ov is not None:
                        out_f[miss_idx[idx_m]] = v_ov
                    else:
                        rem_pos.append(int(miss_idx[idx_m]))
                        rem_pks.append(int(miss_pk[idx_m]))
                miss_idx = np.asarray(rem_pos, dtype=np.int64)
                miss_pk = np.asarray(rem_pks, dtype=np.int64)

            uq_k, inv_k = np.unique(miss_pk, return_inverse=True)
            um_i = (uq_k >> 32).astype(np.int32)
            vm_i = (uq_k & 0xFFFFFFFF).astype(np.int32)
            dm_v = np.einsum(
                "ij,ij->i",
                surv_feats[um_i].astype(np.float64, copy=False),
                surv_feats[vm_i].astype(np.float64, copy=False),
            ).astype(np.float32)
            out_f[miss_idx] = dm_v[inv_k].astype(np.float64)

            visual_ip_count += int(len(uq_k))

            if n_fk == 0 and len(uq_k) >= 64:
                flat_keys = uq_k
                flat_sims = dm_v
            elif len(uq_k) >= 4096:
                all_k = np.concatenate((flat_keys, uq_k))
                all_s = np.concatenate((flat_sims, dm_v))
                m_ord = np.argsort(all_k, kind="mergesort")
                flat_keys = all_k[m_ord]
                flat_sims = all_s[m_ord]
            else:
                for k_int, s_val in zip(uq_k.tolist(), dm_v.tolist()):
                    overflow_sims[int(k_int)] = float(s_val)

            visual_time_sec += time.perf_counter() - t0_v
            return out_f

        def _get_vis_sims_1d(u_snap: int, v_snaps: np.ndarray) -> np.ndarray:
            nonlocal visual_ip_count, visual_time_sec
            m_v = len(v_snaps)
            if m_v == 0:
                return np.empty(0, dtype=np.float64)
            u_loc = int(loc_of_snap[u_snap])
            v_locs = loc_of_snap[v_snaps]
            if use_dense_sim:
                row = sim_mat[u_loc, v_locs]
                if float(row.min()) >= -1.5:
                    return row.astype(np.float64)
                if extracted_loc_mask[u_loc] and bool(extracted_loc_mask[v_locs].all()):
                    t0_f = time.perf_counter()
                    miss = row < -1.5
                    vm = v_locs[miss]
                    dm = (surv_feats[vm] @ surv_feats[u_loc]).astype(np.float32)
                    sim_mat[u_loc, vm] = dm
                    sim_mat[vm, u_loc] = dm
                    visual_ip_count += int(len(vm))
                    out_r = sim_mat[u_loc, v_locs].astype(np.float64)
                    visual_time_sec += time.perf_counter() - t0_f
                    return out_r
            elif m_v <= 256:
                t0_f = time.perf_counter()
                if m_v == 1:
                    vl_int = int(v_locs[0])
                    k_p = ((u_loc << 32) | vl_int) if u_loc <= vl_int else ((vl_int << 32) | u_loc)
                    sv_hit = overflow_sims.get(k_p)
                    if sv_hit is None:
                        sv_hit = float(np.dot(surv_feats[u_loc], surv_feats[vl_int]))
                        overflow_sims[k_p] = sv_hit
                        visual_ip_count += 1
                    visual_time_sec += time.perf_counter() - t0_f
                    return np.array([sv_hit], dtype=np.float64)
                out_r = (surv_feats[v_locs] @ surv_feats[u_loc]).astype(np.float64)
                visual_ip_count += m_v
                visual_time_sec += time.perf_counter() - t0_f
                return out_r
            return _eval_locs_pairs(np.full(m_v, u_loc, dtype=np.int32), v_locs)

        def _get_vis_sims_2d(u_snaps: np.ndarray, v_snaps: np.ndarray) -> np.ndarray:
            nonlocal visual_ip_count, visual_time_sec
            n_u_s = len(u_snaps)
            n_v_s = len(v_snaps)
            if n_u_s == 0 or n_v_s == 0:
                return np.empty((n_u_s, n_v_s), dtype=np.float64)
            if n_u_s == 1:
                return _get_vis_sims_1d(int(u_snaps[0]), v_snaps)[None, :]
            u_locs = loc_of_snap[u_snaps]
            v_locs = loc_of_snap[v_snaps]
            if use_dense_sim:
                sub = sim_mat[u_locs[:, None], v_locs]
                if float(sub.min()) >= -1.5:
                    return sub.astype(np.float64)
                if bool(extracted_loc_mask[u_locs].all()) and bool(extracted_loc_mask[v_locs].all()):
                    t0_f = time.perf_counter()
                    dm_2d = (surv_feats[u_locs] @ surv_feats[v_locs].T).astype(np.float32)
                    n_m2 = int(np.count_nonzero(sub < -1.5))
                    sim_mat[u_locs[:, None], v_locs] = dm_2d
                    sim_mat[v_locs[:, None], u_locs] = dm_2d.T
                    visual_ip_count += n_m2
                    visual_time_sec += time.perf_counter() - t0_f
                    return dm_2d.astype(np.float64)
            elif n_u_s * n_v_s <= 4096:
                t0_f = time.perf_counter()
                out_2d = (surv_feats[u_locs] @ surv_feats[v_locs].T).astype(np.float64)
                visual_ip_count += n_u_s * n_v_s
                visual_time_sec += time.perf_counter() - t0_f
                return out_2d
            ug = np.repeat(u_locs, n_v_s)
            vg = np.tile(v_locs, n_u_s)
            return _eval_locs_pairs(ug, vg).reshape(n_u_s, n_v_s)

        co_gap = float(pushdown_res.max_co_gap)
        tg_min = float(pushdown_res.min_tailgate_gap)
        tg_max = float(pushdown_res.max_tailgate_gap)
        tau_floor = float(pushdown_res.min_transit_floor_sec)

        use_merge_roots = q_type == "converge" and pushdown_res.converge_in_cams is not None
        eff_corridor_k = max(1, min_hops_k - 1) if use_merge_roots else min_hops_k

        if pushdown_res.candidate_root_pairs is not None and len(pushdown_res.candidate_root_pairs) > 0:
            if pushdown_res._csr_data is not None and pushdown_res.min_hops_k == min_hops_k:
                root_arr = np.ascontiguousarray(pushdown_res.candidate_root_pairs, dtype=np.int32)
            else:
                rk_tmp = [
                    (int(sa_r), int(sb_r))
                    for sa_r, sb_r in pushdown_res.candidate_root_pairs.tolist()
                    if pushdown_res.get_reachable_hops(int(sa_r), int(sb_r), symmetric=False) >= eff_corridor_k
                    and (
                        q_type != "tailgate"
                        or pushdown_res.get_turn_reachable_hops(int(sa_r), int(sb_r)) >= eff_corridor_k
                    )
                ]
                root_arr = np.asarray(rk_tmp, dtype=np.int32).reshape(-1, 2) if rk_tmp else np.empty((0, 2), dtype=np.int32)
        else:
            rk_tmp = []
            for pk, h_cap in pushdown_res.reachable_hops.items():
                if h_cap < eff_corridor_k or (eff_corridor_k > 1 and not pushdown_res.has_outgoing_transitions(pk[0], pk[1])):
                    continue
                s_a0, s_b0 = pk
                c_a0 = int(table.camera_ids[s_a0])
                c_b0 = int(table.camera_ids[s_b0])
                if q_type == "converge" and not use_merge_roots:
                    if c_a0 == c_b0:
                        continue
                else:
                    if c_a0 != c_b0:
                        continue
                    dt0 = float(table.timestamps[s_b0] - table.timestamps[s_a0])
                    if q_type == "tailgate":
                        if pushdown_res.get_turn_reachable_hops(s_a0, s_b0) < eff_corridor_k:
                            continue
                        if not (tg_min - 0.1 <= dt0 <= tg_max + 0.2):
                            continue
                    else:
                        if abs(dt0) > co_gap + 0.1:
                            continue
                rk_tmp.append(pk)
            rk_tmp.sort(key=lambda pk: float(table.timestamps[pk[0]]))
            root_arr = np.asarray(rk_tmp, dtype=np.int32).reshape(-1, 2) if rk_tmp else np.empty((0, 2), dtype=np.int32)

        def _dedup_burst_roots_arr(r_arr: np.ndarray) -> np.ndarray:
            if len(r_arr) <= 1:
                return r_arr
            ts_all_r = table.timestamps
            c_all_r = table.camera_ids
            ca_arr = c_all_r[r_arr[:, 0]]
            cb_arr = c_all_r[r_arr[:, 1]]
            same_c = ca_arr == cb_arr
            if int(np.count_nonzero(same_c)) <= 1:
                return r_arr

            sc_idx = np.flatnonzero(same_c)
            u_snaps_r = np.unique(r_arr[sc_idx].ravel())
            if len(u_snaps_r) <= 1:
                return r_arr
            cu_r = c_all_r[u_snaps_r]
            tu_r = ts_all_r[u_snaps_r]
            ord_u = np.lexsort((tu_r, cu_r))
            u_srt = u_snaps_r[ord_u]
            c_srt = cu_r[ord_u]
            t_srt = tu_r[ord_u]
            adj_t = (c_srt[1:] == c_srt[:-1]) & ((t_srt[1:] - t_srt[:-1]) <= 2.2)
            if not np.any(adj_t):
                return r_arr

            dup_r_sim = min(0.77, self._eff_dup_sim - 0.10)
            pair_u_list: List[np.ndarray] = []
            pair_v_list: List[np.ndarray] = []
            n_us = len(u_srt)
            for k_sh in (1, 2, 3, 4):
                if n_us <= k_sh:
                    break
                m_sh = (c_srt[k_sh:] == c_srt[:-k_sh]) & ((t_srt[k_sh:] - t_srt[:-k_sh]) <= 2.2)
                if np.any(m_sh):
                    pair_u_list.append(u_srt[:-k_sh][m_sh])
                    pair_v_list.append(u_srt[k_sh:][m_sh])
            if not pair_u_list:
                return r_arr
            pu_all = np.concatenate(pair_u_list)
            pv_all = np.concatenate(pair_v_list)
            lu_all = loc_of_snap[pu_all]
            lv_all = loc_of_snap[pv_all]
            dots_tw = np.einsum("ij,ij->i", surv_feats[lu_all], surv_feats[lv_all])
            hit_tw = dots_tw >= dup_r_sim
            if not np.any(hit_tw):
                return r_arr

            twin_snap_mask = np.zeros(table.num_snapshots, dtype=bool)
            twin_snap_mask[pu_all[hit_tw]] = True
            twin_snap_mask[pv_all[hit_tw]] = True
            cand_sc_m = twin_snap_mask[r_arr[sc_idx, 0]] | twin_snap_mask[r_arr[sc_idx, 1]]
            if not np.any(cand_sc_m):
                return r_arr
            cand_orig_idx = sc_idx[cand_sc_m]

            keep_rm = np.ones(len(r_arr), dtype=bool)
            buckets_by_cam: Dict[Tuple[int, int], List[Tuple[float, float, int, int]]] = {}
            for idx_rk in cand_orig_idx.tolist():
                sa_r = int(r_arr[idx_rk, 0])
                sb_r = int(r_arr[idx_rk, 1])
                ca_r = int(c_all_r[sa_r])
                ta_r = float(ts_all_r[sa_r])
                tb_r = float(ts_all_r[sb_r])
                la_r = int(loc_of_snap[sa_r])
                lb_r = int(loc_of_snap[sb_r])
                t_key = min(ta_r, tb_r) if is_sym else ta_r
                b_id = int(math.floor(t_key / 2.4))
                is_burst_dup = False
                for nb_b in (b_id - 1, b_id, b_id + 1):
                    blist = buckets_by_cam.get((ca_r, nb_b))
                    if blist is None:
                        continue
                    for p_ta, p_tb, p_la, p_lb in blist:
                        if abs(ta_r - p_ta) <= 2.2 and abs(tb_r - p_tb) <= 2.2:
                            if (p_la == la_r or float(np.dot(surv_feats[la_r], surv_feats[p_la])) >= dup_r_sim) and (
                                p_lb == lb_r or float(np.dot(surv_feats[lb_r], surv_feats[p_lb])) >= dup_r_sim
                            ):
                                is_burst_dup = True
                                break
                        if is_sym and abs(ta_r - p_tb) <= 2.2 and abs(tb_r - p_ta) <= 2.2:
                            if (p_lb == la_r or float(np.dot(surv_feats[la_r], surv_feats[p_lb])) >= dup_r_sim) and (
                                p_la == lb_r or float(np.dot(surv_feats[lb_r], surv_feats[p_la])) >= dup_r_sim
                            ):
                                is_burst_dup = True
                                break
                    if is_burst_dup:
                        break
                if is_burst_dup:
                    keep_rm[idx_rk] = False
                else:
                    buckets_by_cam.setdefault((ca_r, b_id), []).append((ta_r, tb_r, la_r, lb_r))
            return r_arr[keep_rm]

        surv_by_cam: Dict[int, np.ndarray] = {}
        if n_unique > 0:
            c_surv_all = table.camera_ids[surv_snaps]
            ord_cs = np.argsort(c_surv_all, kind="mergesort")
            cs_s = c_surv_all[ord_cs]
            cs_brks = np.flatnonzero(cs_s[1:] != cs_s[:-1]) + 1
            cs_starts = np.concatenate(([0], cs_brks))
            cs_ends = np.concatenate((cs_brks, [n_unique]))
            for g_cs in range(len(cs_starts)):
                st_c = int(cs_starts[g_cs])
                en_c = int(cs_ends[g_cs])
                c_id = int(cs_s[st_c])
                locs_c = ord_cs[st_c:en_c]
                sv_arr = surv_snaps[locs_c]
                ts_sv_c = table.timestamps[sv_arr]
                if len(sv_arr) > 1 and not bool(np.all(ts_sv_c[1:] >= ts_sv_c[:-1])):
                    t_ord_c = np.argsort(ts_sv_c, kind="mergesort")
                    sv_arr = sv_arr[t_ord_c]
                surv_by_cam[c_id] = sv_arr

        feeder_cache: Dict[int, List[Tuple[float, int, int, float]]] = {}
        out_cams_by_u: Dict[int, Set[int]] = {}
        in_cams_by_v: Dict[int, List[int]] = {}
        for uc_xb, vs_xb in table.cam_adj.items():
            u_xi = int(uc_xb)
            s_xo: Set[int] = set()
            for vc_xb in vs_xb:
                v_xi = int(vc_xb)
                if v_xi != u_xi:
                    s_xo.add(v_xi)
                    in_cams_by_v.setdefault(v_xi, []).append(u_xi)
            out_cams_by_u[u_xi] = s_xo

        def _get_merge_feeders(m_s: int, c_m: int) -> List[Tuple[float, int, int, float]]:
            cached_f = feeder_cache.get(m_s)
            if cached_f is not None:
                return cached_f
            assert pushdown_res.converge_in_cams is not None
            specs = pushdown_res.converge_in_cams.get(c_m)
            if not specs or len(specs) < 2:
                feeder_cache[m_s] = []
                return []
            t_m = float(table.timestamps[m_s])
            eff_min_v = self._eff_min_vis_sim
            anc_f_m = self._eff_anchor_clear_floor
            is_hc_mf0 = self._is_high_snr_manifold
            entry_sim_floor = (
                max(self._eff_occ_floor + 0.02, eff_min_v - 0.065)
                if is_hc_mf0
                else max(self._eff_occ_floor, eff_min_v - 0.03)
            )
            out_f: List[Tuple[float, int, int, float]] = []
            sv_cm = surv_by_cam.get(int(c_m))
            ts_cm = table.timestamps[sv_cm] if (sv_cm is not None and len(sv_cm) > 0) else None
            for u_c, min_u, max_u in specs:
                if u_c == c_m:
                    continue
                snaps_u = surv_by_cam.get(int(u_c))
                if snaps_u is None or len(snaps_u) == 0:
                    continue
                ts_u = table.timestamps[snaps_u]
                l_i = int(np.searchsorted(ts_u, t_m - max_u, side="left"))
                r_i = int(np.searchsorted(ts_u, t_m - min_u, side="right"))
                if r_i <= l_i:
                    continue
                c_u = snaps_u[l_i:r_i]
                sims_u = _get_vis_sims_1d(m_s, c_u)
                top_s = float(sims_u.max())
                if top_s < entry_sim_floor:
                    continue
                mu_u = table.transit_mean.get((u_c, c_m), 22.0)
                sig_u = table.transit_std.get((u_c, c_m), 8.5)
                dt_u = t_m - ts_u[l_i:r_i]
                is_hc_mf = self._is_high_snr_manifold
                raw_kin_u = self._compute_kinematic_prior(dt_u, mu_u, sig_u, tau_floor, False)
                kin_u = np.maximum(-2.2, raw_kin_u) if is_hc_mf else raw_kin_u
                hz_u = hz_by_snap[c_u]
                hp_u = (
                    cfg.lambda_hub * np.maximum(0.0, hz_u - eff_hub_thresh)
                    if cfg.enable_hub_defense
                    else np.zeros_like(sims_u)
                )
                phi_u = np.where(sims_u >= entry_sim_floor, tau_v * sims_u + kin_u - hp_u, -1e9)
                i_best = int(np.argmax(phi_u))
                if float(phi_u[i_best]) <= -1e6:
                    continue
                u_best = int(c_u[i_best])
                sim_best = float(sims_u[i_best])
                t_ub = float(table.timestamps[u_best])
                hijacked_fwd = False
                dup_pass_sim = min(0.74, self._eff_dup_sim - 0.14) if is_hc_mf else (self._eff_dup_sim - 0.08)
                far_sep_m = 10.5 if is_hc_mf else 8.5
                hj_add_m = 0.05 if is_hc_mf else 0.03
                if sv_cm is not None and ts_cm is not None:
                    mn_o = max(tau_floor, min(0.28 * mu_u, max(0.05 * mu_u, mu_u - 2.5 * sig_u)))
                    mx_o = max(mn_o + 1.5, mu_u + 2.5 * sig_u)
                    lo_o = int(np.searchsorted(ts_cm, t_ub + mn_o, side="left"))
                    hi_o = int(np.searchsorted(ts_cm, t_ub + mx_o, side="right"))
                    if hi_o > lo_o:
                        far_vo = np.abs(ts_cm[lo_o:hi_o] - t_m) > far_sep_m
                        if far_vo.any():
                            cand_vo = sv_cm[lo_o:hi_o][far_vo]
                            s_vo = _get_vis_sims_1d(u_best, cand_vo)
                            top_vo_i = int(np.argmax(s_vo))
                            if float(s_vo[top_vo_i]) >= max(anc_f_m, sim_best + hj_add_m):
                                self_sim_vo = float(_get_vis_sims_1d(m_s, np.array([int(cand_vo[top_vo_i])], dtype=np.int32))[0])
                                if self_sim_vo < dup_pass_sim:
                                    hijacked_fwd = True
                use_xb_mf = float(self._eff_net_mult_null) > 0.0
                if (not hijacked_fwd) and is_hc_mf and use_xb_mf and sim_best < max(0.68, anc_f_m + 0.24):
                    xb_mg_f = 0.09
                    cm_adj_s = set(table.cam_adj.get(int(c_m), []))
                    for v_alt in table.cam_adj.get(int(u_c), []):
                        v_ai = int(v_alt)
                        if v_ai == int(c_m) or v_ai == int(u_c) or v_ai in cm_adj_s or int(c_m) in set(table.cam_adj.get(v_ai, [])):
                            continue
                        sv_a2 = surv_by_cam.get(v_ai)
                        if sv_a2 is None or len(sv_a2) == 0:
                            continue
                        mu_a2 = table.transit_mean.get((int(u_c), v_ai), 22.0)
                        sg_a2 = table.transit_std.get((int(u_c), v_ai), 8.5)
                        mn_a2 = max(tau_floor, min(0.28 * mu_a2, max(0.05 * mu_a2, mu_a2 - 2.6 * sg_a2)))
                        mx_a2 = max(mn_a2 + 1.5, mu_a2 + 2.6 * sg_a2)
                        ts_a2 = table.timestamps[sv_a2]
                        l_a2 = int(np.searchsorted(ts_a2, t_ub + mn_a2, side="left"))
                        h_a2 = int(np.searchsorted(ts_a2, t_ub + mx_a2, side="right"))
                        if h_a2 > l_a2:
                            top_a2 = float(_get_vis_sims_1d(u_best, sv_a2[l_a2:h_a2]).max())
                            if top_a2 >= max(anc_f_m + 0.06, sim_best + xb_mg_f):
                                hijacked_fwd = True
                                break
                if not hijacked_fwd:
                    out_f.append((float(phi_u[i_best]), u_best, u_c, sim_best))
            if len(out_f) > 1:
                is_hc_mf2 = self._is_high_snr_manifold
                pen_2h = 2.65 if is_hc_mf2 else 0.45
                direct_f: List[Tuple[float, int, int, float]] = []
                for sc_i, u_i, c_i, sm_i in out_f:
                    t_ui = float(table.timestamps[u_i])
                    adj_i = set(table.cam_adj.get(int(c_i), []))
                    is_2hop = False
                    for _, w_j, c_j, sm_j in out_f:
                        if c_j == c_i or int(c_j) not in adj_i or sm_j < anc_f_m:
                            continue
                        t_wj = float(table.timestamps[w_j])
                        if t_ui + tau_floor <= t_wj <= t_m - tau_floor:
                            s_uw = float(_get_vis_sims_1d(u_i, np.array([w_j], dtype=np.int32))[0])
                            if s_uw >= anc_f_m:
                                is_2hop = True
                                break
                    if not is_2hop:
                        direct_f.append((sc_i, u_i, c_i, sm_i))
                    else:
                        direct_f.append((sc_i - pen_2h, u_i, c_i, sm_i))
                out_f = direct_f
            out_f.sort(key=lambda x: x[0], reverse=True)
            feeder_cache[m_s] = out_f
            return out_f

        def _compute_excl_penalty_2d(
            u_snaps: np.ndarray,
            v_snaps: np.ndarray,
            sims_2d: np.ndarray,
            u_c: int,
            v_c: int,
            already_extracted_only: bool = True,
        ) -> np.ndarray:
            if len(u_snaps) == 0 or len(v_snaps) == 0:
                return np.zeros_like(sims_2d)

            anc_f = self._eff_anchor_clear_floor
            ex_scale_mat = 0.88

            if already_extracted_only:
                if sims_2d.shape[1] <= 1 or float(sims_2d.max()) < anc_f:
                    return np.zeros_like(sims_2d)
                tv_q = table.timestamps[v_snaps]
                if cfg.enable_hub_defense:
                    s_adj_2d = sims_2d - (float(cfg.lambda_hub) / float(tau_v)) * np.maximum(0.0, hz_by_snap[v_snaps] - eff_hub_thresh)[None, :]
                else:
                    s_adj_2d = sims_2d
                b_idx = np.argmax(s_adj_2d, axis=1)
                b_sc = s_adj_2d[np.arange(len(u_snaps)), b_idx]
                b_ts = tv_q[b_idx]
                far_o = np.abs(tv_q[None, :] - b_ts[:, None]) > 2.6
                s_sc = np.max(np.where(far_o, s_adj_2d, -2.0), axis=1)
                riv_out = np.where(far_o, b_sc[:, None], s_sc[:, None])
                eff_ro = np.where(riv_out >= anc_f, riv_out, -2.0)
                def_o = np.maximum(0.0, eff_ro - sims_2d - 0.04)
                return -ex_scale_mat * 11.0 * def_o

            su = surv_by_cam.get(int(u_c))
            sv = surv_by_cam.get(int(v_c))
            if su is None or sv is None or len(su) == 0 or len(sv) == 0:
                return np.zeros_like(sims_2d)

            ek = (int(u_c), int(v_c))
            mu_uv = table.transit_mean.get(ek, 22.0)
            sig_uv = table.transit_std.get(ek, 8.5)
            mn_s = max(tau_floor, min(0.28 * mu_uv, max(0.05 * mu_uv, mu_uv - 3.0 * sig_uv)))
            mx_s = max(mn_s + 1.5, mu_uv + 3.0 * sig_uv)
            is_hc_ex = self._is_high_snr_manifold
            dup_pass = min(0.74, self._eff_dup_sim - 0.14) if is_hc_ex else (self._eff_dup_sim - 0.08)
            sep_sec = 4.6 if is_hc_ex else 2.4

            tu_q = table.timestamps[u_snaps]
            tv_q = table.timestamps[v_snaps]
            ts_sv = table.timestamps[sv]
            ts_su = table.timestamps[su]

            lo_v = int(np.searchsorted(ts_sv, float(tu_q.min()) + mn_s, side="left"))
            hi_v = int(np.searchsorted(ts_sv, float(tu_q.max()) + mx_s, side="right"))
            lo_u = int(np.searchsorted(ts_su, float(tv_q.min()) - mx_s, side="left"))
            hi_u = int(np.searchsorted(ts_su, float(tv_q.max()) - mn_s, side="right"))

            riv_out = np.full(sims_2d.shape, -2.0, dtype=np.float64)
            if hi_v > lo_v:
                sv_w = sv[lo_v:hi_v]
                if n_unique > 4096:
                    sv_w = sv_w[extracted_loc_mask[loc_of_snap[sv_w]]]
                if len(sv_w) > 0:
                    tsv_w = table.timestamps[sv_w]
                    dots_out = _get_vis_sims_2d(u_snaps, sv_w)
                    if cfg.enable_hub_defense:
                        dots_out = dots_out - (float(cfg.lambda_hub) / float(tau_v)) * np.maximum(0.0, hz_by_snap[sv_w] - eff_hub_thresh)[None, :]
                    same_v = _get_vis_sims_2d(v_snaps, sv_w) >= dup_pass
                    dt_out = tsv_w[None, :] - tu_q[:, None]
                    in_out = (dt_out >= mn_s) & (dt_out <= mx_s)
                    valid_3d = in_out[:, None, :] & (np.abs(tsv_w[None, :] - tv_q[:, None]) > sep_sec)[None, :, :] & (~same_v)[None, :, :]
                    riv_out = np.max(np.where(valid_3d, dots_out[:, None, :], -2.0), axis=2)

            riv_in = np.full(sims_2d.shape, -2.0, dtype=np.float64)
            if hi_u > lo_u:
                su_w = su[lo_u:hi_u]
                if n_unique > 4096:
                    su_w = su_w[extracted_loc_mask[loc_of_snap[su_w]]]
                if len(su_w) > 0:
                    tsu_w = table.timestamps[su_w]
                    dots_in = _get_vis_sims_2d(su_w, v_snaps)
                    if cfg.enable_hub_defense:
                        dots_in = dots_in - (float(cfg.lambda_hub) / float(tau_v)) * np.maximum(0.0, hz_by_snap[su_w] - eff_hub_thresh)[:, None]
                    same_u = _get_vis_sims_2d(u_snaps, su_w) >= dup_pass
                    dt_in = tv_q[None, :] - tsu_w[:, None]
                    in_in = (dt_in >= mn_s) & (dt_in <= mx_s)
                    valid_3i = in_in.T[None, :, :] & (np.abs(tsu_w[None, :] - tu_q[:, None]) > sep_sec)[:, None, :] & (~same_u)[:, None, :]
                    riv_in = np.max(np.where(valid_3i, dots_in.T[None, :, :], -2.0), axis=2)

            eff_ro = np.where(riv_out >= anc_f, riv_out, -2.0)
            eff_ri = np.where(riv_in >= anc_f, riv_in, -2.0)
            def_o = np.maximum(0.0, eff_ro - sims_2d - 0.03)
            def_i = np.maximum(0.0, eff_ri - sims_2d - 0.03)
            return -ex_scale_mat * (11.0 * np.maximum(def_o, def_i) + 4.5 * np.minimum(def_o, def_i))

        def _attach_converge_entry_hop(
            m_sa: int,
            m_sb: int,
            c_m: int,
            cor_cams: Set[int],
        ) -> Optional[Tuple[int, int, int, int, float, float]]:
            best_a = [x for x in _get_merge_feeders(m_sa, c_m) if x[2] not in cor_cams]
            if not best_a:
                return None
            best_b = [x for x in _get_merge_feeders(m_sb, c_m) if x[2] not in cor_cams]
            if not best_b:
                return None

            eff_min_v = self._eff_min_vis_sim
            anc_f_c = self._eff_anchor_clear_floor
            is_hc_ce = self._is_high_snr_manifold
            entry_fl_c0 = (
                max(self._eff_occ_floor + 0.02, eff_min_v - 0.065)
                if is_hc_ce
                else max(self._eff_occ_floor, eff_min_v - 0.03)
            )
            t_msa = float(table.timestamps[m_sa])
            t_msb = float(table.timestamps[m_sb])

            def _is_anc_chain(u0_s: int, c0_s: int, u1_s: int, c1_s: int, tm_s: float) -> bool:
                if c1_s not in set(table.cam_adj.get(int(c0_s), [])):
                    return False
                t0_s = float(table.timestamps[u0_s])
                t1_s = float(table.timestamps[u1_s])
                if not (t0_s + tau_floor <= t1_s <= tm_s - tau_floor):
                    return False
                return float(_get_vis_sims_1d(u0_s, np.array([u1_s], dtype=np.int32))[0]) >= anc_f_c

            if best_a[0][2] == best_b[0][2] and best_a[0][1] != best_b[0][1]:
                dt_same_u = abs(float(table.timestamps[best_a[0][1]] - table.timestamps[best_b[0][1]]))
                if dt_same_u <= co_gap + 5.0:
                    if is_hc_ce:
                        alt_a_ok = len(best_a) > 1 and (
                            best_a[1][3] >= max(entry_fl_c0 + 0.02, best_a[0][3] - 0.12)
                            or (best_a[1][3] >= anc_f_c + 0.05 and _is_anc_chain(best_a[0][1], best_a[0][2], best_a[1][1], best_a[1][2], t_msa))
                        )
                        alt_b_ok = len(best_b) > 1 and (
                            best_b[1][3] >= max(entry_fl_c0 + 0.02, best_b[0][3] - 0.12)
                            or (best_b[1][3] >= anc_f_c + 0.05 and _is_anc_chain(best_b[0][1], best_b[0][2], best_b[1][1], best_b[1][2], t_msb))
                        )
                    else:
                        alt_a_ok = len(best_a) > 1 and best_a[1][3] >= max(entry_fl_c0 + 0.02, best_a[0][3] - 0.22)
                        alt_b_ok = len(best_b) > 1 and best_b[1][3] >= max(entry_fl_c0 + 0.02, best_b[0][3] - 0.22)
                    if not (alt_a_ok or alt_b_ok):
                        return None

            best_pair: Optional[Tuple[float, int, int, int, int, float, float]] = None
            top_sc_a = best_a[0][0]
            top_sc_b = best_b[0][0]
            top_sm_a = best_a[0][3]
            top_sm_b = best_b[0][3]
            for idx_fa, (sc_a, sa_sel, cam_a_sel, sim_a_sel) in enumerate(best_a[:3]):
                if is_hc_ce:
                    if idx_fa > 0:
                        if sc_a < top_sc_a - 3.2 and sim_a_sel < anc_f_c + 0.06:
                            continue
                        if sim_a_sel < top_sm_a - 0.14 and not _is_anc_chain(best_a[0][1], best_a[0][2], sa_sel, cam_a_sel, t_msa):
                            continue
                else:
                    if sc_a < top_sc_a - 2.2:
                        continue
                mu_ea = table.transit_mean.get((cam_a_sel, c_m), 22.0)
                sg_ea = table.transit_std.get((cam_a_sel, c_m), 8.5)
                t_usa = float(table.timestamps[sa_sel])
                for idx_fb, (sc_b, sb_sel, cam_b_sel, sim_b_sel) in enumerate(best_b[:3]):
                    if cam_a_sel == cam_b_sel or sa_sel == sb_sel:
                        continue
                    if is_hc_ce:
                        if idx_fb > 0:
                            if sc_b < top_sc_b - 3.2 and sim_b_sel < anc_f_c + 0.06:
                                continue
                            if sim_b_sel < top_sm_b - 0.14 and not _is_anc_chain(best_b[0][1], best_b[0][2], sb_sel, cam_b_sel, t_msb):
                                continue
                    else:
                        if sc_b < top_sc_b - 2.2:
                            continue
                    entry_fl_c = (
                        max(self._eff_occ_floor + 0.02, eff_min_v - 0.065)
                        if is_hc_ce
                        else max(self._eff_occ_floor, eff_min_v - 0.02)
                    )
                    sum_fl_c = (2.0 * eff_min_v - 0.05) if (is_hc_ce and max(sim_a_sel, sim_b_sel) >= anc_f_c + 0.12) else (2.0 * eff_min_v)
                    if min(sim_a_sel, sim_b_sel) < entry_fl_c or (sim_a_sel + sim_b_sel) < sum_fl_c:
                        continue
                    if cfg.enable_coupling_potential:
                        mu_eb = table.transit_mean.get((cam_b_sel, c_m), 22.0)
                        sg_eb = table.transit_std.get((cam_b_sel, c_m), 8.5)
                        t_usb = float(table.timestamps[sb_sel])
                        exp_m_gap = (t_usb + mu_eb) - (t_usa + mu_ea)
                        act_m_gap = t_msb - t_msa
                        m_sig = max(4.5, 0.65 * math.hypot(sg_ea, sg_eb))
                        m_sync = 0.70 * math.exp(-0.5 * ((act_m_gap - exp_m_gap) / m_sig) ** 2) - 0.25
                    else:
                        m_sync = 0.0
                    tot_e_sc = sc_a + sc_b + m_sync
                    if best_pair is None or tot_e_sc > best_pair[0]:
                        best_pair = (tot_e_sc, sa_sel, sb_sel, cam_a_sel, cam_b_sel, sim_a_sel, sim_b_sel)

            if best_pair is None:
                return None
            tot_e_sc, sa_sel, sb_sel, cam_a_sel, cam_b_sel, sim_a_sel, sim_b_sel = best_pair
            n_feed_cm = len(pushdown_res.converge_in_cams.get(c_m, [])) if pushdown_res.converge_in_cams else 2
            fanin_c = 0.08 if (is_hc_ce and eff_corridor_k <= 2) else 0.22
            fanin_pen = fanin_c * math.log(max(2.0, float(n_feed_cm * max(1, n_feed_cm - 1))))
            null_sc = 2.0 * tau_v * self._eff_s_null - 0.35 + fanin_pen + (0.20 if cfg.enable_coupling_potential else 0.0)
            logit_e = float(np.clip(0.16 * (tot_e_sc - null_sc) + 0.55 * (0.5 * (sim_a_sel + sim_b_sel) - 0.5 * (eff_min_v + anc_f_c)), -6.0, 6.0))
            min_le = -0.15 if (is_hc_ce and eff_corridor_k <= 2) else 0.14
            if logit_e < min_le:
                return None
            return sa_sel, sb_sel, cam_a_sel, cam_b_sel, tot_e_sc, logit_e

        t_dd0 = time.perf_counter()
        v_dd0 = visual_time_sec
        if len(root_arr) > 0 and use_merge_roots and pushdown_res.converge_in_cams is not None:
            n_cams_tot = max(1, int(table.num_cameras))
            conv_fcnt_np = np.zeros(n_cams_tot, dtype=np.int32)
            for cm_k, sp_list in pushdown_res.converge_in_cams.items():
                u_set_cm = {int(sp_it[0]) for sp_it in sp_list if int(sp_it[0]) != int(cm_k)}
                if 0 <= int(cm_k) < n_cams_tot:
                    conv_fcnt_np[int(cm_k)] = len(u_set_cm)
            root_arr = root_arr[conv_fcnt_np[table.camera_ids[root_arr[:, 0]]] >= 2]

        if (not self._is_high_snr_manifold) or len(root_arr) > 4096:
            root_arr = _dedup_burst_roots_arr(root_arr)
        coupled_time_sec += max(0.0, (time.perf_counter() - t_dd0) - (visual_time_sec - v_dd0))

        skip_cam_set: Set[Tuple[int, int]] = set()
        if int(table.num_cameras) >= 60:
            adj_sets_cpu = {int(cu_k): {int(x) for x in nbrs} for cu_k, nbrs in table.cam_adj.items()}
            for cu_k, nbrs_k in adj_sets_cpu.items():
                for cv_k in nbrs_k:
                    if cv_k == cu_k:
                        continue
                    mu_uv_k = float(table.transit_mean.get((cu_k, cv_k), 22.0))
                    for cw_k in nbrs_k:
                        if cw_k != cu_k and cw_k != cv_k and cv_k in adj_sets_cpu.get(cw_k, set()):
                            mu_uw_k = float(table.transit_mean.get((cu_k, cw_k), 22.0))
                            mu_wv_k = float(table.transit_mean.get((cw_k, cv_k), 22.0))
                            if (mu_uw_k + mu_wv_k) <= 1.35 * mu_uv_k + 4.0:
                                skip_cam_set.add((cu_k, cv_k))
                                break

        rival_link_cache: Dict[Any, bool] = {}

        def _has_rival_passage_switch(seq_a: List[int], seq_b: List[int]) -> bool:
            is_hc_rv = self._is_high_snr_manifold
            start_h = 1 if is_hc_rv else (2 if q_type == "converge" else 1)
            anc_f = self._eff_anchor_clear_floor
            eff_mv = self._eff_min_vis_sim
            cam_arr = table.camera_ids
            sw_resc_t = -1.90
            sw_base_t = -1.08
            sw_conv_t = -0.88
            for seq_x, seq_p in ((seq_a, seq_b), (seq_b, seq_a)):
                for h_i in range(start_h, len(seq_x)):
                    u_s = int(seq_x[h_i - 1])
                    v_s = int(seq_x[h_i])
                    sel_sim = float(_get_vis_sims_1d(u_s, np.array([v_s], dtype=np.int32))[0])
                    if sel_sim >= max(0.72, anc_f + 0.28):
                        continue
                    is_resc_cand = False
                    if cfg.enable_coupling_potential and sel_sim < eff_mv + 0.05 and h_i < len(seq_p):
                        p_sim = float(_get_vis_sims_1d(int(seq_p[h_i - 1]), np.array([int(seq_p[h_i])], dtype=np.int32))[0])
                        if p_sim >= max(anc_f + 0.12, 0.48):
                            if not is_hc_rv:
                                continue
                            is_resc_cand = True
                    lk = (u_s, v_s, is_resc_cand) if is_hc_rv else (u_s, v_s)
                    cached_sw = rival_link_cache.get(lk)
                    if cached_sw is not None:
                        if cached_sw:
                            return True
                        continue
                    ex_p = float(
                        _compute_excl_penalty_2d(
                            np.array([u_s], dtype=np.int32),
                            np.array([v_s], dtype=np.int32),
                            np.array([[sel_sim]], dtype=np.float64),
                            int(cam_arr[u_s]),
                            int(cam_arr[v_s]),
                            already_extracted_only=False,
                        )[0, 0]
                    )
                    if is_hc_rv:
                        sw_thr = sw_resc_t if is_resc_cand else (sw_conv_t if (q_type == "converge" and h_i == 1) else sw_base_t)
                    else:
                        sw_thr = -1.15
                    is_sw = ex_p < sw_thr
                    use_xb_rv = (float(self._eff_net_mult_null) > 0.0) and (q_type in ("converge", "tailgate"))
                    if (not is_sw) and is_hc_rv and use_xb_rv and cfg.enable_coupling_potential:
                        u_ci = int(cam_arr[u_s])
                        v_ci = int(cam_arr[v_s])
                        t_us = float(table.timestamps[u_s])
                        t_vs = float(table.timestamps[v_s])
                        xb_mg = 0.23 if is_resc_cand else (
                            0.08 if (q_type == "converge" and h_i == 1) else 0.12
                        )
                        v_adj_s = out_cams_by_u.get(v_ci, set())
                        u_adj_s = out_cams_by_u.get(u_ci, set())
                        for v_alt in u_adj_s:
                            if v_alt == v_ci or v_alt == u_ci or v_alt in v_adj_s or v_ci in out_cams_by_u.get(v_alt, set()):
                                continue
                            sv_xb = surv_by_cam.get(v_alt)
                            if sv_xb is None or len(sv_xb) == 0:
                                continue
                            mu_xb = table.transit_mean.get((u_ci, v_alt), 22.0)
                            sg_xb = table.transit_std.get((u_ci, v_alt), 8.5)
                            mn_xb = max(tau_floor, min(0.28 * mu_xb, max(0.05 * mu_xb, mu_xb - 2.6 * sg_xb)))
                            mx_xb = max(mn_xb + 1.5, mu_xb + 2.6 * sg_xb)
                            ts_xb = table.timestamps[sv_xb]
                            l_xb = int(np.searchsorted(ts_xb, t_us + mn_xb, side="left"))
                            h_xb = int(np.searchsorted(ts_xb, t_us + mx_xb, side="right"))
                            if h_xb > l_xb:
                                top_xb = float(_get_vis_sims_1d(u_s, sv_xb[l_xb:h_xb]).max())
                                if top_xb >= max(anc_f + 0.07, sel_sim + xb_mg):
                                    is_sw = True
                                    break
                        if not is_sw:
                            for u_alt in in_cams_by_v.get(v_ci, ()):
                                if u_alt == u_ci or u_alt == v_ci or u_alt in u_adj_s or u_ci in out_cams_by_u.get(u_alt, set()):
                                    continue
                                su_xb = surv_by_cam.get(u_alt)
                                if su_xb is None or len(su_xb) == 0:
                                    continue
                                mu_xi = table.transit_mean.get((u_alt, v_ci), 22.0)
                                sg_xi = table.transit_std.get((u_alt, v_ci), 8.5)
                                mn_xi = max(tau_floor, min(0.28 * mu_xi, max(0.05 * mu_xi, mu_xi - 2.6 * sg_xi)))
                                mx_xi = max(mn_xi + 1.5, mu_xi + 2.6 * sg_xi)
                                ts_xi = table.timestamps[su_xb]
                                l_xi = int(np.searchsorted(ts_xi, t_vs - mx_xi, side="left"))
                                h_xi = int(np.searchsorted(ts_xi, t_vs - mn_xi, side="right"))
                                if h_xi > l_xi:
                                    top_xi = float(_get_vis_sims_1d(v_s, su_xb[l_xi:h_xi]).max())
                                    if top_xi >= max(anc_f + 0.07, sel_sim + xb_mg):
                                        is_sw = True
                                        break
                    rival_link_cache[lk] = is_sw
                    if is_sw:
                        return True
            return False

        scored_candidates: List[Tuple[float, float, CandidateTrajectoryPair]] = []
        pending_bp_branches: List[Tuple[int, int, int, List[int], List[int], List[_HopLadderSlice]]] = []
        eff_min_vis_g = self._eff_min_vis_sim
        root_keys = list(zip(root_arr[:, 0].tolist(), root_arr[:, 1].tolist())) if len(root_arr) > 0 else []

        t_sv0 = time.perf_counter()
        v_sv0 = visual_time_sec
        unary_1d_cache: Dict[
            bytes,
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray],
        ] = {}
        sv_group_cache: Dict[Tuple[int, int], Tuple[Any, ...]] = {}
        sv_top_by_uv: Dict[Tuple[int, int], float] = {}
        sv_group_idx: Dict[Tuple[int, int], int] = {}
        sv_raw_arrays: Optional[Tuple[Any, ...]] = None

        if len(root_keys) > 0 and pushdown_res._csr_data is not None and len(pushdown_res._csr_data["va_all"]) > 0:
            d_al = pushdown_res._csr_data
            s_src_al = d_al["s_src"]
            va_al = d_al["va_all"]
            vb_al = d_al["vb_all"]
            fsa_al = d_al["full_sa"]
            fsb_al = d_al["full_sb"]
            n_csr_e = int(len(va_al))
            sv_blk = 8388608
            if table.num_snapshots < 65536:
                acc_uk32 = np.empty(0, dtype=np.uint32)
                for c0_sv in range(0, n_csr_e, sv_blk):
                    c1_sv = min(n_csr_e, c0_sv + sv_blk)
                    src_sl = s_src_al[c0_sv:c1_sv]
                    ka_c32 = (fsa_al[src_sl].astype(np.uint32) << np.uint32(16)) | va_al[c0_sv:c1_sv].astype(np.uint32)
                    kb_c32 = (fsb_al[src_sl].astype(np.uint32) << np.uint32(16)) | vb_al[c0_sv:c1_sv].astype(np.uint32)
                    uq_c32 = np.unique(np.concatenate((ka_c32, kb_c32)))
                    acc_uk32 = uq_c32 if len(acc_uk32) == 0 else np.union1d(acc_uk32, uq_c32)
                u_raw_m = (acc_uk32 >> np.uint32(16)).astype(np.int32)
                v_raw_m = (acc_uk32 & np.uint32(0xFFFF)).astype(np.int32)
                del acc_uk32
            else:
                acc_uk = np.empty(0, dtype=np.int64)
                for c0_sv in range(0, n_csr_e, sv_blk):
                    c1_sv = min(n_csr_e, c0_sv + sv_blk)
                    src_sl = s_src_al[c0_sv:c1_sv]
                    ka_c = (fsa_al[src_sl].astype(np.int64) << 32) | (va_al[c0_sv:c1_sv].astype(np.int64) & 0xFFFFFFFF)
                    kb_c = (fsb_al[src_sl].astype(np.int64) << 32) | (vb_al[c0_sv:c1_sv].astype(np.int64) & 0xFFFFFFFF)
                    uq_c = np.unique(np.concatenate((ka_c, kb_c)))
                    acc_uk = uq_c if len(acc_uk) == 0 else np.union1d(acc_uk, uq_c)
                u_raw_m = (acc_uk >> 32).astype(np.int32)
                v_raw_m = (acc_uk & 0xFFFFFFFF).astype(np.int32)
                del acc_uk
            vc_raw_m = table.camera_ids[v_raw_m]
            k_sv = (u_raw_m.astype(np.int64) << 34) | ((vc_raw_m.astype(np.int64) & 0xFFF) << 22) | (v_raw_m.astype(np.int64) & 0x3FFFFF)
            ord_sv = np.argsort(k_sv)
            u_m = u_raw_m[ord_sv]
            v_m = v_raw_m[ord_sv]
            uc_m = table.camera_ids[u_m]
            vc_m = vc_raw_m[ord_sv]
            del u_raw_m, v_raw_m, vc_raw_m, k_sv, ord_sv

            ul_m = loc_of_snap[u_m]
            vl_m = loc_of_snap[v_m]
            sims_m = _eval_locs_pairs(ul_m, vl_m)
            if not use_dense_sim and len(sims_m) <= 65536:
                pk_al = (np.minimum(ul_m, vl_m).astype(np.int64) << 32) | np.maximum(ul_m, vl_m).astype(np.int64)
                for k_i_al, s_v_al in zip(pk_al.tolist(), sims_m.tolist()):
                    overflow_sims[int(k_i_al)] = float(s_v_al)

            n_c_mat = max(1, int(table.num_cameras))
            mu_mat = np.full((n_c_mat, n_c_mat), 22.0, dtype=np.float64)
            sig_mat = np.full((n_c_mat, n_c_mat), 8.5, dtype=np.float64)
            for (cu_k, cv_k), mv_v in table.transit_mean.items():
                if 0 <= int(cu_k) < n_c_mat and 0 <= int(cv_k) < n_c_mat:
                    mu_mat[int(cu_k), int(cv_k)] = float(mv_v)
            for (cu_k, cv_k), sv_v in table.transit_std.items():
                if 0 <= int(cu_k) < n_c_mat and 0 <= int(cv_k) < n_c_mat:
                    sig_mat[int(cu_k), int(cv_k)] = float(sv_v)

            mu_m = mu_mat[uc_m, vc_m]
            sig_m = sig_mat[uc_m, vc_m]
            dt_m = table.timestamps[v_m] - table.timestamps[u_m]
            kin_nosp_m = self._compute_kinematic_prior(dt_m, mu_m, sig_m, tau_floor, False)
            kin_sp_m = (
                self._compute_kinematic_prior(dt_m, mu_m, sig_m, tau_floor, True)
                if cfg.allow_signal_split
                else kin_nosp_m
            )
            hz_m = hz_by_snap[v_m]
            hb_s_ref = max(0.62, float(self._eff_anchor_clear_floor) + 0.18)
            hp_m = (
                cfg.lambda_hub * np.maximum(0.0, hz_m - eff_hub_thresh) * np.clip((hb_s_ref - sims_m) / 0.10, 0.12, 1.0)
                if cfg.enable_hub_defense
                else np.zeros_like(sims_m)
            )
            hinge_m = -5.5 * np.maximum(0.0, eff_min_vis_g - sims_m)

            gk_sv = (u_m.astype(np.int64) << 16) | (vc_m.astype(np.int64) & 0xFFFF)
            gbr_sv = np.flatnonzero(gk_sv[1:] != gk_sv[:-1]) + 1 if len(gk_sv) > 1 else np.empty(0, dtype=np.int64)
            gs_sv = np.concatenate(([0], gbr_sv))
            ge_sv = np.concatenate((gbr_sv, [len(gk_sv)]))
            anc_f_sv = self._eff_anchor_clear_floor
            occ_f_sv = self._eff_occ_floor
            one_pack = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            top_all_sv = np.maximum.reduceat(sims_m, gs_sv) if len(gs_sv) > 0 else np.empty(0, dtype=np.float32)

            keep_gi_sv = np.flatnonzero(top_all_sv >= occ_f_sv)
            if len(keep_gi_sv) > 0:
                starts_k_sv = gs_sv[keep_gi_sv]
                for gi_v, us_v, vc_v, tg_v in zip(
                    keep_gi_sv.tolist(),
                    u_m[starts_k_sv].tolist(),
                    vc_m[starts_k_sv].tolist(),
                    top_all_sv[keep_gi_sv].tolist(),
                ):
                    uv_k = (int(us_v), int(vc_v))
                    sv_top_by_uv[uv_k] = float(tg_v)
                    sv_group_idx[uv_k] = int(gi_v)
                sv_raw_arrays = (
                    u_m, v_m, uc_m, vc_m, sims_m, hz_m, hp_m, kin_nosp_m, kin_sp_m, hinge_m, mu_m, sig_m,
                    gs_sv, ge_sv, top_all_sv, anc_f_sv, one_pack,
                )
        coupled_time_sec += max(0.0, (time.perf_counter() - t_sv0) - (visual_time_sec - v_sv0))

        def _get_sv_group(uv_key: Tuple[int, int]):
            hit_g = sv_group_cache.get(uv_key)
            if hit_g is not None:
                return hit_g
            g_idx_sv = sv_group_idx.get(uv_key)
            if g_idx_sv is None or sv_raw_arrays is None:
                return None
            (
                u_m_r, v_m_r, uc_m_r, vc_m_r, sims_m_r, hz_m_r, hp_m_r, kin0_r, kin1_r, hinge_r, mu_r, sig_r,
                gs_r, ge_r, top_r, anc_r, one_pk_r,
            ) = sv_raw_arrays
            g_lo_s = int(gs_r[g_idx_sv])
            g_hi_s = int(ge_r[g_idx_sv])
            top_g = float(top_r[g_idx_sv])
            u_s_g = int(u_m_r[g_lo_s])
            u_c_g = int(uc_m_r[g_lo_s])
            v_c_g = int(vc_m_r[g_lo_s])
            sk_g = (-0.115 * tau_v) if (u_c_g, v_c_g) in skip_cam_set else 0.0
            v_sl = v_m_r[g_lo_s:g_hi_s]
            sm_sl = sims_m_r[g_lo_s:g_hi_s]
            hz_sl = hz_m_r[g_lo_s:g_hi_s]
            hp_sl = hp_m_r[g_lo_s:g_hi_s]
            kn0_sl = np.where(kin0_r[g_lo_s:g_hi_s] > -1e8, kin0_r[g_lo_s:g_hi_s] + sk_g, -1e9)
            kn1_sl = np.where(kin1_r[g_lo_s:g_hi_s] > -1e8, kin1_r[g_lo_s:g_hi_s] + sk_g, -1e9)
            hg_sl = hinge_r[g_lo_s:g_hi_s]
            mu_g = float(mu_r[g_lo_s])
            sig_g = float(sig_r[g_lo_s])
            if g_hi_s - g_lo_s <= 1:
                ex_sl = np.zeros_like(sm_sl)
                pk_g = one_pk_r
            else:
                ex_sl = (
                    _compute_excl_penalty_2d(
                        np.array([u_s_g], dtype=np.int32), v_sl, sm_sl[None, :], u_c_g, v_c_g
                    )[0]
                    if top_g >= anc_r
                    else np.zeros_like(sm_sl)
                )
                r_0, probs_0 = self._stream_risk_components(sm_sl, hz_sl, 10.0)
                if cfg.enable_hub_defense:
                    cm_g = sm_sl >= max(float(eff_min_vis_g), top_g - 0.12)
                    mz_g = float(hz_sl[cm_g].max()) if bool(cm_g.any()) else 0.0
                else:
                    mz_g = 0.0
                pk_g = np.append(np.cumsum(probs_0), [r_0, mz_g])
            bk0 = kn0_sl + hg_sl + ex_sl
            th1_0 = np.where(kn0_sl > -1e8, tau_v * sm_sl + bk0, -1e9)
            th2_0 = np.where(kn0_sl > -1e8, 0.72 * tau_v * sm_sl + bk0, -1e9)
            if cfg.allow_signal_split:
                bk1 = kn1_sl + hg_sl + ex_sl
                th1_1 = np.where(kn1_sl > -1e8, tau_v * sm_sl + bk1, -1e9)
                th2_1 = np.where(kn1_sl > -1e8, 0.72 * tau_v * sm_sl + bk1, -1e9)
            else:
                th1_1, th2_1 = th1_0, th2_0
            built_g = (
                v_sl, sm_sl, th1_0, th2_0, th1_1, th2_1, hz_sl, hp_sl, kn0_sl, kn1_sl, top_g, mu_g, sig_g, pk_g
            )
            sv_group_cache[uv_key] = built_g
            return built_g

        def _get_cached_1d_slice(
            u_s: int, u_c: int, v_c: int, cands_v: np.ndarray, allow_sp: bool
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]:
            grp_hit = _get_sv_group((u_s, v_c))
            if grp_hit is not None:
                v_sl, sm_sl, th1_0, th2_0, th1_1, th2_1, hz_sl, hp_sl, kn0_sl, kn1_sl, top_g, mu_g, sig_g, pk_g = grp_hit
                if len(cands_v) == len(v_sl) and (len(v_sl) <= 1 or (int(cands_v[0]) == int(v_sl[0]) and int(cands_v[-1]) == int(v_sl[-1]))):
                    return (
                        sm_sl,
                        (th1_1 if allow_sp else th1_0),
                        (th2_1 if allow_sp else th2_0),
                        hz_sl,
                        hp_sl,
                        (kn1_sl if allow_sp else kn0_sl),
                        top_g,
                        mu_g,
                        sig_g,
                        pk_g,
                    )
            ck = u_s.to_bytes(4, "little", signed=True) + v_c.to_bytes(4, "little", signed=True) + (b"\x01" if allow_sp else b"\x00") + cands_v.tobytes()
            hit_u = unary_1d_cache.get(ck)
            if hit_u is not None:
                return hit_u
            if grp_hit is not None:
                v_sl, sm_sl, th1_0, th2_0, th1_1, th2_1, hz_sl, hp_sl, kn0_sl, kn1_sl, _, mu_g, sig_g, _ = grp_hit
                idx_s = np.searchsorted(v_sl, cands_v)
                if np.all((idx_s < len(v_sl)) & (v_sl[np.minimum(idx_s, len(v_sl) - 1)] == cands_v)):
                    sims_1 = sm_sl[idx_s]
                    top_s = float(sims_1.max())
                    hz_1 = hz_sl[idx_s]
                    hp_1 = hp_sl[idx_s]
                    kin_1 = (kn1_sl if allow_sp else kn0_sl)[idx_s]
                    if len(cands_v) <= 1:
                        pk_sub = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        t_h1 = (th1_1 if allow_sp else th1_0)[idx_s]
                        t_h2 = (th2_1 if allow_sp else th2_0)[idx_s]
                    else:
                        hinge_1 = -5.5 * np.maximum(0.0, eff_min_vis_g - sims_1)
                        excl_1 = (
                            _compute_excl_penalty_2d(
                                np.array([u_s], dtype=np.int32), cands_v, sims_1[None, :], u_c, v_c
                            )[0]
                            if top_s >= self._eff_anchor_clear_floor
                            else np.zeros_like(sims_1)
                        )
                        bk = kin_1 + hinge_1 + excl_1
                        t_h1 = np.where(kin_1 > -1e8, tau_v * sims_1 + bk, -1e9)
                        t_h2 = np.where(kin_1 > -1e8, 0.72 * tau_v * sims_1 + bk, -1e9)
                        r_0, probs_0 = self._stream_risk_components(sims_1, hz_1, 10.0)
                        if cfg.enable_hub_defense:
                            cm_1 = sims_1 >= max(float(eff_min_vis_g), top_s - 0.12)
                            mz_1 = float(hz_1[cm_1].max()) if bool(cm_1.any()) else 0.0
                        else:
                            mz_1 = 0.0
                        pk_sub = np.append(np.cumsum(probs_0), [r_0, mz_1])
                    res_t = (sims_1, t_h1, t_h2, hz_1, hp_1, kin_1, top_s, mu_g, sig_g, pk_sub)
                    unary_1d_cache[ck] = res_t
                    return res_t
            sims_1 = _get_vis_sims_1d(u_s, cands_v)
            top_s = float(sims_1.max())
            hz_1 = hz_by_snap[cands_v]
            hb_s_ref1 = max(0.62, float(self._eff_anchor_clear_floor) + 0.18)
            hp_1 = (
                cfg.lambda_hub * np.maximum(0.0, hz_1 - eff_hub_thresh) * np.clip((hb_s_ref1 - sims_1) / 0.10, 0.12, 1.0)
                if cfg.enable_hub_defense
                else np.zeros_like(sims_1)
            )
            mu_1 = table.transit_mean.get((u_c, v_c), 22.0)
            sig_1 = table.transit_std.get((u_c, v_c), 8.5)
            dt_1 = table.timestamps[cands_v] - float(table.timestamps[u_s])
            sk_1 = (-0.115 * tau_v) if (u_c, v_c) in skip_cam_set else 0.0
            kin_1 = self._compute_kinematic_prior(dt_1, mu_1, sig_1, tau_floor, allow_sp)
            if sk_1 != 0.0:
                kin_1 = np.where(kin_1 > -1e8, kin_1 + sk_1, -1e9)
            hinge_1 = -5.5 * np.maximum(0.0, eff_min_vis_g - sims_1)
            excl_1 = (
                _compute_excl_penalty_2d(
                    np.array([u_s], dtype=np.int32), cands_v, sims_1[None, :], u_c, v_c
                )[0]
                if len(cands_v) > 1 and top_s >= self._eff_anchor_clear_floor
                else np.zeros_like(sims_1)
            )
            base_khe = kin_1 + hinge_1 + excl_1
            t_h1 = np.where(kin_1 > -1e8, tau_v * sims_1 + base_khe, -1e9)
            t_h2 = np.where(kin_1 > -1e8, 0.72 * tau_v * sims_1 + base_khe, -1e9)
            if len(cands_v) <= 1:
                pk_out = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                r_0, probs_0 = self._stream_risk_components(sims_1, hz_1, 10.0)
                if cfg.enable_hub_defense:
                    cm_o = sims_1 >= max(float(eff_min_vis_g), top_s - 0.12)
                    mz_o = float(hz_1[cm_o].max()) if bool(cm_o.any()) else 0.0
                else:
                    mz_o = 0.0
                pk_out = np.append(np.cumsum(probs_0), [r_0, mz_o])
            res_t = (sims_1, t_h1, t_h2, hz_1, hp_1, kin_1, top_s, mu_1, sig_1, pk_out)
            unary_1d_cache[ck] = res_t
            return res_t

        _fast_alloc_k = self._fast_alloc_k
        stream_2d_cache: Dict[
            bytes,
            Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray],
        ] = {}

        def _get_cached_2d_slice(
            w_prev: np.ndarray, u_c: int, v_c: int, cands_v: np.ndarray, allow_sp: bool
        ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
            if len(w_prev) == 1:
                s1, th1, th2, hz1, hp1, _, top1, mu1, sg1, pk1 = _get_cached_1d_slice(
                    int(w_prev[0]), u_c, v_c, cands_v, allow_sp
                )
                return s1[None, :], s1, top1, th1[None, :], th2[None, :], hz1, hp1, mu1, sg1, pk1
            ck2 = (
                len(w_prev).to_bytes(2, "little")
                + w_prev.tobytes()
                + v_c.to_bytes(4, "little", signed=True)
                + (b"\x01" if allow_sp else b"\x00")
                + cands_v.tobytes()
            )
            hit2 = stream_2d_cache.get(ck2)
            if hit2 is not None:
                return hit2
            s2d = _get_vis_sims_2d(w_prev, cands_v)
            b_in = s2d.max(axis=0)
            top2 = float(b_in.max())
            hz2 = hz_by_snap[cands_v]
            hb_s_ref2 = max(0.62, float(self._eff_anchor_clear_floor) + 0.18)
            hp2 = (
                cfg.lambda_hub * np.maximum(0.0, hz2 - eff_hub_thresh) * np.clip((hb_s_ref2 - b_in) / 0.10, 0.12, 1.0)
                if cfg.enable_hub_defense
                else np.zeros_like(b_in)
            )
            mu2 = table.transit_mean.get((u_c, v_c), 22.0)
            sg2 = table.transit_std.get((u_c, v_c), 8.5)
            dt2 = table.timestamps[cands_v][None, :] - table.timestamps[w_prev][:, None]
            sk2 = (-0.115 * tau_v) if (u_c, v_c) in skip_cam_set else 0.0
            kin2 = self._compute_kinematic_prior(dt2, mu2, sg2, tau_floor, allow_sp)
            if sk2 != 0.0:
                kin2 = np.where(kin2 > -1e8, kin2 + sk2, -1e9)
            hg2 = -5.5 * np.maximum(0.0, eff_min_vis_g - s2d)
            ex2 = (
                _compute_excl_penalty_2d(w_prev, cands_v, s2d, u_c, v_c)
                if (s2d.shape[0] > 1 or s2d.shape[1] > 1) and top2 >= self._eff_anchor_clear_floor
                else np.zeros_like(s2d)
            )
            bk2 = kin2 + hg2 + ex2
            tf1 = np.where(kin2 > -1e8, tau_v * s2d + bk2, -1e9)
            tf2 = np.where(kin2 > -1e8, 0.72 * tau_v * s2d + bk2, -1e9)
            if len(cands_v) <= 1:
                pk2 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                r2, pr2 = self._stream_risk_components(b_in, hz2, 10.0)
                if cfg.enable_hub_defense:
                    cm_2 = b_in >= max(float(eff_min_vis_g), top2 - 0.12)
                    mz_2 = float(hz2[cm_2].max()) if bool(cm_2.any()) else 0.0
                else:
                    mz_2 = 0.0
                pk2 = np.append(np.cumsum(pr2), [r2, mz_2])
            res2 = (s2d, b_in, top2, tf1, tf2, hz2, hp2, mu2, sg2, pk2)
            stream_2d_cache[ck2] = res2
            return res2

        pre_occ_fl = self._eff_occ_floor
        pre_min_fl = self._eff_min_vis_sim
        pre_anc_fl = self._eff_anchor_clear_floor
        pre_sum_fl = self._eff_hop_pair_sum_floor
        can_prescreen_root = bool(sv_top_by_uv) and eff_corridor_k > 1 and (q_type != "converge" or use_merge_roots)

        for r_loop_idx, (s_a0, s_b0) in enumerate(root_keys):
            c_a0 = int(table.camera_ids[s_a0])
            c_b0 = int(table.camera_ids[s_b0])
            if can_prescreen_root and c_a0 == c_b0:
                t_ps0 = time.perf_counter()
                any_vc_ok = False
                for vc_cand in out_cams_by_u.get(c_a0, ()):
                    ta_ub = sv_top_by_uv.get((s_a0, vc_cand), -2.0)
                    if ta_ub < pre_occ_fl:
                        continue
                    tb_ub = sv_top_by_uv.get((s_b0, vc_cand), -2.0)
                    if (
                        tb_ub >= pre_occ_fl
                        and (ta_ub + tb_ub) >= pre_sum_fl
                        and not (ta_ub < pre_min_fl and tb_ub < pre_min_fl)
                        and not ((ta_ub < pre_min_fl or tb_ub < pre_min_fl) and max(ta_ub, tb_ub) < pre_anc_fl)
                    ):
                        any_vc_ok = True
                        break
                coupled_time_sec += time.perf_counter() - t_ps0
                if not any_vc_ok:
                    continue

            eff_min_vis = self._eff_min_vis_sim
            occ_floor = self._eff_occ_floor
            eff_anc_vis = self._eff_anchor_clear_floor
            corridor_branches: List[
                Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[_HopLadderSlice], List[int], List[int], int, int, int]
            ] = [
                (
                    np.array([s_a0], dtype=np.int32),
                    np.array([s_b0], dtype=np.int32),
                    np.zeros(1, dtype=np.float64),
                    np.zeros(1, dtype=np.float64),
                    [],
                    [c_a0],
                    [c_b0],
                    0,
                    0,
                    0,
                )
            ]

            for hop in range(1, eff_corridor_k):
                rem_req = eff_corridor_k - hop
                next_branches: List[
                    Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[_HopLadderSlice], List[int], List[int], int, int, int]
                ] = []

                for w_prev_a, w_prev_b, fwd_prev_a, fwd_prev_b, slices_so_far, cams_a, cams_b, turns_cnt, occ_a_cnt, occ_b_cnt in corridor_branches:
                    by_vcam: Dict[int, List[Tuple[int, int, CrossCamCandidateTransition]]] = {}
                    sym_lookup = is_sym and (use_merge_roots or hop > 1 or q_type == "convoy")
                    if slices_so_far:
                        feas_prev = np.any(slices_so_far[-1].valid_4d, axis=(0, 1))
                        active_ij = np.argwhere(feas_prev).tolist()
                    else:
                        active_ij = [[0, 0]]

                    for ia, ib in active_ij:
                        ua = int(w_prev_a[ia])
                        ub = int(w_prev_b[ib])
                        if ua == ub:
                            continue
                        if can_prescreen_root:
                            c_ua_i = int(table.camera_ids[ua])
                            if c_ua_i == int(table.camera_ids[ub]):
                                any_ij_vc = False
                                for vc_ij in out_cams_by_u.get(c_ua_i, ()):
                                    if vc_ij in cams_b and (q_type != "converge" or use_merge_roots):
                                        continue
                                    ta_ij = sv_top_by_uv.get((ua, vc_ij), -2.0)
                                    if ta_ij < occ_floor or (occ_a_cnt >= 2 and ta_ij < eff_min_vis):
                                        continue
                                    tb_ij = sv_top_by_uv.get((ub, vc_ij), -2.0)
                                    if (
                                        tb_ij >= occ_floor
                                        and (ta_ij + tb_ij) >= pre_sum_fl
                                        and not (occ_b_cnt >= 2 and tb_ij < eff_min_vis)
                                        and not (ta_ij < eff_min_vis and tb_ij < eff_min_vis)
                                        and not ((ta_ij < eff_min_vis or tb_ij < eff_min_vis) and max(ta_ij, tb_ij) < eff_anc_vis)
                                    ):
                                        any_ij_vc = True
                                        break
                                if not any_ij_vc:
                                    continue
                        for tr in pushdown_res.get_transitions(ua, ub, symmetric=sym_lookup):
                            if tr.cam_v in cams_b and (q_type != "converge" or use_merge_roots):
                                continue
                            by_vcam.setdefault(tr.cam_v, []).append((ia, ib, tr))

                    if not by_vcam:
                        continue

                    for v_cam, tr_entries in by_vcam.items():
                        if can_prescreen_root:
                            m_ta_vc = max((sv_top_by_uv.get((int(ua_v), v_cam), -2.0) for ua_v in w_prev_a), default=-2.0)
                            if m_ta_vc < occ_floor or (occ_a_cnt >= 2 and m_ta_vc < eff_min_vis):
                                continue
                            m_tb_vc = max((sv_top_by_uv.get((int(ub_v), v_cam), -2.0) for ub_v in w_prev_b), default=-2.0)
                            if (
                                m_tb_vc < occ_floor
                                or (m_ta_vc + m_tb_vc) < pre_sum_fl
                                or (occ_b_cnt >= 2 and m_tb_vc < eff_min_vis)
                                or (m_ta_vc < eff_min_vis and m_tb_vc < eff_min_vis)
                                or ((m_ta_vc < eff_min_vis or m_tb_vc < eff_min_vis) and max(m_ta_vc, m_tb_vc) < eff_anc_vis)
                            ):
                                continue
                        is_turn_hop = any(e[2].is_turn for e in tr_entries)
                        new_turns = turns_cnt + (1 if is_turn_hop else 0)
                        if q_type == "tailgate" and hop == eff_corridor_k - 1 and new_turns < 1:
                            continue

                        single_tr = len(tr_entries) == 1
                        if single_tr:
                            all_va = tr_entries[0][2].cand_v_snaps_a
                            all_vb = tr_entries[0][2].cand_v_snaps_b
                        elif (
                            len(tr_entries) == 2
                            and np.array_equal(tr_entries[0][2].cand_v_snaps_a, tr_entries[1][2].cand_v_snaps_a)
                            and np.array_equal(tr_entries[0][2].cand_v_snaps_b, tr_entries[1][2].cand_v_snaps_b)
                        ):
                            all_va = tr_entries[0][2].cand_v_snaps_a
                            all_vb = tr_entries[0][2].cand_v_snaps_b
                        else:
                            all_va = np.unique(np.concatenate([e[2].cand_v_snaps_a for e in tr_entries])).astype(np.int32)
                            all_vb = np.unique(np.concatenate([e[2].cand_v_snaps_b for e in tr_entries])).astype(np.int32)
                        if len(all_va) == 0 or len(all_vb) == 0:
                            continue

                        u_cam_a0 = tr_entries[0][2].cam_u_a
                        u_cam_b0 = tr_entries[0][2].cam_u_b
                        mean_dt_u = tr_entries[0][2].dt_u if single_tr else float(sum(e[2].dt_u for e in tr_entries) / len(tr_entries))

                        if len(w_prev_a) == 1 and len(w_prev_b) == 1:
                            v_sl0 = visual_time_sec
                            tc0 = time.perf_counter()
                            s1_a, th1_a, th2_a, hub_z_a, hub_pen_a, _, top_a, mu_a, sig_a, pk_a = _get_cached_1d_slice(
                                int(w_prev_a[0]), u_cam_a0, v_cam, all_va, False
                            )
                            if top_a < occ_floor or (occ_a_cnt >= 2 and top_a < eff_min_vis):
                                coupled_time_sec += max(0.0, (time.perf_counter() - tc0) - (visual_time_sec - v_sl0))
                                continue
                            s1_b, th1_b, th2_b, hub_z_b, hub_pen_b, _, top_b, mu_b, sig_b, pk_b = _get_cached_1d_slice(
                                int(w_prev_b[0]), u_cam_b0, v_cam, all_vb, cfg.allow_signal_split
                            )
                            if (
                                top_b < occ_floor
                                or (top_a + top_b) < self._eff_hop_pair_sum_floor
                                or (occ_b_cnt >= 2 and top_b < eff_min_vis)
                                or (top_a < eff_min_vis and top_b < eff_min_vis)
                                or ((top_a < eff_min_vis or top_b < eff_min_vis) and max(top_a, top_b) < eff_anc_vis)
                            ):
                                coupled_time_sec += max(0.0, (time.perf_counter() - tc0) - (visual_time_sec - v_sl0))
                                continue
                            sims_2d_a = s1_a[None, :]
                            sims_2d_b = s1_b[None, :]
                            new_occ_a = (1 if top_a < eff_min_vis else 0) if occ_a_cnt == 0 else 2
                            new_occ_b = (1 if top_b < eff_min_vis else 0) if occ_b_cnt == 0 else 2
                            k_h = _fast_alloc_k(
                                len(all_va), len(all_vb), pk_a, pk_b, mean_dt_u, hz_a=hub_z_a, hz_b=hub_z_b, top_a=top_a, top_b=top_b
                            )
                            loc_sig = table.transit_local_std.get((u_cam_b0, v_cam), 1.20)
                            temp_full_a = (th1_a if hop == 1 else th2_a)[None, :]
                            temp_full_b = (th1_b if hop == 1 else th2_b)[None, :]
                        else:
                            v_sl0 = visual_time_sec
                            tc0 = time.perf_counter()
                            sims_2d_a, _, top_a, tf1_a, tf2_a, hub_z_a, hub_pen_a, mu_a, sig_a, pk_a = _get_cached_2d_slice(
                                w_prev_a, u_cam_a0, v_cam, all_va, False
                            )
                            if top_a < occ_floor or (occ_a_cnt >= 2 and top_a < eff_min_vis):
                                coupled_time_sec += max(0.0, (time.perf_counter() - tc0) - (visual_time_sec - v_sl0))
                                continue

                            sims_2d_b, _, top_b, tf1_b, tf2_b, hub_z_b, hub_pen_b, mu_b, sig_b, pk_b = _get_cached_2d_slice(
                                w_prev_b, u_cam_b0, v_cam, all_vb, cfg.allow_signal_split
                            )
                            if (
                                top_b < occ_floor
                                or (top_a + top_b) < self._eff_hop_pair_sum_floor
                                or (occ_b_cnt >= 2 and top_b < eff_min_vis)
                                or (top_a < eff_min_vis and top_b < eff_min_vis)
                                or ((top_a < eff_min_vis or top_b < eff_min_vis) and max(top_a, top_b) < eff_anc_vis)
                            ):
                                coupled_time_sec += max(0.0, (time.perf_counter() - tc0) - (visual_time_sec - v_sl0))
                                continue

                            new_occ_a = (1 if top_a < eff_min_vis else 0) if occ_a_cnt == 0 else 2
                            new_occ_b = (1 if top_b < eff_min_vis else 0) if occ_b_cnt == 0 else 2
                            k_h = _fast_alloc_k(
                                len(all_va), len(all_vb), pk_a, pk_b, mean_dt_u, hz_a=hub_z_a, hz_b=hub_z_b, top_a=top_a, top_b=top_b
                            )
                            loc_sig = table.transit_local_std.get((u_cam_b0, v_cam), 1.20)
                            temp_full_a = tf1_a if hop == 1 else tf2_a
                            temp_full_b = tf1_b if hop == 1 else tf2_b

                        if len(w_prev_a) == 1:
                            eff_ta_max = temp_full_a[0]
                        else:
                            eff_ta_cpu = np.where((fwd_prev_a[:, None] > -1e8) & (temp_full_a > -1e8), 0.75 * fwd_prev_a[:, None] + temp_full_a, -1e9)
                            eff_ta_max = eff_ta_cpu.max(axis=0)
                        if len(w_prev_b) == 1:
                            eff_tb_max = temp_full_b[0]
                        else:
                            eff_tb_cpu = np.where((fwd_prev_b[:, None] > -1e8) & (temp_full_b > -1e8), 0.75 * fwd_prev_b[:, None] + temp_full_b, -1e9)
                            eff_tb_max = eff_tb_cpu.max(axis=0)

                        if (
                            cfg.fixed_k is None
                            and k_h == 1
                            and int(cfg.k_max) >= 2
                            and max(len(all_va), len(all_vb)) >= 2
                            and int(all_va[int(np.argmax(-hub_pen_a + eff_ta_max))]) == int(all_vb[int(np.argmax(-hub_pen_b + eff_tb_max))])
                        ):
                            k_h = 2
                        allocated_k_list.append(k_h)

                        if hop == 1:
                            unary_full_a = -hub_pen_a
                            unary_full_b = -hub_pen_b
                            valid_pre_a = np.ones(len(all_va), dtype=bool)
                            valid_pre_b = np.ones(len(all_vb), dtype=bool)
                        else:
                            w_pre_a = min(len(all_va), k_h)
                            w_pre_b = min(len(all_vb), k_h)
                            p_ord_a_c = np.argsort(-hub_pen_a + eff_ta_max)[::-1][:w_pre_a]
                            p_ord_b_c = np.argsort(-hub_pen_b + eff_tb_max)[::-1][:w_pre_b]
                            seed_sims_a = np.full(len(all_va), -2.0, dtype=np.float64)
                            seed_sims_b = np.full(len(all_vb), -2.0, dtype=np.float64)
                            seed_sims_a[p_ord_a_c] = _get_vis_sims_1d(s_a0, all_va[p_ord_a_c])
                            seed_sims_b[p_ord_b_c] = _get_vis_sims_1d(s_b0, all_vb[p_ord_b_c])
                            valid_pre_a = seed_sims_a > -1.5
                            valid_pre_b = seed_sims_b > -1.5
                            unary_full_a = -hub_pen_a + 0.28 * tau_v * seed_sims_a
                            unary_full_b = -hub_pen_b + 0.28 * tau_v * seed_sims_b
                        coupled_time_sec -= (visual_time_sec - v_sl0)

                        rank_score_a = np.where(valid_pre_a, unary_full_a + eff_ta_max, -1e12)
                        rank_score_b = np.where(valid_pre_b, unary_full_b + eff_tb_max, -1e12)
                        ord_a = np.argsort(rank_score_a)[::-1][: min(k_h, int(np.count_nonzero(valid_pre_a)))]
                        ord_b = np.argsort(rank_score_b)[::-1][: min(k_h, int(np.count_nonzero(valid_pre_b)))]

                        w_cur_a = all_va[ord_a]
                        w_cur_b = all_vb[ord_b]

                        ka_prev, kb_prev = len(w_prev_a), len(w_prev_b)
                        ka_cur, kb_cur = len(w_cur_a), len(w_cur_b)
                        rks_a_cur = rank_score_a[ord_a]
                        rks_b_cur = rank_score_b[ord_b]
                        dev_a_c = np.maximum(0.0, float(rks_a_cur[0]) - rks_a_cur)
                        dev_b_c = np.maximum(0.0, float(rks_b_cur[0]) - rks_b_cur)
                        ext_hub_c = max(2.25, eff_hub_thresh)
                        h0_a_c = bool(cfg.enable_hub_defense and float(hz_by_snap[w_cur_a[0]]) >= ext_hub_c)
                        h0_b_c = bool(cfg.enable_hub_defense and float(hz_by_snap[w_cur_b[0]]) >= ext_hub_c)
                        same_top0_c = int(w_cur_a[0]) == int(w_cur_b[0])
                        if not cfg.allow_signal_split:
                            dt00_c = float(table.timestamps[w_cur_b[0]] - table.timestamps[w_cur_a[0]])
                            p00_ok_c = (tg_min - 0.1 <= dt00_c <= tg_max + 0.3) if q_type == "tailgate" else (abs(dt00_c) <= co_gap + 0.2)
                            div_00_c = not p00_ok_c
                        else:
                            div_00_c = False
                        g01_ac = float(rks_a_cur[0] - rks_a_cur[1]) if ka_cur > 1 else 10.0
                        g01_bc = float(rks_b_cur[0] - rks_b_cur[1]) if kb_cur > 1 else 10.0
                        resc_ac = div_00_c and (top_b >= eff_anc_vis) and (top_a < 0.54 or g01_ac < 1.35)
                        resc_bc = div_00_c and (top_a >= eff_anc_vis) and (top_b < 0.54 or g01_bc < 1.35)
                        lim_a_c = 5.20 if same_top0_c else (4.20 if (h0_a_c or resc_ac) else (2.65 if (top_a < eff_anc_vis + 0.16 or g01_ac < 1.15) else 0.45))
                        lim_b_c = 5.20 if same_top0_c else (4.20 if (h0_b_c or resc_bc) else (2.65 if (top_b < eff_anc_vis + 0.16 or g01_bc < 1.15) else 0.45))
                        anc_a_c = dev_a_c <= 0.35
                        anc_b_c = dev_b_c <= 0.35
                        both_hub_c = bool(h0_a_c and h0_b_c)
                        pair_reach_2d = (
                            (w_cur_a[:, None] != w_cur_b[None, :])
                            & (anc_a_c[:, None] | anc_b_c[None, :] | both_hub_c)
                            & (dev_a_c <= lim_a_c)[:, None]
                            & (dev_b_c <= lim_b_c)[None, :]
                        )
                        if rem_req > 1:
                            csr_ak = pushdown_res._csr_data
                            if csr_ak is not None and pushdown_res._reachable_cache is None:
                                ak_arr = csr_ak["act_keys_uniq"]
                                ah0_arr = csr_ak["act_h0"]
                                if len(ak_arr) == 0:
                                    pair_reach_2d[:, :] = False
                                else:
                                    k_grid = (w_cur_a[:, None].astype(np.int64) << 32) | (
                                        w_cur_b[None, :].astype(np.int64) & 0xFFFFFFFF
                                    )
                                    p_g = np.searchsorted(ak_arr, k_grid)
                                    h_g = np.where(
                                        (p_g < len(ak_arr)) & (ak_arr[np.minimum(p_g, len(ak_arr) - 1)] == k_grid),
                                        ah0_arr[np.minimum(p_g, len(ak_arr) - 1)],
                                        1,
                                    )
                                    if is_sym:
                                        k_grid_r = (w_cur_b[None, :].astype(np.int64) << 32) | (
                                            w_cur_a[:, None].astype(np.int64) & 0xFFFFFFFF
                                        )
                                        p_gr = np.searchsorted(ak_arr, k_grid_r)
                                        h_gr = np.where(
                                            (p_gr < len(ak_arr)) & (ak_arr[np.minimum(p_gr, len(ak_arr) - 1)] == k_grid_r),
                                            ah0_arr[np.minimum(p_gr, len(ak_arr) - 1)],
                                            1,
                                        )
                                        h_g = np.maximum(h_g, h_gr)
                                    pair_reach_2d &= h_g >= rem_req
                            else:
                                for pa_i in range(ka_cur):
                                    sa_v = int(w_cur_a[pa_i])
                                    for pb_i in range(kb_cur):
                                        if pair_reach_2d[pa_i, pb_i]:
                                            sb_v = int(w_cur_b[pb_i])
                                            if pushdown_res.get_reachable_hops(sa_v, sb_v, symmetric=is_sym) < rem_req:
                                                pair_reach_2d[pa_i, pb_i] = False

                        if not pair_reach_2d.any():
                            coupled_time_sec += time.perf_counter() - tc0
                            continue

                        if single_tr and ka_prev == 1 and kb_prev == 1:
                            valid_4d = (
                                tr_entries[0][2].valid_pair_mask[ord_a[:, None], ord_b] & pair_reach_2d
                            )[None, None, :, :]
                        else:
                            valid_4d = np.zeros((ka_prev, kb_prev, ka_cur, kb_cur), dtype=bool)
                            for ia, ib, tr in tr_entries:
                                c_va = tr.cand_v_snaps_a
                                c_vb = tr.cand_v_snaps_b
                                pm_2d = tr.valid_pair_mask
                                if len(c_va) > 1 and c_va[0] > c_va[-1]:
                                    oa = np.argsort(c_va)
                                    c_va = c_va[oa]
                                    pm_2d = pm_2d[oa, :]
                                if len(c_vb) > 1 and c_vb[0] > c_vb[-1]:
                                    ob = np.argsort(c_vb)
                                    c_vb = c_vb[ob]
                                    pm_2d = pm_2d[:, ob]

                                idx_a = np.searchsorted(c_va, w_cur_a)
                                hit_a = (idx_a < len(c_va)) & (c_va[np.minimum(idx_a, len(c_va) - 1)] == w_cur_a)
                                if not hit_a.any():
                                    continue
                                idx_b = np.searchsorted(c_vb, w_cur_b)
                                hit_b = (idx_b < len(c_vb)) & (c_vb[np.minimum(idx_b, len(c_vb) - 1)] == w_cur_b)
                                if not hit_b.any():
                                    continue

                                pa_idx = np.flatnonzero(hit_a)
                                pb_idx = np.flatnonzero(hit_b)
                                sub_valid = (
                                    pm_2d[idx_a[pa_idx][:, None], idx_b[pb_idx]]
                                    & pair_reach_2d[pa_idx[:, None], pb_idx]
                                )
                                valid_4d[ia, ib, pa_idx[:, None], pb_idx] |= sub_valid

                        if not valid_4d.any():
                            coupled_time_sec += time.perf_counter() - tc0
                            continue

                        is_conv_m = q_type == "converge" and (not use_merge_roots) and hop == 1
                        h_slice = _HopLadderSlice(
                            cam_id=v_cam,
                            is_turn=is_turn_hop,
                            cands_a=w_cur_a,
                            cands_b=w_cur_b,
                            k_allocated=k_h,
                            phi_unary_a=unary_full_a[ord_a],
                            phi_unary_b=unary_full_b[ord_b],
                            psi_temp_a=temp_full_a[:, ord_a],
                            psi_temp_b=temp_full_b[:, ord_b],
                            sims_mat_a=sims_2d_a[:, ord_a],
                            sims_mat_b=sims_2d_b[:, ord_b],
                            valid_4d=valid_4d,
                            mu_a=mu_a,
                            sig_a=sig_a,
                            mu_b=mu_b,
                            sig_b=sig_b,
                            loc_sig=loc_sig,
                            is_converge_merge=is_conv_m,
                        )
                        feas_cur_2d = np.any(valid_4d, axis=(0, 1))
                        psi_prev, _ = self._compute_coupling_2d(
                            w_cur_a,
                            w_cur_b,
                            table.timestamps[w_cur_a],
                            table.timestamps[w_cur_b],
                            mean_dt_u,
                            loc_sig,
                            q_type,
                            is_turn_hop,
                            co_gap,
                            tg_min,
                            tg_max,
                            feas_cur_2d,
                            indep_merge_sig=(math.hypot(sig_a, sig_b) if is_conv_m else None),
                        )
                        if (ka_cur > 1 or kb_cur > 1) and (not h0_a_c) and (not h0_b_c):
                            s00_ac = float(sims_2d_a[:, ord_a[0]].max())
                            s00_bc = float(sims_2d_b[:, ord_b[0]].max())
                            g1_ac = float(rks_a_cur[0] - rks_a_cur[1]) if ka_cur > 1 else 10.0
                            g1_bc = float(rks_b_cur[0] - rks_b_cur[1]) if kb_cur > 1 else 10.0
                            psi_ok_00 = (float(psi_prev[0, 0]) > 0.35 * self._eff_coup_scale * cfg.beta_cons) if cfg.enable_coupling_potential else (float(psi_prev[0, 0]) > -1e8)
                            if s00_ac >= 0.58 and s00_bc >= 0.58 and g1_ac >= 0.95 and g1_bc >= 0.95 and bool(valid_4d[:, :, 0, 0].any()) and psi_ok_00:
                                valid_4d[:, :, 1:, :] = False
                                valid_4d[:, :, :, 1:] = False
                                h_slice.valid_4d = valid_4d
                                feas_cur_2d = np.any(valid_4d, axis=(0, 1))
                                psi_prev = np.where(feas_cur_2d, psi_prev, -1e9)
                        joint_br = rank_score_a[ord_a][:, None] + rank_score_b[ord_b][None, :] + psi_prev
                        raw_fa_c = joint_br.max(axis=1)
                        mx_fa_c = float(raw_fa_c.max()) if len(raw_fa_c) > 0 else -1e9
                        next_fwd_a = np.where(raw_fa_c > -1e7, raw_fa_c - mx_fa_c, -1e9) if mx_fa_c > -1e7 else np.full_like(raw_fa_c, -1e9)
                        raw_fb_c = joint_br.max(axis=0)
                        mx_fb_c = float(raw_fb_c.max()) if len(raw_fb_c) > 0 else -1e9
                        next_fwd_b = np.where(raw_fb_c > -1e7, raw_fb_c - mx_fb_c, -1e9) if mx_fb_c > -1e7 else np.full_like(raw_fb_c, -1e9)
                        branch_quality = float(joint_br.max()) + (0.35 if (q_type == "tailgate" and new_turns >= 1) else 0.0)
                        coupled_time_sec += time.perf_counter() - tc0
                        next_branches.append(
                            (
                                branch_quality,
                                w_cur_a,
                                w_cur_b,
                                next_fwd_a,
                                next_fwd_b,
                                slices_so_far + [h_slice],
                                cams_a + [v_cam],
                                cams_b + [v_cam],
                                new_turns,
                                new_occ_a,
                                new_occ_b,
                            )
                        )

                if not next_branches:
                    corridor_branches = []
                    break
                next_branches.sort(key=lambda item: item[0], reverse=True)
                best_bq = next_branches[0][0]
                kept_br = [b for b in next_branches[:2] if b[0] >= best_bq - 2.5]
                corridor_branches = [
                    (b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10]) for b in kept_br
                ]

            if not corridor_branches:
                continue

            use_batched_bp = eff_corridor_k > 1
            best_branch_sol: Optional[Tuple[float, float, CandidateTrajectoryPair]] = None

            for _, _, _, _, ladder_slices, cams_a, cams_b, turns_cnt, _, _ in corridor_branches:
                if len(ladder_slices) != eff_corridor_k - 1:
                    continue
                if q_type == "tailgate" and turns_cnt < 1:
                    continue
                if eff_corridor_k > 1:
                    req_sum_ub = float(len(ladder_slices)) * (eff_min_vis - 0.015)
                    if (
                        sum(float(sl.sims_mat_a.max()) for sl in ladder_slices) < req_sum_ub
                        or sum(float(sl.sims_mat_b.max()) for sl in ladder_slices) < req_sum_ub
                    ):
                        continue

                ladder_bytes = sum(
                    sl.psi_temp_a.nbytes + sl.psi_temp_b.nbytes + sl.valid_4d.nbytes
                    for sl in ladder_slices
                )
                peak_ladder_bytes = max(peak_ladder_bytes, ladder_bytes)

                if use_batched_bp:
                    pending_bp_branches.append((r_loop_idx, s_a0, s_b0, cams_a, cams_b, ladder_slices))
                    continue

                tc0 = time.perf_counter()
                pred_obj = CandidateTrajectoryPair(
                    snap_seq_a=[s_a0],
                    snap_seq_b=[s_b0],
                    cam_seq_a=[c_a0],
                    cam_seq_b=[c_b0],
                    posterior_prob=0.5,
                    avg_cand_k=1.0,
                    vid_a_pred=int(s_a0),
                    vid_b_pred=int(s_b0),
                )
                sol = (0.5, 0.0, pred_obj)
                coupled_time_sec += time.perf_counter() - tc0

                path_post, tot_sc, pred_obj = sol
                if not set(pred_obj.snap_seq_a).isdisjoint(set(pred_obj.snap_seq_b)):
                    continue
                if self._is_same_vehicle_self_pair(pred_obj.snap_seq_a, pred_obj.snap_seq_b, q_type, surv_snaps, surv_feats):
                    continue

                if use_merge_roots:
                    n_cor_hops = max(0, eff_corridor_k - 1)
                    cor_logit = math.log(max(1e-6, min(0.9999, path_post)) / max(1e-6, 1.0 - min(0.9999, path_post)))
                    thr_logit_m = math.log(
                        max(1e-6, min(0.9999, cfg.posterior_threshold))
                        / max(1e-6, 1.0 - min(0.9999, cfg.posterior_threshold))
                    )
                    is_hc_c1 = self._is_high_snr_manifold
                    base_csh_c1 = 0.16 if (is_hc_c1 and eff_corridor_k <= 2) else 0.36
                    min_clg_c1 = 0.05 if (is_hc_c1 and eff_corridor_k <= 2) else 0.22
                    conv_sh_cpu = base_csh_c1 + 0.10 * float(self._eff_net_mult_null)
                    if cor_logit < min_clg_c1 or ((1.85 + n_cor_hops * cor_logit) / float(n_cor_hops + 1) - conv_sh_cpu) < thr_logit_m:
                        continue
                    v_e0 = visual_time_sec
                    tc_e = time.perf_counter()
                    entry_out = _attach_converge_entry_hop(
                        pred_obj.snap_seq_a[0],
                        pred_obj.snap_seq_b[0],
                        pred_obj.cam_seq_a[0],
                        set(pred_obj.cam_seq_a[1:]),
                    )
                    coupled_time_sec += max(0.0, (time.perf_counter() - tc_e) - (visual_time_sec - v_e0))
                    if entry_out is None:
                        continue
                    sa_e, sb_e, ca_e, cb_e, sc_e, logit_e = entry_out
                    raw_mean_l = min(logit_e + 0.25, (logit_e + n_cor_hops * cor_logit) / float(n_cor_hops + 1)) - conv_sh_cpu
                    mean_l = thr_logit_m + 0.24 * (raw_mean_l - thr_logit_m)
                    path_post = round(1.0 / (1.0 + math.exp(-mean_l)), 4)
                    tot_sc = tot_sc + sc_e
                    pred_obj = CandidateTrajectoryPair(
                        snap_seq_a=[sa_e] + pred_obj.snap_seq_a,
                        snap_seq_b=[sb_e] + pred_obj.snap_seq_b,
                        cam_seq_a=[ca_e] + pred_obj.cam_seq_a,
                        cam_seq_b=[cb_e] + pred_obj.cam_seq_b,
                        posterior_prob=path_post,
                        avg_cand_k=pred_obj.avg_cand_k,
                        vid_a_pred=int(sa_e),
                        vid_b_pred=int(sb_e),
                    )
                    sol = (path_post, tot_sc, pred_obj)
                    if path_post < cfg.posterior_threshold:
                        continue
                    if not set(pred_obj.snap_seq_a).isdisjoint(set(pred_obj.snap_seq_b)):
                        continue
                    if self._is_same_vehicle_self_pair(pred_obj.snap_seq_a, pred_obj.snap_seq_b, q_type, surv_snaps, surv_feats):
                        continue
                else:
                    if path_post < cfg.posterior_threshold:
                        continue

                if not self._passes_exact_headway_bounds(pred_obj.snap_seq_a, pred_obj.snap_seq_b, q_type, co_gap, tg_min, tg_max):
                    continue
                if not self._passes_path_visual_floor(pred_obj.snap_seq_a, pred_obj.snap_seq_b, _get_vis_sims_1d, q_type=q_type):
                    continue
                v_rv0 = visual_time_sec
                t_rv0 = time.perf_counter()
                has_sw = _has_rival_passage_switch(pred_obj.snap_seq_a, pred_obj.snap_seq_b)
                coupled_time_sec += max(0.0, (time.perf_counter() - t_rv0) - (visual_time_sec - v_rv0))
                if has_sw:
                    continue

                if best_branch_sol is None or (path_post, tot_sc) > (best_branch_sol[0], best_branch_sol[1]):
                    best_branch_sol = sol

            if best_branch_sol is not None and best_branch_sol[0] >= cfg.posterior_threshold:
                scored_candidates.append(best_branch_sol)

        if pending_bp_branches:
            t_bp_b0 = time.perf_counter()
            batched_sols = self._solve_coupled_ladder_bp_batched(
                pending_bp_branches, q_type, co_gap, tg_min, tg_max
            )
            coupled_time_sec += time.perf_counter() - t_bp_b0

            best_by_root: Dict[int, Tuple[float, float, CandidateTrajectoryPair]] = {}
            for (r_idx_b, _, _, _, _, _), sol in zip(pending_bp_branches, batched_sols):
                if sol is None:
                    continue
                path_post, tot_sc, pred_obj = sol
                if not set(pred_obj.snap_seq_a).isdisjoint(set(pred_obj.snap_seq_b)):
                    continue
                if self._is_same_vehicle_self_pair(pred_obj.snap_seq_a, pred_obj.snap_seq_b, q_type, surv_snaps, surv_feats):
                    continue

                if use_merge_roots:
                    n_cor_hops = max(0, eff_corridor_k - 1)
                    cor_logit = math.log(max(1e-6, min(0.9999, path_post)) / max(1e-6, 1.0 - min(0.9999, path_post)))
                    thr_logit_m = math.log(
                        max(1e-6, min(0.9999, cfg.posterior_threshold))
                        / max(1e-6, 1.0 - min(0.9999, cfg.posterior_threshold))
                    )
                    is_hc_c1 = self._is_high_snr_manifold
                    base_csh_c1 = 0.16 if (is_hc_c1 and eff_corridor_k <= 2) else 0.36
                    min_clg_c1 = 0.05 if (is_hc_c1 and eff_corridor_k <= 2) else 0.22
                    conv_sh_cpu = base_csh_c1 + 0.10 * float(self._eff_net_mult_null)
                    if cor_logit < min_clg_c1 or ((1.85 + n_cor_hops * cor_logit) / float(n_cor_hops + 1) - conv_sh_cpu) < thr_logit_m:
                        continue
                    v_e0 = visual_time_sec
                    tc_e = time.perf_counter()
                    entry_out = _attach_converge_entry_hop(
                        pred_obj.snap_seq_a[0],
                        pred_obj.snap_seq_b[0],
                        pred_obj.cam_seq_a[0],
                        set(pred_obj.cam_seq_a[1:]),
                    )
                    coupled_time_sec += max(0.0, (time.perf_counter() - tc_e) - (visual_time_sec - v_e0))
                    if entry_out is None:
                        continue
                    sa_e, sb_e, ca_e, cb_e, sc_e, logit_e = entry_out
                    raw_mean_l = min(logit_e + 0.25, (logit_e + n_cor_hops * cor_logit) / float(n_cor_hops + 1)) - conv_sh_cpu
                    mean_l = thr_logit_m + 0.24 * (raw_mean_l - thr_logit_m)
                    path_post = round(1.0 / (1.0 + math.exp(-mean_l)), 4)
                    tot_sc = tot_sc + sc_e
                    pred_obj = CandidateTrajectoryPair(
                        snap_seq_a=[sa_e] + pred_obj.snap_seq_a,
                        snap_seq_b=[sb_e] + pred_obj.snap_seq_b,
                        cam_seq_a=[ca_e] + pred_obj.cam_seq_a,
                        cam_seq_b=[cb_e] + pred_obj.cam_seq_b,
                        posterior_prob=path_post,
                        avg_cand_k=pred_obj.avg_cand_k,
                        vid_a_pred=int(sa_e),
                        vid_b_pred=int(sb_e),
                    )
                    sol = (path_post, tot_sc, pred_obj)
                    if path_post < cfg.posterior_threshold:
                        continue
                    if not set(pred_obj.snap_seq_a).isdisjoint(set(pred_obj.snap_seq_b)):
                        continue
                    if self._is_same_vehicle_self_pair(pred_obj.snap_seq_a, pred_obj.snap_seq_b, q_type, surv_snaps, surv_feats):
                        continue
                else:
                    if path_post < cfg.posterior_threshold:
                        continue

                if not self._passes_exact_headway_bounds(pred_obj.snap_seq_a, pred_obj.snap_seq_b, q_type, co_gap, tg_min, tg_max):
                    continue
                if not self._passes_path_visual_floor(pred_obj.snap_seq_a, pred_obj.snap_seq_b, _get_vis_sims_1d, q_type=q_type):
                    continue
                v_rv0 = visual_time_sec
                t_rv0 = time.perf_counter()
                has_sw = _has_rival_passage_switch(pred_obj.snap_seq_a, pred_obj.snap_seq_b)
                coupled_time_sec += max(0.0, (time.perf_counter() - t_rv0) - (visual_time_sec - v_rv0))
                if has_sw:
                    continue

                prev_best = best_by_root.get(r_idx_b)
                if prev_best is None or (path_post, tot_sc) > (prev_best[0], prev_best[1]):
                    best_by_root[r_idx_b] = sol

            for sol_best in best_by_root.values():
                scored_candidates.append(sol_best)

        tnms0 = time.perf_counter()
        vnms0 = visual_time_sec
        predictions = self._apply_pair_nms(
            scored_candidates,
            q_type,
            surv_snaps,
            surv_feats,
            loc_of_snap=loc_of_snap,
            co_gap=co_gap,
            tg_min=tg_min,
            tg_max=tg_max,
        )
        coupled_time_sec += max(0.0, (time.perf_counter() - tnms0) - (visual_time_sec - vnms0))

        if tm_was_running:
            _, tm_peak = tracemalloc.get_traced_memory()
            tm_delta_bytes = max(0, int(tm_peak - tm_base))
        else:
            tm_delta_bytes = 0

        pruning_ms = round(float(pushdown_res.total_pushdown_time_ms) + extra_cal_ms, 3)
        vis_ms = round(visual_time_sec * 1000.0, 3)
        coup_ms = round(coupled_time_sec * 1000.0, 3)
        tot_ms = round(pruning_ms + vis_ms + coup_ms, 3)
        avg_k = round(float(np.mean(allocated_k_list)) if allocated_k_list else float(cfg.k_min), 2)

        meta = table.metadata if table.metadata is not None else {}
        ms_per_crop = (
            float(cfg.reid_gpu_ms_per_crop)
            if cfg.reid_gpu_ms_per_crop is not None
            else float(meta.get("reid_gpu_ms_per_crop", 0.3608))
        )
        n_extracted = int(np.count_nonzero(extracted_loc_mask))
        reid_ms = round(float(n_extracted) * ms_per_crop, 3)
        e2e_unmat_ms = round(tot_ms + reid_ms, 3)
        meta_col_bytes = int(table.num_snapshots) * (4 + 4 + 8)
        extracted_feat_bytes = n_extracted * int(table.feat_dim) * 4
        analytic_mem_bytes = (
            meta_col_bytes
            + int(pushdown_res.working_bytes)
            + extracted_feat_bytes
            + int(surv_snaps.nbytes)
            + (int(sim_mat.nbytes) if use_dense_sim else int(flat_keys.nbytes + flat_sims.nbytes) + len(overflow_sims) * 24)
            + peak_ladder_bytes
        )
        total_mem_bytes = max(analytic_mem_bytes, meta_col_bytes + tm_delta_bytes)
        peak_mem_mb = round(total_mem_bytes / (1024.0 * 1024.0), 3)

        join_res = JoinExecutionResult(
            query_type=q_type,
            predictions=predictions,
            pruning_time_ms=pruning_ms,
            visual_matching_time_ms=vis_ms,
            coupled_inference_time_ms=coup_ms,
            total_latency_ms=tot_ms,
            visual_inner_products=visual_ip_count,
            avg_cand_k=avg_k,
            pushdown_telemetry=pushdown_res.to_telemetry(),
            method_name="Unison",
            reid_extraction_time_ms=reid_ms,
            end_to_end_unmat_ms=e2e_unmat_ms,
            extracted_crops_count=n_extracted,
            peak_working_mem_mb=peak_mem_mb,
        )
        join_res._extracted_snap_ids = surv_snaps[extracted_loc_mask]  # type: ignore[attr-defined]
        return join_res

    def _solve_coupled_ladder_bp_batched(
        self,
        branches: List[Tuple[int, int, int, List[int], List[int], List[_HopLadderSlice]]],
        q_type: str,
        co_gap: float,
        tg_min: float,
        tg_max: float,
    ) -> List[Optional[Tuple[float, float, CandidateTrajectoryPair]]]:
        """Vectorized batched non-reverse cavity belief propagation across surviving ladder branches."""
        n_total = len(branches)
        if n_total == 0:
            return []
        table = self.table
        cfg = self.config
        ts_table = table.timestamps
        tau_v = self._eff_tau_vis
        c_scale = self._eff_coup_scale
        s_null = self._eff_s_null
        n_bp_b = int(cfg.num_bp_iters)
        it_sc_b_top, bwd_w_b_top = self._bp_sweep_weights(n_bp_b)
        has_active_cp_b = bool(cfg.enable_coupling_potential and n_bp_b > 0)
        is_hc_b = self._is_high_snr_manifold
        coup_null = (0.48 * it_sc_b_top * c_scale * cfg.beta_cons) if has_active_cp_b else 0.0
        anc_sc_thr_b = tau_v * self._eff_min_vis_sim - 0.55
        null_log = 2.0 * tau_v * s_null + coup_null + 0.14 + float(self._eff_net_mult_null)
        gamma_cal = 0.115

        def _lse_last_centered(mat: np.ndarray) -> np.ndarray:
            mx = mat.max(axis=-1)
            safe_mx = np.where(mx <= -1e8, 0.0, mx)
            ex = np.where(mat <= -1e8, 0.0, np.exp(mat - safe_mx[..., None]))
            s = ex.sum(axis=-1)
            raw = np.where((mx <= -1e8) | (s <= 0.0), -1e9, safe_mx + np.log(s + 1e-12))
            rmx = raw.max(axis=-1, keepdims=True)
            return np.where(rmx <= -1e7, 0.0, np.where(raw > -1e7, raw - rmx, -25.0))

        out_all: List[Optional[Tuple[float, float, CandidateTrajectoryPair]]] = [None] * n_total
        batch_chunk = 512

        for b0 in range(0, n_total, batch_chunk):
            b1 = min(n_total, b0 + batch_chunk)
            sub_br = branches[b0:b1]
            B = len(sub_br)
            S = len(sub_br[0][5])
            k_max = max(
                1,
                max(max(len(sl.cands_a), len(sl.cands_b)) for _, _, _, _, _, sls in sub_br for sl in sls),
            )

            cands_a = np.full((B, S + 1, k_max), -1, dtype=np.int32)
            cands_b = np.full((B, S + 1, k_max), -2, dtype=np.int32)
            phi_a = np.full((B, S + 1, k_max), -1e9, dtype=np.float64)
            phi_b = np.full((B, S + 1, k_max), -1e9, dtype=np.float64)
            ts_a = np.zeros((B, S + 1, k_max), dtype=np.float64)
            ts_b = np.zeros((B, S + 1, k_max), dtype=np.float64)
            psi_ta = np.full((B, S, k_max, k_max), -1e9, dtype=np.float64)
            psi_tb = np.full((B, S, k_max, k_max), -1e9, dtype=np.float64)
            sims_ma = np.zeros((B, S, k_max, k_max), dtype=np.float64)
            sims_mb = np.zeros((B, S, k_max, k_max), dtype=np.float64)
            valid_4d = np.zeros((B, S, k_max, k_max, k_max, k_max), dtype=bool)
            feas_2d = np.zeros((B, S, k_max, k_max), dtype=bool)

            loc_s = np.ones((B, S), dtype=np.float64)
            is_turn = np.zeros((B, S), dtype=bool)
            is_conv_m = np.zeros((B, S), dtype=bool)
            mu_a_arr = np.zeros((B, S), dtype=np.float64)
            mu_b_arr = np.zeros((B, S), dtype=np.float64)
            multi_a = np.zeros((B, S + 1), dtype=bool)
            multi_b = np.zeros((B, S + 1), dtype=bool)
            avg_ks = np.zeros(B, dtype=np.float64)

            for bi, (_, sa0, sb0, _, _, sls) in enumerate(sub_br):
                cands_a[bi, 0, 0] = sa0
                cands_b[bi, 0, 0] = sb0
                phi_a[bi, 0, 0] = 0.0
                phi_b[bi, 0, 0] = 0.0
                ts_a[bi, 0, 0] = float(ts_table[sa0])
                ts_b[bi, 0, 0] = float(ts_table[sb0])
                ka_prev_b = 1
                kb_prev_b = 1
                k_sum_b = 0.0
                for hi, sl in enumerate(sls):
                    ka = len(sl.cands_a)
                    kb = len(sl.cands_b)
                    cands_a[bi, hi + 1, :ka] = sl.cands_a
                    cands_b[bi, hi + 1, :kb] = sl.cands_b
                    phi_a[bi, hi + 1, :ka] = sl.phi_unary_a
                    phi_b[bi, hi + 1, :kb] = sl.phi_unary_b
                    ts_a[bi, hi + 1, :ka] = ts_table[sl.cands_a]
                    ts_b[bi, hi + 1, :kb] = ts_table[sl.cands_b]
                    psi_ta[bi, hi, :ka_prev_b, :ka] = sl.psi_temp_a
                    psi_tb[bi, hi, :kb_prev_b, :kb] = sl.psi_temp_b
                    sims_ma[bi, hi, :ka_prev_b, :ka] = sl.sims_mat_a
                    sims_mb[bi, hi, :kb_prev_b, :kb] = sl.sims_mat_b
                    valid_4d[bi, hi, :ka_prev_b, :kb_prev_b, :ka, :kb] = sl.valid_4d
                    feas_2d[bi, hi, :ka, :kb] = np.any(sl.valid_4d, axis=(0, 1))
                    loc_s[bi, hi] = sl.loc_sig
                    is_turn[bi, hi] = sl.is_turn
                    is_conv_m[bi, hi] = sl.is_converge_merge
                    mu_a_arr[bi, hi] = sl.mu_a
                    mu_b_arr[bi, hi] = sl.mu_b
                    multi_a[bi, hi + 1] = ka > 1
                    multi_b[bi, hi + 1] = kb > 1
                    k_sum_b += float(sl.k_allocated)
                    ka_prev_b, kb_prev_b = ka, kb
                avg_ks[bi] = round(k_sum_b / max(1, S), 2)

            multi_ab = multi_a | multi_b
            dt_mat_all = ts_b[:, 1:, None, :] - ts_a[:, 1:, :, None]

            def _batch_psi_2d(si: int, dt_ref_vec: np.ndarray, mask_bkk: np.ndarray) -> np.ndarray:
                dt_v = dt_mat_all[:, si]
                distinct = cands_a[:, si + 1, :, None] != cands_b[:, si + 1, None, :]
                feas = distinct & mask_bkk
                if q_type == "tailgate":
                    if cfg.allow_signal_split:
                        pred_ok = ((dt_v >= tg_min - 0.1) & (dt_v <= tg_max + 0.3)) | (
                            (dt_v >= tg_min + cfg.red_phase_sec - 4.0) & (dt_v <= tg_max + cfg.red_phase_sec + 4.0)
                        )
                    else:
                        pred_ok = (dt_v >= tg_min - 0.1) & (dt_v <= tg_max + 0.3)
                else:
                    if cfg.allow_signal_split:
                        pred_ok = (np.abs(dt_v) <= co_gap + 0.2) | (
                            (np.abs(dt_v) >= max(co_gap + 0.2, cfg.red_phase_sec - co_gap - 3.5))
                            & (np.abs(dt_v) <= co_gap + cfg.red_phase_sec + 4.0)
                        )
                    else:
                        pred_ok = np.abs(dt_v) <= co_gap + 0.2
                feas &= pred_ok
                if not cfg.enable_coupling_potential:
                    return np.where(feas, 0.0, -1e9)
                raw_diff = np.abs(dt_v - dt_ref_vec[:, None, None])
                diff_err = np.minimum(raw_diff, np.abs(raw_diff - cfg.red_phase_sec)) if cfg.allow_signal_split else raw_diff
                turn_m = np.where(is_turn[:, si] > 0, 1.20, 1.0)
                eff_loc = (np.clip(loc_s[:, si], 0.95, 4.20) * turn_m)[:, None, None]
                out_pen = abs(cfg.beta_cons_out)
                gauss_b = np.exp(-0.50 * (diff_err / eff_loc) ** 2)
                psi = (cfg.beta_cons + out_pen) * gauss_b - out_pen
                psi = np.where(is_conv_m[:, si][:, None, None], 0.0, c_scale * psi)
                return np.where(feas, psi, -1e9)

            m_fwd_a = np.zeros((B, S + 1, k_max), dtype=np.float64)
            m_fwd_b = np.zeros((B, S + 1, k_max), dtype=np.float64)
            m_bwd_a = np.zeros((B, S + 1, k_max), dtype=np.float64)
            m_bwd_b = np.zeros((B, S + 1, k_max), dtype=np.float64)
            m_b2a = np.zeros((B, S + 1, k_max), dtype=np.float64)
            m_a2b = np.zeros((B, S + 1, k_max), dtype=np.float64)

            n_iters = max(0, int(cfg.num_bp_iters)) if bool(multi_ab[:, 1:].any()) else 0
            dt_ref_0 = np.where(
                is_conv_m[:, 0],
                (ts_b[:, 0, 0] + mu_b_arr[:, 0]) - (ts_a[:, 0, 0] + mu_a_arr[:, 0]),
                ts_b[:, 0, 0] - ts_a[:, 0, 0],
            )
            psi_h1 = _batch_psi_2d(0, dt_ref_0, feas_2d[:, 0]) if (cfg.enable_coupling_potential and n_iters > 0) else None

            for t_step in range(1, n_iters + 1):
                if cfg.bp_damping_schedule and t_step in cfg.bp_damping_schedule:
                    lam = float(np.clip(cfg.bp_damping_schedule[t_step], 0.05, 0.98))
                else:
                    lam = float(np.clip(cfg.bp_damping, 0.05, 0.98))

                for h in range(1, S + 1):
                    ma = multi_a[:, h]
                    if ma.any():
                        cav_pa = phi_a[ma, h - 1] + m_fwd_a[ma, h - 1] + m_b2a[ma, h - 1]
                        raw_fa = _lse_last_centered(np.swapaxes(cav_pa[:, :, None] + psi_ta[ma, h - 1], 1, 2))
                        m_fwd_a[ma, h] = raw_fa if (h == 1 and t_step == 1) else ((1.0 - lam) * m_fwd_a[ma, h] + lam * raw_fa)
                    mb = multi_b[:, h]
                    if mb.any():
                        cav_pb = phi_b[mb, h - 1] + m_fwd_b[mb, h - 1] + m_a2b[mb, h - 1]
                        raw_fb = _lse_last_centered(np.swapaxes(cav_pb[:, :, None] + psi_tb[mb, h - 1], 1, 2))
                        m_fwd_b[mb, h] = raw_fb if (h == 1 and t_step == 1) else ((1.0 - lam) * m_fwd_b[mb, h] + lam * raw_fb)

                if cfg.enable_coupling_potential:
                    dt_ref_cur = dt_ref_0.copy()
                    for h in range(1, S + 1):
                        mab = multi_ab[:, h]
                        if mab.any():
                            lpsi = psi_h1 if (h == 1 and psi_h1 is not None) else _batch_psi_2d(h - 1, dt_ref_cur, feas_2d[:, h - 1])
                            st_sc_a = phi_a[:, h] + psi_ta[:, h - 1].max(axis=1)
                            st_sc_b = phi_b[:, h] + psi_tb[:, h - 1].max(axis=1)
                            wa_b = 1.0 / (1.0 + np.exp(-np.clip(0.85 * (st_sc_a - anc_sc_thr_b), -30.0, 30.0)))
                            wb_b = 1.0 / (1.0 + np.exp(-np.clip(0.85 * (st_sc_b - anc_sc_thr_b), -30.0, 30.0)))
                            mb = multi_b[:, h]
                            if mb.any():
                                lpsi_a2b = np.where(lpsi[mb] > -1e8, wa_b[mb, :, None] * np.maximum(0.0, lpsi[mb]) + np.minimum(0.0, lpsi[mb]), -1e9)
                                cav_ca = phi_a[mb, h] + m_fwd_a[mb, h] + 0.55 * m_bwd_a[mb, h]
                                raw_a2b = _lse_last_centered(np.swapaxes(cav_ca[:, :, None] + lpsi_a2b, 1, 2))
                                m_a2b[mb, h] = (1.0 - lam) * m_a2b[mb, h] + lam * raw_a2b
                            ma = multi_a[:, h]
                            if ma.any():
                                lpsi_b2a = np.where(lpsi[ma] > -1e8, wb_b[ma, None, :] * np.maximum(0.0, lpsi[ma]) + np.minimum(0.0, lpsi[ma]), -1e9)
                                cav_cb = phi_b[ma, h] + m_fwd_b[ma, h] + 0.55 * m_bwd_b[ma, h]
                                raw_b2a = _lse_last_centered(cav_cb[:, None, :] + lpsi_b2a)
                                m_b2a[ma, h] = (1.0 - lam) * m_b2a[ma, h] + lam * raw_b2a

                            gp_b = np.maximum(wa_b[mab, :, None], wb_b[mab, None, :]) * np.clip(
                                (wa_b[mab, :, None] + wb_b[mab, None, :] - 0.25) / 0.70, 0.0, 1.0
                            )
                            lpsi_pr_b = np.where(lpsi[mab] > -1e8, gp_b * np.maximum(0.0, lpsi[mab]) + np.minimum(0.0, lpsi[mab]), -1e9)
                            fj = np.where(
                                lpsi_pr_b > -1e8,
                                (phi_a[mab, h] + m_fwd_a[mab, h])[:, :, None]
                                + (phi_b[mab, h] + m_fwd_b[mab, h])[:, None, :]
                                + lpsi_pr_b,
                                -1e9,
                            )
                            fj_flat = fj.reshape(fj.shape[0], k_max * k_max)
                            f_mx = fj_flat.max(axis=1, keepdims=True)
                            f_ex = np.where(fj_flat <= -1e8, 0.0, np.exp(fj_flat - np.where(f_mx <= -1e8, 0.0, f_mx)))
                            f_sum = f_ex.sum(axis=1, keepdims=True)
                            probs = np.where(f_sum > 0.0, f_ex / np.maximum(f_sum, 1e-12), 1.0 / (k_max * k_max))
                            dt_exp = np.sum(probs * dt_mat_all[mab, h - 1].reshape(-1, k_max * k_max), axis=1)
                            dt_ref_cur = np.where(mab, 0.0, ts_b[:, h, 0] - ts_a[:, h, 0])
                            dt_ref_cur[mab] = dt_exp
                        else:
                            dt_ref_cur = ts_b[:, h, 0] - ts_a[:, h, 0]

                for h in range(S - 1, 0, -1):
                    ma = multi_a[:, h]
                    if ma.any():
                        cav_na = phi_a[ma, h + 1] + m_bwd_a[ma, h + 1] + m_b2a[ma, h + 1]
                        raw_ba = _lse_last_centered(psi_ta[ma, h] + cav_na[:, None, :])
                        m_bwd_a[ma, h] = (1.0 - lam) * m_bwd_a[ma, h] + lam * raw_ba
                    mb = multi_b[:, h]
                    if mb.any():
                        cav_nb = phi_b[mb, h + 1] + m_bwd_b[mb, h + 1] + m_a2b[mb, h + 1]
                        raw_bb = _lse_last_centered(psi_tb[mb, h] + cav_nb[:, None, :])
                        m_bwd_b[mb, h] = (1.0 - lam) * m_bwd_b[mb, h] + lam * raw_bb

            b_idx = np.arange(B, dtype=np.int64)
            cur_ia = np.zeros(B, dtype=np.int64)
            cur_ib = np.zeros(B, dtype=np.int64)
            valid_br = np.ones(B, dtype=bool)
            tot_scores = np.zeros(B, dtype=np.float64)
            sum_logits = np.zeros(B, dtype=np.float64)
            sp_cnt_b = np.zeros(B, dtype=np.int32)
            any_sp_b = np.zeros(B, dtype=bool)
            resc_cnt_b = np.zeros(B, dtype=np.int32)
            sel_snaps_a = np.empty((B, S + 1), dtype=np.int32)
            sel_snaps_b = np.empty((B, S + 1), dtype=np.int32)
            sel_snaps_a[:, 0] = cands_a[:, 0, 0]
            sel_snaps_b[:, 0] = cands_b[:, 0, 0]
            if cfg.allow_signal_split:
                dt0_sp_b = np.abs(ts_b[:, 0, 0] - ts_a[:, 0, 0])
                any_sp_b |= dt0_sp_b > float(co_gap + 0.5)
            eff_min_v_b = float(self._eff_min_vis_sim)
            anc_fl_b_top = float(self._eff_anchor_clear_floor)
            sync_resc_fl_b = (0.30 if is_hc_b else 0.24) * c_scale * float(cfg.beta_cons)

            for h in range(1, S + 1):
                si = h - 1
                dt_prev_ex = np.where(
                    is_conv_m[:, si],
                    (ts_b[b_idx, h - 1, cur_ib] + mu_b_arr[:, si]) - (ts_a[b_idx, h - 1, cur_ia] + mu_a_arr[:, si]),
                    ts_b[b_idx, h - 1, cur_ib] - ts_a[b_idx, h - 1, cur_ia],
                )
                step_m = valid_4d[b_idx, si, cur_ia, cur_ib]
                lpsi_st = _batch_psi_2d(si, dt_prev_ex, step_m)
                bwd_w_b = bwd_w_b_top
                it_sc_b = it_sc_b_top
                st_da_b = phi_a[:, h] + psi_ta[b_idx, si, cur_ia]
                st_db_b = phi_b[:, h] + psi_tb[b_idx, si, cur_ib]
                wa_db = 1.0 / (1.0 + np.exp(-np.clip(0.85 * (st_da_b - anc_sc_thr_b), -30.0, 30.0)))
                wb_db = 1.0 / (1.0 + np.exp(-np.clip(0.85 * (st_db_b - anc_sc_thr_b), -30.0, 30.0)))
                gp_db = np.maximum(wa_db[:, :, None], wb_db[:, None, :]) * np.clip((wa_db[:, :, None] + wb_db[:, None, :] - 0.25) / 0.70, 0.0, 1.0)
                lpsi_gated_b = np.where(
                    lpsi_st > -1e8,
                    it_sc_b * gp_db * np.maximum(0.0, lpsi_st) + np.minimum(0.0, lpsi_st),
                    -1e9,
                )
                cav_a = st_da_b + bwd_w_b * m_bwd_a[:, h]
                cav_b = st_db_b + bwd_w_b * m_bwd_b[:, h]
                eff_p = lpsi_gated_b if int(cfg.num_bp_iters) > 0 else np.where(lpsi_st > -1e8, 0.0, -1e9)
                if k_max > 1:
                    ua0_b = np.argmax(st_da_b, axis=1)
                    ub0_b = np.argmax(st_db_b, axis=1)
                    ia_grid_b = np.arange(k_max, dtype=np.int64)[None, :, None]
                    ib_grid_b = np.arange(k_max, dtype=np.int64)[None, None, :]
                    is_ua0_b = ia_grid_b == ua0_b[:, None, None]
                    is_ub0_b = ib_grid_b == ub0_b[:, None, None]
                    ca_top_b = cands_a[b_idx, h, ua0_b]
                    cb_top_b = cands_b[b_idx, h, ub0_b]
                    hz_arr_b = getattr(self, "_active_hz_by_snap", table.hubness_scores)
                    if cfg.enable_hub_defense:
                        hub_a0_b = (ca_top_b >= 0) & (hz_arr_b[np.maximum(0, ca_top_b)] >= float(cfg.hub_z_threshold))
                        hub_b0_b = (cb_top_b >= 0) & (hz_arr_b[np.maximum(0, cb_top_b)] >= float(cfg.hub_z_threshold))
                    else:
                        hub_a0_b = np.zeros(B, dtype=bool)
                        hub_b0_b = np.zeros(B, dtype=bool)
                    same_00_b = (ca_top_b >= 0) & (ca_top_b == cb_top_b)
                    same_a0_b = (ca_top_b[:, None, None] >= 0) & (ca_top_b[:, None, None] == cands_b[:, h, None, :])
                    same_b0_a = (cb_top_b[:, None, None] >= 0) & (cb_top_b[:, None, None] == cands_a[:, h, :, None])
                    gain_a_b = bwd_w_b * (m_bwd_a[:, h, :] - m_bwd_a[b_idx, h, ua0_b][:, None])[:, :, None] + eff_p
                    gain_b_b = bwd_w_b * (m_bwd_b[:, h, :] - m_bwd_b[b_idx, h, ub0_b][:, None])[:, None, :] + eff_p
                    sim_cur_a_b = sims_ma[b_idx, si, cur_ia]
                    sim_cur_b_b = sims_mb[b_idx, si, cur_ib]
                    anc_req_b = (anc_fl_b_top - 0.04) if is_hc_b else anc_fl_b_top
                    gn_req_b = 0.42 if is_hc_b else 0.52
                    mg_req_b = -0.08 if is_hc_b else -0.04
                    part_anc_b_b = (sim_cur_b_b >= anc_req_b)[:, None, :]
                    part_anc_a_b = (sim_cur_a_b >= anc_req_b)[:, :, None]
                    one_anc_b = is_ua0_b | is_ub0_b | (hub_a0_b & hub_b0_b)[:, None, None]
                    ok_a_b = (
                        is_ua0_b
                        | hub_a0_b[:, None, None]
                        | same_a0_b
                        | (part_anc_b_b & (gain_a_b > gn_req_b) & ((st_da_b[:, :, None] + gain_a_b) >= (st_da_b[b_idx, ua0_b][:, None, None] + mg_req_b)))
                    ) & one_anc_b
                    ok_b_b = (
                        is_ub0_b
                        | hub_b0_b[:, None, None]
                        | same_b0_a
                        | (part_anc_a_b & (gain_b_b > gn_req_b) & ((st_db_b[:, None, :] + gain_b_b) >= (st_db_b[b_idx, ub0_b][:, None, None] + mg_req_b)))
                    )
                else:
                    ua0_b = np.zeros(B, dtype=np.int64)
                    ub0_b = np.zeros(B, dtype=np.int64)
                    hub_a0_b = np.zeros(B, dtype=bool)
                    hub_b0_b = np.zeros(B, dtype=bool)
                    same_00_b = np.zeros(B, dtype=bool)
                    ok_a_b = True
                    ok_b_b = True
                jh = np.where(
                    (lpsi_st > -1e8) & (cav_a[:, :, None] > -1e8) & (cav_b[:, None, :] > -1e8) & ok_a_b & ok_b_b,
                    cav_a[:, :, None] + cav_b[:, None, :] + eff_p,
                    -1e9,
                )
                best_fl = np.argmax(jh.reshape(B, k_max * k_max), axis=1)
                ia_st, ib_st = np.divmod(best_fl, k_max)
                sc_h = jh[b_idx, ia_st, ib_st]
                valid_br &= sc_h > -1e5

                sv_a = sims_ma[b_idx, si, cur_ia, ia_st]
                sv_b = sims_mb[b_idx, si, cur_ib, ib_st]
                eff_p_sel = eff_p[b_idx, ia_st, ib_st]
                if has_active_cp_b and (not is_hc_b) and (not cfg.allow_signal_split):
                    resc_ok_ab = (
                        ((sv_a >= eff_min_v_b) | ((eff_p_sel >= sync_resc_fl_b) & (sv_b >= anc_fl_b_top + 0.02)))
                        & ((sv_b >= eff_min_v_b) | ((eff_p_sel >= sync_resc_fl_b) & (sv_a >= anc_fl_b_top + 0.02)))
                    )
                    valid_br &= resc_ok_ab
                if (k_max > 1) and (not is_hc_b):
                    is_nh_r = (
                        ((ia_st != ua0_b) & (sv_a < eff_min_v_b) & (~hub_a0_b) & (~same_00_b))
                        | ((ib_st != ub0_b) & (sv_b < eff_min_v_b) & (~hub_b0_b) & (~same_00_b))
                    )
                    resc_cnt_b = resc_cnt_b + is_nh_r.astype(np.int32)
                    valid_br &= resc_cnt_b <= 1
                    resc_null_b = np.where(is_nh_r, 0.14, 0.0)
                else:
                    resc_null_b = 0.0

                if cfg.allow_signal_split:
                    dt_prev_raw_b = ts_b[b_idx, h - 1, cur_ib] - ts_a[b_idx, h - 1, cur_ia]
                    dt_sel_h_b = np.abs(ts_b[b_idx, h, ib_st] - ts_a[b_idx, h, ia_st])
                    is_sp_jump_b = np.abs(dt_sel_h_b - np.abs(dt_prev_raw_b)) > float(co_gap + 4.0)
                    sp_cnt_b = sp_cnt_b + is_sp_jump_b.astype(np.int32)
                    in_sp_mode_b = dt_sel_h_b > float(co_gap + 0.5)
                    any_sp_b |= in_sp_mode_b
                    valid_br &= (sp_cnt_b <= 1) & (
                        (~is_sp_jump_b) | ((sv_a >= eff_min_v_b) & (sv_b >= eff_min_v_b))
                    )
                    sp_null_add_b = np.where(in_sp_mode_b, 0.38, 0.0)
                else:
                    sp_null_add_b = 0.0

                step_base = tau_v * (sv_a + sv_b)
                bwd_sh = np.maximum(0.0, sc_h - (step_base + c_scale * cfg.beta_cons + 0.90))
                adj_top = sc_h - 0.72 * bwd_sh
                l0 = gamma_cal * adj_top
                l1 = gamma_cal * (null_log + sp_null_add_b + resc_null_b)
                p_h = np.clip(1.0 / (1.0 + np.exp(-np.clip(l0 - l1, -40.0, 40.0))), 1e-4, 0.998)
                sum_logits += np.log(p_h / np.maximum(1e-6, 1.0 - p_h))

                tot_scores += (
                    phi_a[b_idx, h, ia_st]
                    + phi_b[b_idx, h, ib_st]
                    + psi_ta[b_idx, si, cur_ia, ia_st]
                    + psi_tb[b_idx, si, cur_ib, ib_st]
                    + eff_p[b_idx, ia_st, ib_st]
                )
                sel_snaps_a[:, h] = cands_a[b_idx, h, ia_st]
                sel_snaps_b[:, h] = cands_b[b_idx, h, ib_st]
                cur_ia, cur_ib = ia_st, ib_st

            mean_logits = sum_logits / max(1, S)
            if cfg.allow_signal_split:
                mean_logits = np.where(any_sp_b, mean_logits - 0.05, mean_logits)
            path_posts = 1.0 / (1.0 + np.exp(-mean_logits))
            for bi in np.flatnonzero(valid_br).tolist():
                _, _, _, cams_a_b, cams_b_b, _ = sub_br[bi]
                sa_list = sel_snaps_a[bi].tolist()
                sb_list = sel_snaps_b[bi].tolist()
                pp_val = float(path_posts[bi])
                pred_b = CandidateTrajectoryPair(
                    snap_seq_a=sa_list,
                    snap_seq_b=sb_list,
                    cam_seq_a=cams_a_b,
                    cam_seq_b=cams_b_b,
                    posterior_prob=round(pp_val, 4),
                    avg_cand_k=float(avg_ks[bi]),
                    vid_a_pred=int(sa_list[0]),
                    vid_b_pred=int(sb_list[0]),
                )
                out_all[b0 + bi] = (pp_val, float(tot_scores[bi]), pred_b)

        return out_all

    def _passes_path_visual_floor(
        self,
        seq_a: List[int],
        seq_b: List[int],
        sim_fn_1d: Any,
        q_type: str = "convoy",
        pre_sims_a: Optional[List[float]] = None,
        pre_sims_b: Optional[List[float]] = None,
    ) -> bool:
        if len(seq_a) <= 1:
            return True
        if pre_sims_a is not None and len(pre_sims_a) == len(seq_a) - 1:
            sims_a = pre_sims_a
        else:
            sims_a = [
                float(sim_fn_1d(seq_a[h - 1], np.array([seq_a[h]], dtype=np.int32))[0])
                for h in range(1, len(seq_a))
            ]
        if pre_sims_b is not None and len(pre_sims_b) == len(seq_b) - 1:
            sims_b = pre_sims_b
        else:
            sims_b = [
                float(sim_fn_1d(seq_b[h - 1], np.array([seq_b[h]], dtype=np.int32))[0])
                for h in range(1, len(seq_b))
            ]
        min_v = self._eff_min_vis_sim
        occ_v = self._eff_occ_floor
        anc_v = self._eff_anchor_clear_floor
        mean_v = self._eff_path_mean_floor

        is_hc_vf = self._is_high_snr_manifold
        if q_type == "converge" and len(sims_a) >= 2:
            ent_min_ok = (
                min(sims_a[0], sims_b[0]) >= max(occ_v, min_v - 0.03)
                and (sims_a[0] + sims_b[0]) >= (2.0 * min_v - 0.03)
            ) or (
                is_hc_vf
                and self.config.enable_coupling_potential
                and int(self.config.num_bp_iters) > 0
                and min(sims_a[0], sims_b[0]) >= max(occ_v + 0.04, min_v - 0.06)
                and max(sims_a[0], sims_b[0]) >= anc_v + 0.14
                and (sims_a[0] + sims_b[0]) >= (2.0 * min_v + 0.02)
            )
            if not ent_min_ok:
                return False
            sub_seq_a = seq_a[1:]
            sub_seq_b = seq_b[1:]
            sub_sims_a = sims_a[1:]
            sub_sims_b = sims_b[1:]
        else:
            sub_seq_a = seq_a
            sub_seq_b = seq_b
            sub_sims_a = sims_a
            sub_sims_b = sims_b

        def _stream_passes(seq_x: List[int], sims_x: List[float], partner_sims: List[float]) -> bool:
            low_idx = [i for i, sx in enumerate(sims_x) if sx < min_v]
            if any(sx < occ_v for sx in sims_x):
                return False
            for li in low_idx:
                if partner_sims[li] < anc_v:
                    return False
            n_sx = len(sims_x)
            if len(low_idx) == 0:
                if (sum(sims_x) / float(n_sx)) < mean_v:
                    return False
                if is_hc_vf and n_sx >= 3 and len(seq_x) >= 4:
                    if sims_x[1] >= 0.70 and sims_x[2] >= 0.70 and sims_x[0] < (min_v + 0.055) and (min(sims_x[1], sims_x[2]) - sims_x[0]) >= 0.36:
                        if float(sim_fn_1d(seq_x[0], np.asarray(seq_x[2:], dtype=np.int32)).max()) < (min_v + 0.01):
                            return False
                    if sims_x[-2] >= 0.70 and sims_x[-3] >= 0.70 and sims_x[-1] < (min_v + 0.055) and (min(sims_x[-2], sims_x[-3]) - sims_x[-1]) >= 0.36:
                        if float(sim_fn_1d(seq_x[-1], np.asarray(seq_x[:-2], dtype=np.int32)).max()) < (min_v + 0.01):
                            return False
                return True
            has_coup_vf = bool(self.config.enable_coupling_potential and int(self.config.num_bp_iters) > 0)
            if not has_coup_vf:
                return False
            if len(low_idx) == 1:
                li = low_idx[0]
                clear_x = [sx for i, sx in enumerate(sims_x) if i != li]
                if not clear_x or (sum(clear_x) / float(len(clear_x))) < mean_v or (sum(sims_x) / float(n_sx)) < (min_v - 0.015):
                    return False
                if 0 < li < len(sims_x) - 1 and len(seq_x) >= 4:
                    pre_ids = np.asarray(seq_x[: li + 1], dtype=np.int32)
                    post_s = int(seq_x[-1])
                    int_req = min_v if (is_hc_vf and sims_x[0] >= (anc_v + 0.22) and sims_x[-1] >= (anc_v + 0.22)) else occ_v
                    if float(sim_fn_1d(post_s, pre_ids).max()) < int_req:
                        return False
                end_trig = min_v if is_hc_vf else (min_v - 0.04)
                if (li == 0 or li == len(sims_x) - 1) and len(seq_x) >= 3 and sims_x[li] < end_trig:
                    end_s = seq_x[0] if li == 0 else seq_x[-1]
                    others = np.asarray(seq_x[1:] if li == 0 else seq_x[:-1], dtype=np.int32)
                    end_req = (min_v - 0.025) if is_hc_vf else (occ_v if partner_sims[li] >= (anc_v + 0.06) else (min_v - 0.01))
                    if float(sim_fn_1d(end_s, others).max()) < end_req:
                        return False
                return True
            if len(low_idx) == 2 and low_idx[1] == low_idx[0] + 1:
                h_occ = low_idx[0] + 1
                bridge_s = float(sim_fn_1d(seq_x[h_occ - 1], np.array([seq_x[h_occ + 1]], dtype=np.int32))[0])
                if bridge_s < (min_v if n_sx >= 4 else mean_v):
                    return False
                clear_x = [sx for i, sx in enumerate(sims_x) if i not in low_idx]
                if clear_x and (sum(clear_x) / float(len(clear_x))) < min_v:
                    return False
                return True
            if len(low_idx) == 2 and n_sx >= 4:
                clear_x = [sx for i, sx in enumerate(sims_x) if i not in low_idx]
                if not clear_x or (sum(clear_x) / float(len(clear_x))) < mean_v or (sum(sims_x) / float(n_sx)) < (min_v - 0.03):
                    return False
                return True
            return False

        if any((sa_h + sb_h) < self._eff_hop_pair_sum_floor for sa_h, sb_h in zip(sub_sims_a, sub_sims_b)):
            return False
        if 0.5 * ((sum(sub_sims_a) / float(len(sub_sims_a))) + (sum(sub_sims_b) / float(len(sub_sims_b)))) < self._eff_pair_path_mean_floor:
            return False
        return _stream_passes(sub_seq_a, sub_sims_a, sub_sims_b) and _stream_passes(sub_seq_b, sub_sims_b, sub_sims_a)

    def _is_same_vehicle_self_pair(
        self,
        seq_a: List[int],
        seq_b: List[int],
        q_type: str,
        surv_snaps: np.ndarray,
        surv_feats: np.ndarray,
    ) -> bool:
        start_h = 1 if q_type == "converge" else 0
        if len(seq_a) - start_h < 2:
            return False

        loc_a = np.searchsorted(surv_snaps, np.asarray(seq_a, dtype=np.int32))
        loc_b = np.searchsorted(surv_snaps, np.asarray(seq_b, dtype=np.int32))
        fa = surv_feats[loc_a]
        fb = surv_feats[loc_b]

        dts = np.abs(self.table.timestamps[seq_b[start_h:]] - self.table.timestamps[seq_a[start_h:]])
        if float(np.mean(dts)) > 3.8:
            return False

        same_cam_cross = np.sum(fa[start_h:] * fb[start_h:], axis=1)
        if float(np.mean(same_cam_cross)) < 0.88:
            return False

        self_step = 0.5 * (
            np.sum(fa[start_h:-1] * fa[start_h + 1 :], axis=1)
            + np.sum(fb[start_h:-1] * fb[start_h + 1 :], axis=1)
        )
        swap_step = 0.5 * (
            np.sum(fa[start_h:-1] * fb[start_h + 1 :], axis=1)
            + np.sum(fb[start_h:-1] * fa[start_h + 1 :], axis=1)
        )
        return float(np.mean(swap_step)) >= float(np.mean(self_step)) - 0.04

    def _passes_exact_headway_bounds(
        self,
        seq_a: Sequence[int],
        seq_b: Sequence[int],
        q_type: str,
        co_gap: float,
        tg_min: float,
        tg_max: float,
    ) -> bool:
        if len(seq_a) != len(seq_b) or not seq_a:
            return False
        ts = self.table.timestamps
        cams = self.table.camera_ids
        allow_sp = bool(self.config.allow_signal_split)
        red_s = float(self.config.red_phase_sec)
        if q_type == "converge" and int(cams[int(seq_a[0])]) == int(cams[int(seq_b[0])]):
            return False
        start_h = 1 if q_type == "converge" else 0
        for h in range(start_h, len(seq_a)):
            sa, sb = int(seq_a[h]), int(seq_b[h])
            if sa == sb or int(cams[sa]) != int(cams[sb]):
                return False
            dt = float(ts[sb]) - float(ts[sa])
            if q_type == "tailgate":
                in_prim = tg_min <= dt <= tg_max
                in_sp = allow_sp and ((tg_min + red_s - 4.0) <= dt <= (tg_max + red_s + 4.0))
                if not (in_prim or in_sp):
                    return False
            else:
                adt = abs(dt)
                in_prim = 0.0 < adt <= co_gap
                in_sp = allow_sp and (max(co_gap + 0.2, red_s - co_gap - 6.5) <= adt <= (co_gap + red_s + 6.5))
                if not (in_prim or in_sp):
                    return False
        return True

    def _apply_pair_nms(
        self,
        scored_candidates: List[Tuple[float, float, CandidateTrajectoryPair]],
        q_type: str,
        surv_snaps: np.ndarray,
        surv_feats: np.ndarray,
        loc_of_snap: Optional[np.ndarray] = None,
        co_gap: Optional[float] = None,
        tg_min: Optional[float] = None,
        tg_max: Optional[float] = None,
    ) -> List[CandidateTrajectoryPair]:
        if not scored_candidates:
            return []

        meta = self.table.metadata or {}
        eff_co_gap = float(co_gap if co_gap is not None else meta.get("max_co_gap_sec", 10.0))
        eff_tg_min = float(tg_min if tg_min is not None else meta.get("min_tailgate_gap_sec", 0.8))
        eff_tg_max = float(tg_max if tg_max is not None else meta.get("max_tailgate_gap_sec", 10.0))

        scored_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        is_sym = q_type in ("convoy", "converge")
        ts_all = self.table.timestamps

        kept_preds: List[CandidateTrajectoryPair] = []
        kept_meta: List[
            Tuple[Set[int], Set[int], Dict[int, Tuple[int, float, int]], Dict[int, Tuple[int, float, int]]]
        ] = []

        def _build_cam_map(snaps: List[int], cams: List[int]) -> Dict[int, Tuple[int, float, int]]:
            mp: Dict[int, Tuple[int, float, int]] = {}
            for s, c in zip(snaps, cams):
                loc_i = int(loc_of_snap[s]) if loc_of_snap is not None else int(np.searchsorted(surv_snaps, s))
                mp[int(c)] = (int(s), float(ts_all[s]), loc_i)
            return mp

        dup_thresh = max(0.72, self._eff_dup_sim - 0.06)

        def _streams_match(
            set1: Set[int],
            map1: Dict[int, Tuple[int, float, int]],
            set2: Set[int],
            map2: Dict[int, Tuple[int, float, int]],
        ) -> bool:
            min_len = min(len(set1), len(set2))
            if min_len <= 1:
                return not set1.isdisjoint(set2)
            if len(set1 & set2) >= max(2, (min_len + 1) // 2):
                return True
            shared_c = set(map1.keys()) & set(map2.keys())
            if len(shared_c) < 2:
                return False
            dup_hits = 0
            for c in shared_c:
                s1, t1, l1 = map1[c]
                s2, t2, l2 = map2[c]
                if s1 == s2 or (abs(t1 - t2) <= 3.5 and float(np.dot(surv_feats[l1], surv_feats[l2])) >= dup_thresh):
                    dup_hits += 1
                    if dup_hits >= 2:
                        return True
            return False

        def _has_branch_conflict(
            set1: Set[int],
            map1: Dict[int, Tuple[int, float, int]],
            set2: Set[int],
            map2: Dict[int, Tuple[int, float, int]],
        ) -> bool:
            if set1.isdisjoint(set2):
                return False
            for c in set(map1.keys()) & set(map2.keys()):
                s1, t1, l1 = map1[c]
                s2, t2, l2 = map2[c]
                if s1 != s2:
                    if abs(t1 - t2) > 2.5 or float(np.dot(surv_feats[l1], surv_feats[l2])) < dup_thresh:
                        return True
            return False

        cam_to_kept: Dict[int, List[int]] = {}

        for _, _, cand in scored_candidates:
            set_a = set(cand.snap_seq_a)
            set_b = set(cand.snap_seq_b)
            if not set_a.isdisjoint(set_b):
                continue
            if not self._passes_exact_headway_bounds(cand.snap_seq_a, cand.snap_seq_b, q_type, eff_co_gap, eff_tg_min, eff_tg_max):
                continue

            map_a = _build_cam_map(cand.snap_seq_a, cand.cam_seq_a)
            map_b = _build_cam_map(cand.snap_seq_b, cand.cam_seq_b)
            cand_cams = set(map_a.keys()) | set(map_b.keys())

            cand_k_indices: Set[int] = set()
            for c_id_k in cand_cams:
                lst_k = cam_to_kept.get(c_id_k)
                if lst_k:
                    cand_k_indices.update(lst_k)

            suppressed = False
            for k_idx in cand_k_indices:
                k_set_a, k_set_b, k_map_a, k_map_b = kept_meta[k_idx]
                if _streams_match(set_a, map_a, k_set_a, k_map_a) and _streams_match(set_b, map_b, k_set_b, k_map_b):
                    suppressed = True
                    break
                if is_sym and _streams_match(set_a, map_a, k_set_b, k_map_b) and _streams_match(set_b, map_b, k_set_a, k_map_a):
                    suppressed = True
                    break
                if (
                    _has_branch_conflict(set_a, map_a, k_set_a, k_map_a)
                    or _has_branch_conflict(set_b, map_b, k_set_b, k_map_b)
                    or _has_branch_conflict(set_a, map_a, k_set_b, k_map_b)
                    or _has_branch_conflict(set_b, map_b, k_set_a, k_map_a)
                ):
                    suppressed = True
                    break

            if not suppressed:
                new_k_idx = len(kept_meta)
                kept_preds.append(cand)
                kept_meta.append((set_a, set_b, map_a, map_b))
                for c_id_k in cand_cams:
                    cam_to_kept.setdefault(c_id_k, []).append(new_k_idx)

        return kept_preds

    def execute_partitioned_join(
        self,
        query_type: str = "convoy",
        min_hops_k: int = 4,
        partition_sec: float = 1500.0,
        overlap_sec: float = 240.0,
        gamma_diff: float = 1.50,
        max_co_gap: Optional[float] = None,
        compact_cpu_stage3: bool = True,
    ) -> JoinExecutionResult:
        """Bounded-horizon temporal window-partitioned execution for city-scale streams."""
        table = self.table
        cfg = self.config
        if table.num_snapshots == 0:
            empty_p = ThreeStagePredicatePushdown(table).run_pushdown(query_type, min_hops_k)
            return UnisonEngine(table, config=cfg).execute_join(empty_p, min_hops_k)

        t_pcal0 = time.perf_counter()
        if not table.cam_to_snaps:
            table.rebuild_camera_index()
        if not table.transit_mean:
            estimate_link_priors_unlabeled(table, phys_max_sec=180.0)
        part_cal_ms = (time.perf_counter() - t_pcal0) * 1000.0

        ts_all = table.timestamps
        n_tot = int(table.num_snapshots)
        eff_part_sec = max(60.0, float(partition_sec))
        eff_ov_sec = max(0.0, float(overlap_sec))
        span_sec = float(ts_all[-1] - ts_all[0]) if n_tot > 1 else 0.0
        if span_sec <= eff_part_sec and n_tot <= 14000:
            p_res = ThreeStagePredicatePushdown(
                table,
                gamma_transit=4.0,
                gamma_diff=gamma_diff,
                max_co_gap=max_co_gap,
                allow_signal_split=cfg.allow_signal_split,
                red_phase_sec=cfg.red_phase_sec,
                max_companions=16,
                phys_max_sec=180.0,
            ).run_pushdown(query_type=query_type, min_hops_k=min_hops_k, compact_cpu_stage3=compact_cpu_stage3)
            res_single = UnisonEngine(
                table, config=cfg, _precomputed_vis_cal=(self._vis_cal if self._has_fixed_vis_cal else None)
            ).execute_join(p_res, min_hops_k=min_hops_k)
            res_single.pruning_time_ms = round(float(res_single.pruning_time_ms) + part_cal_ms, 3)
            res_single.pushdown_telemetry.stage1_ms += part_cal_ms
            res_single.total_latency_ms = round((time.perf_counter() - t_pcal0) * 1000.0, 3)
            res_single.end_to_end_unmat_ms = round(res_single.total_latency_ms + res_single.reid_extraction_time_ms, 3)
            return res_single

        global_ext_mask = np.zeros(n_tot, dtype=bool)
        tot_prune_ms = float(part_cal_ms)
        tot_vis_ms = 0.0
        tot_coup_ms = 0.0
        tot_vis_ips = 0
        tot_raw_tr = 0
        tot_s1_tr = 0
        tot_s2_tr = 0
        tot_s3_tr = 0
        max_win_extra_mb = 0.0
        all_k_vals: List[float] = []
        emitted_by_sig: Dict[Tuple[int, int], CandidateTrajectoryPair] = {}

        shared_part_cal = self._vis_cal if self._has_fixed_vis_cal else None
        stage1_ms = part_cal_ms
        stage2_ms = 0.0
        stage3_ms = 0.0
        for i0, i_own_end, i1 in iter_time_partitions(ts_all, eff_part_sec, eff_ov_sec):
            n_w = i1 - i0
            if n_w >= 2 * min_hops_k:
                win_cams = table.camera_ids[i0:i1]
                win_ts = ts_all[i0:i1]
                win_c2s: Dict[int, np.ndarray] = {}
                for c_id, full_c_arr in table.cam_to_snaps.items():
                    if len(full_c_arr) == 0:
                        win_c2s[c_id] = np.empty(0, dtype=np.int32)
                        continue
                    c_lo = int(np.searchsorted(full_c_arr, i0, side="left"))
                    c_hi = int(np.searchsorted(full_c_arr, i1, side="left"))
                    win_c2s[c_id] = (full_c_arr[c_lo:c_hi] - i0).astype(np.int32)

                win_meta = dict(table.metadata) if table.metadata else {}
                win_tbl = UnmaterializedVideoTable(
                    dataset_name=f"{table.dataset_name}-Part",
                    num_snapshots=n_w,
                    num_cameras=table.num_cameras,
                    feat_dim=table.feat_dim,
                    snap_ids=np.arange(n_w, dtype=np.int32),
                    camera_ids=win_cams,
                    timestamps=win_ts,
                    features=table.features[i0:i1],
                    hubness_scores=table.hubness_scores[i0:i1],
                    cam_adj=table.cam_adj,
                    transit_mean=table.transit_mean,
                    transit_std=table.transit_std,
                    transit_local_std=table.transit_local_std,
                    is_turn_edge=table.is_turn_edge,
                    gt_vids=None,
                    rknn_degrees=(table.rknn_degrees[i0:i1] if table.rknn_degrees is not None else None),
                    cam_to_snaps=win_c2s,
                    metadata=win_meta,
                )
                push_w = ThreeStagePredicatePushdown(
                    win_tbl,
                    gamma_transit=4.0,
                    gamma_diff=gamma_diff,
                    max_co_gap=max_co_gap,
                    allow_signal_split=cfg.allow_signal_split,
                    red_phase_sec=cfg.red_phase_sec,
                    max_companions=16,
                    phys_max_sec=180.0,
                ).run_pushdown(query_type=query_type, min_hops_k=min_hops_k, compact_cpu_stage3=compact_cpu_stage3)

                if i_own_end < n_tot and len(push_w.candidate_root_pairs) > 0:
                    local_roots = push_w.candidate_root_pairs[:, 0]
                    push_w.candidate_root_pairs = push_w.candidate_root_pairs[local_roots < i_own_end - i0]

                stage1_ms += push_w.stage1_time_ms
                stage2_ms += push_w.stage2_time_ms
                stage3_ms += push_w.stage3_time_ms
                tot_prune_ms += float(push_w.total_pushdown_time_ms)
                tot_raw_tr += int(push_w.raw_pair_transitions)
                tot_s1_tr += int(push_w.stage1_surviving_transitions)
                tot_s2_tr += int(push_w.stage2_surviving_transitions)
                tot_s3_tr += int(push_w.stage3_surviving_transitions)

                if len(push_w.candidate_root_pairs) > 0:
                    eng_w = UnisonEngine(win_tbl, config=cfg, _precomputed_vis_cal=shared_part_cal)
                    res_w = eng_w.execute_join(push_w, min_hops_k=min_hops_k)
                    if shared_part_cal is None and eng_w._vis_cal_initialized:
                        shared_part_cal = eng_w._vis_cal
                    tot_vis_ms += float(res_w.visual_matching_time_ms)
                    tot_coup_ms += float(res_w.coupled_inference_time_ms)
                    tot_vis_ips += int(res_w.visual_inner_products)
                    all_k_vals.append(float(res_w.avg_cand_k))

                    ext_local = getattr(res_w, "_extracted_snap_ids", np.empty(0, dtype=np.int32))
                    if len(ext_local) > 0:
                        global_ext_mask[i0 + ext_local] = True

                    win_meta_mb = float(n_w * 16) / (1024.0 * 1024.0)
                    max_win_extra_mb = max(max_win_extra_mb, max(0.0, float(res_w.peak_working_mem_mb) - win_meta_mb))

                    for pr in res_w.predictions:
                        ga = [int(i0 + s_l) for s_l in pr.snap_seq_a]
                        gb = [int(i0 + s_l) for s_l in pr.snap_seq_b]
                        sig_k = (min(ga[0], gb[0]), max(ga[0], gb[0])) if query_type != "tailgate" else (ga[0], gb[0])
                        prev_p = emitted_by_sig.get(sig_k)
                        if prev_p is None or pr.posterior_prob > prev_p.posterior_prob:
                            emitted_by_sig[sig_k] = CandidateTrajectoryPair(
                                snap_seq_a=ga,
                                snap_seq_b=gb,
                                cam_seq_a=pr.cam_seq_a,
                                cam_seq_b=pr.cam_seq_b,
                                posterior_prob=pr.posterior_prob,
                                avg_cand_k=pr.avg_cand_k,
                                vid_a_pred=ga[0],
                                vid_b_pred=gb[0],
                            )
                push_w._csr_data = None
                del push_w, win_tbl
                if compact_cpu_stage3:
                    gc.collect()

        n_ext_tot = int(np.count_nonzero(global_ext_mask))
        meta = table.metadata if table.metadata is not None else {}
        ms_per_crop = (
            float(cfg.reid_gpu_ms_per_crop)
            if cfg.reid_gpu_ms_per_crop is not None
            else float(meta.get("reid_gpu_ms_per_crop", 0.3608))
        )
        reid_ms = round(float(n_ext_tot) * ms_per_crop, 3)
        pr_ms = round(tot_prune_ms, 3)
        vs_ms = round(tot_vis_ms, 3)
        meta_col_mb = float(table.num_snapshots * 16) / (1024.0 * 1024.0)
        peak_mb = round(meta_col_mb + max_win_extra_mb, 3)

        raw_d = max(1, tot_raw_tr)
        tot_prune_pct = round(100.0 * (1.0 - min(1.0, tot_s3_tr / float(raw_d))), 4)
        tel = PushdownTelemetry(
            raw_candidate_transitions=raw_d,
            stage1_surviving=tot_s1_tr,
            stage2_surviving=tot_s2_tr,
            stage3_surviving=tot_s3_tr,
            stage1_rem_pct=round(100.0 * tot_s1_tr / float(raw_d), 4),
            stage2_rem_pct=round(100.0 * tot_s2_tr / float(raw_d), 4),
            stage3_rem_pct=round(100.0 * tot_s3_tr / float(raw_d), 4),
            total_pruning_pct=tot_prune_pct,
            unique_surviving_snaps=n_ext_tot,
            stage1_ms=round(stage1_ms, 3),
            stage2_ms=round(stage2_ms, 3),
            stage3_ms=round(stage3_ms, 3),
        )
        t_pnms0 = time.perf_counter()
        raw_part_preds = list(emitted_by_sig.values())
        if len(raw_part_preds) > 1:
            u_pt = np.unique(np.asarray([s for p in raw_part_preds for s in (p.snap_seq_a + p.snap_seq_b)], dtype=np.int32))
            rf_pt = np.asarray(table.features[u_pt], dtype=np.float32)
            uf_pt = rf_pt / np.maximum(np.linalg.norm(rf_pt, axis=1, keepdims=True), 1e-12)
            sc_pt = [(p.posterior_prob, p.posterior_prob, p) for p in raw_part_preds]
            preds_final = self._apply_pair_nms(sc_pt, query_type, u_pt, uf_pt, loc_of_snap=None)
        else:
            preds_final = sorted(raw_part_preds, key=lambda x: x.posterior_prob, reverse=True)
        tot_coup_ms += (time.perf_counter() - t_pnms0) * 1000.0
        cp_ms = round(tot_coup_ms, 3)
        warm_ms = round((time.perf_counter() - t_pcal0) * 1000.0, 3)
        unmat_ms = round(warm_ms + reid_ms, 3)
        return JoinExecutionResult(
            query_type=query_type,
            predictions=preds_final,
            pruning_time_ms=pr_ms,
            visual_matching_time_ms=vs_ms,
            coupled_inference_time_ms=cp_ms,
            total_latency_ms=warm_ms,
            visual_inner_products=tot_vis_ips,
            avg_cand_k=round(float(np.mean(all_k_vals)) if all_k_vals else float(cfg.k_min), 2),
            pushdown_telemetry=tel,
            method_name="Unison",
            reid_extraction_time_ms=reid_ms,
            end_to_end_unmat_ms=unmat_ms,
            extracted_crops_count=n_ext_tot,
            peak_working_mem_mb=peak_mb,
        )


__all__ = [
    "AdaptiveSizingConfig",
    "UnisonEngine",
    "iter_time_partitions",
]
