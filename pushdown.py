"""Three-stage arrival-gap-guided lazy pushdown over unmaterialized detection streams."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import yaml

from profiling import estimate_link_priors_unlabeled
from schema import PushdownTelemetry, UnmaterializedVideoTable


@dataclass
class PushdownConfig:
    """Configuration for three-stage arrival-gap-guided lazy pushdown."""

    bucket_width_sec: float = 10.0
    gamma_transit: float = 4.0
    gamma_diff: float = 1.50
    max_co_gap_sec: float = 10.0
    max_companions: int = 16
    min_tailgate_gap_sec: float = 0.8
    max_tailgate_gap_sec: float = 10.0
    min_loc_std_sec: float = 0.75
    min_transit_floor_sec: float = 1.5
    partition_sec: float = 1500.0
    overlap_sec: float = 240.0
    enable_stage1: bool = True
    enable_stage2_diff: bool = True
    enable_stage3_hop: bool = True
    allow_signal_split: bool = False
    red_phase_sec: float = 28.0
    phys_max_sec: float = 180.0

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PushdownConfig":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        p = data.get("pushdown", data)
        max_gap = float(p.get("max_co_gap_sec", 10.0))
        return cls(
            bucket_width_sec=float(p.get("bucket_width_sec", max_gap)),
            gamma_transit=float(p.get("gamma_transit", 4.0)),
            gamma_diff=float(p.get("gamma_diff", 1.50)),
            max_co_gap_sec=max_gap,
            max_companions=int(p.get("max_companions", 16)),
            min_tailgate_gap_sec=float(p.get("min_tailgate_gap_sec", 0.8)),
            max_tailgate_gap_sec=float(p.get("max_tailgate_gap_sec", 10.0)),
            min_loc_std_sec=float(p.get("min_loc_std_sec", 0.75)),
            min_transit_floor_sec=float(p.get("min_transit_floor_sec", 1.5)),
            partition_sec=float(p.get("partition_sec", 1500.0)),
            overlap_sec=float(p.get("overlap_sec", 240.0)),
            enable_stage1=bool(p.get("enable_stage1", True)),
            enable_stage2_diff=bool(p.get("enable_stage2_diff", True)),
            enable_stage3_hop=bool(p.get("enable_stage3_hop", True)),
            allow_signal_split=bool(p.get("allow_signal_split", False)),
            red_phase_sec=float(p.get("red_phase_sec", 28.0)),
            phys_max_sec=float(p.get("phys_max_sec", 180.0)),
        )


@dataclass
class IntraCamPairSeed:
    """Co-occurring snapshot pair inside a single camera."""

    cam_id: int
    snap_a: int
    snap_b: int
    t_a: float
    t_b: float
    delta_t: float


@dataclass
class CrossCamCandidateTransition:
    """Surviving cross-camera candidate pair transition from camera u to camera v."""

    cam_u_a: int
    cam_u_b: int
    cam_v: int
    u_snap_a: int
    u_snap_b: int
    dt_u: float
    cand_v_snaps_a: np.ndarray
    cand_v_snaps_b: np.ndarray
    valid_pair_mask: np.ndarray
    is_turn: bool


def _reduce_destination_depths(
    dst: np.ndarray,
    camera: np.ndarray,
    depth: np.ndarray,
    floor: np.ndarray,
    old_best: np.ndarray,
    old_second: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute the top two depths from distinct cameras without sorting backward edges."""
    best = floor.copy()
    second = floor.copy()
    sentinel = np.iinfo(np.int32).max
    best_cam = np.full(len(floor), sentinel, dtype=np.int32)
    chunk = 262144
    for start in range(0, len(dst), chunk):
        rows = slice(start, start + chunk)
        nodes, values = dst[rows], depth[rows]
        active = values > floor[nodes]
        if np.any(active):
            np.maximum.at(best, nodes[active], values[active])
    any_gain = np.any(best > floor)
    if any_gain:
        for start in range(0, len(dst), chunk):
            rows = slice(start, start + chunk)
            nodes, values, cams = dst[rows], depth[rows], camera[rows]
            tied = (values == best[nodes]) & (values > floor[nodes])
            if np.any(tied):
                np.minimum.at(best_cam, nodes[tied], cams[tied])
        for start in range(0, len(dst), chunk):
            rows = slice(start, start + chunk)
            nodes, values = dst[rows], depth[rows]
            alternate = (camera[rows] != best_cam[nodes]) & (values > floor[nodes])
            if np.any(alternate):
                np.maximum.at(second, nodes[alternate], values[alternate])
    best_cam[best_cam == sentinel] = -1
    changed = bool(any_gain and (not np.array_equal(best, old_best) or not np.array_equal(second, old_second)))
    return best, best_cam, second, changed


def _expand_index_ranges(
    lo_arr: np.ndarray,
    hi_arr: np.ndarray,
    max_width: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized segmented range expansion in C-level NumPy."""
    hi_capped = np.minimum(hi_arr, lo_arr + max_width)
    counts = np.maximum(0, hi_capped - lo_arr)
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    nz = np.flatnonzero(counts > 0)
    cnt = counts[nz]
    i_idx = np.repeat(nz, cnt)
    cum = np.cumsum(cnt)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(cum - cnt, cnt)
    j_idx = np.repeat(lo_arr[nz], cnt) + offsets
    return i_idx, j_idx


@dataclass
class PushdownResult:
    """Candidate CSR DAG and selectivity telemetry from three-stage lazy pushdown."""

    query_type: str
    min_hops_k: int
    raw_pair_transitions: int
    stage1_surviving_transitions: int
    stage2_first_order_transitions: int
    stage2_surviving_transitions: int
    stage3_surviving_transitions: int
    stage1_pruning_pct: float
    stage2_pruning_pct: float
    stage3_pruning_pct: float
    total_pruning_pct: float
    stage1_time_ms: float
    stage2_time_ms: float
    stage3_time_ms: float
    total_pushdown_time_ms: float
    unique_surviving_snaps: int = 0
    surviving_snap_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    telemetry: Optional[PushdownTelemetry] = None
    _transitions_cache: Optional[Dict[Tuple[int, int], List[CrossCamCandidateTransition]]] = field(default=None, repr=False)
    _reachable_cache: Optional[Dict[Tuple[int, int], int]] = field(default=None, repr=False)
    _turn_reachable_cache: Optional[Dict[Tuple[int, int], int]] = field(default=None, repr=False)
    gamma_diff: float = 1.50
    max_co_gap: float = 10.0
    min_tailgate_gap: float = 0.8
    max_tailgate_gap: float = 10.0
    min_transit_floor_sec: float = 1.5
    link_calibration_ms: float = 0.0
    working_bytes: int = 0
    candidate_root_pairs: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32), repr=False)
    converge_in_cams: Optional[Dict[int, List[Tuple[int, float, float]]]] = field(default=None, repr=False)
    _seed_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(default=None, repr=False)
    _csr_data: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _partial_tr_cache: Dict[Tuple[int, int], Optional[List[CrossCamCandidateTransition]]] = field(default_factory=dict, repr=False)
    _sym_tr_cache: Dict[Tuple[int, int], List[CrossCamCandidateTransition]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.telemetry is None:
            raw = max(1, int(self.raw_pair_transitions))
            self.telemetry = PushdownTelemetry(
                raw_candidate_transitions=int(self.raw_pair_transitions),
                stage1_surviving=int(self.stage1_surviving_transitions),
                stage2_surviving=int(self.stage2_surviving_transitions),
                stage3_surviving=int(self.stage3_surviving_transitions),
                stage1_rem_pct=round(100.0 * self.stage1_surviving_transitions / raw, 4),
                stage2_rem_pct=round(100.0 * self.stage2_surviving_transitions / raw, 4),
                stage3_rem_pct=round(100.0 * self.stage3_surviving_transitions / raw, 4),
                total_pruning_pct=round(float(self.total_pruning_pct), 4),
                unique_surviving_snaps=int(self.unique_surviving_snaps),
                stage1_ms=round(float(self.stage1_time_ms), 3),
                stage2_ms=round(float(self.stage2_time_ms), 3),
                stage3_ms=round(float(self.stage3_time_ms), 3),
            )

    def to_telemetry(self) -> PushdownTelemetry:
        assert self.telemetry is not None
        return self.telemetry

    @staticmethod
    def _pack_pair_key(u_a: int, u_b: int) -> int:
        return (int(u_a) << 32) | (int(u_b) & 0xFFFFFFFF)

    def _build_single_group_tr(self, g_idx: int) -> CrossCamCandidateTransition:
        assert self._csr_data is not None
        d = self._csr_data
        g_lo = int(d["grp_starts"][g_idx])
        g_hi = int(d["grp_ends"][g_idx])
        u_nd = int(d["s_src"][g_lo])
        v_cam = int(d["s_vcam"][g_lo])
        u_sa = int(d["full_sa"][u_nd])
        u_sb = int(d["full_sb"][u_nd])
        va_seg = d["va_all"][g_lo:g_hi]
        vb_seg = d["vb_all"][g_lo:g_hi]

        n_seg = g_hi - g_lo
        if n_seg == 1:
            cands_va = np.array([int(va_seg[0])], dtype=np.int32)
            cands_vb = np.array([int(vb_seg[0])], dtype=np.int32)
            mask_2d = np.ones((1, 1), dtype=bool)
        elif n_seg <= 24:
            va_lst = va_seg.tolist()
            vb_lst = vb_seg.tolist()
            u_va = sorted(set(va_lst))
            u_vb = sorted(set(vb_lst))
            cands_va = np.array(u_va, dtype=np.int32)
            cands_vb = np.array(u_vb, dtype=np.int32)
            if len(u_va) == 1 or len(u_vb) == 1:
                mask_2d = np.ones((len(u_va), len(u_vb)), dtype=bool)
            else:
                mask_2d = np.zeros((len(u_va), len(u_vb)), dtype=bool)
                mp_a = {v: i for i, v in enumerate(u_va)}
                mp_b = {v: i for i, v in enumerate(u_vb)}
                for a_v, b_v in zip(va_lst, vb_lst):
                    mask_2d[mp_a[a_v], mp_b[b_v]] = True
        else:
            cands_va, r_inv = np.unique(va_seg, return_inverse=True)
            cands_vb, c_inv = np.unique(vb_seg, return_inverse=True)
            cands_va = cands_va.astype(np.int32)
            cands_vb = cands_vb.astype(np.int32)
            mask_2d = np.zeros((len(cands_va), len(cands_vb)), dtype=bool)
            mask_2d[r_inv, c_inv] = True

        return CrossCamCandidateTransition(
            cam_u_a=int(d["full_cam_a"][u_nd]),
            cam_u_b=int(d["full_cam_b"][u_nd]),
            cam_v=v_cam,
            u_snap_a=u_sa,
            u_snap_b=u_sb,
            dt_u=float(d["full_dt"][u_nd]),
            cand_v_snaps_a=cands_va,
            cand_v_snaps_b=cands_vb,
            valid_pair_mask=mask_2d,
            is_turn=bool(d["s_turn"][g_lo]),
        )

    def _lookup_direct_transitions(self, u_a: int, u_b: int) -> Optional[List[CrossCamCandidateTransition]]:
        if self._transitions_cache is not None:
            return self._transitions_cache.get((u_a, u_b))
        pk = (int(u_a), int(u_b))
        if pk in self._partial_tr_cache:
            return self._partial_tr_cache[pk]
        if self._csr_data is None:
            return None
        d = self._csr_data
        ukey_uniq = d["ukey_uniq"]
        if len(ukey_uniq) == 0:
            return None
        k64 = self._pack_pair_key(u_a, u_b)
        pos = int(np.searchsorted(ukey_uniq, k64, side="left"))
        if pos >= len(ukey_uniq) or int(ukey_uniq[pos]) != k64:
            if len(self._partial_tr_cache) > 8192:
                self._partial_tr_cache.clear()
            self._partial_tr_cache[pk] = None
            return None
        g0 = int(d["ukey_grp_starts"][pos])
        g1 = int(d["ukey_grp_ends"][pos])
        tr_list = [self._build_single_group_tr(gi) for gi in range(g0, g1)]
        if len(self._partial_tr_cache) > 8192:
            self._partial_tr_cache.clear()
        self._partial_tr_cache[pk] = tr_list
        return tr_list

    def has_outgoing_transitions(self, u_a: int, u_b: int, symmetric: bool = False) -> bool:
        if self._transitions_cache is not None:
            if (u_a, u_b) in self._transitions_cache:
                return True
            return bool(symmetric and (u_b, u_a) in self._transitions_cache)
        if self._csr_data is None:
            return False
        ukey_uniq = self._csr_data["ukey_uniq"]
        if len(ukey_uniq) == 0:
            return False
        k64 = self._pack_pair_key(u_a, u_b)
        pos = int(np.searchsorted(ukey_uniq, k64, side="left"))
        if pos < len(ukey_uniq) and int(ukey_uniq[pos]) == k64:
            return True
        if symmetric:
            k64_r = self._pack_pair_key(u_b, u_a)
            pos_r = int(np.searchsorted(ukey_uniq, k64_r, side="left"))
            if pos_r < len(ukey_uniq) and int(ukey_uniq[pos_r]) == k64_r:
                return True
        return False

    @property
    def reachable_hops(self) -> Dict[Tuple[int, int], int]:
        if self._reachable_cache is not None:
            return self._reachable_cache
        out: Dict[Tuple[int, int], int] = {}
        if self._csr_data is not None:
            d = self._csr_data
            ak = d["act_keys_uniq"]
            ah0 = d["act_h0"]
            for i_k in range(len(ak)):
                k64 = int(ak[i_k])
                out[(int(k64 >> 32), int(k64 & 0xFFFFFFFF))] = int(ah0[i_k])
        self._reachable_cache = out
        return out

    @property
    def turn_reachable_hops(self) -> Dict[Tuple[int, int], int]:
        if self._turn_reachable_cache is not None:
            return self._turn_reachable_cache
        out: Dict[Tuple[int, int], int] = {}
        if self._csr_data is not None and self.query_type == "tailgate":
            d = self._csr_data
            ak = d["act_keys_uniq"]
            ah1 = d["act_h1"]
            for i_k in range(len(ak)):
                k64 = int(ak[i_k])
                out[(int(k64 >> 32), int(k64 & 0xFFFFFFFF))] = int(ah1[i_k])
        self._turn_reachable_cache = out
        return out

    def get_transitions(
        self,
        u_a: int,
        u_b: int,
        symmetric: bool = False,
    ) -> List[CrossCamCandidateTransition]:
        if symmetric:
            spk = (int(u_a), int(u_b))
            cached_s = self._sym_tr_cache.get(spk)
            if cached_s is not None:
                return cached_s
            if len(self._sym_tr_cache) > 8192:
                self._sym_tr_cache.clear()
            direct = self._lookup_direct_transitions(u_a, u_b)
            if direct is not None:
                self._sym_tr_cache[spk] = direct
                return direct
            rev = self._lookup_direct_transitions(u_b, u_a)
            if rev is not None:
                swapped = [
                    CrossCamCandidateTransition(
                        cam_u_a=tr.cam_u_b,
                        cam_u_b=tr.cam_u_a,
                        cam_v=tr.cam_v,
                        u_snap_a=u_a,
                        u_snap_b=u_b,
                        dt_u=-tr.dt_u,
                        cand_v_snaps_a=tr.cand_v_snaps_b,
                        cand_v_snaps_b=tr.cand_v_snaps_a,
                        valid_pair_mask=tr.valid_pair_mask.T,
                        is_turn=tr.is_turn,
                    )
                    for tr in rev
                ]
                self._sym_tr_cache[spk] = swapped
                return swapped
            self._sym_tr_cache[spk] = []
            return []
        direct = self._lookup_direct_transitions(u_a, u_b)
        return direct if direct is not None else []

    def get_reachable_hops(self, u_a: int, u_b: int, symmetric: bool = False) -> int:
        if self._reachable_cache is not None:
            if (u_a, u_b) in self._reachable_cache:
                return self._reachable_cache[(u_a, u_b)]
            if symmetric and (u_b, u_a) in self._reachable_cache:
                return self._reachable_cache[(u_b, u_a)]
            return 1
        if self._csr_data is not None:
            ak = self._csr_data["act_keys_uniq"]
            ah0 = self._csr_data["act_h0"]
            if len(ak) > 0:
                k64 = self._pack_pair_key(u_a, u_b)
                pos = int(np.searchsorted(ak, k64, side="left"))
                if pos < len(ak) and int(ak[pos]) == k64:
                    return int(ah0[pos])
                if symmetric:
                    k64_r = self._pack_pair_key(u_b, u_a)
                    pos_r = int(np.searchsorted(ak, k64_r, side="left"))
                    if pos_r < len(ak) and int(ak[pos_r]) == k64_r:
                        return int(ah0[pos_r])
        return 1

    def get_turn_reachable_hops(self, u_a: int, u_b: int) -> int:
        if self._turn_reachable_cache is not None:
            return self._turn_reachable_cache.get((u_a, u_b), 0)
        if self._csr_data is not None:
            ak = self._csr_data["act_keys_uniq"]
            ah1 = self._csr_data["act_h1"]
            if len(ak) > 0:
                k64 = self._pack_pair_key(u_a, u_b)
                pos = int(np.searchsorted(ak, k64, side="left"))
                if pos < len(ak) and int(ak[pos]) == k64:
                    return int(ah1[pos])
        return 0


class Stage1BucketIndex:
    """Sliding time-bucket and two-pointer index over chronological camera streams."""

    def __init__(
        self,
        table: UnmaterializedVideoTable,
        bucket_width: float = 10.0,
        max_companions: int = 16,
    ) -> None:
        self.table = table
        self.bucket_width = float(bucket_width)
        self.max_companions = int(max_companions)

    def build_camera_buckets(self, cam_id: int) -> Dict[int, np.ndarray]:
        snaps = self.table.cam_to_snaps.get(cam_id, np.empty(0, dtype=np.int32))
        if len(snaps) == 0:
            return {}
        ts = self.table.timestamps[snaps]
        w_b = max(1e-6, self.bucket_width)
        b_ids = np.floor(ts / w_b).astype(np.int64)
        splits = np.flatnonzero(np.diff(b_ids) != 0) + 1
        groups = np.split(snaps, splits)
        keys = b_ids[np.concatenate([[0], splits])]
        return {int(k): grp for k, grp in zip(keys.tolist(), groups)}

    def extract_cooccurring_arrays(
        self,
        query_type: str = "convoy",
        max_gap: float = 10.0,
        min_tailgate_gap: float = 0.8,
        max_tailgate_gap: float = 10.0,
        allow_signal_split: bool = False,
        red_phase_sec: float = 28.0,
        allowed_cameras: Optional[Set[int]] = None,
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Dict[int, Tuple[int, int]],
        int,
    ]:
        table = self.table
        w_hi = float(max_tailgate_gap if query_type == "tailgate" else max_gap)
        w_lo = float(min_tailgate_gap if query_type == "tailgate" else 1e-4)
        incoming_cams = (
            {int(v) for nbrs in table.cam_adj.values() for v in nbrs}
            if allow_signal_split
            else set()
        )

        cam_chunks: List[np.ndarray] = []
        sa_chunks: List[np.ndarray] = []
        sb_chunks: List[np.ndarray] = []
        ta_chunks: List[np.ndarray] = []
        tb_chunks: List[np.ndarray] = []
        cam_slices: Dict[int, Tuple[int, int]] = {}

        cursor = 0
        raw_intra_pairs = 0

        for c in range(table.num_cameras):
            snaps = table.cam_to_snaps.get(c, np.empty(0, dtype=np.int32))
            n_c = len(snaps)
            if n_c < 2:
                cam_slices[c] = (cursor, cursor)
                continue

            raw_intra_pairs += n_c * min(n_c - 1, 36) // 2
            if allowed_cameras is not None and c not in allowed_cameras:
                cam_slices[c] = (cursor, cursor)
                continue
            ts = table.timestamps[snaps]

            idx_lo = np.searchsorted(ts, ts + w_lo, side="left")
            idx_lo = np.maximum(idx_lo, np.arange(n_c, dtype=np.int64) + 1)
            idx_hi = np.searchsorted(ts, ts + w_hi, side="right")
            i_p, j_p = _expand_index_ranges(idx_lo, idx_hi, max_width=self.max_companions)

            if allow_signal_split and (c in incoming_cams):
                sig_lo = (
                    max(w_hi + 0.5, w_lo + red_phase_sec - 3.5)
                    if query_type == "tailgate"
                    else max(w_hi + 0.5, red_phase_sec - w_hi - 2.0)
                )
                sig_hi = w_hi + red_phase_sec + 3.5
                s_lo = np.searchsorted(ts, ts + sig_lo, side="left")
                s_lo = np.maximum(s_lo, np.arange(n_c, dtype=np.int64) + 1)
                s_hi = np.searchsorted(ts, ts + sig_hi, side="right")
                i_s, j_s = _expand_index_ranges(s_lo, s_hi, max_width=64)
                if len(i_s) > 0:
                    if len(i_p) > 0:
                        i_all = np.concatenate([i_p, i_s])
                        j_all = np.concatenate([j_p, j_s])
                        ord_ij = np.lexsort((j_all, i_all))
                        i_all = i_all[ord_ij]
                        j_all = j_all[ord_ij]
                        uniq_m = np.ones(len(i_all), dtype=bool)
                        uniq_m[1:] = (i_all[1:] != i_all[:-1]) | (j_all[1:] != j_all[:-1])
                        i_p = i_all[uniq_m]
                        j_p = j_all[uniq_m]
                    else:
                        i_p, j_p = i_s, j_s

            m_c = len(i_p)
            if m_c > 0:
                cam_chunks.append(np.full(m_c, c, dtype=np.int32))
                sa_chunks.append(snaps[i_p])
                sb_chunks.append(snaps[j_p])
                ta_chunks.append(ts[i_p])
                tb_chunks.append(ts[j_p])

            cam_slices[c] = (cursor, cursor + m_c)
            cursor += m_c

        if cursor == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_f = np.empty(0, dtype=np.float64)
            return empty_i, empty_i, empty_i, empty_f, empty_f, cam_slices, max(1, raw_intra_pairs)

        return (
            np.concatenate(cam_chunks),
            np.concatenate(sa_chunks),
            np.concatenate(sb_chunks),
            np.concatenate(ta_chunks),
            np.concatenate(tb_chunks),
            cam_slices,
            max(1, raw_intra_pairs),
        )


class ThreeStagePredicatePushdown:
    """Three-stage vision-free arrival-gap-guided spatio-temporal predicate pushdown."""

    def __init__(
        self,
        table: UnmaterializedVideoTable,
        config: Optional[PushdownConfig] = None,
        *,
        gamma_transit: float = 4.0,
        gamma_diff: float = 1.50,
        max_co_gap: Optional[float] = None,
        bucket_width: Optional[float] = None,
        min_tailgate_gap: Optional[float] = None,
        max_tailgate_gap: Optional[float] = None,
        min_loc_std: float = 0.75,
        min_transit_floor_sec: float = 1.5,
        enable_stage1: bool = True,
        enable_stage2_diff: bool = True,
        enable_stage3_hop: bool = True,
        allow_signal_split: bool = False,
        red_phase_sec: float = 28.0,
        max_companions: int = 16,
        phys_max_sec: float = 180.0,
    ) -> None:
        if not table.cam_to_snaps:
            table.rebuild_camera_index()

        self.table = table
        if config is not None:
            self.config = config
            self.gamma_transit = float(config.gamma_transit)
            self.gamma_diff = float(config.gamma_diff)
            self.max_co_gap = float(config.max_co_gap_sec)
            self.bucket_width = float(config.bucket_width_sec)
            self.min_tailgate_gap = float(config.min_tailgate_gap_sec)
            self.max_tailgate_gap = float(config.max_tailgate_gap_sec)
            self.min_loc_std = float(config.min_loc_std_sec)
            self.min_transit_floor_sec = max(0.1, float(config.min_transit_floor_sec))
            self.enable_stage1 = bool(config.enable_stage1)
            self.enable_stage2_diff = bool(config.enable_stage2_diff)
            self.enable_stage3_hop = bool(config.enable_stage3_hop)
            self.allow_signal_split = bool(config.allow_signal_split)
            self.red_phase_sec = float(config.red_phase_sec)
            self.max_companions = max(1, int(config.max_companions))
            self.phys_max_sec = float(config.phys_max_sec)
        else:
            meta = table.metadata if table.metadata is not None else {}
            resolved_co_gap = float(
                max_co_gap if max_co_gap is not None else meta.get("max_co_gap_sec", 10.0)
            )
            resolved_tg_min = float(
                min_tailgate_gap if min_tailgate_gap is not None else meta.get("min_tailgate_gap_sec", 0.8)
            )
            resolved_tg_max = float(
                max_tailgate_gap if max_tailgate_gap is not None else meta.get("max_tailgate_gap_sec", 10.0)
            )
            resolved_bw = float(bucket_width) if bucket_width is not None else resolved_co_gap
            self.gamma_transit = float(gamma_transit)
            self.gamma_diff = float(gamma_diff)
            self.max_co_gap = resolved_co_gap
            self.bucket_width = resolved_bw
            self.min_tailgate_gap = resolved_tg_min
            self.max_tailgate_gap = resolved_tg_max
            self.min_loc_std = float(min_loc_std)
            self.min_transit_floor_sec = max(0.1, float(min_transit_floor_sec))
            self.enable_stage1 = bool(enable_stage1)
            self.enable_stage2_diff = bool(enable_stage2_diff)
            self.enable_stage3_hop = bool(enable_stage3_hop)
            self.allow_signal_split = bool(allow_signal_split)
            self.red_phase_sec = float(red_phase_sec)
            self.max_companions = max(1, int(max_companions))
            self.phys_max_sec = float(phys_max_sec)
            self.config = PushdownConfig(
                bucket_width_sec=self.bucket_width,
                gamma_transit=self.gamma_transit,
                gamma_diff=self.gamma_diff,
                max_co_gap_sec=self.max_co_gap,
                max_companions=self.max_companions,
                min_tailgate_gap_sec=self.min_tailgate_gap,
                max_tailgate_gap_sec=self.max_tailgate_gap,
                min_loc_std_sec=self.min_loc_std,
                min_transit_floor_sec=self.min_transit_floor_sec,
                enable_stage1=self.enable_stage1,
                enable_stage2_diff=self.enable_stage2_diff,
                enable_stage3_hop=self.enable_stage3_hop,
                allow_signal_split=self.allow_signal_split,
                red_phase_sec=self.red_phase_sec,
                phys_max_sec=self.phys_max_sec,
            )

    @classmethod
    def from_yaml(cls, table: UnmaterializedVideoTable, yaml_path: str) -> "ThreeStagePredicatePushdown":
        return cls(table=table, config=PushdownConfig.from_yaml(yaml_path))

    def _count_raw_macroscopic_transitions(self, query_type: str, cycle_horizon_sec: float = 60.0) -> int:
        table = self.table
        total_raw = 0
        tau_floor = self.min_transit_floor_sec
        for u, nbrs in table.cam_adj.items():
            if not nbrs:
                continue
            snaps_u = table.cam_to_snaps.get(u, np.empty(0, dtype=np.int32))
            n_u = len(snaps_u)
            if n_u < 2:
                continue
            ts_u = table.timestamps[snaps_u]
            r_u = np.searchsorted(ts_u, ts_u + cycle_horizon_sec, side="right")
            idx_next = np.arange(n_u, dtype=np.int64) + 1

            for v in nbrs:
                if v == u:
                    continue
                if query_type == "convoy" and table.is_turn_edge.get((u, v), False):
                    continue
                snaps_v = table.cam_to_snaps.get(v, np.empty(0, dtype=np.int32))
                if len(snaps_v) < 2:
                    continue
                ts_v = table.timestamps[snaps_v]
                mu = table.transit_mean.get((u, v), 22.0)
                sig = table.transit_std.get((u, v), 8.5)
                half_w = self.gamma_transit * sig
                min_step = max(tau_floor, min(0.28 * mu, max(0.05 * mu, mu - half_w)))
                max_step = max(min_step + 1.5, mu + half_w)
                lo_v = np.searchsorted(ts_v, ts_u + min_step, side="left")
                hi_v = np.searchsorted(ts_v, ts_u + max_step, side="right")
                m_v = (hi_v - lo_v).astype(np.int64)
                pref_m = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(m_v)))
                rem_sum = np.maximum(0, pref_m[r_u] - pref_m[idx_next])
                overlap_end = np.searchsorted(lo_v, hi_v, side="left")
                overlap_end = np.maximum(idx_next, np.minimum(r_u, overlap_end))
                pref_lo = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(lo_v)))
                overlaps = (overlap_end - idx_next) * hi_v - (pref_lo[overlap_end] - pref_lo[idx_next])
                total_raw += int(np.sum(m_v * rem_sum - overlaps))
        return max(1, total_raw)

    def run_pushdown(
        self,
        query_type: str = "convoy",
        min_hops_k: int = 5,
        *,
        compact_cpu_stage3: bool = True,
    ) -> PushdownResult:
        """Execute Stages 1, 2, and compact CSR Stage 3 on CPU."""
        table = self.table
        tau_floor = self.min_transit_floor_sec

        # Stage 1: Timestamp link profiling + intra-camera co-occurrence bucket index
        cal_ms = 0.0
        if not table.transit_mean and table.num_snapshots > 0:
            t_cal0 = time.perf_counter()
            estimate_link_priors_unlabeled(table, phys_max_sec=self.phys_max_sec)
            cal_ms = (time.perf_counter() - t_cal0) * 1000.0

        raw_transitions = self._count_raw_macroscopic_transitions(query_type=query_type)
        t0 = time.perf_counter()
        eff_max_comp = self.max_companions if self.enable_stage1 else 256
        bucket_idx = Stage1BucketIndex(
            table, bucket_width=self.bucket_width, max_companions=eff_max_comp
        )

        eff_co_gap = self.max_co_gap if self.enable_stage1 else 60.0
        eff_tg_min = self.min_tailgate_gap if self.enable_stage1 else 0.0
        eff_tg_max = self.max_tailgate_gap if self.enable_stage1 else 60.0

        allowed_cams_s1: Optional[Set[int]] = None
        if self.enable_stage3_hop and min_hops_k >= 2 and table.num_cameras > 0:
            req_cam_k = max(1, min_hops_k - 1) if query_type == "converge" else min_hops_k
            if req_cam_k >= 2:
                nc_t = int(table.num_cameras)
                c_out: Dict[int, List[int]] = {c: [] for c in range(nc_t)}
                for u_t, vs_t in table.cam_adj.items():
                    if 0 <= int(u_t) < nc_t and len(table.cam_to_snaps.get(int(u_t), ())) >= 2:
                        for v_t in vs_t:
                            if int(v_t) != int(u_t) and 0 <= int(v_t) < nc_t and len(table.cam_to_snaps.get(int(v_t), ())) >= 2:
                                if query_type == "convoy" and bool(table.is_turn_edge.get((int(u_t), int(v_t)), False)):
                                    continue
                                c_out[int(u_t)].append(int(v_t))
                on_k_walk: Set[int] = set()
                for c_start in range(nc_t):
                    if not c_out[c_start]:
                        continue
                    stack_c: List[Tuple[int, Tuple[int, ...]]] = [(c_start, (c_start,))]
                    while stack_c:
                        cur_c, path_c = stack_c.pop()
                        if len(path_c) >= req_cam_k:
                            on_k_walk.update(path_c)
                            continue
                        for nxt_c in c_out[cur_c]:
                            if nxt_c not in path_c:
                                stack_c.append((nxt_c, path_c + (nxt_c,)))
                allowed_cams_s1 = on_k_walk

        node_cam, node_sa, node_sb, node_ta, node_tb, cam_slices, _ = bucket_idx.extract_cooccurring_arrays(
            query_type=query_type,
            max_gap=eff_co_gap,
            min_tailgate_gap=eff_tg_min,
            max_tailgate_gap=eff_tg_max,
            allow_signal_split=self.allow_signal_split,
            red_phase_sec=self.red_phase_sec,
            allowed_cameras=allowed_cams_s1,
        )
        node_dt = node_tb - node_ta
        m_intra = len(node_sa)
        t1 = time.perf_counter()
        stage1_ms = cal_ms + (t1 - t0) * 1000.0

        # Stage 2: Differential arrival-gap band pushdown
        t2_start = time.perf_counter()
        first_order_pair_count = 0
        is_symmetric = query_type in ("convoy", "converge")

        edge_specs: List[Tuple[int, int, int, int, int, int, float, float, float, float, bool]] = []
        for u, nbrs in table.cam_adj.items():
            if not nbrs:
                continue
            u_lo, u_hi = cam_slices.get(u, (0, 0))
            if u_hi <= u_lo:
                continue
            t_ua_u = node_ta[u_lo:u_hi]
            t_ub_u = node_tb[u_lo:u_hi]
            for v in nbrs:
                if v == u:
                    continue
                turn_flag = bool(table.is_turn_edge.get((u, v), False))
                if query_type == "convoy" and turn_flag:
                    continue
                snaps_v_all = table.cam_to_snaps.get(v, np.empty(0, dtype=np.int32))
                if len(snaps_v_all) < 2:
                    continue
                mu = table.transit_mean.get((u, v), 22.0)
                sig = table.transit_std.get((u, v), 8.5)
                loc_raw = table.transit_local_std.get((u, v), 1.05)
                turn_loc_pad = 0.45 if turn_flag else 0.0
                loc_cap = 3.15 if turn_flag else 2.95
                loc_sig = min(loc_cap, max(self.min_loc_std, math.hypot(loc_raw, 1.28) + turn_loc_pad))
                half_win = self.gamma_transit * sig
                min_step = max(tau_floor, min(0.28 * mu, max(0.05 * mu, mu - half_win)))
                max_step = max(min_step + 1.5, mu + half_win)

                ts_v_all = table.timestamps[snaps_v_all]
                lo_a = np.searchsorted(ts_v_all, t_ua_u + min_step, side="left")
                hi_a = np.searchsorted(ts_v_all, t_ua_u + max_step, side="right")
                lo_b = np.searchsorted(ts_v_all, t_ub_u + min_step, side="left")
                hi_b = np.searchsorted(ts_v_all, t_ub_u + max_step, side="right")
                shared = np.maximum(0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b))
                first_order_pair_count += int(np.sum((hi_a - lo_a) * (hi_b - lo_b) - shared))

                v_lo, v_hi = cam_slices.get(v, (0, 0))
                if v_hi <= v_lo:
                    continue

                diff_bound = (
                    self.gamma_diff * math.sqrt(2.0) * loc_sig
                    if self.enable_stage2_diff
                    else 1e9
                )
                sw_bound = (
                    min(1.40 * self.max_co_gap, max(diff_bound * 1.85, diff_bound + 2.40))
                    if self.enable_stage2_diff
                    else (2.0 * self.max_co_gap)
                )
                edge_specs.append(
                    (u, v, u_lo, u_hi, v_lo, v_hi, min_step, max_step, diff_bound, sw_bound, turn_flag)
                )

        src_chunks: List[np.ndarray] = []
        dst_chunks: List[np.ndarray] = []
        turn_chunks: List[np.ndarray] = []
        swap_chunks: List[np.ndarray] = []

        max_w_s2 = 384 if self.enable_stage1 else 2048
        for u, v, u_lo, u_hi, v_lo, v_hi, min_step, max_step, diff_bound, sw_bound, turn_flag in edge_specs:
            t_ua = node_ta[u_lo:u_hi]
            t_ub = node_tb[u_lo:u_hi]
            dt_u = node_dt[u_lo:u_hi]
            t_v1 = node_ta[v_lo:v_hi]
            t_v2 = node_tb[v_lo:v_hi]
            dt_v = node_dt[v_lo:v_hi]
            can_split = self.allow_signal_split and (not turn_flag)

            n_u_edge = len(t_ua)
            n_v_edge = len(t_v1)
            u_blk_sz = 8192
            for u_b0 in range(0, n_u_edge, u_blk_sz):
                u_b1 = min(n_u_edge, u_b0 + u_blk_sz)
                t_ua_b = t_ua[u_b0:u_b1]
                p_lo = np.searchsorted(t_v1, t_ua_b + min_step, side="left")
                p_hi = np.searchsorted(t_v1, t_ua_b + max_step, side="right")
                ru_loc, rv = _expand_index_ranges(p_lo, p_hi, max_width=min(n_v_edge + 1, max_w_s2))
                if len(ru_loc) == 0:
                    continue
                ru = u_b0 + ru_loc

                if can_split:
                    max_step_b = np.where(
                        dt_u[ru] <= (self.max_tailgate_gap if query_type == "tailgate" else self.max_co_gap) + 1.0,
                        max_step + self.red_phase_sec,
                        max_step,
                    )
                    min_step_b = np.where(
                        dt_u[ru] > (self.max_tailgate_gap if query_type == "tailgate" else self.max_co_gap) + 1.0,
                        max(tau_floor, min_step - self.red_phase_sec),
                        min_step,
                    )
                else:
                    min_step_b = min_step
                    max_step_b = max_step

                b_ok = (t_v2[rv] >= t_ub[ru] + min_step_b) & (t_v2[rv] <= t_ub[ru] + max_step_b)
                if np.any(b_ok):
                    ru_1 = ru[b_ok]
                    rv_1 = rv[b_ok]
                    raw_diff = np.abs(dt_v[rv_1] - dt_u[ru_1])
                    if self.allow_signal_split:
                        split_diff_bound = max(diff_bound * 2.25, 5.20)
                        gap_lim = (self.max_tailgate_gap if query_type == "tailgate" else self.max_co_gap) + 1.0
                        eff_db = np.where(dt_u[ru_1] > gap_lim, split_diff_bound, diff_bound)
                        diff_ok = (raw_diff <= eff_db) | (
                            np.abs(raw_diff - self.red_phase_sec) <= split_diff_bound
                        )
                    else:
                        split_diff_bound = diff_bound
                        diff_ok = raw_diff <= diff_bound

                    if query_type == "tailgate":
                        pred_ok = (dt_v[rv_1] >= self.min_tailgate_gap) & (dt_v[rv_1] <= self.max_tailgate_gap)
                        if self.allow_signal_split:
                            pred_ok = pred_ok | (
                                (dt_v[rv_1] >= self.min_tailgate_gap + self.red_phase_sec - split_diff_bound)
                                & (dt_v[rv_1] <= self.max_tailgate_gap + self.red_phase_sec + split_diff_bound)
                            )
                    else:
                        pred_ok = dt_v[rv_1] <= self.max_co_gap
                        if self.allow_signal_split:
                            pred_ok = pred_ok | (
                                (dt_v[rv_1] >= max(self.max_co_gap + 0.2, self.red_phase_sec - self.max_co_gap - split_diff_bound))
                                & (dt_v[rv_1] <= self.max_co_gap + self.red_phase_sec + split_diff_bound)
                            )

                    keep_1 = diff_ok & pred_ok
                    if np.any(keep_1):
                        cnt_k1 = int(np.sum(keep_1))
                        src_chunks.append((u_lo + ru_1[keep_1]).astype(np.int32))
                        dst_chunks.append((v_lo + rv_1[keep_1]).astype(np.int32))
                        turn_chunks.append(np.full(cnt_k1, turn_flag, dtype=bool))
                        swap_chunks.append(np.zeros(cnt_k1, dtype=bool))

            if is_symmetric:
                sub_u = np.flatnonzero(dt_u <= sw_bound)
                sub_v = np.flatnonzero((dt_v <= sw_bound) & (dt_v <= self.max_co_gap))
                if len(sub_u) > 0 and len(sub_v) > 0:
                    t_v1_sub = t_v1[sub_v]
                    t_v2_sub = t_v2[sub_v]
                    dt_v_sub = dt_v[sub_v]
                    for s_b0 in range(0, len(sub_u), u_blk_sz):
                        sub_b = sub_u[s_b0 : s_b0 + u_blk_sz]
                        p_lo_sw = np.searchsorted(t_v1_sub, t_ub[sub_b] + min_step, side="left")
                        p_hi_sw = np.searchsorted(t_v1_sub, t_ub[sub_b] + max_step, side="right")
                        idx_su, idx_sv = _expand_index_ranges(p_lo_sw, p_hi_sw, max_width=min(len(sub_v) + 1, max_w_s2))
                        if len(idx_su) > 0:
                            ru_sw = sub_b[idx_su]
                            a_ok = (t_v2_sub[idx_sv] >= t_ua[ru_sw] + min_step) & (t_v2_sub[idx_sv] <= t_ua[ru_sw] + max_step)
                            if np.any(a_ok):
                                ru_2 = ru_sw[a_ok]
                                sv_2 = idx_sv[a_ok]
                                sum_gap = dt_u[ru_2] + dt_v_sub[sv_2]
                                keep_2 = (sum_gap <= sw_bound) & ((dt_u[ru_2] > 0.0) | (dt_v_sub[sv_2] > 0.0))
                                if np.any(keep_2):
                                    cnt_k2 = int(np.sum(keep_2))
                                    src_chunks.append((u_lo + ru_2[keep_2]).astype(np.int32))
                                    dst_chunks.append((v_lo + sub_v[sv_2[keep_2]]).astype(np.int32))
                                    turn_chunks.append(np.full(cnt_k2, turn_flag, dtype=bool))
                                    swap_chunks.append(np.ones(cnt_k2, dtype=bool))
                if can_split:
                    split_sw_bound = max(diff_bound * 2.25, 5.20)
                    sub_u_sp = np.flatnonzero(dt_u <= self.max_co_gap)
                    sub_v_sp = np.flatnonzero(
                        (dt_v >= max(self.max_co_gap + 0.2, self.red_phase_sec - self.max_co_gap - split_sw_bound))
                        & (dt_v <= self.red_phase_sec + split_sw_bound)
                    )
                    if len(sub_u_sp) > 0 and len(sub_v_sp) > 0:
                        tv1_sp = t_v1[sub_v_sp]
                        tv2_sp = t_v2[sub_v_sp]
                        dtv_sp = dt_v[sub_v_sp]
                        p_lo_s2 = np.searchsorted(tv1_sp, t_ub[sub_u_sp] + min_step, side="left")
                        p_hi_s2 = np.searchsorted(tv1_sp, t_ub[sub_u_sp] + max_step, side="right")
                        isu2, isv2 = _expand_index_ranges(p_lo_s2, p_hi_s2, max_width=min(len(sub_v_sp) + 1, 256))
                        if len(isu2) > 0:
                            ru_s2 = sub_u_sp[isu2]
                            a_ok_s2 = (tv2_sp[isv2] >= t_ua[ru_s2] + min_step) & (
                                tv2_sp[isv2] <= t_ua[ru_s2] + max_step + self.red_phase_sec
                            )
                            if np.any(a_ok_s2):
                                ru_s2 = ru_s2[a_ok_s2]
                                isv2 = isv2[a_ok_s2]
                                keep_s2 = np.abs((dt_u[ru_s2] + dtv_sp[isv2]) - self.red_phase_sec) <= split_sw_bound
                                if np.any(keep_s2):
                                    cnt_ks2 = int(np.sum(keep_s2))
                                    src_chunks.append((u_lo + ru_s2[keep_s2]).astype(np.int32))
                                    dst_chunks.append((v_lo + sub_v_sp[isv2[keep_s2]]).astype(np.int32))
                                    turn_chunks.append(np.full(cnt_ks2, turn_flag, dtype=bool))
                                    swap_chunks.append(np.ones(cnt_ks2, dtype=bool))

        if src_chunks:
            intra_edge_src = np.concatenate(src_chunks)
            intra_edge_dst = np.concatenate(dst_chunks)
            intra_edge_turn = np.concatenate(turn_chunks)
            intra_edge_swap = np.concatenate(swap_chunks)
            if compact_cpu_stage3:
                del src_chunks, dst_chunks, turn_chunks, swap_chunks
        else:
            intra_edge_src = np.empty(0, dtype=np.int32)
            intra_edge_dst = np.empty(0, dtype=np.int32)
            intra_edge_turn = np.empty(0, dtype=bool)
            intra_edge_swap = np.empty(0, dtype=bool)

        converge_in_cams: Optional[Dict[int, List[Tuple[int, float, float]]]] = None
        valid_merge_mask = np.zeros(m_intra, dtype=bool)
        req_k_dp = max(1, min_hops_k - 1) if query_type == "converge" else min_hops_k

        if query_type == "converge":
            converge_in_cams = {}
            in_edges_by_v: Dict[int, List[int]] = {}
            for u_c, nbrs in table.cam_adj.items():
                for v_c in nbrs:
                    if v_c != u_c:
                        in_edges_by_v.setdefault(int(v_c), []).append(int(u_c))

            for v_c, u_raw_list in in_edges_by_v.items():
                u_sorted = sorted(set(u_raw_list))
                if len(u_sorted) < 2:
                    continue
                specs: List[Tuple[int, float, float]] = []
                for u_c in u_sorted:
                    snaps_u = table.cam_to_snaps.get(u_c, np.empty(0, dtype=np.int32))
                    if len(snaps_u) == 0:
                        continue
                    mu_u = table.transit_mean.get((u_c, v_c), 22.0)
                    sig_u = table.transit_std.get((u_c, v_c), 8.5)
                    min_u = max(tau_floor, min(0.28 * mu_u, max(0.05 * mu_u, mu_u - self.gamma_transit * sig_u)))
                    max_u = max(min_u + 1.5, mu_u + self.gamma_transit * sig_u)
                    specs.append((u_c, min_u, max_u))
                if len(specs) < 2:
                    continue
                if req_k_dp >= 2:
                    spec_u_set = {int(s_it[0]) for s_it in specs}
                    if req_k_dp >= 3:
                        has_valid_cor = any(
                            int(w1) != v_c
                            and len(spec_u_set - {int(w1)}) >= 2
                            and any(
                                int(w2) != int(w1)
                                and int(w2) != v_c
                                and len(spec_u_set - {int(w1), int(w2)}) >= 2
                                for w2 in table.cam_adj.get(int(w1), [])
                            )
                            for w1 in table.cam_adj.get(v_c, [])
                        )
                    else:
                        has_valid_cor = any(
                            int(w_out) != v_c and len(spec_u_set - {int(w_out)}) >= 2
                            for w_out in table.cam_adj.get(v_c, [])
                        )
                    if not has_valid_cor:
                        continue
                converge_in_cams[v_c] = specs

                v_lo, v_hi = cam_slices.get(v_c, (0, 0))
                if v_hi <= v_lo:
                    continue
                t_m1 = node_ta[v_lo:v_hi]
                t_m2 = node_tb[v_lo:v_hi]
                n_mv = len(t_m1)
                cnt_m1 = np.zeros(n_mv, dtype=np.int32)
                cnt_m2 = np.zeros(n_mv, dtype=np.int32)
                both_m = np.zeros(n_mv, dtype=np.int32)

                for u_c, min_u, max_u in specs:
                    ts_u = table.timestamps[table.cam_to_snaps[u_c]]
                    l1 = np.searchsorted(ts_u, t_m1 - max_u, side="left")
                    r1 = np.searchsorted(ts_u, t_m1 - min_u, side="right")
                    l2 = np.searchsorted(ts_u, t_m2 - max_u, side="left")
                    r2 = np.searchsorted(ts_u, t_m2 - min_u, side="right")
                    ok1 = r1 > l1
                    ok2 = r2 > l2
                    cnt_m1 += ok1.astype(np.int32)
                    cnt_m2 += ok2.astype(np.int32)
                    both_m += (ok1 & ok2).astype(np.int32)

                valid_merge_mask[v_lo:v_hi] = (
                    (cnt_m1 >= 1)
                    & (cnt_m2 >= 1)
                    & ~((cnt_m1 == 1) & (cnt_m2 == 1) & (both_m == 1))
                )

        full_cam_a = node_cam
        full_cam_b = node_cam
        full_sa = node_sa
        full_sb = node_sb
        full_dt = node_dt
        m_total = m_intra
        edge_src = intra_edge_src
        edge_dst = intra_edge_dst
        edge_turn = intra_edge_turn
        edge_swap = intra_edge_swap
        if compact_cpu_stage3:
            del intra_edge_src, intra_edge_dst, intra_edge_turn, intra_edge_swap

        stage2_pair_count = int(len(edge_src))
        t2_end = time.perf_counter()
        stage2_ms = (t2_end - t2_start) * 1000.0

        # Stage 3: Compact CSR 2-cycle-free hop-capacity and turn-topology pruning
        t3_start = time.perf_counter()
        if m_total > 1:
            node_keys_64 = (full_sa.astype(np.int64) << 32) | (full_sb.astype(np.int64) & 0xFFFFFFFF)
            node_perm = np.argsort(node_keys_64)
            old_to_new = np.empty(m_total, dtype=np.int32)
            old_to_new[node_perm] = np.arange(m_total, dtype=np.int32)
            full_cam_a = full_cam_a[node_perm]
            full_cam_b = full_cam_a if compact_cpu_stage3 else full_cam_b[node_perm]
            full_sa = full_sa[node_perm]
            full_sb = full_sb[node_perm]
            full_dt = full_dt[node_perm]
            if query_type == "converge":
                valid_merge_mask = valid_merge_mask[node_perm]
            if len(edge_src) > 0:
                edge_src = old_to_new[edge_src]
                edge_dst = old_to_new[edge_dst]
            if compact_cpu_stage3:
                del node_keys_64, node_perm, old_to_new

        h0_fwd = np.ones(m_total, dtype=np.int32)
        h0_fwd_cam = np.full(m_total, -1, dtype=np.int32)
        h0_fwd_sec = np.ones(m_total, dtype=np.int32)
        h1_fwd = np.zeros(m_total, dtype=np.int32)
        h1_fwd_cam = np.full(m_total, -1, dtype=np.int32)
        h1_fwd_sec = np.zeros(m_total, dtype=np.int32)

        def _build_groups_from_sorted(sk_nc: np.ndarray, nodes_s: np.ndarray, cams_s: np.ndarray):
            if len(sk_nc) == 0:
                empty_i = np.empty(0, dtype=np.int32)
                return empty_i, empty_i, empty_i, empty_i, empty_i
            g_brks = np.flatnonzero(sk_nc[1:] != sk_nc[:-1]) + 1
            g_starts = np.concatenate(([0], g_brks))
            g_nodes = nodes_s[g_starts]
            g_cams = cams_s[g_starts]
            u_brks = np.flatnonzero(g_nodes[1:] != g_nodes[:-1]) + 1
            u_starts = np.concatenate(([0], u_brks))
            uniq_n = g_nodes[u_starts]
            return g_starts, g_nodes, g_cams, u_starts, uniq_n

        def _prep_csr_groups(nodes: np.ndarray, cams: np.ndarray):
            if len(nodes) == 0:
                empty_i = np.empty(0, dtype=np.int32)
                return empty_i, empty_i, empty_i, empty_i, empty_i, empty_i
            if m_total < (1 << 21) and table.num_cameras < 1024:
                key_nc = (nodes.astype(np.uint32) << np.uint32(10)) | cams.astype(np.uint32)
            else:
                key_nc = (nodes.astype(np.int64) << 16) | (cams.astype(np.int64) & 0xFFFF)
            ord_n = np.argsort(key_nc)
            g_starts, g_nodes, g_cams, u_starts, uniq_n = _build_groups_from_sorted(
                key_nc[ord_n], nodes[ord_n], cams[ord_n]
            )
            return ord_n, g_starts, g_nodes, g_cams, u_starts, uniq_n

        def _relax_two_best_csr(
            base_floor: np.ndarray,
            cur_best: np.ndarray,
            cur_sec: np.ndarray,
            ord_n: Optional[np.ndarray],
            g_starts: np.ndarray,
            g_nodes: np.ndarray,
            g_cams: np.ndarray,
            u_starts: np.ndarray,
            uniq_n: np.ndarray,
            cand_vals: np.ndarray,
            pre_grouped: bool = False,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
            if len(g_starts) == 0:
                return base_floor.copy(), np.full(len(base_floor), -1, dtype=np.int32), base_floor.copy(), False
            if pre_grouped:
                cv_g = cand_vals
            else:
                cv_ordered = cand_vals if ord_n is None else cand_vals[ord_n]
                cv_g = np.maximum.reduceat(cv_ordered, g_starts)
            bf_g = base_floor[g_nodes]
            max_u = np.maximum.reduceat(cv_g, u_starts)
            nb = base_floor.copy()
            nb[uniq_n] = np.maximum(nb[uniq_n], max_u)

            hits = (cv_g == nb[g_nodes]) & (cv_g > bf_g)
            min_c_u = np.minimum.reduceat(np.where(hits, g_cams, 1 << 29), u_starts)
            max_c_u = np.maximum.reduceat(np.where(hits, g_cams, -1), u_starts)

            nc = np.full(len(base_floor), -1, dtype=np.int32)
            has_h = max_c_u >= 0
            nc[uniq_n[has_h]] = min_c_u[has_h]

            cv_alt = np.where(g_cams != nc[g_nodes], cv_g, bf_g)
            sec_u = np.maximum.reduceat(cv_alt, u_starts)
            ns = base_floor.copy()
            ns[uniq_n] = np.maximum(ns[uniq_n], sec_u)

            changed = (not np.array_equal(nb, cur_best)) or (not np.array_equal(ns, cur_sec))
            return nb, nc, ns, changed

        if self.enable_stage3_hop and (stage2_pair_count > 0 or (query_type == "converge" and req_k_dp == 1)):
            if stage2_pair_count > 0 and req_k_dp > 1:
                n_hops_req = req_k_dp - 1
                rf_layers = [np.ones(m_total, dtype=bool)]
                for _ in range(n_hops_req):
                    prev_rf = rf_layers[-1]
                    nxt_rf = np.zeros(m_total, dtype=bool)
                    nxt_rf[edge_src[prev_rf[edge_dst]]] = True
                    rf_layers.append(nxt_rf)
                rb_cur = (valid_merge_mask & rf_layers[n_hops_req]) if query_type == "converge" else rf_layers[n_hops_req].copy()
                pre_keep = np.zeros(len(edge_src), dtype=bool)
                for d_step in range(1, n_hops_req + 1):
                    step_m = rb_cur[edge_src] & rf_layers[n_hops_req - d_step][edge_dst]
                    pre_keep |= step_m
                    if d_step < n_hops_req:
                        nxt_rb = np.zeros(m_total, dtype=bool)
                        nxt_rb[edge_dst[step_m]] = True
                        rb_cur = nxt_rb
                if not pre_keep.all():
                    edge_src = edge_src[pre_keep]
                    edge_dst = edge_dst[pre_keep]
                    edge_turn = edge_turn[pre_keep]
                    edge_swap = edge_swap[pre_keep]
                if compact_cpu_stage3:
                    del rf_layers, rb_cur, pre_keep

            n_active_s2 = int(len(edge_src))
            if n_active_s2 > 1:
                v_cams_raw = full_cam_a[edge_dst]
                if m_total < (1 << 21) and table.num_cameras < 1024:
                    src_key = (edge_src.astype(np.uint32) << np.uint32(10)) | v_cams_raw.astype(np.uint32)
                    dst_flags = (
                        (edge_dst.astype(np.uint32) << np.uint32(2))
                        | (edge_turn.astype(np.uint32) << np.uint32(1))
                        | edge_swap.astype(np.uint32)
                    )
                    if compact_cpu_stage3:
                        del edge_src, edge_dst, edge_turn, edge_swap, v_cams_raw
                    ord_pre = np.argsort(src_key)
                    src_key_s = src_key[ord_pre]
                    df_s = dst_flags[ord_pre]
                    del dst_flags
                    edge_src = (src_key_s >> np.uint32(10)).astype(np.int32)
                    v_cams_e = (src_key_s & np.uint32(0x3FF)).astype(np.int32)
                    edge_dst = (df_s >> np.uint32(2)).astype(np.int32)
                    edge_turn = (df_s & np.uint32(2)) != 0
                    edge_swap = (df_s & np.uint32(1)) != 0
                    del df_s
                else:
                    src_key = (edge_src.astype(np.int64) << 16) | (v_cams_raw.astype(np.int64) & 0xFFFF)
                    ord_pre = np.argsort(src_key)
                    src_key_s = src_key[ord_pre]
                    edge_src = edge_src[ord_pre]
                    edge_dst = edge_dst[ord_pre]
                    edge_turn = edge_turn[ord_pre]
                    edge_swap = edge_swap[ord_pre]
                    v_cams_e = v_cams_raw[ord_pre]
                gs_src, gn_src, gc_src, us_src, uniq_src = _build_groups_from_sorted(src_key_s, edge_src, v_cams_e)
                if compact_cpu_stage3:
                    del src_key_s, src_key, ord_pre
            elif n_active_s2 == 1:
                v_cams_e = full_cam_a[edge_dst]
                gs_src = np.zeros(1, dtype=np.int32)
                gn_src = edge_src.copy()
                gc_src = v_cams_e.copy()
                us_src = np.zeros(1, dtype=np.int32)
                uniq_src = edge_src.copy()
            else:
                v_cams_e = np.empty(0, dtype=np.int32)
                gs_src = gn_src = gc_src = us_src = uniq_src = np.empty(0, dtype=np.int32)

            u_cams_e = full_cam_a[edge_src]
            ones_base = np.ones(m_total, dtype=np.int32)
            zeros_base = np.zeros(m_total, dtype=np.int32)

            if n_active_s2 > 0 and req_k_dp > 1:
                for step_f in range(req_k_dp - 1):
                    if step_f == 0 and query_type != "tailgate":
                        cv_g0 = np.full(len(gs_src), min(req_k_dp, 2), dtype=np.int32)
                        nxt_h0, nxt_c0, nxt_s0, ch0 = _relax_two_best_csr(
                            ones_base, h0_fwd, h0_fwd_sec, None, gs_src, gn_src, gc_src, us_src, uniq_src, cv_g0, pre_grouped=True
                        )
                        changed = ch0
                        h0_fwd, h0_fwd_cam, h0_fwd_sec = nxt_h0, nxt_c0, nxt_s0
                        if not changed:
                            break
                        continue
                    eff_dst_h0 = np.where(h0_fwd_cam[edge_dst] == u_cams_e, h0_fwd_sec[edge_dst], h0_fwd[edge_dst])
                    cand_f0 = np.minimum(req_k_dp, 1 + eff_dst_h0)
                    nxt_h0, nxt_c0, nxt_s0, ch0 = _relax_two_best_csr(
                        ones_base, h0_fwd, h0_fwd_sec, None, gs_src, gn_src, gc_src, us_src, uniq_src, cand_f0
                    )
                    if query_type == "tailgate":
                        eff_dst_h1 = np.where(h1_fwd_cam[edge_dst] == u_cams_e, h1_fwd_sec[edge_dst], h1_fwd[edge_dst])
                        cand_t = np.where(
                            edge_turn,
                            cand_f0,
                            np.where(eff_dst_h1 > 0, np.minimum(req_k_dp, 1 + eff_dst_h1), 0),
                        )
                        nxt_h1, nxt_c1, nxt_s1, ch1 = _relax_two_best_csr(
                            zeros_base, h1_fwd, h1_fwd_sec, None, gs_src, gn_src, gc_src, us_src, uniq_src, cand_t
                        )
                        changed = ch0 or ch1
                        h0_fwd, h0_fwd_cam, h0_fwd_sec = nxt_h0, nxt_c0, nxt_s0
                        h1_fwd, h1_fwd_cam, h1_fwd_sec = nxt_h1, nxt_c1, nxt_s1
                    else:
                        changed = ch0
                        h0_fwd, h0_fwd_cam, h0_fwd_sec = nxt_h0, nxt_c0, nxt_s0
                    if not changed:
                        break

            if query_type == "converge":
                is_root = valid_merge_mask & (h0_fwd >= req_k_dp)
            elif query_type == "tailgate":
                is_root = h1_fwd >= req_k_dp
            else:
                is_root = h0_fwd >= req_k_dp

            b0_floor = np.where(is_root, 1, 0).astype(np.int32)
            h0_bwd = b0_floor.copy()
            h0_bwd_cam = np.full(m_total, -1, dtype=np.int32)
            h0_bwd_sec = b0_floor.copy()
            h1_bwd = np.zeros(m_total, dtype=np.int32)
            h1_bwd_cam = np.full(m_total, -1, dtype=np.int32)
            h1_bwd_sec = np.zeros(m_total, dtype=np.int32)

            if n_active_s2 > 0 and req_k_dp > 1:
                eff_dst_h0 = np.where(h0_fwd_cam[edge_dst] == u_cams_e, h0_fwd_sec[edge_dst], h0_fwd[edge_dst])
                eff_dst_h1 = (
                    np.where(h1_fwd_cam[edge_dst] == u_cams_e, h1_fwd_sec[edge_dst], h1_fwd[edge_dst])
                    if query_type == "tailgate"
                    else zeros_base[:0]
                )

                def _relax_sparse_dst(
                    base_floor: np.ndarray,
                    cur_best: np.ndarray,
                    cur_sec: np.ndarray,
                    cand_vals: np.ndarray,
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
                    if compact_cpu_stage3:
                        return _reduce_destination_depths(edge_dst, u_cams_e, cand_vals, base_floor, cur_best, cur_sec)
                    nz = np.flatnonzero(cand_vals > base_floor[edge_dst])
                    if len(nz) == 0:
                        return base_floor.copy(), np.full(len(base_floor), -1, dtype=np.int32), base_floor.copy(), False
                    d_nz = edge_dst[nz]
                    c_nz = u_cams_e[nz]
                    v_nz = cand_vals[nz]
                    o_d, g_s, g_n, g_c, u_s, u_n = _prep_csr_groups(d_nz, c_nz)
                    return _relax_two_best_csr(base_floor, cur_best, cur_sec, o_d, g_s, g_n, g_c, u_s, u_n, v_nz)

                for _ in range(max(0, req_k_dp - 2)):
                    eff_src_b0 = np.where(h0_bwd_cam[edge_src] == v_cams_e, h0_bwd_sec[edge_src], h0_bwd[edge_src])
                    if query_type == "tailgate":
                        eff_src_b1 = np.where(h1_bwd_cam[edge_src] == v_cams_e, h1_bwd_sec[edge_src], h1_bwd[edge_src])
                        best_u = np.maximum(eff_src_b0, eff_src_b1)

                        ok_turn_edge = edge_turn & (best_u > 0) & (best_u < req_k_dp) & (best_u + eff_dst_h0 >= req_k_dp)
                        ok_prev_turn = (~edge_turn) & (eff_src_b1 > 0) & (eff_src_b1 < req_k_dp) & (eff_src_b1 + eff_dst_h0 >= req_k_dp)
                        ok_fut_turn = (~edge_turn) & (eff_src_b0 > 0) & (eff_src_b0 < req_k_dp) & (eff_dst_h1 > 0) & (eff_src_b0 + eff_dst_h1 >= req_k_dp)

                        cand_b1 = np.where(
                            ok_turn_edge,
                            np.minimum(req_k_dp - 1, best_u + 1),
                            np.where(ok_prev_turn, np.minimum(req_k_dp - 1, eff_src_b1 + 1), 0),
                        )
                        cand_b0 = np.where(ok_fut_turn, np.minimum(req_k_dp - 1, eff_src_b0 + 1), 0)
                        nxt_b0, nxt_bc0, nxt_bs0, cb0 = _relax_sparse_dst(b0_floor, h0_bwd, h0_bwd_sec, cand_b0)
                        nxt_b1, nxt_bc1, nxt_bs1, cb1 = _relax_sparse_dst(zeros_base, h1_bwd, h1_bwd_sec, cand_b1)
                        changed = cb0 or cb1
                        h0_bwd, h0_bwd_cam, h0_bwd_sec = nxt_b0, nxt_bc0, nxt_bs0
                        h1_bwd, h1_bwd_cam, h1_bwd_sec = nxt_b1, nxt_bc1, nxt_bs1
                    else:
                        ok_e = (eff_src_b0 > 0) & (eff_src_b0 < req_k_dp) & (eff_src_b0 + eff_dst_h0 >= req_k_dp)
                        cand_b0 = np.where(ok_e, np.minimum(req_k_dp - 1, eff_src_b0 + 1), 0)
                        nxt_b0, nxt_bc0, nxt_bs0, changed = _relax_sparse_dst(b0_floor, h0_bwd, h0_bwd_sec, cand_b0)
                        h0_bwd, h0_bwd_cam, h0_bwd_sec = nxt_b0, nxt_bc0, nxt_bs0
                    if not changed:
                        break

                eff_src_b0 = np.where(h0_bwd_cam[edge_src] == v_cams_e, h0_bwd_sec[edge_src], h0_bwd[edge_src])
                if query_type == "tailgate":
                    eff_src_b1 = np.where(h1_bwd_cam[edge_src] == v_cams_e, h1_bwd_sec[edge_src], h1_bwd[edge_src])
                    best_u = np.maximum(eff_src_b0, eff_src_b1)
                    edge_keep = (
                        (edge_turn & (best_u > 0) & (best_u < req_k_dp) & (best_u + eff_dst_h0 >= req_k_dp))
                        | ((~edge_turn) & (eff_src_b1 > 0) & (eff_src_b1 < req_k_dp) & (eff_src_b1 + eff_dst_h0 >= req_k_dp))
                        | ((~edge_turn) & (eff_src_b0 > 0) & (eff_src_b0 < req_k_dp) & (eff_dst_h1 > 0) & (eff_src_b0 + eff_dst_h1 >= req_k_dp))
                    )
                else:
                    edge_keep = (eff_src_b0 > 0) & (eff_src_b0 < req_k_dp) & (eff_src_b0 + eff_dst_h0 >= req_k_dp)
            else:
                edge_keep = np.zeros(n_active_s2, dtype=bool)
        else:
            if stage2_pair_count > 1:
                vc_raw0 = full_cam_a[edge_dst]
                sk0 = (edge_src.astype(np.int64) << 16) | (vc_raw0.astype(np.int64) & 0xFFFF)
                op0 = np.argsort(sk0)
                edge_src = edge_src[op0]
                edge_dst = edge_dst[op0]
                edge_turn = edge_turn[op0]
                edge_swap = edge_swap[op0]
            h0_fwd = np.full(m_total, req_k_dp, dtype=np.int32)
            h1_fwd = np.full(m_total, req_k_dp, dtype=np.int32)
            is_root = valid_merge_mask if query_type == "converge" else np.ones(m_total, dtype=bool)
            edge_keep = np.ones(len(edge_src), dtype=bool)

        s2_edge_bytes = int(edge_src.nbytes + edge_dst.nbytes)
        surv_src = edge_src[edge_keep]
        surv_dst = edge_dst[edge_keep]
        surv_turn = edge_turn[edge_keep]
        surv_swap = edge_swap[edge_keep]
        stage3_pair_count = int(len(surv_src))
        if compact_cpu_stage3:
            del edge_src, edge_dst, edge_turn, edge_swap, edge_keep

        csr_data: Optional[Dict[str, Any]] = None
        cand_root_pairs = np.empty((0, 2), dtype=np.int32)
        snap_mask = np.zeros(table.num_snapshots, dtype=bool)

        if stage3_pair_count > 0 or (query_type == "converge" and req_k_dp == 1 and np.any(is_root)):
            if not self.enable_stage3_hop:
                act_mask = np.ones(m_total, dtype=bool)
            else:
                act_mask = np.zeros(m_total, dtype=bool)
                if stage3_pair_count > 0:
                    act_mask[surv_src] = True
                    act_mask[surv_dst] = True
            if query_type == "converge" and req_k_dp == 1:
                act_mask |= is_root
            active_nodes = np.flatnonzero(act_mask).astype(np.int32)

            snap_mask[full_sa[active_nodes]] = True
            snap_mask[full_sb[active_nodes]] = True

            act_keys_uniq = (full_sa[active_nodes].astype(np.int64) << 32) | (
                full_sb[active_nodes].astype(np.int64) & 0xFFFFFFFF
            )
            act_h0 = h0_fwd[active_nodes]
            act_h1 = h1_fwd[active_nodes] if query_type == "tailgate" else np.empty(0, dtype=np.int32)

            if stage3_pair_count > 0:
                s_src = surv_src
                s_dst = surv_dst
                s_turn = surv_turn
                s_swap = surv_swap
                s_vcam = full_cam_a[s_dst]

                va_all = np.where(s_swap, full_sb[s_dst], full_sa[s_dst])
                vb_all = np.where(s_swap, full_sa[s_dst], full_sb[s_dst])
                if compact_cpu_stage3:
                    del s_dst, s_swap, surv_dst, surv_swap

                grp_breaks = np.flatnonzero((s_src[1:] != s_src[:-1]) | (s_vcam[1:] != s_vcam[:-1])) + 1
                grp_starts = np.concatenate(([0], grp_breaks))
                grp_ends = np.concatenate((grp_breaks, [stage3_pair_count]))
                grp_src_nodes = s_src[grp_starts]
                grp_ukeys = (full_sa[grp_src_nodes].astype(np.int64) << 32) | (
                    full_sb[grp_src_nodes].astype(np.int64) & 0xFFFFFFFF
                )

                uk_breaks = np.flatnonzero(grp_ukeys[1:] != grp_ukeys[:-1]) + 1
                ukey_grp_starts = np.concatenate(([0], uk_breaks))
                ukey_grp_ends = np.concatenate((uk_breaks, [len(grp_ukeys)]))
                ukey_uniq = grp_ukeys[ukey_grp_starts]
            else:
                ukey_uniq = np.empty(0, dtype=np.int64)
                ukey_grp_starts = np.empty(0, dtype=np.int32)
                ukey_grp_ends = np.empty(0, dtype=np.int32)
                grp_starts = np.empty(0, dtype=np.int32)
                grp_ends = np.empty(0, dtype=np.int32)
                s_src = np.empty(0, dtype=np.int32)
                s_vcam = np.empty(0, dtype=np.int32)
                s_turn = np.empty(0, dtype=bool)
                va_all = np.empty(0, dtype=np.int32)
                vb_all = np.empty(0, dtype=np.int32)

            csr_data = {
                "row_ptr": grp_starts,
                "col_idx": va_all,
                "act_keys_uniq": act_keys_uniq,
                "act_h0": act_h0,
                "act_h1": act_h1,
                "ukey_uniq": ukey_uniq,
                "ukey_grp_starts": ukey_grp_starts,
                "ukey_grp_ends": ukey_grp_ends,
                "grp_starts": grp_starts,
                "grp_ends": grp_ends,
                "s_src": s_src,
                "s_vcam": s_vcam,
                "s_turn": s_turn,
                "va_all": va_all,
                "vb_all": vb_all,
                "full_cam_a": full_cam_a,
                "full_cam_b": full_cam_b,
                "full_sa": full_sa,
                "full_sb": full_sb,
                "full_dt": full_dt,
            }

            if req_k_dp > 1:
                has_out = np.zeros(m_total, dtype=bool)
                has_out[s_src] = True
                root_nd = np.flatnonzero(is_root & has_out)
            else:
                root_nd = np.flatnonzero(is_root)

            if len(root_nd) > 0:
                r_sa = full_sa[root_nd]
                r_sb = full_sb[root_nd]
                r_dt = full_dt[root_nd]
                if query_type == "tailgate":
                    dt_ok = (r_dt >= self.min_tailgate_gap - 0.1) & (r_dt <= self.max_tailgate_gap + 0.2)
                else:
                    dt_ok = np.abs(r_dt) <= self.max_co_gap + 0.1
                r_sa = r_sa[dt_ok]
                r_sb = r_sb[dt_ok]
                if len(r_sa) > 0:
                    ord_rt = np.argsort(table.timestamps[r_sa], kind="mergesort")
                    cand_root_pairs = np.column_stack((r_sa[ord_rt], r_sb[ord_rt])).astype(np.int32)

                    if query_type == "converge" and converge_in_cams:
                        r_cams = table.camera_ids[cand_root_pairs[:, 0]]
                        ord_rc = np.argsort(r_cams, kind="mergesort")
                        rc_s = r_cams[ord_rc]
                        rc_brks = np.flatnonzero(rc_s[1:] != rc_s[:-1]) + 1
                        rc_starts = np.concatenate(([0], rc_brks))
                        rc_ends = np.concatenate((rc_brks, [len(rc_s)]))
                        for g_i in range(len(rc_starts)):
                            v_c = int(rc_s[rc_starts[g_i]])
                            specs = converge_in_cams.get(v_c)
                            if not specs:
                                continue
                            sub_roots = cand_root_pairs[ord_rc[rc_starts[g_i] : rc_ends[g_i]]]
                            t_r1 = table.timestamps[sub_roots[:, 0]]
                            t_r2 = table.timestamps[sub_roots[:, 1]]
                            t_min_r = float(t_r1[0])
                            t_max_r = float(np.max(t_r2))
                            for u_c, min_u, max_u in specs:
                                snaps_u = table.cam_to_snaps[u_c]
                                ts_u = table.timestamps[snaps_u]
                                n_tsu = len(ts_u)
                                if n_tsu == 0 or ts_u[-1] < t_min_r - max_u or ts_u[0] > t_max_r - min_u:
                                    continue
                                l1 = np.searchsorted(ts_u, t_r1 - max_u, side="left")
                                h1 = np.searchsorted(ts_u, t_r1 - min_u, side="right")
                                l2 = np.searchsorted(ts_u, t_r2 - max_u, side="left")
                                h2 = np.searchsorted(ts_u, t_r2 - min_u, side="right")
                                v1_m = h1 > l1
                                v2_m = h2 > l2
                                if v1_m.any() or v2_m.any():
                                    diff_u = np.zeros(n_tsu + 1, dtype=np.int64)
                                    if v1_m.any():
                                        diff_u += np.bincount(l1[v1_m], minlength=n_tsu + 1)
                                        diff_u -= np.bincount(h1[v1_m], minlength=n_tsu + 1)
                                    if v2_m.any():
                                        diff_u += np.bincount(l2[v2_m], minlength=n_tsu + 1)
                                        diff_u -= np.bincount(h2[v2_m], minlength=n_tsu + 1)
                                    snap_mask[snaps_u[np.cumsum(diff_u[:-1]) > 0]] = True

            surviving_snap_ids = np.flatnonzero(snap_mask).astype(np.int32)
        else:
            surviving_snap_ids = np.empty(0, dtype=np.int32)

        unique_surviving_snaps = int(len(surviving_snap_ids))
        t3_end = time.perf_counter()
        stage3_ms = (t3_end - t3_start) * 1000.0

        stage1_surviving = max(stage2_pair_count, first_order_pair_count)
        raw_transitions = max(raw_transitions, stage1_surviving)
        s1_pct = 100.0 * (1.0 - min(1.0, stage1_surviving / float(raw_transitions)))
        s2_pct = 100.0 * (1.0 - min(1.0, stage2_pair_count / float(raw_transitions)))
        s3_pct = 100.0 * (1.0 - min(1.0, stage3_pair_count / float(raw_transitions)))

        working_bytes = int(
            full_sa.nbytes
            + full_sb.nbytes
            + full_dt.nbytes
            + s2_edge_bytes
            + h0_fwd.nbytes
            + surviving_snap_ids.nbytes
        )

        return PushdownResult(
            query_type=query_type,
            min_hops_k=min_hops_k,
            raw_pair_transitions=raw_transitions,
            stage1_surviving_transitions=stage1_surviving,
            stage2_first_order_transitions=stage1_surviving,
            stage2_surviving_transitions=stage2_pair_count,
            stage3_surviving_transitions=stage3_pair_count,
            stage1_pruning_pct=round(s1_pct, 4),
            stage2_pruning_pct=round(s2_pct, 4),
            stage3_pruning_pct=round(s3_pct, 4),
            total_pruning_pct=round(s3_pct, 4),
            stage1_time_ms=round(stage1_ms, 3),
            stage2_time_ms=round(stage2_ms, 3),
            stage3_time_ms=round(stage3_ms, 3),
            total_pushdown_time_ms=round(stage1_ms + stage2_ms + stage3_ms, 3),
            unique_surviving_snaps=unique_surviving_snaps,
            surviving_snap_ids=surviving_snap_ids,
            gamma_diff=self.gamma_diff,
            max_co_gap=self.max_co_gap,
            min_tailgate_gap=self.min_tailgate_gap,
            max_tailgate_gap=self.max_tailgate_gap,
            min_transit_floor_sec=self.min_transit_floor_sec,
            link_calibration_ms=round(cal_ms, 3),
            working_bytes=working_bytes,
            candidate_root_pairs=cand_root_pairs,
            converge_in_cams=converge_in_cams,
            _seed_arrays=(node_cam, node_sa, node_sb, node_ta, node_tb),
            _csr_data=csr_data,
        )


__all__ = [
    "PushdownConfig",
    "IntraCamPairSeed",
    "CrossCamCandidateTransition",
    "PushdownResult",
    "Stage1BucketIndex",
    "ThreeStagePredicatePushdown",
]
