"""Camera road-graph, detection archive, and reference witness loader."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np

from schema import (
    CameraRoadGraph,
    CoMovementQueryWorkload,
    GroundTruthPair,
    RoadEdge,
    UnmaterializedVideoTable,
)

ARCHIVE_SPECS: Dict[str, Tuple[str, int]] = {
    "CityFlowV2": ("cityflow_v2.npz", 4),
    "VeRi-776": ("veri776.npz", 3),
    "SZ-Traffic": ("sz_traffic_main.npz", 4),
    "TownSim-MC": ("townsim_mc.npz", 4),
}

OPERATORS: Tuple[str, ...] = ("convoy", "tailgate", "converge")

_CANONICAL_NAMES: Dict[str, str] = {
    "cityflowv2": "CityFlowV2",
    "cityflow_v2": "CityFlowV2",
    "veri-776": "VeRi-776",
    "veri776": "VeRi-776",
    "sz-traffic": "SZ-Traffic",
    "sz_traffic": "SZ-Traffic",
    "townsim-mc": "TownSim-MC",
    "townsim_mc": "TownSim-MC",
}


def resolve_dataset_name(dataset_name: str) -> str:
    """Resolve a dataset identifier to its canonical benchmark key."""
    if dataset_name in ARCHIVE_SPECS:
        return dataset_name
    key = str(dataset_name).strip().lower()
    if key in _CANONICAL_NAMES:
        return _CANONICAL_NAMES[key]
    raise ValueError(
        f"Unknown dataset {dataset_name!r}. Supported datasets: {tuple(ARCHIVE_SPECS)}"
    )


def deserialize_road_graph(z: Any, num_cameras: int) -> CameraRoadGraph:
    """Deserialize directed road-network edges and travel-time priors from an archive."""
    cam_adj: Dict[int, List[int]] = {c: [] for c in range(num_cameras)}
    transit_mean: Dict[Tuple[int, int], float] = {}
    transit_std: Dict[Tuple[int, int], float] = {}
    transit_local_std: Dict[Tuple[int, int], float] = {}
    is_turn_edge: Dict[Tuple[int, int], bool] = {}
    edge_dist_m: Dict[Tuple[int, int], float] = {}
    edges: List[RoadEdge] = []

    edges_u = z["edges_u"].astype(np.int32)
    edges_v = z["edges_v"].astype(np.int32)
    e_mean = z["edges_mean"].astype(np.float64)
    e_std = z["edges_std"].astype(np.float64)
    e_loc = z["edges_local_std"].astype(np.float64)
    e_turn = z["edges_is_turn"].astype(bool)
    e_dist = (
        z["edges_dist_m"].astype(np.float64)
        if "edges_dist_m" in z.files
        else (e_mean * 13.5)
    )

    for u, v, mu, sig, loc_s, trn, dm in zip(
        edges_u, edges_v, e_mean, e_std, e_loc, e_turn, e_dist
    ):
        ui, vi = int(u), int(v)
        mf, sf, lf, tf, df = float(mu), float(sig), float(loc_s), bool(trn), float(dm)
        cam_adj.setdefault(ui, []).append(vi)
        transit_mean[(ui, vi)] = mf
        transit_std[(ui, vi)] = sf
        transit_local_std[(ui, vi)] = lf
        is_turn_edge[(ui, vi)] = tf
        edge_dist_m[(ui, vi)] = df
        edges.append(RoadEdge(ui, vi, mf, sf, lf, tf, df))

    for c in cam_adj:
        cam_adj[c].sort()

    return CameraRoadGraph(
        num_cameras=num_cameras,
        edges=edges,
        cam_adj=cam_adj,
        transit_mean=transit_mean,
        transit_std=transit_std,
        transit_local_std=transit_local_std,
        is_turn_edge=is_turn_edge,
        edge_dist_m=edge_dist_m,
    )


def extract_oracle_vehicle_trajectories(
    table: UnmaterializedVideoTable,
    merge_same_cam_sec: float = 18.0,
) -> Dict[int, List[Tuple[int, float, int]]]:
    """Extract chronological per-vehicle camera passes from evaluation-only ground-truth IDs."""
    if table.gt_vids is None:
        raise ValueError("Reference trajectory extraction requires evaluation-only `table.gt_vids`.")

    gt_vids = table.gt_vids
    cam_ids = table.camera_ids
    timestamps = table.timestamps

    valid_mask = np.where(gt_vids >= 0)[0]
    if len(valid_mask) == 0:
        return {}

    sub_ts = timestamps[valid_mask]
    order = valid_mask[np.argsort(sub_ts, kind="mergesort")]

    by_vid: Dict[int, List[int]] = defaultdict(list)
    for sid in order:
        by_vid[int(gt_vids[sid])].append(int(sid))

    veh_passes: Dict[int, List[Tuple[int, float, int]]] = {}
    for vid, sids in sorted(by_vid.items()):
        merged: List[Tuple[int, float, int]] = []
        cur_c = int(cam_ids[sids[0]])
        cur_group = [sids[0]]
        for s in sids[1:]:
            c = int(cam_ids[s])
            dt = float(timestamps[s] - timestamps[cur_group[-1]])
            if c == cur_c and dt <= merge_same_cam_sec:
                cur_group.append(s)
            else:
                pick = cur_group[len(cur_group) // 2]
                merged.append((cur_c, float(timestamps[pick]), int(pick)))
                cur_c = c
                cur_group = [s]
        pick = cur_group[len(cur_group) // 2]
        merged.append((cur_c, float(timestamps[pick]), int(pick)))
        if len(merged) >= 2:
            veh_passes[vid] = merged

    return veh_passes


def _build_direct_cross_intersection_dag(
    veh_passes: Dict[int, List[Tuple[int, float, int]]],
    adj_set: Set[Tuple[int, int]],
    is_turn: Dict[Tuple[int, int], bool],
    min_transit_floor_sec: float = 1.5,
    max_step_transit_sec: float = 300.0,
) -> Tuple[
    Dict[int, List[List[Tuple[int, int, bool]]]],
    Dict[int, List[int]],
    Dict[int, List[Tuple[float, int, int]]],
]:
    floor = max(0.1, float(min_transit_floor_sec))
    max_step = float(max_step_transit_sec)
    veh_next: Dict[int, List[List[Tuple[int, int, bool]]]] = {}
    veh_reach: Dict[int, List[int]] = {}
    cam_events: Dict[int, List[Tuple[float, int, int]]] = defaultdict(list)

    for vid, pl in veh_passes.items():
        m = len(pl)
        nxt: List[List[Tuple[int, int, bool]]] = [[] for _ in range(m)]
        for i in range(m):
            c_i, t_i, _ = pl[i]
            cam_events[c_i].append((t_i, vid, i))
            for j in range(i + 1, m):
                c_j, t_j, _ = pl[j]
                dt = t_j - t_i
                if dt > max_step:
                    break
                if dt < floor or c_i == c_j or (c_i, c_j) not in adj_set:
                    continue
                nxt[i].append((j, c_j, bool(is_turn.get((c_i, c_j), False))))
        veh_next[vid] = nxt

        reach = [1] * m
        for i in range(m - 1, -1, -1):
            for j_nxt, _, _ in nxt[i]:
                if 1 + reach[j_nxt] > reach[i]:
                    reach[i] = 1 + reach[j_nxt]
        veh_reach[vid] = reach

    for c in cam_events:
        cam_events[c].sort(key=lambda x: x[0])

    return veh_next, veh_reach, cam_events


def mine_oracle_comovement_pairs(
    table: UnmaterializedVideoTable,
    target_hops_k: int = 4,
    max_co_gap_sec: float = 10.0,
    tau_min_sec: float = 0.8,
    tau_max_sec: float = 10.0,
    merge_same_cam_sec: float = 18.0,
    min_transit_floor_sec: float = 1.5,
    max_step_transit_sec: float = 300.0,
) -> Dict[str, List[GroundTruthPair]]:
    """Mine complete-witness ground-truth co-movement pairs over the road graph."""
    k = int(target_hops_k)
    if k < 2:
        raise ValueError(f"target_hops_k must be >= 2, got {k}")

    veh_passes = extract_oracle_vehicle_trajectories(
        table, merge_same_cam_sec=float(merge_same_cam_sec)
    )
    adj_set: Set[Tuple[int, int]] = {
        (int(u), int(v)) for u, nbrs in table.cam_adj.items() for v in nbrs if int(u) != int(v)
    }
    veh_next, veh_reach, cam_events = _build_direct_cross_intersection_dag(
        veh_passes,
        adj_set,
        table.is_turn_edge,
        min_transit_floor_sec=float(min_transit_floor_sec),
        max_step_transit_sec=float(max_step_transit_sec),
    )

    best_convoy: Dict[Tuple[int, int], Tuple[List[int], List[int], List[int], float]] = {}
    best_tailgate: Dict[Tuple[int, int], Tuple[List[int], List[int], List[int], float]] = {}
    best_converge: Dict[
        Tuple[int, int], Tuple[List[int], List[int], List[int], List[int], List[int], float]
    ] = {}

    def _longest_shared_extension(
        va: int,
        ia: int,
        vb: int,
        ib: int,
        mode: str,
        visited_cams: Set[int],
        rem_min: int,
        turns_so_far: int = 0,
    ) -> Optional[Tuple[List[int], List[int], List[int], int]]:
        pa = veh_passes[va]
        pb = veh_passes[vb]
        best_ext: Optional[Tuple[List[int], List[int], List[int], int]] = None

        if rem_min <= 0 and (mode != "tailgate" or turns_so_far >= 1):
            best_ext = ([], [], [], turns_so_far)

        if rem_min > 0 and (veh_reach[va][ia] < rem_min + 1 or veh_reach[vb][ib] < rem_min + 1):
            return best_ext

        for ja, ca_nxt, trn_a in veh_next[va][ia]:
            if ca_nxt in visited_cams:
                continue
            if mode == "convoy" and trn_a:
                continue
            sa_nxt = pa[ja][2]
            ta_nxt = pa[ja][1]
            for jb, cb_nxt, _ in veh_next[vb][ib]:
                if cb_nxt != ca_nxt:
                    continue
                sb_nxt = pb[jb][2]
                if sa_nxt == sb_nxt:
                    continue
                dt_h = pb[jb][1] - ta_nxt
                if mode == "tailgate":
                    if not (tau_min_sec <= dt_h <= tau_max_sec):
                        continue
                else:
                    if not (0.0 < abs(dt_h) <= max_co_gap_sec):
                        continue

                new_turns = turns_so_far + (1 if trn_a else 0)
                visited_cams.add(ca_nxt)
                sub = _longest_shared_extension(
                    va,
                    ja,
                    vb,
                    jb,
                    mode=mode,
                    visited_cams=visited_cams,
                    rem_min=max(0, rem_min - 1),
                    turns_so_far=new_turns,
                )
                visited_cams.remove(ca_nxt)
                if sub is not None:
                    cand = ([ca_nxt] + sub[0], [sa_nxt] + sub[1], [sb_nxt] + sub[2], sub[3])
                    if best_ext is None or len(cand[0]) > len(best_ext[0]):
                        best_ext = cand
                        if len(best_ext[0]) >= max(rem_min, 3):
                            return best_ext
        return best_ext

    search_win = max(float(max_co_gap_sec), float(tau_max_sec))

    for c, evs in sorted(cam_events.items()):
        if len(evs) < 2:
            continue
        ts = np.array([e[0] for e in evs], dtype=np.float64)
        hi_arr = np.searchsorted(ts, ts + search_win, side="right")

        for i in range(len(evs)):
            t_i, va, pos_a = evs[i]
            if veh_reach[va][pos_a] < k:
                continue
            pa = veh_passes[va]

            for j in range(i + 1, int(hi_arr[i])):
                t_j, vb, pos_b = evs[j]
                if va == vb or veh_reach[vb][pos_b] < k:
                    continue
                pb = veh_passes[vb]
                if pa[pos_a][2] == pb[pos_b][2]:
                    continue

                dt_abs = abs(t_j - t_i)
                if 0.0 < dt_abs <= max_co_gap_sec:
                    key_c = (min(va, vb), max(va, vb))
                    prev_c = best_convoy.get(key_c)
                    if prev_c is None or len(prev_c[0]) < k + 1:
                        vis_c = {c}
                        ext_c = _longest_shared_extension(
                            va, pos_a, vb, pos_b, "convoy", vis_c, rem_min=k - 1
                        )
                        if ext_c is not None and (1 + len(ext_c[0])) >= k:
                            c_seq = [c] + ext_c[0]
                            sa_full = [pa[pos_a][2]] + ext_c[1]
                            sb_full = [pb[pos_b][2]] + ext_c[2]
                            rec_c = (
                                (c_seq, sa_full, sb_full, t_i)
                                if va < vb
                                else (c_seq, sb_full, sa_full, t_j)
                            )
                            if (
                                prev_c is None
                                or len(rec_c[0]) > len(prev_c[0])
                                or (len(rec_c[0]) == len(prev_c[0]) and rec_c[3] < prev_c[3])
                            ):
                                best_convoy[key_c] = rec_c

                for lead_v, lead_p, lead_pos, fol_v, fol_p, fol_pos in (
                    (va, pa, pos_a, vb, pb, pos_b),
                    (vb, pb, pos_b, va, pa, pos_a),
                ):
                    dt0 = fol_p[fol_pos][1] - lead_p[lead_pos][1]
                    if not (tau_min_sec <= dt0 <= tau_max_sec):
                        continue
                    key_t = (lead_v, fol_v)
                    prev_t = best_tailgate.get(key_t)
                    if prev_t is not None and len(prev_t[0]) >= k + 1:
                        continue
                    vis_t = {c}
                    ext_t = _longest_shared_extension(
                        lead_v,
                        lead_pos,
                        fol_v,
                        fol_pos,
                        "tailgate",
                        vis_t,
                        rem_min=k - 1,
                        turns_so_far=0,
                    )
                    if ext_t is not None and (1 + len(ext_t[0])) >= k and ext_t[3] >= 1:
                        c_seq_t = [c] + ext_t[0]
                        s_l = [lead_p[lead_pos][2]] + ext_t[1]
                        s_f = [fol_p[fol_pos][2]] + ext_t[2]
                        t0_t = lead_p[lead_pos][1]
                        if (
                            prev_t is None
                            or len(c_seq_t) > len(prev_t[0])
                            or (len(c_seq_t) == len(prev_t[0]) and t0_t < prev_t[3])
                        ):
                            best_tailgate[key_t] = (c_seq_t, s_l, s_f, t0_t)

    k_shared = k - 1
    in_by_cm: Dict[int, List[Tuple[float, int, int, int, int]]] = defaultdict(list)
    for vid, pl in veh_passes.items():
        for ia in range(len(pl)):
            ca0 = pl[ia][0]
            for ja, cm, _ in veh_next[vid][ia]:
                if ca0 != cm and veh_reach[vid][ja] >= k_shared:
                    in_by_cm[cm].append((pl[ja][1], vid, ia, ja, ca0))

    for c_m, evs_m in sorted(in_by_cm.items()):
        if len(evs_m) < 2:
            continue
        evs_m.sort(key=lambda x: x[0])
        ts_m = np.array([e[0] for e in evs_m], dtype=np.float64)
        hi_m = np.searchsorted(ts_m, ts_m + float(max_co_gap_sec), side="right")

        for i in range(len(evs_m)):
            tma, va, ia0, iam, ca0 = evs_m[i]
            pa = veh_passes[va]
            for j in range(i + 1, int(hi_m[i])):
                tmb, vb, ib0, ibm, cb0 = evs_m[j]
                if va == vb or ca0 == cb0:
                    continue
                pb = veh_passes[vb]
                if pa[iam][2] == pb[ibm][2] or pa[ia0][2] == pb[ib0][2]:
                    continue
                if not (0.0 < abs(tmb - tma) <= max_co_gap_sec):
                    continue

                key_m = (min(va, vb), max(va, vb))
                prev_m = best_converge.get(key_m)
                if prev_m is not None and len(prev_m[4]) >= k_shared + 1:
                    continue

                vis_m = {c_m, ca0, cb0}
                ext_m = _longest_shared_extension(
                    va, iam, vb, ibm, "converge", vis_m, rem_min=k_shared - 1
                )
                if ext_m is not None and (1 + len(ext_m[0])) >= k_shared:
                    sh_cams = [c_m] + ext_m[0]
                    sa_sh = [pa[iam][2]] + ext_m[1]
                    sb_sh = [pb[ibm][2]] + ext_m[2]
                    t0_m = min(pa[ia0][1], pb[ib0][1])
                    if va < vb:
                        rec_m = (
                            [ca0] + sh_cams,
                            [cb0] + sh_cams,
                            [pa[ia0][2]] + sa_sh,
                            [pb[ib0][2]] + sb_sh,
                            sh_cams,
                            t0_m,
                        )
                    else:
                        rec_m = (
                            [cb0] + sh_cams,
                            [ca0] + sh_cams,
                            [pb[ib0][2]] + sb_sh,
                            [pa[ia0][2]] + sa_sh,
                            sh_cams,
                            t0_m,
                        )
                    if (
                        prev_m is None
                        or len(rec_m[4]) > len(prev_m[4])
                        or (len(rec_m[4]) == len(prev_m[4]) and rec_m[5] < prev_m[5])
                    ):
                        best_converge[key_m] = rec_m

    pair_id = 1
    convoy_out: List[GroundTruthPair] = []
    for (va, vb), (c_seq, sa, sb, _) in sorted(best_convoy.items()):
        convoy_out.append(
            GroundTruthPair(
                pair_id=pair_id,
                query_type="convoy",
                vid_a=int(va),
                vid_b=int(vb),
                cam_seq_a=list(c_seq),
                cam_seq_b=list(c_seq),
                snap_seq_a=list(sa),
                snap_seq_b=list(sb),
                shared_cams=list(c_seq),
            )
        )
        pair_id += 1

    tailgate_out: List[GroundTruthPair] = []
    for (va, vb), (c_seq, sa, sb, _) in sorted(best_tailgate.items()):
        tailgate_out.append(
            GroundTruthPair(
                pair_id=pair_id,
                query_type="tailgate",
                vid_a=int(va),
                vid_b=int(vb),
                cam_seq_a=list(c_seq),
                cam_seq_b=list(c_seq),
                snap_seq_a=list(sa),
                snap_seq_b=list(sb),
                shared_cams=list(c_seq),
            )
        )
        pair_id += 1

    converge_out: List[GroundTruthPair] = []
    for (va, vb), (ca_seq, cb_seq, sa, sb, sh_cams, _) in sorted(best_converge.items()):
        converge_out.append(
            GroundTruthPair(
                pair_id=pair_id,
                query_type="converge",
                vid_a=int(va),
                vid_b=int(vb),
                cam_seq_a=list(ca_seq),
                cam_seq_b=list(cb_seq),
                snap_seq_a=list(sa),
                snap_seq_b=list(sb),
                shared_cams=list(sh_cams),
            )
        )
        pair_id += 1

    return {
        "convoy": convoy_out,
        "tailgate": tailgate_out,
        "converge": converge_out,
    }


def load_benchmark(
    dataset_name: str = "CityFlowV2",
    data_dir: Union[str, Path] = Path("./data"),
    target_hops_k: Optional[int] = None,
    max_co_gap_sec: float = 10.0,
    tau_min_sec: float = 0.8,
    tau_max_sec: float = 10.0,
) -> CoMovementQueryWorkload:
    """Load a prepared benchmark archive and mine reference co-movement witnesses."""
    canon = resolve_dataset_name(dataset_name)
    archive_name, default_hops = ARCHIVE_SPECS[canon]
    hops_k = int(default_hops if target_hops_k is None else target_hops_k)

    d_dir = Path(data_dir).expanduser().resolve()
    if not d_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {d_dir}")
    npz_path = d_dir / archive_name
    if not npz_path.is_file():
        raise FileNotFoundError(f"Benchmark archive not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as z:
        num_cameras = int(z["num_cameras"])
        feat_dim = int(z["feat_dim"])
        snap_ids = z["snap_ids"].astype(np.int32)
        camera_ids = z["camera_ids"].astype(np.int32)
        timestamps = z["timestamps"].astype(np.float64)
        features = z["features"].astype(np.float32)
        gt_vids = z["gt_vids"].astype(np.int32)
        metadata: Dict[str, Any] = json.loads(str(z["metadata_json"].item()))
        oracle_merge_sec = float(
            metadata.pop("oracle_merge_sec", metadata.pop("merge_same_cam_sec", 18.0))
        )
        metadata["max_co_gap_sec"] = float(max_co_gap_sec)
        metadata["min_tailgate_gap_sec"] = float(tau_min_sec)
        metadata["max_tailgate_gap_sec"] = float(tau_max_sec)
        if "gallery_crop_idx" in z.files:
            metadata["_gallery_crop_idx"] = z["gallery_crop_idx"].astype(np.int32)

        road_graph = deserialize_road_graph(z, num_cameras)
        metadata["edge_dist_m"] = {
            f"{u},{v}": d for (u, v), d in road_graph.edge_dist_m.items()
        }

    table = UnmaterializedVideoTable(
        dataset_name=canon,
        num_snapshots=int(len(snap_ids)),
        num_cameras=num_cameras,
        feat_dim=feat_dim,
        snap_ids=snap_ids,
        camera_ids=camera_ids,
        timestamps=timestamps,
        features=features,
        hubness_scores=np.zeros(len(snap_ids), dtype=np.float32),
        cam_adj=road_graph.cam_adj,
        transit_mean=road_graph.transit_mean,
        transit_std=road_graph.transit_std,
        transit_local_std=road_graph.transit_local_std,
        is_turn_edge=road_graph.is_turn_edge,
        gt_vids=gt_vids,
        rknn_degrees=np.zeros(len(snap_ids), dtype=np.int32),
        metadata=metadata,
        road_graph=road_graph,
    )

    gt_pairs = mine_oracle_comovement_pairs(
        table=table,
        target_hops_k=hops_k,
        max_co_gap_sec=float(max_co_gap_sec),
        tau_min_sec=float(tau_min_sec),
        tau_max_sec=float(tau_max_sec),
        merge_same_cam_sec=oracle_merge_sec,
    )

    return CoMovementQueryWorkload(
        table=table,
        gt_pairs=gt_pairs,
        target_hops_k=hops_k,
    )


__all__ = [
    "ARCHIVE_SPECS",
    "OPERATORS",
    "resolve_dataset_name",
    "deserialize_road_graph",
    "extract_oracle_vehicle_trajectories",
    "mine_oracle_comovement_pairs",
    "load_benchmark",
]
