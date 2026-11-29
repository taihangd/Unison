"""Complete-witness accuracy and pushdown/latency telemetry evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from profiling import (
    check_converge_predicate,
    check_convoy_predicate,
    check_tailgate_predicate,
)
from schema import (
    CandidateTrajectoryPair,
    GroundTruthPair,
    JoinExecutionResult,
    UnmaterializedVideoTable,
)


def valid_reported_witness(
    table: UnmaterializedVideoTable,
    pred: CandidateTrajectoryPair,
    query_type: str,
    min_hops: int,
) -> bool:
    """Verify a reported trajectory witness against physical road-graph and predicate constraints."""
    for seq, reported_cams in ((pred.snap_seq_a, pred.cam_seq_a), (pred.snap_seq_b, pred.cam_seq_b)):
        if any(s < 0 or s >= table.num_snapshots for s in seq):
            return False
        cams = [int(table.camera_ids[s]) for s in seq]
        if cams != list(reported_cams) or len(cams) != len(set(cams)):
            return False
        for i, (u, v) in enumerate(zip(cams, cams[1:])):
            dt = float(table.timestamps[seq[i + 1]] - table.timestamps[seq[i]])
            if v not in table.cam_adj.get(u, ()) or not 1.5 <= dt <= 300.0:
                return False
    if query_type == "tailgate":
        return check_tailgate_predicate(table, pred.snap_seq_a, pred.snap_seq_b, min_hops)
    start = 1 if query_type == "converge" else 0
    if any(table.timestamps[a] == table.timestamps[b] for a, b in zip(pred.snap_seq_a[start:], pred.snap_seq_b[start:])):
        return False
    if query_type == "converge":
        if pred.cam_seq_a[0] in pred.cam_seq_b[1:] or pred.cam_seq_b[0] in pred.cam_seq_a[1:]:
            return False
        return check_converge_predicate(table, pred.snap_seq_a, pred.snap_seq_b, min_hops)
    if query_type == "convoy":
        return check_convoy_predicate(table, pred.snap_seq_a, pred.snap_seq_b, min_hops)
    raise ValueError(f"Unknown pair predicate {query_type!r}")


def evaluate_join_result(
    dataset_name: str,
    result: JoinExecutionResult,
    gt_pairs: Sequence[GroundTruthPair],
    table: Optional[UnmaterializedVideoTable] = None,
    min_hops_k: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate complete-witness TP/FP/FN/Precision/Recall/F1 and lazy pushdown telemetry."""
    q_type = result.query_type
    is_sym = q_type != "tailgate"
    gt_vids = table.gt_vids if table is not None else None

    if min_hops_k is not None:
        req_k = max(2, int(min_hops_k))
    elif gt_pairs:
        req_k = max(2, min(min(len(g.snap_seq_a), len(g.snap_seq_b)) for g in gt_pairs))
    else:
        req_k = 2

    snap_vid_fallback: Dict[int, int] = {}
    if gt_vids is None:
        for g in gt_pairs:
            for s_a in g.snap_seq_a:
                snap_vid_fallback[int(s_a)] = int(g.vid_a)
            for s_b in g.snap_seq_b:
                snap_vid_fallback[int(s_b)] = int(g.vid_b)

    def _lookup_vid(snap_id: int) -> int:
        s_i = int(snap_id)
        if gt_vids is not None:
            if 0 <= s_i < len(gt_vids):
                return int(gt_vids[s_i])
            return -1
        return snap_vid_fallback.get(s_i, -1)

    seen_gt_keys: Set[Tuple[int, int]] = set()
    for g in gt_pairs:
        va_g, vb_g = int(g.vid_a), int(g.vid_b)
        key_g = (min(va_g, vb_g), max(va_g, vb_g)) if is_sym else (va_g, vb_g)
        seen_gt_keys.add(key_g)

    n_gt_total = len(seen_gt_keys)
    matched_gt_keys: Set[Tuple[int, int]] = set()

    preds_sorted = sorted(result.predictions, key=lambda p: float(p.posterior_prob), reverse=True)
    tp = 0
    fp = 0
    id_switch_fp = 0
    invalid_witness_fp = 0

    for pred in preds_sorted:
        seq_a = pred.snap_seq_a
        seq_b = pred.snap_seq_b
        len_a = len(seq_a)
        len_b = len(seq_b)

        vids_a = [_lookup_vid(s) for s in seq_a]
        vids_b = [_lookup_vid(s) for s in seq_b]

        if len_a < req_k or len_a != len_b or not set(seq_a).isdisjoint(set(seq_b)):
            fp += 1
            continue
        if len(set(vids_a)) > 1 or len(set(vids_b)) > 1:
            id_switch_fp += 1
            fp += 1
            continue
        va = vids_a[0]
        vb = vids_b[0]
        if va < 0 or vb < 0 or va == vb:
            fp += 1
            continue

        cand_key = (min(va, vb), max(va, vb)) if is_sym else (va, vb)
        if table is not None and not valid_reported_witness(table, pred, q_type, req_k):
            invalid_witness_fp += 1
            fp += 1
            continue
        if cand_key in seen_gt_keys and cand_key not in matched_gt_keys:
            matched_gt_keys.add(cand_key)
            tp += 1
        else:
            fp += 1

    fn = max(0, n_gt_total - tp)
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(n_gt_total) if n_gt_total > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    tel = result.pushdown_telemetry
    total_snaps = int(table.num_snapshots) if table is not None else max(1, int(result.extracted_crops_count))
    extracted_crops = int(result.extracted_crops_count)
    crop_savings_pct = (
        round(100.0 * (1.0 - min(1.0, float(extracted_crops) / float(max(1, total_snaps)))), 2)
        if total_snaps > 0
        else 0.0
    )

    return {
        "dataset": dataset_name,
        "query_type": q_type,
        "target_hops_k": req_k,
        "method": result.method_name,
        "n_gt": n_gt_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switch_fp": id_switch_fp,
        "invalid_witness_fp": invalid_witness_fp,
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "raw_transitions": int(tel.raw_candidate_transitions),
        "stage1_surviving": int(tel.stage1_surviving),
        "stage2_surviving": int(tel.stage2_surviving),
        "stage3_surviving": int(tel.stage3_surviving),
        "pruning_ratio_pct": round(float(tel.total_pruning_pct), 4),
        "unique_surviving_snaps": int(tel.unique_surviving_snaps),
        "extracted_crops": extracted_crops,
        "total_snapshots": total_snaps,
        "crop_savings_pct": crop_savings_pct,
        "visual_inner_products": int(result.visual_inner_products),
        "avg_cand_k": round(float(result.avg_cand_k), 2),
        "latency_ms": round(float(result.total_latency_ms), 2),
        "end_to_end_unmat_ms": round(float(result.end_to_end_unmat_ms), 2),
    }


def evaluate_workload(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate query accuracy and pushdown telemetry across a multi-cell workload."""
    row_list = list(rows)
    if not row_list:
        return {"method": "Unison", "num_queries": 0, "rows": []}

    latencies = np.asarray([r["latency_ms"] for r in row_list], dtype=np.float64)
    unmat_latencies = np.asarray([r["end_to_end_unmat_ms"] for r in row_list], dtype=np.float64)
    return {
        "method": str(row_list[0].get("method", "Unison")),
        "num_queries": len(row_list),
        "precision": round(float(np.mean([r["precision"] for r in row_list])), 2),
        "recall": round(float(np.mean([r["recall"] for r in row_list])), 2),
        "f1": round(float(np.mean([r["f1"] for r in row_list])), 2),
        "pruning_ratio_pct": round(float(np.mean([r["pruning_ratio_pct"] for r in row_list])), 2),
        "crop_savings_pct": round(float(np.mean([r["crop_savings_pct"] for r in row_list])), 2),
        "latency_ms": round(float(np.mean(latencies)), 2),
        "end_to_end_unmat_ms": round(float(np.mean(unmat_latencies)), 2),
        "rows": row_list,
    }


__all__ = [
    "valid_reported_witness",
    "evaluate_join_result",
    "evaluate_workload",
]
