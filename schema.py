"""Unmaterialized detection table, camera road graph, and join result schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class RoadEdge:
    """Directed road-network camera link with travel-time and turn metadata."""

    u: int
    v: int
    transit_mean: float
    transit_std: float
    transit_local_std: float
    is_turn: bool = False
    dist_m: float = 0.0


@dataclass
class CameraRoadGraph:
    """Directed multi-camera road graph and per-link kinematic statistics."""

    num_cameras: int
    edges: List[RoadEdge] = field(default_factory=list)
    cam_adj: Dict[int, List[int]] = field(default_factory=dict)
    transit_mean: Dict[Tuple[int, int], float] = field(default_factory=dict)
    transit_std: Dict[Tuple[int, int], float] = field(default_factory=dict)
    transit_local_std: Dict[Tuple[int, int], float] = field(default_factory=dict)
    is_turn_edge: Dict[Tuple[int, int], bool] = field(default_factory=dict)
    edge_dist_m: Dict[Tuple[int, int], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.edges and not self.cam_adj:
            adj: Dict[int, List[int]] = {c: [] for c in range(self.num_cameras)}
            for edge in self.edges:
                u, v = int(edge.u), int(edge.v)
                adj.setdefault(u, []).append(v)
                self.transit_mean[(u, v)] = float(edge.transit_mean)
                self.transit_std[(u, v)] = float(edge.transit_std)
                self.transit_local_std[(u, v)] = float(edge.transit_local_std)
                self.is_turn_edge[(u, v)] = bool(edge.is_turn)
                self.edge_dist_m[(u, v)] = float(edge.dist_m)
            for c in adj:
                adj[c].sort()
            self.cam_adj = adj


@dataclass
class GroundTruthPair:
    """Reference co-movement witness pair derived from labeled vehicle trajectories."""

    pair_id: int
    query_type: str
    vid_a: int
    vid_b: int
    cam_seq_a: List[int]
    cam_seq_b: List[int]
    snap_seq_a: List[int]
    snap_seq_b: List[int]
    shared_cams: List[int]


@dataclass
class UnmaterializedVideoTable:
    """Unmaterialized multi-camera detection relation and road-graph view."""

    dataset_name: str
    num_snapshots: int
    num_cameras: int
    feat_dim: int
    snap_ids: np.ndarray
    camera_ids: np.ndarray
    timestamps: np.ndarray
    features: np.ndarray
    hubness_scores: np.ndarray
    cam_adj: Dict[int, List[int]]
    transit_mean: Dict[Tuple[int, int], float]
    transit_std: Dict[Tuple[int, int], float]
    transit_local_std: Dict[Tuple[int, int], float]
    is_turn_edge: Dict[Tuple[int, int], bool]
    gt_vids: Optional[np.ndarray] = None
    rknn_degrees: Optional[np.ndarray] = None
    cam_to_snaps: Dict[int, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)
    road_graph: Optional[CameraRoadGraph] = None

    def __post_init__(self) -> None:
        if self.rknn_degrees is None:
            self.rknn_degrees = np.zeros(self.num_snapshots, dtype=np.int32)
        if not self.cam_to_snaps:
            self.rebuild_camera_index()

    def rebuild_camera_index(self) -> None:
        """Build per-camera snapshot index arrays sorted chronologically by timestamp."""
        cam_map: Dict[int, np.ndarray] = {}
        for c in range(self.num_cameras):
            mask = np.where(self.camera_ids == c)[0]
            if len(mask) > 0:
                order = np.argsort(self.timestamps[mask], kind="mergesort")
                cam_map[c] = mask[order].astype(np.int32)
            else:
                cam_map[c] = np.empty(0, dtype=np.int32)
        self.cam_to_snaps = cam_map

    def unlabeled_view(self, keep_priors: bool = True) -> "UnmaterializedVideoTable":
        """Return an unlabeled view withholding ground-truth IDs and offline priors."""
        clean_meta = dict(self.metadata) if self.metadata else {}
        clean_meta.pop("_unlabeled_vis_cal", None)
        for key in (
            "_gallery_crop_idx",
            "reid_rank1",
            "num_unique_vehicles",
            "num_unique_labeled_vehicles",
            "num_labeled_detections",
            "num_unlabeled_solo_detections",
            "num_segmented_vehicle_trips",
        ):
            clean_meta.pop(key, None)
        t_mean = dict(self.transit_mean) if keep_priors else {}
        t_std = dict(self.transit_std) if keep_priors else {}
        t_loc = dict(self.transit_local_std) if keep_priors else {}
        graph_view = CameraRoadGraph(
            num_cameras=self.num_cameras,
            cam_adj=self.cam_adj,
            transit_mean=t_mean,
            transit_std=t_std,
            transit_local_std=t_loc,
            is_turn_edge=self.is_turn_edge,
        )
        return UnmaterializedVideoTable(
            dataset_name=self.dataset_name,
            num_snapshots=self.num_snapshots,
            num_cameras=self.num_cameras,
            feat_dim=self.feat_dim,
            snap_ids=self.snap_ids,
            camera_ids=self.camera_ids,
            timestamps=self.timestamps,
            features=self.features,
            hubness_scores=np.zeros(self.num_snapshots, dtype=np.float32),
            cam_adj=self.cam_adj,
            transit_mean=t_mean,
            transit_std=t_std,
            transit_local_std=t_loc,
            is_turn_edge=self.is_turn_edge,
            gt_vids=None,
            rknn_degrees=np.zeros(self.num_snapshots, dtype=np.int32),
            cam_to_snaps=self.cam_to_snaps,
            metadata=clean_meta,
            road_graph=graph_view,
        )


@dataclass
class CoMovementQueryWorkload:
    """Benchmark workload bundling an unmaterialized video table and reference witnesses."""

    table: UnmaterializedVideoTable
    gt_pairs: Dict[str, List[GroundTruthPair]]
    target_hops_k: int


@dataclass
class CandidateTrajectoryPair:
    """Decoded co-movement trajectory pair returned by Unison."""

    snap_seq_a: List[int]
    snap_seq_b: List[int]
    cam_seq_a: List[int]
    cam_seq_b: List[int]
    posterior_prob: float
    avg_cand_k: float = 1.0
    vid_a_pred: int = -1
    vid_b_pred: int = -1


@dataclass
class PushdownTelemetry:
    """Selectivity and timing telemetry for three-stage arrival-gap-guided pushdown."""

    raw_candidate_transitions: int
    stage1_surviving: int
    stage2_surviving: int
    stage3_surviving: int
    stage1_rem_pct: float
    stage2_rem_pct: float
    stage3_rem_pct: float
    total_pruning_pct: float
    unique_surviving_snaps: int = 0
    stage1_ms: float = 0.0
    stage2_ms: float = 0.0
    stage3_ms: float = 0.0


@dataclass
class JoinExecutionResult:
    """Execution result and telemetry for Unison trajectory joins."""

    query_type: str
    predictions: List[CandidateTrajectoryPair]
    pruning_time_ms: float
    visual_matching_time_ms: float
    coupled_inference_time_ms: float
    total_latency_ms: float
    visual_inner_products: int
    avg_cand_k: float
    pushdown_telemetry: PushdownTelemetry
    method_name: str = "Unison"
    reid_extraction_time_ms: float = 0.0
    end_to_end_unmat_ms: float = 0.0
    extracted_crops_count: int = 0
    peak_working_mem_mb: float = 0.0

    def __post_init__(self) -> None:
        if self.end_to_end_unmat_ms <= 0.0:
            self.end_to_end_unmat_ms = self.total_latency_ms + self.reid_extraction_time_ms


__all__ = [
    "RoadEdge",
    "CameraRoadGraph",
    "GroundTruthPair",
    "UnmaterializedVideoTable",
    "CoMovementQueryWorkload",
    "CandidateTrajectoryPair",
    "PushdownTelemetry",
    "JoinExecutionResult",
]
