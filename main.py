#!/usr/bin/env python3
"""Query-guided co-movement trajectory join compilation and execution pipeline for Unison."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARCHIVE_SPECS = {
    "CityFlowV2": ("cityflow_v2.npz", 4),
    "VeRi-776": ("veri776.npz", 3),
    "SZ-Traffic": ("sz_traffic_main.npz", 4),
    "TownSim-MC": ("townsim_mc.npz", 4),
}
OPERATORS = ("convoy", "tailgate", "converge")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        "--cfg_file",
        dest="config",
        type=Path,
        default=ROOT / "configs" / "default_unison.yaml",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--dataset", choices=(*ARCHIVE_SPECS.keys(), "all"), default="all")
    parser.add_argument("--operator", choices=(*OPERATORS, "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def run_pipeline(
    cfg_path: Path,
    data_dir: Path,
    dataset: str = "all",
    operator: str = "all",
    device: str = "cpu",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ[key] = "1"

    resolved_cfg = cfg_path.expanduser().resolve()
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_cfg}")

    resolved_data = data_dir.expanduser().resolve()
    if not resolved_data.is_dir():
        raise FileNotFoundError(f"Data directory not found: {resolved_data}")

    datasets = list(ARCHIVE_SPECS) if dataset == "all" else [dataset]
    operators = list(OPERATORS) if operator == "all" else [operator]
    for ds in datasets:
        archive_file = resolved_data / ARCHIVE_SPECS[ds][0]
        if not archive_file.is_file():
            raise FileNotFoundError(f"Required benchmark archive not found: {archive_file}")

    from eval import evaluate_join_result, evaluate_workload
    from load_data import load_benchmark
    from inference import AdaptiveSizingConfig, UnisonEngine
    from pushdown import ThreeStagePredicatePushdown

    cfg = AdaptiveSizingConfig.from_yaml(str(resolved_cfg))
    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        _, hops_k = ARCHIVE_SPECS[ds]
        wl = load_benchmark(ds, data_dir=resolved_data, target_hops_k=hops_k)
        for op in operators:
            table = wl.table.unlabeled_view(keep_priors=False)
            push = ThreeStagePredicatePushdown.from_yaml(table, str(resolved_cfg)).run_pushdown(
                op, min_hops_k=hops_k
            )
            res = UnisonEngine(table, config=cfg).execute_join(push, min_hops_k=hops_k)
            rows.append(
                evaluate_join_result(ds, res, wl.gt_pairs[op], table=wl.table, min_hops_k=hops_k)
            )

    summary = evaluate_workload(rows)
    if output_dir is not None and rows:
        out_dir = output_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary


def main() -> None:
    args = parse_args()
    try:
        summary = run_pipeline(
            cfg_path=args.config,
            data_dir=args.data_dir,
            dataset=args.dataset,
            operator=args.operator,
            device=args.device,
            output_dir=args.output_dir,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
