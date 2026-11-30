# Unison: Query-Guided Co-Movement Trajectory Joins over Unmaterialized Multi-Camera Video

Reference implementation of **Unison** for query-guided co-movement trajectory joins over unmaterialized multi-camera video. Extended proofs and evaluation details are provided in [Unison_Supplement.pdf](Unison_Supplement.pdf).

## Repository Structure

```text
.
├── main.py                    # Main query compilation and execution pipeline
├── load_data.py               # Camera road-graph, detection archive, and reference witness loader
├── eval.py                    # Complete-witness accuracy and pushdown/latency telemetry evaluation
├── schema.py                  # Unmaterialized detection relation, road graph, and join result schema
├── profiling.py               # Timestamp-only link transit profiler and surviving-set Querybank calibration
├── pushdown.py                # Three-stage arrival-gap-guided lazy pushdown (Stages 1, 2, 3)
├── inference.py               # Risk-adaptive pool sizing, non-reverse ladder cavity BP, and trajectory decoding
├── Unison_Supplement.pdf      # Extended proofs, sensitivity grids, and system control details
└── configs/
    └── default_unison.yaml    # Default pushdown, link-profiling, and ladder-inference parameters
```

## Quick Start

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. Place benchmark archives (`cityflow_v2.npz`, `veri776.npz`, `sz_traffic_main.npz`, `townsim_mc.npz`) in `./data` and run:
   ```bash
   python3 main.py --config configs/default_unison.yaml --data-dir ./data --device cpu --output-dir ./outputs
   ```
