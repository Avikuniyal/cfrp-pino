"""Generate shards: panels from the generator, g from a plate solver."""

import argparse
import numpy as np

from cfrp_pino.dataset.shards import SHARD_SPEC, PANELS_PER_SHARD, shard_paths, write_shard
from cfrp_pino.dataset.simple_solver import solve_reciprocal, local_stiffness_ratio
from cfrp_pino.defects.generator import sample_panel

CALIBRATION = {"E": 55e9, "nu": 0.10, "rho_h": 2.19, "eta0": 0.02,
               "Dt_over_D": 0.45, "h": 1.5875e-3}


def build_shard(k):
    """Return (arrays, panel_params) for shard k."""
    seeds = np.arange(k * PANELS_PER_SHARD, (k + 1) * PANELS_PER_SHARD, dtype=np.int64)
    panels = [sample_panel(int(seed)) for seed in seeds]

    for panel in panels:
        panel["g"] = solve_reciprocal(panel["s_global"], panel["eta"], panel["r"], panel["freqs"], cfg=CALIBRATION)
        panel["kappa"] = local_stiffness_ratio(panel["s_local"])

    arrays = {"seed": seeds}
    for key in SHARD_SPEC:
        if key != "seed":
            arrays[key] = np.stack([panel[key] for panel in panels])        
    return arrays, [panel["params"] for panel in panels]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--version", type=str, default="0-simple")
    args = parser.parse_args()
    for k in range(args.start, args.start + args.count):
        npz_path, json_path = shard_paths("data/shards", args.version, k)
        if npz_path.exists() and json_path.exists():
            print("skipping", k)
            continue
        arrays, params = build_shard(k)
        write_shard(npz_path, json_path, arrays, params, {"solver": "simple_solver", "calibration": CALIBRATION})
        print("wrote", npz_path)