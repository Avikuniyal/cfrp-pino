"""Shard writer and reader. Spec 4.5."""

import json
from pathlib import Path

import numpy as np


N = 64
PANELS_PER_SHARD = 100
N_FREQ = 32

SHARD_SPEC = {
    "s_global": ((100, N, N), np.float32),  "s_local": ((100, N, N), np.float32),
    "eta": ((100, N, N), np.float32), "r": ((100, N, N), np.float32),
    "kappa": ((100, N, N), np.float32), "freqs": ((100,32), np.float32), 
    "g": ((100, 32, N, N), np.complex64),
    "sensor_mask": ((100, N, N), np.uint8), "defect_mask": ((100, N, N), np.uint8),
    "defect_id": ((100, N, N), np.int16), "seed": ((100,), np.int64)
}


def shard_paths(root, version, k):
    """Return (npz_path, json_path) for shard k of a dataset version."""
    folder = Path(root) / f"v{version}"
    npz_path = folder / f"shard_{k}.npz"
    json_path = folder / f"shard_{k}.json"
    return npz_path, json_path


def validate_shard(arrays, panel_params):
    """Raise ValueError if any key, shape, dtype, or the params length is wrong."""
    for key, (shape, dtype) in SHARD_SPEC.items():
        if key not in arrays:
            raise ValueError(f"missing: {key}")
        if arrays[key].shape != shape:
            raise ValueError(f"{key}: got shape {arrays[key].shape}, expected {shape}")
        if arrays[key].dtype != dtype:
            raise ValueError(f"{key}: got dtype {arrays[key].dtype}, expected {dtype}")
    if len(panel_params) != PANELS_PER_SHARD:
        raise ValueError(f"got params for {len(panel_params)} panels, expected {PANELS_PER_SHARD}")

def to_plain(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"can't convert {type(obj)}")

def write_shard(npz_path, json_path, arrays, panel_params, meta):
    validate_shard(arrays, panel_params)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    report = {"meta": meta, "panels": panel_params}
    with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=to_plain)


def read_shard(npz_path, json_path):
    data = np.load(npz_path)
    arrays = {}
    for key in data:
        arrays[key] = data[key]
    with open(json_path) as f:
        report = json.load(f)
    panel_params = report["panels"]
    meta = report["meta"]
    return arrays, panel_params, meta
