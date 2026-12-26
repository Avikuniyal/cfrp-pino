"""Tests for dataset/shards.py. Spec 4.5."""

import numpy as np
import pytest

from cfrp_pino.dataset.shards import (SHARD_SPEC, shard_paths, validate_shard,
                                      write_shard, read_shard)
from cfrp_pino.defects.generator import sample_panel


def make_fake_shard():
    """Return (arrays, panel_params) for 100 panels, with zeros for g and kappa."""
    panels = [sample_panel(i) for i in range(100)]

    arrays = {}
    for  key, (shape, dtype) in SHARD_SPEC.items():
        if(key == "seed"):
            arrays[key] = np.arange(100, dtype=np.int64)
        elif key in ("g", "kappa"):
            arrays[key] = np.zeros(shape, dtype=dtype)
        else:
            arrays[key] = np.stack([panel[key] for panel in panels])
    panel_params = [panel["params"] for panel in panels]
    return arrays, panel_params


def test_round_trip(tmp_path):
    """Write a shard, read it back, get the same data."""
    arrays, panel_params = make_fake_shard()
    meta = {"dataset_version": "test"}
    npz_path, json_path = shard_paths(tmp_path, "test", 0)

    write_shard(npz_path, json_path, arrays, panel_params, meta)
    arrays2, params2, meta2 = read_shard(npz_path, json_path)

    for key in SHARD_SPEC:
        assert np.array_equal(arrays[key], arrays2[key])
        assert arrays[key].dtype == arrays2[key].dtype
    assert meta2 == meta
    assert len(params2) == 100
    assert params2[1]["E_mult"] == pytest.approx(panel_params[1]["E_mult"])

def test_validate_rejects_bad_input():
    """A missing key, wrong dtype, or 99 params each raise ValueError."""
    arrays, panel_params = make_fake_shard()

    missing = dict(arrays)              
    del missing["eta"]
    with pytest.raises(ValueError):
        validate_shard(missing, panel_params)

    wrong_type = dict(arrays)
    wrong_type["eta"] = arrays["eta"].astype(np.float64)
    with pytest.raises(ValueError):
        validate_shard(wrong_type, panel_params)

    with pytest.raises(ValueError):
        validate_shard(arrays, panel_params[:99])       
