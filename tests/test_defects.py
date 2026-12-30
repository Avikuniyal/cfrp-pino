"""Tests for defects/generator.py. Spec 6.4."""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from pathlib import Path

from cfrp_pino.defects.generator import (fbh_multipliers, delam_multipliers, ellipse_mask,
                                         semi_axes_from, draw_family, sample_defects,
                                         background_field, sample_panel)
N = 64
W = 0.3048
DX = W / (N - 1)

# Test ellipse shared by the ellipse tests: centered on pixel [31, 31], 2 cm x 1 cm.
CENTER = (0.15, 0.15)
AXES = (0.02, 0.01)


def make_grid():
    """Return (x, y) node-coordinate arrays, each [N, N]."""
    coords = np.arange(N) * DX
    x, y = np.meshgrid(coords, coords)
    return x, y


def test_fbh_formulas():
    """Thickness loss: s_global = s_local = f^3, r = f."""
    s_g, s_l, r = fbh_multipliers(0.5)
    assert s_g == pytest.approx(0.125)
    assert s_l == pytest.approx(0.125)
    assert r == pytest.approx(0.5)

    # A second input catches bugs that happen to match at 0.5.
    s_g, s_l, r = fbh_multipliers(0.2)
    assert s_g == pytest.approx(0.008)
    assert s_l == pytest.approx(0.008)
    assert r == pytest.approx(0.2)


def test_delam_formulas():
    """Delamination: s_global = d^3 + (1-d)^3, s_local = d^3, r = 1."""
    s_g, s_l, r = delam_multipliers(0.5)
    assert s_g == pytest.approx(0.25)
    assert s_l == pytest.approx(0.125)
    assert r == 1.0

    s_g, s_l, r = delam_multipliers(0.2)
    assert s_g == pytest.approx(0.52)
    assert s_l == pytest.approx(0.008)
    assert r == 1.0


def test_delam_symmetric_global():
    """Global stiffness is symmetric in depth; local stiffness is not."""
    top = delam_multipliers(0.15)
    bottom = delam_multipliers(0.85)
    assert top[0] == pytest.approx(bottom[0])
    assert top[1] != pytest.approx(bottom[1])


def test_ellipse_inside_outside():
    """Center pixel ~1, far corner ~0, every value in [0, 1]."""
    x, y = make_grid()
    mask = ellipse_mask(x, y, CENTER, AXES, 0.0, DX / 2)
    assert mask[31, 31] > 0.99
    assert mask[0, 0] < 0.01
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0


def test_ellipse_area():
    """Mask area ~ pi * a1 * a2, within 5% (the soft edge makes it ~2% high)."""
    x, y = make_grid()
    mask = ellipse_mask(x, y, CENTER, AXES, 0.0, DX / 2)
    area = mask.sum() * DX**2
    exact = np.pi * AXES[0] * AXES[1]
    assert area == pytest.approx(exact, rel=0.05)


def test_ellipse_rotation():
    """Rotated 90 degrees, the 2 cm axis becomes vertical (mask is indexed [y, x])."""
    x, y = make_grid()
    mask = ellipse_mask(x, y, CENTER, AXES, np.pi / 2, DX / 2)
    above = mask[34, 31]   # 1.5 cm above the center
    right = mask[31, 34]   # 1.5 cm right of the center
    assert above > 0.9
    assert right < 0.05


def test_semi_axes_from():
    """Two defining facts hold for several sizes and shapes."""
    for diam, aspect in [(0.02, 2.0), (0.008, 1.0), (0.06, 3.0)]:
        a1, a2 = semi_axes_from(diam, aspect)
        assert a1 / a2 == pytest.approx(aspect)
        assert 2 * np.sqrt(a1 * a2) == pytest.approx(diam)


def test_draw_family():
    """500 draws: right keys, right ranges, right physics for each family."""
    rng = np.random.default_rng(0)
    keys = {"family", "depth_param", "eta_factor", "s_global", "s_local", "r"}
    seen = set()
    for _ in range(500):
        d = draw_family(rng)
        assert set(d.keys()) == keys
        seen.add(d["family"])
        if d["family"] == "fbh":
            assert 0.2 <= d["depth_param"] <= 0.75
            assert 1.0 <= d["eta_factor"] <= 2.0
            assert d["s_global"] == pytest.approx(d["depth_param"] ** 3)
            assert d["r"] == pytest.approx(d["depth_param"])
        else:
            assert d["family"] == "delam"
            assert 0.15 <= d["depth_param"] <= 0.85
            assert 2.0 <= d["eta_factor"] <= 10.0
            dd = d["depth_param"]
            assert d["s_global"] == pytest.approx(dd**3 + (1-dd)**3)
            assert d["r"] == 1.0
    assert seen == {"fbh", "delam"}


def test_sample_defects_properties():
    """50 panels: count, margins, sizes, and NO overlaps."""
    x, y = make_grid()
    for seed in range(50):
        defects = sample_defects(np.random.default_rng(seed), x, y, W)
        assert 0 <= len(defects) <= 3
        masks = []
        for d in defects:
            xc, yc = d["center"]
            assert 0.015 <= xc <= W - 0.015
            assert 0.015 <= yc <= W - 0.015
            a1, a2 = d["semi_axes"]
            assert 0.008 <= 2 * np.sqrt(a1 * a2) <= 0.060
            masks.append(ellipse_mask(x, y, d["center"], d["semi_axes"], d["angle"], DX / 2) > 0.5)
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                assert not (masks[i] & masks[j]).any()


def test_sample_defects_deterministic():
    """Same seed twice -> identical defect lists."""
    x, y = make_grid()
    a = sample_defects(np.random.default_rng(7), x, y, W)
    b = sample_defects(np.random.default_rng(7), x, y, W)
    assert a == b


def test_background_field():
    """Shape, type, mean 0, std 0.02, smooth, and seed-dependent."""
    f = background_field(np.random.default_rng(0), N, DX)
    assert f.shape == (N, N)
    assert f.dtype == np.float32
    assert f.mean() == pytest.approx(0.0, abs=1e-6)
    assert f.std() == pytest.approx(0.02, rel=1e-3)
    assert np.abs(np.diff(f, axis=1)).mean() < 0.005
    g = background_field(np.random.default_rng(1), N, DX)
    assert not np.array_equal(f, g)


def test_sample_panel_ranges():
    """Spec 6.4 ranges over 20 panels: s in (0, 1.3], eta > 0, r in (0, 1.2], no NaN."""
    for seed in range(20):
        p = sample_panel(seed)
        assert p["s_global"].dtype == np.float32
        for key in ("s_global", "s_local"):
            assert p[key].min() > 0
            assert p[key].max() <= 1.3
        assert p["eta"].min() > 0
        assert p["r"].min() > 0
        assert p["r"].max() <= 1.2
        for key in ("s_global", "s_local", "eta", "r"):
            assert not np.isnan(p[key]).any()
        assert len(p["freqs"]) == 32
        assert p["freqs"].min() >= 50.0
        assert p["freqs"].max() <= 5000.0


def test_sample_panel_deterministic():
    """Same seed -> every array identical, bit for bit (spec 6.4)."""
    a = sample_panel(5)
    b = sample_panel(5)
    for key in ("s_global", "s_local", "eta", "r", "defect_mask", "defect_id", "sensor_mask", "freqs"):
        assert np.array_equal(a[key], b[key])


def test_sample_panel_known_seed():
    """Seed 1 matches the check table from Saturday."""
    p = sample_panel(1)
    assert p["params"]["E_mult"] == pytest.approx(1.0104, abs=1e-4)
    assert len(p["params"]["defects"]) == 1
    assert p["params"]["defects"][0]["family"] == "delam"
    assert int(p["defect_mask"].sum()) == 82
    assert int(p["sensor_mask"].sum()) == 14

@pytest.mark.slow
def test_coverage_statistics():
    """1,000 panels: defect-count probabilities, family balance, and diameter
    histogram match the generator's targets. Saves docs/coverage.png.

    Tolerances are absolute: noise at 1,000 panels is ~±0.011 on the 0.15 bin,
    so a 10% relative check would fail by chance. abs=0.04 and abs=40 are ~3x the noise.
    """
    counts = [0, 0, 0, 0]
    families = []
    diameters = []
    for seed in range(1000):
        panel = sample_panel(seed)
        defects = panel["params"]["defects"]
        counts[len(defects)] += 1
        for d in defects:
            families.append(d["family"])
            a1, a2 = d["semi_axes"]
            diameters.append(2 * np.sqrt(a1 * a2) * 1000)

    n_panels = sum(counts)
    n_defects = len(families)
    count_frac = [c / n_panels for c in counts]
    targets = [0.15, 0.35, 0.30, 0.20]
    fbh_frac = families.count("fbh") / n_defects
    hist, edges = np.histogram(diameters, bins=8, range=(8, 60))
    expected_per_bin = n_defects / 8

    Path("docs").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].bar([0, 1, 2, 3], count_frac)
    axes[0].plot([0, 1, 2, 3], targets, "k_", markersize=20)
    axes[0].set_xlabel("defects per panel")
    axes[0].set_ylabel("fraction of panels")
    axes[1].bar(["fbh", "delam"], [families.count("fbh"), families.count("delam")])
    axes[1].set_ylabel("number of defects")
    axes[2].hist(diameters, bins=8, range=(8, 60))
    axes[2].axhline(expected_per_bin, color="k", linestyle="--")
    axes[2].set_xlabel("equivalent diameter (mm)")
    axes[2].set_ylabel("number of defects")
    fig.suptitle(f"Generator coverage over {n_panels} panels")
    fig.tight_layout()
    fig.savefig("docs/coverage.png", dpi=150)
    plt.close(fig)

    for frac, target in zip(count_frac, targets):
        assert frac == pytest.approx(target, abs=0.04)
    assert fbh_frac == pytest.approx(0.5, abs=0.04)
    for count in hist:
        assert count == pytest.approx(expected_per_bin, abs=40)