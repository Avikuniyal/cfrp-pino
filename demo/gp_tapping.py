"""Demo: choosing tap points with a Gaussian process vs an even grid."""
"""made for mit think"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from cfrp_pino.defects.generator import sample_panel
from cfrp_pino.eval.metrics import dice

N = 64              # pixels per side
W = 0.3048          # panel width (m)
NOISE = 0.1         # std of the tap noise
LENGTH = 0.02       # how far apart two points can be and still be related (m)
GAP = 0.01
SOFT = np.log(0.7)
BUDGETS = [16, 25, 36, 49, 64]

def make_points():
    """Return [4096, 2]: the x and y of every pixel."""
    side = np.linspace(0, W, N)
    X, Y = np.meshgrid(side, side)
    return np.column_stack([X.ravel(), Y.ravel()],)


def make_panel(seed):
    """Return (readings, damaged): noisy softness and the true damage, each [4096]."""
    panel = sample_panel(seed)
    softness = panel["s_local"]
    truth = np.log(softness).ravel()
    rng = np.random.default_rng(seed)
    readings = truth + rng.normal(0, NOISE, size=4096)
    damaged = panel["defect_mask"].ravel() > 0
    return readings, damaged

def fit_map(points, taps, readings):
    """Return (guess, unsure), each [4096], from the tapped pixels only."""
    gp = GaussianProcessRegressor(
        kernel=Matern(LENGTH, nu=2.5),
        alpha = NOISE**2,
        optimizer=None)
    gp.fit(points[taps], readings[taps])
    guess, unsure = gp.predict(points, return_std=True)
    return guess, unsure

def grid_taps(k):
    """Return pixel numbers for an even k x k grid. (step 3)"""
    spots = np.round((np.arange(k) + 0.5) / k * (N-1)).astype(int)
    return [row * N + col for row in spots for col in spots]

def smart_taps(points, readings, n_taps):
    """Start with a 4 x 4 grid, then choose each next tap. (step 3)"""
    taps = grid_taps(4)
    x, y = points[:, 0], points[:, 1]
    inside = (x > GAP) & (x < W - GAP) & (y > GAP) & (y < W - GAP)

    while len(taps) < n_taps:
        guess, unsure = fit_map(points, taps, readings)
        score = unsure - guess
        allowed = inside.copy()
        for t in taps:
            distance = np.hypot(x-x[t], y-y[t])
            allowed = allowed & (distance > LENGTH)
        score[~allowed] = -np.inf
        taps.append(int(np.argmax(score)))
    return taps

def score_taps(points, readings, damaged, taps):
    """Dice between the true damage and the map built from these taps."""
    guess, unsure = fit_map(points, taps, readings)
    predicted = guess < SOFT
    return dice(damaged, predicted)

def compare(points, n_panels):
    """return {method: [average Dice at each budget]}"""
    scores = {"smart": [], "grid": [], "random": []}
    for seed in range(n_panels):
        readings, damaged = make_panel(seed)
        if damaged.sum() == 0:
            continue
        smart = smart_taps(points, readings, 64)
        rand = np.random.default_rng(seed).choice(4096, size=64, replace=False)
        scores["smart"].append([score_taps(points, readings, damaged, smart[:b]) for b in BUDGETS])
        scores["random"].append([score_taps(points, readings, damaged, rand[:b]) for b in BUDGETS])
        scores["grid"].append([score_taps(points, readings, damaged, grid_taps(int(b ** 0.5))) for b in BUDGETS])
    s = np.array(scores["smart"])[:, -1]          
    g = np.array(scores["grid"])[:, -1]
    print("panels:", len(s), "smart wins:", (s > g).sum(), "grid wins:", (g > s).sum())
    return {name: np.mean(rows, axis=0) for name, rows in scores.items()}

if __name__ == "__main__":
    points = make_points()
    readings, damaged = make_panel(1)
    print(points.shape, readings.shape, damaged.sum())

    taps = np.random.default_rng(0).choice(4096, size=16, replace=False)
    guess, unsure = fit_map(points, taps, readings)
    print(guess.shape, unsure.shape)
    print("at taps:", unsure[taps].mean(), "everywhere:", unsure.mean())
    print(grid_taps(4)[:4])
    smart = smart_taps(points, readings, 64)
    print(len(smart), len(set(smart)))
    print("on the defect:", damaged[smart].sum(), "vs grid:", damaged[grid_taps(8)].sum())
    print("smart:", score_taps(points, readings, damaged, smart))
    print("grid: ", score_taps(points, readings, damaged, grid_taps(8)))
    results = compare(points, 60)
    for name, averages in results.items():
        print(name, averages.round(2))
    plt.figure(figsize=(6, 4))                    
    plt.plot(BUDGETS, results["smart"], marker="o", label="Chosen taps")
    plt.plot(BUDGETS, results["grid"], marker="s", label="Even grid")
    plt.plot(BUDGETS, results["random"], marker="^", label="Random taps")
    plt.xlabel("Number of taps")
    plt.ylabel("Overlap with true damage (Dice)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("docs/tap_demo.png", dpi=150)