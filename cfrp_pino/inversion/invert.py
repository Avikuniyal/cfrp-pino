"""Find the damage: adjust a guess until its predicted ringing matches the taps. Spec 8."""

import matplotlib.pyplot as plt
import torch

from cfrp_pino.surrogate.data import PlateDataset
from cfrp_pino.surrogate.validate import load_model

import json
import numpy as np

from cfrp_pino.eval.metrics import dice
from cfrp_pino.inversion.damage import damage_mask, describe

ETA0 = 0.02


def maps_from_logs(u, v):
    """Turn the numbers we adjust (u, v) into stiffness s and damping eta."""
    s = torch.exp(u).clamp(0.01, 1.3)
    eta = ETA0 * torch.exp(v)
    return s, eta


def best_gain(pred, meas):
    """Return the one number that best scales pred to match meas."""
    return (pred.conj() * meas).sum() / (pred.abs() ** 2).sum()


def misfit(pred, meas):
    """Return how badly the predicted ringing misses the real taps."""
    c = best_gain(pred, meas)
    return 0.5 * ((c * pred - meas).abs() ** 2).mean()


def tv(u, eps=1e-3):
    """Return how rough a map is. Low means flat patches with clean edges."""
    dx = torch.nn.functional.pad(u[:, 1:] - u[:, :-1], (0, 1))         # right neighbor
    dy = torch.nn.functional.pad(u[1:, :] - u[:-1, :], (0, 0, 0, 1))   # next row
    return torch.sqrt(dx ** 2 + dy ** 2 + eps ** 2).sum()


def build_inputs(s, eta, r, freqs, sensor):
    """Return [n_freq, 5, 64, 64]: the same 5 maps, in the same order, as data.py."""
    n = len(freqs)
    same = torch.stack([s, torch.log(eta / ETA0), r])
    f_maps = torch.log10(freqs / 1000).reshape(n, 1, 1, 1)
    return torch.cat([
        same.expand(n, 3, 64, 64),
        f_maps.expand(n, 1, 64, 64),
        sensor.expand(n, 1, 64, 64),
    ], dim=1)


def predict_taps(model, x, rows, cols):
    """Return complex [n_freq, n_taps]: the predicted ringing at each tap."""
    y = model(x)
    g = torch.complex(y[:, 0], y[:, 1])
    return g[:, rows, cols]


def start_map(seed):
    """Seed 0 starts healthy. Other seeds start from random smooth blobs."""
    if seed == 0:
        return torch.zeros(64, 64, requires_grad=True)
    torch.manual_seed(seed)
    rough = 0.3 * torch.randn(1, 1, 8, 8)
    smooth = torch.nn.functional.interpolate(rough, size=(64, 64), mode="bilinear")
    return smooth[0, 0].clone().requires_grad_(True)


def invert(model, meas, freqs, sensor, rows, cols, steps=150, lr=0.02, lam=1e-5, seed=0):
    """Search for the damage map whose predicted taps match the measured ones."""
    u = start_map(seed)
    v = torch.zeros(64, 64, requires_grad=True)
    r = torch.ones(64, 64)
    opt = torch.optim.Adam([u, v], lr=lr)
    for step in range(steps):
        opt.zero_grad()
        s, eta = maps_from_logs(u, v)
        x = build_inputs(s, eta, r, freqs, sensor)
        pred = predict_taps(model, x, rows, cols)
        miss = misfit(pred, meas)
        loss = miss + lam * (tv(u) + tv(v))
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print("start", seed, "step", step, "misfit", round(miss.item(), 5), flush=True)
    s, eta = maps_from_logs(u, v)
    return s.detach(), eta.detach()


def invert_many(model, meas, freqs, sensor, rows, cols, n_starts=3, steps=100):
    """Return (average map, disagreement map) over several starting guesses."""
    maps = []
    for seed in range(n_starts):
        s, eta = invert(model, meas, freqs, sensor, rows, cols, steps=steps, seed=seed)
        maps.append(s)
    maps = torch.stack(maps)
    return maps.mean(dim=0), maps.std(dim=0)


def save_picture(path, true_s, found, unsure, rows, cols):
    """Draw the hidden damage, what the search found, and where it was unsure."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    pictures = [ax[0].imshow(true_s, vmin=0.3, vmax=1, origin="lower"),
                ax[1].imshow(found, vmin=0.3, vmax=1, origin="lower"),
                ax[2].imshow(unsure, origin="lower", cmap="magma")]
    titles = ["Hidden damage (stiffness)", "Found from 64 taps (stiffness)",
              "Disagreement between searches"]
    for a, picture, title in zip(ax, pictures, titles):
        a.set_title(title)
        fig.colorbar(picture, ax=a)
    ax[1].plot(cols, rows, "r.", markersize=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    model, envelope = load_model("data/checkpoints/fno.pt", "fno")
    for w in model.parameters():
        w.requires_grad_(False)                       # freeze the network
    data = PlateDataset("data/shards", "0-simple", [1], envelope)
    freqs = torch.from_numpy(data.shards[0]["freqs"][0]).float()
    sensor = torch.from_numpy(data.shards[0]["sensor_mask"][0]).float()

    line = torch.linspace(4, 59, 8).long()            # an 8x8 grid = 64 taps
    rows, cols = torch.meshgrid(line, line, indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()

    true_s = torch.ones(64, 64)
    true_s[30:42, 14:26] = 0.4                        # the hidden damage
    eta = ETA0 * torch.ones(64, 64)
    x = build_inputs(true_s, eta, torch.ones(64, 64), freqs, sensor)
    meas = (2 - 1j) * predict_taps(model, x, rows, cols)      # the "recording"

    found, unsure = invert_many(model, meas, freqs, sensor, rows, cols)
    save_picture("docs/inversion_test.png", true_s, found, unsure, rows, cols)

    damaged = true_s < 0.9
    print("softest spot:", divmod(int(found.argmin()), 64))
    print("inside:", round(found[damaged].mean().item(), 3),
          "outside:", round(found[~damaged].mean().item(), 3))
    print("disagreement inside:", round(unsure[damaged].mean().item(), 3),
          "outside:", round(unsure[~damaged].mean().item(), 3))
    s_map = found.numpy()
    mask = damage_mask(s_map, np.ones((64, 64)))                        
    print(json.dumps(describe(mask, s_map, 0.3048 / 63), indent=2))   
    print("Dice:", round(dice(damaged.numpy().astype(int), mask), 3))  