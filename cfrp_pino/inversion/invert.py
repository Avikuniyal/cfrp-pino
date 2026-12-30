"""Find the damage: adjust a guess until its predicted ringing matches the taps. Spec 8."""

import torch

from cfrp_pino.surrogate.data import PlateDataset
from cfrp_pino.surrogate.validate import load_model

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
    dx = u[:-1, 1:] - u[:-1, :-1]            
    dy = u[1:, :-1] - u[:-1, :-1]            
    return torch.sqrt(dx**2 + dy**2 + eps ** 2).sum() 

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

if __name__ == "__main__":
    torch.manual_seed(0)
    zero = torch.zeros(64, 64)
    u = zero.clone()
    u[20, 30] = -1.0
    s, eta = maps_from_logs(u, zero)
    print(s[0, 0], s[20, 30], eta[0, 0])

    pred = torch.randn(50, dtype=torch.complex64)
    meas = (2 - 1j) * pred
    print(best_gain(pred, meas), misfit(pred, meas))

    patch = zero.clone()
    patch[20:28, 20:28] = -1
    specks = zero.clone().ravel()
    specks[torch.randperm(4096)[:64]] = -1
    print(tv(zero), tv(patch), tv(specks.reshape(64, 64)))
    model, envelope = load_model("data/checkpoints/fno.pt", "fno")
    data = PlateDataset("data/shards", "0-simple", [1], envelope)
    panel = {key: torch.from_numpy(data.shards[0][key][0]).float()
             for key in ["s_global", "eta", "r", "freqs", "sensor_mask"]}
    x = build_inputs(panel["s_global"], panel["eta"], panel["r"], panel["freqs"], panel["sensor_mask"])
    x_true = torch.stack([data[i][0] for i in range(32)])
    print(x.shape, (x - x_true).abs().max())

    line = torch.linspace(4, 59, 8).long()                   # an 8x8 grid = 64 taps
    rows, cols = torch.meshgrid(line, line, indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()

    u = torch.zeros(64, 64, requires_grad=True)              # start by guessing "healthy"
    s, eta = maps_from_logs(u, torch.zeros(64, 64))
    pred = predict_taps(model, build_inputs(s, eta, torch.ones(64, 64), panel["freqs"], panel["sensor_mask"]), rows, cols)
    meas = torch.stack([torch.complex(*data[i][1])[rows, cols] for i in range(32)])
    loss = misfit(pred, meas)
    loss.backward()
    print(pred.shape, loss.item(), u.grad.shape)