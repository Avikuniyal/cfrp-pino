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

def invert(model, meas, freqs, sensor, rows, cols, steps=150, lr=0.02, lam=1e-5):
    """Search for the damage map whose predicted taps match the measured ones."""
    u = torch.zeros(64, 64, requires_grad=True)       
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
            print(step, round(miss.item(), 5))
    s, eta = maps_from_logs(u, v)
    return s.detach(), eta.detach()                                           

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

    found, _ = invert(model, meas, freqs, sensor, rows, cols)
    damaged = true_s < 0.9
    print("softest spot:", divmod(int(found.argmin()), 64))
    print("inside:", round(found[damaged].mean().item(), 3),
          "outside:", round(found[~damaged].mean().item(), 3))