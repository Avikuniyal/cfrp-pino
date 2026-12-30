"""Turn shards into training examples: one (panel, frequency) pair each."""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from cfrp_pino.dataset.shards import N, N_FREQ, PANELS_PER_SHARD, shard_paths, read_shard
from cfrp_pino.surrogate.normalize import envelope_at 

ETA0 = 0.02


class PlateDataset(Dataset):
    def __init__(self, root, version, shard_ids, envelope=None):
        self.envelope = envelope
        self.shards = []
        for k in shard_ids:
            npz_path, json_path = shard_paths(root, version, k)
            arrays, params, meta = read_shard(npz_path, json_path)
            self.shards.append(arrays)

    def __len__(self):
        return len(self.shards) * PANELS_PER_SHARD * N_FREQ

    def __getitem__(self, i):
        i, fi = divmod(i, N_FREQ)
        k, p = divmod(i, PANELS_PER_SHARD)
        a = self.shards[k]

        f = a["freqs"][p, fi]
        x = np.stack([
            a["s_global"][p],
            np.log(a["eta"][p] / ETA0),
            a["r"][p],
            np.full((N, N), np.log10(f / 1000)),
            a["sensor_mask"][p],
        ])
        g = a["g"][p, fi]
        if self.envelope is not None:
            g = g / envelope_at(f, *self.envelope)
        y = np.stack([g.real, g.imag])
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))


if __name__ == "__main__":
    data = PlateDataset("data/shards", "1-test", [0])
    print(len(data))
    x, y = data[33]
    print(x.shape, y.shape, x.dtype, y.dtype)
    print(x[3, 0, 0].item(), x[4].sum().item(), y.abs().max().item())
    xb, yb = next(iter(DataLoader(data, batch_size=8, shuffle=True)))
    print(xb.shape, yb.shape)