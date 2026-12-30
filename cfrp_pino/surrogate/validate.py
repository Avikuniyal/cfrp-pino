"""Check a trained network: where is it good, and where is it bad? Spec 7.4."""

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from cfrp_pino.surrogate.data import PlateDataset
from cfrp_pino.surrogate.train import make_model


def load_model(path, kind):
    """Return (model, envelope) from a saved checkpoint."""
    saved = torch.load(path, weights_only=False, map_location="cpu")
    model = make_model(kind)
    model.load_state_dict(saved["model"])                               
    model.eval()
    envelope = (np.array(saved["centers"]), np.array(saved["sigma"]))    
    return model, envelope


def example_errors(model, data):
    """Return one error per example."""
    errors = []
    with torch.no_grad():
        for x, y in DataLoader(data, batch_size=32):
            diff = torch.linalg.vector_norm(model(x) - y, dim=(1, 2, 3))   
            size = torch.linalg.vector_norm(y, dim=(1, 2, 3))
            errors.append(diff/size)                                       
    return torch.cat(errors).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="starter")
    parser.add_argument("--model", type=str, default="starter")
    parser.add_argument("--version", type=str, default="0-simple")
    parser.add_argument("--shard", type=int, default=1)
    args = parser.parse_args()

    model, envelope = load_model(f"data/checkpoints/{args.name}.pt", args.model)
    data = PlateDataset("data/shards", args.version, [args.shard], envelope)      
    errors = example_errors(model, data)
    freqs = data.shards[0]["freqs"].ravel()
    print("overall:", round(float(errors.mean()), 3))

    edges = [50, 100, 200, 500, 1000, 2000, 5000]
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (freqs >= low) & (freqs < high)                       
        print(low, "to", high, "Hz:", round(float(errors[inside].mean()), 3))   