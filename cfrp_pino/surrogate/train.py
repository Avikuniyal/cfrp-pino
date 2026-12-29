"""Train the network that predicts a panel's response. Spec 7.4."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from cfrp_pino.dataset.shards import shard_paths, read_shard
from cfrp_pino.surrogate.data import PlateDataset
from cfrp_pino.surrogate.normalize import example_sizes, fit_envelope

from pathlib import Path

def relative_error(pred, y):
    """Return the size of the mistake divided by the size of the answer."""
    diff = torch.linalg.vector_norm(y-pred, dim=(1, 2, 3))   
    size = torch.linalg.vector_norm(y, dim=(1, 2, 3))   
    return (diff / size).mean()

def train_one_epoch(model, loader, opt):
    """Update the model once per batch. Return the average loss."""
    model.train()
    total = 0
    for x, y in loader:
        opt.zero_grad()
        pred = model(x)
        loss = relative_error(pred, y)
        loss.backward()
        opt.step()
        total+=loss.item()
    return total / len(loader)

def evaluate(model, loader):
    """Return the average loss without changing the model."""
    model.eval()
    total = 0
    with torch.no_grad():
        for x, y in loader:
            total += relative_error(model(x), y).item()
    return total / len(loader)

def make_model():
    """Small starter network: 5 maps in, 2 maps out."""
    return nn.Sequential(
        nn.Conv2d(5, 32, 5, padding=2),     
        nn.GELU(),
        nn.Conv2d(32, 32, 5, padding=2),
        nn.GELU(),
        nn.Conv2d(32, 2, 5, padding=2),     
    )

def save_checkpoint(path, model, envelope, epoch, val_loss):
    """Save everything needed to use this model later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    centers, sigma = envelope
    torch.save({
        "model": model.state_dict(),
        "centers": centers.tolist(),
        "sigma": sigma.tolist(),
        "epoch": epoch,
        "val_loss": val_loss
    }, path)

if __name__ == "__main__":
    torch.manual_seed(0)
    root, version = "data/shards", "0-simple"

    arrays, params, meta = read_shard(*shard_paths(root, version, 0))
    envelope = fit_envelope(arrays["freqs"], example_sizes(arrays["g"]))            

    train_data = PlateDataset(root, version, [0], envelope)
    val_data = PlateDataset(root, version, [1], envelope)                
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32)

    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)            

    print("before training:", round(evaluate(model, val_loader), 3))
    best = float("inf")
    for epoch in range(5):
        train_loss = train_one_epoch(model, train_loader, opt)            
        val_loss = evaluate(model, val_loader)                     
        print(epoch, round(train_loss, 3), round(val_loss, 3))
        if val_loss < best:
            best = val_loss
            save_checkpoint("data/checkpoints/starter.pt", model, envelope, epoch, val_loss)
            print("saved")