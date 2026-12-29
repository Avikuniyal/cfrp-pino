"""Train the network that predicts a panel's response. Spec 7.4."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from cfrp_pino.dataset.shards import shard_paths, read_shard
from cfrp_pino.surrogate.data import PlateDataset
from cfrp_pino.surrogate.normalize import example_sizes, fit_envelope

from pathlib import Path

import argparse
from neuralop.models import FNO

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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

def make_model(kind):
    """Small starter network: 5 maps in, 2 maps out."""
    if kind == "fno":
        return FNO(
            n_modes=(16,16),
            in_channels=5,
            out_channels=2,
            hidden_channels=24,
            n_layers=4,
            positional_embedding="grid",
        )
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--name", type=str, default="starter")
    parser.add_argument("--model", type=str, default="starter")
    args = parser.parse_args()
    torch.manual_seed(0)
    root, version = "data/shards", "0-simple"

    arrays, params, meta = read_shard(*shard_paths(root, version, 0))
    envelope = fit_envelope(arrays["freqs"], example_sizes(arrays["g"]))            

    train_data = PlateDataset(root, version, [0], envelope)
    val_data = PlateDataset(root, version, [1], envelope)                
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32)

    model = make_model(args.model)
    print("weights:", sum(w.numel() for w in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)            
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)
    
    print("before training:", round(evaluate(model, val_loader), 3))
    best = float("inf")
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, opt)
        schedule.step()            
        val_loss = evaluate(model, val_loader)                     
        print(epoch, round(train_loss, 3), round(val_loss, 3))
        if val_loss < best:
            best = val_loss
            save_checkpoint(f"data/checkpoints/{args.name}.pt", model, envelope, epoch, val_loss)
            print("saved")