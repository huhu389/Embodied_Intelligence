"""Train on all fourth-gear retries, including contact without a clean lift."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shifang.contact.slip import SlipNet, features
from shifang.paths import DATASETS


def split_data():
    rows = []
    for name, splits in (("contact", [0, 1]), ("slippery", [4, 5])):
        with np.load(DATASETS / (name + ".npz"), allow_pickle=False) as f:
            meta = f["meta"]
            keep = np.isin(meta[:, 0], splits)
            rows.append((meta[keep], f["trace"][keep, 3]))
    meta, trace = map(np.concatenate, zip(*rows))
    if len(np.unique(meta[:, 1])) != len(meta):
        raise ValueError("Duplicate scenario")
    return trace, meta[:, 4].astype("f4"), meta[:, 0]


def train(output, seed=71, epochs=100):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    trace, grams, split = split_data()
    train_idx = np.flatnonzero(np.isin(split, [0, 4]))
    val = np.isin(split, [1, 5])
    x = features(trace)
    mean = x[train_idx].mean(0)
    std = x[train_idx].std(0).clip(0.025)
    inputs = torch.from_numpy((x - mean) / std)
    targets = torch.from_numpy(grams / 240 - 1)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        for batch in torch.tensor(train_idx)[torch.randperm(len(train_idx))].split(128):
            opt.zero_grad()
            pred = net(inputs[batch]).flatten()
            loss = nn.functional.smooth_l1_loss(pred, targets[batch], beta=0.06)
            loss.backward()
            opt.step()
        scheduler.step()
        with torch.no_grad():
            error = 240 * (net(inputs[val]).flatten() - targets[val])
            mae = float(error.abs().mean())
            history.append(round(mae, 4))
            if mae < best:
                best, best_epoch = mae, epoch
                chosen = copy.deepcopy(net)
    weights = dict(mean=mean, std=std)
    for i, layer in enumerate(chosen[::2]):
        weights[f"w{i}"] = layer.weight.detach().numpy().T
        weights[f"b{i}"] = layer.bias.detach().numpy()
    reference = (chosen(inputs[val]).detach().numpy().flatten() + 1) * 240
    delta = reference.clip(0, 480) - grams[val]
    weights["residual_sd"] = np.sqrt((delta**2).mean())
    output.mkdir(parents=True, exist_ok=True)
    path = output / "slip.npz"
    np.savez_compressed(path, **weights)
    model = SlipNet(path)
    np.testing.assert_allclose(
        model.predict(trace[val]), reference.clip(0, 480), atol=0.001
    )
    info = dict(
        seed=seed,
        epochs=epochs,
        best_epoch=best_epoch,
        train=len(train_idx),
        validation=int(val.sum()),
        rmse_g=float(weights["residual_sd"]),
        validation_mae_g=history,
    )
    for name, group in (("normal", 1), ("slippery", 5)):
        idx = split == group
        physical = trace[idx, -6:, 0].mean(-1) * 1000 / 9.81 - 90
        info[name] = dict(
            model_mae_g=float(np.abs(model.predict(trace[idx]) - grams[idx]).mean()),
            formula_mae_g=float(np.abs(physical.clip(0, 480) - grams[idx]).mean()),
        )
    print({k: v for k, v in info.items() if not isinstance(v, list)})
    (output / "slip-training.json").write_text(
        json.dumps(info, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/slip"))
    train(parser.parse_args().output)
