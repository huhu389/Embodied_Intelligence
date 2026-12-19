"""Train contact-action, reliability and mass prediction heads on MuJoCo episodes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shifang.contact.model import ContactNet, decide_grip, encode
from shifang.paths import DATASETS


def labels(actual):
    # Privileged ground truth only for training and offline evaluation.
    # A useful hold must clear the surface and not slip appreciably during the dwell.
    valid = (actual[..., 0] >= 12) & (np.abs(actual[..., 1]) < 3)
    # Imitate the lightest successful action. If all fail there is no action label.
    return valid, valid.argmax(-1)


def load(path, extra=None):
    with np.load(path, allow_pickle=False) as f:
        meta, trace, actual = f["meta"], f["trace"], f["actual"]
    if set(meta[:, 0]) != {0, 1, 2, 3}:
        raise ValueError("Expected all four groups")
    if extra:
        with np.load(extra, allow_pickle=False) as f:
            if set(f["meta"][:, 0]) != {4, 5}:
                raise ValueError("Expected slippery training and validation groups")
            meta, trace, actual = [
                np.concatenate([a, f[key]])
                for a, key in zip([meta, trace, actual], ["meta", "trace", "actual"])
            ]
    if len(set(meta[:, 1])) != len(meta):
        raise ValueError("Duplicate source scenarios")
    valid, actions = labels(actual)
    x = encode(trace, np.broadcast_to(np.arange(4), valid.shape))
    return meta, trace, valid, actions, x


def evaluate(net, meta, trace, valid, actions, mask):
    obs = trace[mask]
    gt = valid[mask]
    y = meta[mask, 4]
    n = len(gt)
    scores, reliable, mass = net.predict(obs, np.broadcast_to(np.arange(4), gt.shape))
    chosen = decide_grip(scores[:, 0], reliable[:, 0])
    rows = np.arange(n)

    def policy(idx):
        ok = gt[rows, idx]
        accept = reliable[rows, idx] >= 0.5
        return dict(
            stable=int(ok.sum()),
            accepted=int(accept.sum()),
            false_accept=int((accept & ~ok).sum()),
            mean_closure_mm=round(float(np.mean(np.array([3.5, 7, 12, 19])[idx])), 3),
            selection_counts=np.bincount(idx, minlength=4).tolist(),
        )

    mae = np.abs(mass - y[:, None])
    physical = np.maximum(0, 1000 * obs[:, :, -6:, 0].mean(-1) / 9.81 - 90)
    return dict(
        groups=n,
        valid_holds=int(gt.sum()),
        reliability_accuracy=float(((reliable >= 0.5) == gt).mean()),
        action_agreement=float((chosen == actions[mask])[gt.any(1)].mean()),
        mass_mae_g=float(mae[gt].mean()),
        formula_mae_g=float(np.abs(physical - y[:, None])[gt].mean()),
        learned=policy(chosen),
        light=policy(np.zeros(n, int)),
        medium=policy(np.ones(n, int)),
        strong=policy(np.full(n, 3)),
        oracle_stable=int(gt.any(1).sum()),
    )


def loss_parts(logits, valid, actions, grams, risk):
    pred = logits.reshape(-1, 4, 6)
    pi = F.cross_entropy(pred[:, 0, :4], actions, reduction="none")
    mask = valid.amax(dim=1)
    action_loss = (pi * mask).sum() / mask.sum().clamp_min(1)
    # Matched alternatives give a direct expected failure cost, including
    # cases where multiple actions are physically stable.
    fail = (pred[:, 0, :4].softmax(-1) * (1 - valid)).sum(-1).mean()
    quality = F.binary_cross_entropy_with_logits(pred[:, :, 4], valid)
    delta = pred[:, :, 5] - (grams[:, None] / 240.0 - 1.0)
    regression = (
        F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.08, reduction="none")
        * valid
    ).sum() / valid.sum().clamp_min(1)
    return action_loss + risk * fail + 0.65 * quality + 3 * regression


def train(
    path,
    out,
    epochs=100,
    seed=17,
    groups=2048,
    device="auto",
    risk=8,
    domain="mixed",
    extra=DATASETS / "slippery.npz",
):
    begin = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    mixed = domain == "mixed"
    meta, trace, valid, actions, x = load(path, extra if mixed else None)

    def indices(split):
        return np.flatnonzero(meta[:, 0] == split)

    if mixed:
        n = min(groups // 2, len(indices(0)), len(indices(4)))
        v = min(len(indices(1)) // 2, len(indices(5)))
        idx = np.r_[indices(0)[:n], indices(4)[:n]]
        val = np.r_[indices(1)[:v], indices(5)[:v]]
    else:
        idx = indices(0)[:groups]
        val = indices(1)
    if not len(idx) or not len(val) or epochs < 1:
        raise ValueError("Empty training or validation")
    mu = x[idx].mean(axis=(0, 1))
    std = x[idx].std(axis=(0, 1)).clip(0.025)
    norm = (x - mu) / std

    def as_tensor(a):
        return torch.as_tensor(a, device=device)

    features, ok, action, grams = [
        as_tensor(a)
        for a in (
            norm,
            valid.astype("f4"),
            actions.astype("int64"),
            meta[:, 4].astype("f4"),
        )
    ]
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 96),
        nn.ReLU(),
        nn.Linear(96, 64),
        nn.ReLU(),
        nn.Linear(64, 6),
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00015
    )

    def objective(batch):
        return loss_parts(
            net(features[batch]), ok[batch], action[batch], grams[batch], risk
        )

    def report(row):
        print(json.dumps(row, ensure_ascii=True), flush=True)

    summary = dict(
        seed=seed,
        domain=domain,
        risk=risk,
        train_groups=len(idx),
        validation_groups=len(val),
        epochs=epochs,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        torch=torch.__version__,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if mixed:
        summary["extra_sha256"] = hashlib.sha256(extra.read_bytes()).hexdigest()
    report(summary)
    best = float("inf")
    history = []
    ti, vi = as_tensor(idx), as_tensor(val)
    for epoch in range(epochs + 1):
        if epoch:
            net.train()
            for batch in ti[torch.randperm(len(idx), device=device)].split(64):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(batch)
                loss.backward()
                optimizer.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            row = dict(
                epoch=epoch, train=float(objective(ti)), val=float(objective(vi))
            )
        history.append(row)
        if row["val"] < best:
            best = row["val"]
            summary["best_epoch"] = epoch
            weights = {
                f"{k}{i}": v.detach().cpu().numpy().copy()
                for i, m in enumerate(net[::2])
                for k, v in [("w", m.weight.T), ("b", m.bias)]
            }
        report(row)
    np.savez_compressed(out / "contact.npz", mean=mu, std=std, **weights)
    deploy = ContactNet(out / "contact.npz")
    _, _, forecast = deploy.predict(
        trace[val], np.broadcast_to(np.arange(4), valid[val].shape)
    )
    residual_sd = float(
        np.sqrt(np.mean(((forecast - meta[val, 4, None])[valid[val]]) ** 2))
    )
    summary["residual_sd"] = residual_sd
    np.savez_compressed(
        out / "contact.npz", mean=mu, std=std, residual_sd=residual_sd, **weights
    )
    summary.update(history=history, seconds=round(time.monotonic() - begin, 2))
    summary["validation"] = evaluate(deploy, meta, trace, valid, actions, val)
    for split, name in [(2, "test"), (3, "low_friction")]:
        summary[name] = evaluate(
            deploy, meta, trace, valid, actions, meta[:, 0] == split
        )
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(
        dict(
            done=True,
            best_epoch=summary["best_epoch"],
            test=summary["test"],
            low_friction=summary["low_friction"],
        )
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=DATASETS / "contact.npz")
    p.add_argument("--output", type=Path, default=Path("data/trained"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--groups", type=int, default=2048)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--risk", type=int, choices=[0, 8], default=8)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--domain", choices=["mixed", "normal"], default="mixed")
    p.add_argument("--extra", type=Path, default=DATASETS / "slippery.npz")
    args = p.parse_args()
    train(
        args.dataset,
        args.output,
        args.epochs,
        args.seed,
        args.groups,
        args.device,
        args.risk,
        args.domain,
        args.extra,
    )
