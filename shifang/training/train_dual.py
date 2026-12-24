"""Heteroscedastic residual net and finite-horizon fitted Q on dual probe replay."""

import argparse
import copy
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shifang.dual.exploration import (
    BINS,
    BUDGET,
    estimate,
    evidence,
    features,
    physical,
    state_index,
)


def noisy(x, rng):
    out = x.copy()
    out[:, :, 0] += rng.normal(0, 0.035, (len(x), 52)) - rng.normal(
        0, 0.035 / np.sqrt(6), (len(x), 1)
    )
    return out


def fit_net(train, val, rng):
    x, y = train
    vx, vy = val
    base, z = features(noisy(x, rng))
    p = dict(mean=z.mean(0), std=z.std(0).clip(0.012), scale=np.array(1.0))

    def encode(data):
        offset, z = features(data)
        return torch.tensor(
            ((z - p["mean"]) / p["std"]).clip(-8, 8), dtype=torch.float32
        ), torch.tensor(offset, dtype=torch.float32)

    net = nn.Sequential(
        nn.Linear(z.shape[-1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 140, eta_min=0.0002)

    def loss(batch, offset, truth):
        residual, logsd = net(batch).unbind(1)
        logsd = logsd.clamp(-1.5, 4.5)
        error = offset + residual - truth
        # Gaussian negative log likelihood plus a small robust location loss.
        return (
            0.5 * (error * torch.exp(-logsd)) ** 2 + logsd + 0.04 * error.abs()
        ).mean()

    v, off = encode(vx)
    best = np.inf
    history = []
    for ep in range(140):
        data, offset = encode(noisy(x, rng))
        for batch in torch.randperm(len(x)).split(96):
            opt.zero_grad()
            obj = loss(
                data[batch], offset[batch], torch.tensor(y, dtype=torch.float32)[batch]
            )
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        schedule.step()
        with torch.no_grad():
            score = loss(v, off, torch.tensor(vy, dtype=torch.float32)).item()
            history.append(round(score, 5))
            if score < best:
                best = score
                chosen = copy.deepcopy(net)
    for i, layer in enumerate(chosen[::2]):
        p["w" + str(i)] = layer.weight.detach().numpy().T
        p["b" + str(i)] = layer.bias.detach().numpy()
    return p, history


def fit_q(x, y, p, rng, n=24000):
    # A replay bank stores measured physics. Resample sensor and tare noise,
    # keeping a common latent trace on repeated probes of the same object.
    bank = np.tile(x, (48, 1, 1))
    mu, sd = estimate(noisy(bank, rng), p)
    mu, sd = mu.reshape(48, -1), sd.reshape(48, -1)
    # Build tasks around the measured masses; targets vary, never an input label.
    objects = rng.integers(len(y), size=(n, 3))
    truth = y[objects]
    target = truth.max(1) + rng.integers(-18, 19, n)
    target = target.clip(10, 470)
    ids = (rng.integers(48, size=(n, 3, 4)), objects[:, :, None])
    precision = 1 / sd[ids] ** 2
    total = precision.cumsum(2)
    mean = (precision * mu[ids]).cumsum(2) / total
    std = 1 / np.sqrt(total)
    nstate = 2 * (len(BINS) + 1)
    q = np.full((2, 2, BUDGET + 1, nstate, 5), -np.inf)
    support = np.zeros_like(q, dtype=int)
    # Backward fitted Q iteration. Enumerate reachable measurement counts,
    # regress Bellman targets within bins of standardized evidence.
    index = np.arange(n)
    for maximal in (0, 1):
        future = {}
        for used in range(BUDGET, 1, -1):
            left = BUDGET - used
            unseen = int(used == 2)
            states = (
                [(1, 1, 0)]
                if unseen
                else [c for c in product(range(1, 5), repeat=3) if sum(c) == used]
            )
            sums = np.zeros((nstate, 5))
            counts = support[maximal, unseen, left]
            ids_by_state = {}
            for c in states:
                m = np.stack(
                    [
                        mean[:, j, k - 1] if k else np.full(n, -1e6)
                        for j, k in enumerate(c)
                    ],
                    1,
                )
                s = np.stack([std[:, j, max(0, k - 1)] for j, k in enumerate(c)], 1)
                a, b = np.argsort(-m, axis=1)[:, :2].T
                za, zb = s[index, a], s[index, b]
                z = evidence(m[index, a], m[index, b], za, zb, maximal, target)
                state = state_index(z, za >= zb)
                ids_by_state[c] = state

                def add(act, reward, mask=None):
                    ii = state if mask is None else state[mask]
                    rr = reward if mask is None else reward[mask]
                    sums[:, act] += np.bincount(ii, weights=rr, minlength=nstate)
                    counts[:, act] += np.bincount(ii, minlength=nstate)

                if not (maximal and unseen):
                    goal = truth.max(1) if maximal else target
                    add(0, np.where(truth[index, a] >= goal, 1.0, -3.0))
                    add(1, np.where(truth.max(1) < goal, 1.0, -0.8))
                if left:
                    for j in range(3):
                        nxt = tuple(v + int(j == k) for k, v in enumerate(c))
                        if nxt not in future:
                            continue
                        reward = future[nxt] - 0.025
                        if unseen:
                            add(2, reward)
                        else:
                            add(3, reward, a == j)
                            add(4, reward, b == j)
            table = q[maximal, unseen, left]
            np.divide(sums, counts, out=table, where=counts > 0)
            seen = np.flatnonzero(counts.sum(1))
            for k in np.flatnonzero(counts.sum(1) == 0):
                table[k] = table[seen[np.argmin(abs(seen - k))]]
            future = {c: table[ids].max(1) for c, ids in ids_by_state.items()}
    return q, support


def train(dataset, out, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    with np.load(dataset) as f:
        k = f["seed"] - 400000
        x, y = f["trace"], f["grams"]
    if len(np.unique(k)) != 768 or len(k) != 1536:
        raise ValueError("Expected all 768 dual-arm layouts")

    def split(lo, hi, repeat=1):
        mask = (k >= lo) & (k < hi)
        return noisy(np.tile(x[mask], (repeat, 1, 1)), rng), np.tile(y[mask], repeat)

    val = split(576, 672, 8)
    p, hist = fit_net((x[k < 480], y[k < 480]), val, rng)
    vx, vy = val

    def error(ab):
        return abs(physical(vx, *ab) - vy).mean()

    p["window"] = np.array(
        min(((a, b) for a in range(22, 50) for b in range(a + 3, 53)), key=error)
    )
    cx, cy = split(672, 720, 16)
    mu, sd = estimate(cx, p)
    p["scale"] = np.quantile(abs(mu - cy) / sd, 0.95) / 1.96
    for key, ab in [("window", (39, 46)), ("tuned", p["window"])]:
        p[key + "_sd"] = np.quantile(abs(physical(cx, *ab) - cy), 0.95) / 1.96
    mask = (k >= 480) & (k < 576)
    p["q"], p["support"] = fit_q(x[mask], y[mask], p, rng)
    tx, ty = split(720, 768)
    mu, sd = estimate(tx, p)
    info = dict(
        seed=seed,
        source_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        layout_counts=[480, 96, 96, 48, 48],
        best_epoch=int(np.argmin(hist)) + 1,
        val_loss=hist,
        window=p["window"].tolist(),
        calibration=float(p["scale"]),
        q_tasks_per_goal=24000,
        reward=dict(correct=1, wrong=-3, miss=-0.8, probe=-0.025),
    )
    for key, pred, sigma in [
        ("window", physical(tx, 39, 46), p["window_sd"]),
        ("tuned", physical(tx, *p["window"]), p["tuned_sd"]),
        ("net", mu, sd),
    ]:
        e = abs(pred - ty)
        info[key + "_test"] = dict(
            n=len(e),
            mae=float(e.mean()),
            p95=float(np.quantile(e, 0.95)),
            coverage=float(np.mean(e <= 1.96 * sigma)),
            mean_sd=float(np.mean(sigma)),
        )
    out.mkdir(exist_ok=True, parents=True)
    path = out / "dual-explore.npz"
    np.savez_compressed(path, **p)
    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "dual-training.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print({k: v for k, v in info.items() if k != "val_loss"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/dual-probes.npz")
    )
    parser.add_argument("--output", type=Path, default=Path("data/dual-training"))
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    train(args.dataset, args.output, args.seed)
