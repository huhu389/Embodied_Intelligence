"""Offline contextual bandit. Predict measured return with optional pairwise human supervision."""

import argparse
import json
from pathlib import Path

import numpy as np

from shifang.push.model import DATA, forward, score


def evaluate(x, y, model):
    choice = score(x, model).argmax(1)

    def metrics(values):
        return dict(
            success=int(values[:, 1].sum()),
            n=len(values),
            unsafe=int(values[:, 3].sum()),
            mean_return=float(values[:, 0].mean().round(5)),
        )

    return dict(
        network=metrics(y[np.arange(len(y)), choice]),
        rule=metrics(y[:, 0]),
        random_success=float(y[:, :, 1].mean()),
        changed=int(np.sum(choice != 0)),
    )


def train(output, feedback=(), epochs=65, seed=17, progress=None, dataset=DATA):
    with np.load(dataset, allow_pickle=False) as data:
        meta, x, y = data["meta"], data["x"], data["y"]
    # Split whole layouts, including all five actions, before normalization.
    assert len(set(meta[:, 1])) == len(x)
    a, b = len(x) * 7 // 10, len(x) * 8 // 10
    xx = x[:a].reshape(-1, x.shape[-1])
    yy = y[:a, :, 0].ravel()
    rng = np.random.default_rng(seed)
    # Keep the physical minibatch order identical across both conditions.
    preference_rng = np.random.default_rng(seed + 1)
    size = 40
    model = dict(
        mean=xx.mean(0),
        scale=xx.std(0).clip(0.001),
        w=rng.normal(0, 0.12, (xx.shape[1], size)),
        b=np.zeros(size),
        v=rng.normal(0, 0.08, size),
        bias=np.array(yy.mean()),
    )
    keys = ["w", "b", "v", "bias"]
    m, v = ({k: np.zeros_like(model[k]) for k in keys} for _ in range(2))
    history = []
    best = np.inf
    step = 0
    pairs = np.array([r["pair"] for r in feedback])
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(xx))
        for start in range(0, len(xx), 128):
            idx = order[start : start + 128]
            batch = xx[idx]
            if len(pairs):
                # Preferred vs rejected action from the same initial scene.
                pair = pairs[
                    preference_rng.integers(len(pairs), size=min(len(pairs), 16))
                ]
                batch = np.vstack((batch, pair.reshape(-1, xx.shape[1])))
            z, h, pred = forward(batch, model)
            grad = (pred[: len(idx)] - yy[idx]) / len(idx)
            if len(pairs):
                gap = pred[len(idx) :].reshape(-1, 2) @ np.array([1.0, -1.0])
                d = -0.055 / (1 + np.exp(gap)) / len(gap)
                grad = np.r_[grad, np.column_stack((d, -d)).ravel()]
            dh = grad[:, None] * model["v"] * (1 - h * h)
            grads = dict(v=h.T @ grad, bias=grad.sum(), w=z.T @ dh, b=dh.sum(0))
            step += 1
            for k, g in grads.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                model[k] -= (
                    0.003
                    * (m[k] / (1 - 0.9**step))
                    / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
                )

        def mse(lo, hi):
            return float(np.mean((score(x[lo:hi], model) - y[lo:hi, :, 0]) ** 2))

        row = dict(epoch=epoch, train=mse(0, a), validation=mse(a, b))
        history.append(row)
        if row["validation"] < best:
            best = row["validation"]
            weights = {k: p.copy() for k, p in model.items()}
            selected = epoch
        if progress:
            progress(row)
    report = dict(
        seed=seed,
        epochs=epochs,
        selected=selected,
        groups=[a, b - a, len(x) - b],
        actions=x.shape[1],
        feedback=len(feedback),
        history=history,
        test=evaluate(x[b:], y[b:], weights),
    )
    if len(pairs):
        pref = score(pairs, weights)
        report["agreed"] = int((pref[:, 0] > pref[:, 1]).sum())
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "push.npz", **weights)
    (output / "push.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/trained"))
    p.add_argument("--dataset", type=Path, default=DATA)
    p.add_argument("--feedback", type=Path)
    p.add_argument("--epochs", type=int, default=65)
    args = p.parse_args()
    feedback = (
        json.loads(args.feedback.read_text(encoding="utf8"))["labels"]
        if args.feedback
        else []
    )
    print(train(args.output, feedback, args.epochs, dataset=args.dataset)["test"])
