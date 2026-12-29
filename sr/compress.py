"""CPU-only structured MLP channel elimination on the unscored prefix. Never read RGB or evaluation refs."""

from pathlib import Path
import csv
import sys
import numpy as np
import torch

d = Path(sys.argv[1])
activations = Path(sys.argv[2]) if len(sys.argv) > 2 else d
torch.set_num_threads(2)
lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
flut = (
    torch.arange(65536, dtype=torch.int32)
    .short()
    .view(torch.float16)
    .float()
    .nan_to_num()
    .clamp(-448, 448)
    .to(torch.float8_e4m3fn)
    .view(torch.uint8)
    .numpy()
)


def code(x):
    return flut[x.astype("e").view("H")]


def fp(x):
    return lut[code(x)]


def compress(i, writer):
    scale, up, bu, down, bd = [weights[f"b{i}.{k}"] for k in ("scale2", "up", "bu", "down", "bd")]
    x = np.concatenate([np.load(activations / f"act{i}_{n}.npy") for n in range(7, 17)]).astype("f")
    c = x.shape[1]
    if up.shape != (4 * c, c) or x.shape[0] <= 1536 * 8:
        raise ValueError("Expected an uncompressed 4x FFN and at least one held-out row")
    x = fp(x * scale / np.sqrt((x * x).sum(1, keepdims=True) + 2**-13))
    hidden = x @ lut[up].T + bu
    q = hidden.clip(-2, 2)
    h = fp(hidden * (0.5 + q * (0.412109375 - 0.0810546875 * np.abs(q))))
    w = lut[down].T.astype("d")
    y = h @ w + bd
    n = 1536 * 8
    avg = h[:n].mean(0, dtype="d")
    a = h[:n] - avg
    gram = a.T @ a / n
    gram.flat[:: len(w) + 1] += np.diag(gram).mean() * 0.002
    idx = np.arange(len(w))
    inv = np.linalg.inv(gram)
    for ratio in (3, 2):
        while len(idx) > ratio * c:
            # Predicted least-square increase after eliminating one channel; prune four per update.
            cost = (w * w).sum(1) / inv.diagonal()
            cut = cost.argsort()[:4]
            keep = np.flatnonzero(~np.isin(np.arange(len(idx)), cut))
            dxy = inv[np.ix_(keep, cut)] @ np.linalg.inv(inv[np.ix_(cut, cut)])
            w = w[keep] - dxy @ w[cut]
            inv = inv[np.ix_(keep, keep)] - dxy @ inv[np.ix_(cut, keep)]
            idx = idx[keep]
        # Refit downward weight rounding one coordinate at a time using input covariance.
        g = gram[np.ix_(idx, idx)]
        wq = fp(w)
        for _ in range(3):
            err = g @ (wq - w)
            for j in np.argsort(-g.diagonal()):
                new = fp(wq[j] - err[j] / g[j, j])
                err += g[:, j, None] * (new - wq[j])
                wq[j] = new
        b = (y[:n].mean(0) - avg[idx] @ wq).astype("e")
        pred = h[n:, idx] @ wq + b
        rel = np.std(y[n:] - pred) / np.std(y[n:])
        print(i, ratio, round(rel, 4), flush=True)
        writer.writerow([i, ratio, c, len(idx), rel])
        if ratio == 2:
            for name, value in zip(
                ("up", "bu", "down", "bd"), (up[idx], bu[idx], code(wq.T.copy()), b)
            ):
                weights[f"b{i}.{name}"] = value


with np.load(d / "full.npz", allow_pickle=False) as source:
    weights = dict(source)
with (d / "fit.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["block", "expansion", "width", "retained", "relative_std"])
    for i in range(1, 10):
        compress(i, w)
np.savez(d / "slim.npz", **weights)
