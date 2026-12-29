"""The project's 108-parameter controller, evaluated once per real key."""
import json
from pathlib import Path

import numpy as np


def _load():
    with Path(__file__).with_name("kernel.json").open() as f:
        return {k: np.array(v, np.float32) for k, v in json.load(f).items()}


WEIGHTS = _load()


def features(rgb, depth):
    """Eight statistics per 2x2 input tile. RGB is nonnegative, linear HDR."""
    h, w = depth.shape
    if h % 2 or w % 2:
        raise ValueError("Input height and width must be even")

    def tiles(x):
        return x.reshape(h // 2, 2, w // 2, 2)

    y = np.sqrt(rgb / (rgb + 32))
    c = (y[..., 0] + 2 * y[..., 1] + y[..., 2]) * .25
    a, b = c[::2, ::2], c[::2, 1::2]
    u, v = c[1::2, ::2], c[1::2, 1::2]
    gx, gy = b + v - a - u, u + v - a - b
    z = tiles(depth)
    span = np.ptp(z, (1, 3)) / np.maximum(.5, .012 * z.min((1, 3)))
    return np.stack([
        .5 * (a + b + u + v) - 1, 5 * np.ptp(tiles(c), (1, 3)),
        3 * abs(gx), 3 * abs(gy), 6 * gx * gy / (abs(gx) + abs(gy) + .04),
        3 * abs(v - b - u + a), np.minimum(1, span),
        3 * tiles(np.ptp(y, 2)).mean((1, 3)),
    ], -1).astype(np.float32)


def predict(rgb, depth):
    """Return positive-definite kernel coefficients xx, xy, yy and display gate."""
    w = WEIGHTS
    hidden = np.maximum(0, features(rgb, depth) @ w["hidden"].T + w["bias"])
    a, b, c, g = np.moveaxis(hidden @ w["out"].T + w["offset"], -1, 0)
    k = .5 / .31**2
    xx = k * np.exp(.85 * np.tanh(a))
    yy = k * np.exp(.85 * np.tanh(c))
    xy = .72 * np.sqrt(xx * yy) * np.tanh(b)
    gate = .4 / (1 + .6 * np.exp(-g))
    return np.stack((xx, xy, yy, gate), -1)
