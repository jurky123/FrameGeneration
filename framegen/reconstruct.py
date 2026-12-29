"""Portable reference for 1.5x spatial reconstruction and 2x/4x interpolation.

All positions are measured from the top-left pixel corner in output pixels.
Depth is positive camera-space distance. Surface IDs in this reference must
stay stable across frames. GPU local IDs are only for within-frame boundaries.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .kernel import predict

OFFSETS = np.array([[-1, -3], [3, -1], [-3, 1], [1, 3]], np.float32) / 8
SCALE = 1.5


@dataclass
class Surface:
    depth: np.ndarray
    ids: np.ndarray


@dataclass
class Key:
    time: float
    jitter: tuple[float, float]
    rgb: np.ndarray
    geometry: Surface
    kernel: np.ndarray = field(init=False)

    def __post_init__(self):
        self.kernel = predict(self.rgb, self.geometry.depth)


def grid(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return x + .5, y + .5


def key_geometry(key, x, y):
    """Reuse low-rate depth and IDs at the four output sample locations."""
    h, w = key.geometry.depth.shape
    i = np.floor(x / SCALE - key.jitter[0]).astype(int).clip(0, w - 1)
    j = np.floor(y / SCALE - key.jitter[1]).astype(int).clip(0, h - 1)
    return Surface(key.geometry.depth[j, i], key.geometry.ids[j, i])


def gather(key, x, y, surface, time, project):
    """Project into a true observation and reject taps on the wrong surface."""
    x, y, z = project(x, y, surface, time, key.time)
    u = x / SCALE - key.jitter[0] - .5
    v = y / SCALE - key.jitter[1] - .5
    h, w = key.geometry.ids.shape
    ix = np.floor(u + .5).astype(np.int32)
    iy = np.floor(v + .5).astype(np.int32)
    tile = key.kernel[iy.clip(0, h - 1) // 2, ix.clip(0, w - 1) // 2]
    xx, xy, yy, gate = np.moveaxis(tile, -1, 0)
    color = np.zeros((*z.shape, 3), np.float32)
    mass = np.zeros_like(z, dtype=np.float32)
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        i = np.floor(u).astype(np.int32) + dx
        j = np.floor(v).astype(np.int32) + dy
        inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        i, j = i.clip(0, w - 1), j.clip(0, h - 1)
        same = key.geometry.ids[j, i] == surface.ids
        visible = abs(key.geometry.depth[j, i] - z) <= np.maximum(.5, .012 * z)
        a, b = (i - u) * SCALE, (j - v) * SCALE
        weight = np.exp(-(xx * a*a + 2 * xy * a*b + yy * b*b))
        weight *= inside & same & visible
        color += key.rgb[j, i] * weight[..., None]
        mass += weight
    ok = mass > 1e-6
    return color / np.maximum(mass[..., None], 1e-6), ok, gate


def resolve(keys, time, phase, x, y, surface, project):
    left, right = keys[-2:]
    a, va, ga = gather(left, x, y, surface, time, project)
    b, vb, gb = gather(right, x, y, surface, time, project)
    # An unsupported endpoint contributes zero if only the other endpoint sees it.
    t = np.where(va == vb, phase, vb.astype(np.float32)).astype(np.float32)
    result = a + (b - a) * t[..., None]
    gate = ga + (gb - ga) * t
    missing = ~(va | vb)
    for key in reversed(keys[:-2]):
        if not missing.any():
            break
        idx = np.where(missing)
        target = Surface(surface.depth[idx], surface.ids[idx])
        c, valid, g = gather(key, x[idx], y[idx], target, time, project)
        result[idx], gate[idx] = c, g
        missing[idx] = ~valid
    if missing.any():
        # Last resort when no input has seen this surface.
        h, w = right.geometry.ids.shape
        i = (x[missing] / SCALE).astype(int).clip(0, w - 1)
        j = (y[missing] / SCALE).astype(int).clip(0, h - 1)
        result[missing] = right.rgb[j, i]
    return result, gate


def interval(keys: list[Key], visibility: Callable, project: Callable,
             multiple=4, reuse=True):
    """Yield (time, linear RGB) in presentation order. Never append generated RGB."""
    if multiple not in (2, 4) or len(keys) < 2:
        raise ValueError("Need two or more real keys and a multiplier of 2 or 4")
    keys = keys[-8:]
    left, right = keys[-2:]
    shape = tuple(int(v * SCALE) for v in right.geometry.depth.shape)
    x, y = grid(shape)
    for step in range(1, multiple + 1):
        phase = step / multiple
        time = left.time + phase * (right.time - left.time)
        colors, gates = [], []
        for dx, dy in OFFSETS:
            u, v = x + dx, y + dy
            if reuse and step == multiple:
                surface = key_geometry(right, u, v)
            else:
                surface = visibility(u, v, time)
            c, g = resolve(keys, time, phase, u, v, surface, project)
            colors.append(c)
            gates.append(g)
        rgb = np.mean(colors, axis=0)
        # Public display filter uses the predicted gate for a mild local correction.
        pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = (pad[2:, 1:-1] + pad[:-2, 1:-1] + pad[1:-1, 2:] + pad[1:-1, :-2]) * .25
        yield time, np.maximum(0, rgb + np.mean(gates, axis=0)[..., None] * (rgb - avg))
