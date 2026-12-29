"""Offline compaction for opaque, flat-ID visibility passes only."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Batch:
    positions: np.ndarray
    indices: np.ndarray
    two_sided: bool


def _split(positions, triangles, two_sided):
    if not len(triangles):
        return
    vertices, first, inverse = np.unique(
        triangles.ravel(), return_index=True, return_inverse=True
    )
    if len(vertices) > 65535:
        mid = len(triangles) // 2
        yield from _split(positions, triangles[:mid], two_sided)
        yield from _split(positions, triangles[mid:], two_sided)
        return
    order = first.argsort()
    local = order.argsort()[inverse].reshape(-1, 3).astype(np.uint16)
    yield Batch(positions[vertices[order]], local, two_sided)


def compact(positions, triangles):
    """Call separately for each constant surface ID and culling state.

    Cyclic permutations have the same winding. Opposite windings may share
    one two-sided draw only when no material or coverage depends on facing.
    """
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    if not len(t):
        return
    perm = (t.argmin(1)[:, None] + np.arange(3)) % 3
    canonical = np.take_along_axis(t, perm, axis=1)
    _, first = np.unique(canonical, axis=0, return_index=True)
    t = t[np.sort(first)]
    _, pick, group, count = np.unique(
        np.sort(t, axis=1), axis=0, return_index=True, return_inverse=True,
        return_counts=True,
    )
    paired = count[group.ravel()] == 2
    # Avoid extra draw calls for small groups.
    if paired.sum() > max(3000, .15 * len(t)):
        yield from _split(positions, t[~paired], False)
        yield from _split(positions, t[np.sort(pick[count == 2])], True)
    else:
        yield from _split(positions, t, False)
