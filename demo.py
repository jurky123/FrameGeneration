"""Render a real 3D fly-by through the D3D12 -> CUDA -> RGBA path."""

import argparse
import ctypes as ct
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from scene.harbor import build, camera, sunlight

P = ct.c_void_p
F = 960 / 0.839099631
K = np.array([[F, 0, 959.5], [0, -F, 539.5], [0, 0, 1.0]])
INV_K = np.linalg.inv(K)
MODES = {"full4": 11, "low4": 12, "half4": 14, "ref2": 11}


def halton(i, base):
    v, f = 0.0, 1.0
    while i:
        i, r = divmod(i, base)
        f /= base
        v += r * f
    return v - 0.5


def offsets(j):
    return [halton(j % 18 + 1, b) for b in (2, 3)]


def transform(src, target, jitter):
    a = src[:, :3] @ target[:, :3].T
    m = K @ np.column_stack((a @ INV_K, src[:, 3] - a @ target[:, 3]))
    return [*m.flat, *jitter]


def schedule(j, intervals):
    def pose(i):
        return camera(math.tau * i / (4 * intervals))

    cams = [pose(4 * j + i) for i in (-3, -2, -1, 0)]
    sources = [j - 1, j, *range(j - 2, j - 8, -1)]
    mat = [transform(pose(4 * k), c, offsets(k)) for c in cams for k in sources]
    return [np.ascontiguousarray(a, dtype="f") for a in (cams, pose(4 * j - 4), offsets(j), mat)]


def ptr(x):
    return P(x.ctypes.data)


def check(code):
    if code:
        raise RuntimeError(f"GPU call failed ({code})")


def run(args):
    import torch

    torch.cuda.init()
    stream = torch.cuda.current_stream()
    handle = P(stream.cuda_stream)
    dll = ct.CDLL(str(args.library.resolve()))
    addresses = (P * 3)()
    verts, ind = build()
    light = sunlight()
    check(
        dll.setup(
            addresses, ptr(verts), len(verts), ptr(ind), len(ind), ptr(light), int(args.window)
        )
    )
    check(dll.startSequence(*map(P, addresses)))
    sr = None
    if args.weights:
        from sr.network import TemporalSR

        sr = TemporalSR(dll, args.modules, args.weights)
    mult = 2 if args.mode == "ref2" else 4
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        pixels = np.empty((1080, 1920, 4), "B")
    times = []
    geometry = ct.c_double()
    schedules = [schedule(i, args.intervals) for i in range(-8, args.intervals)]
    try:
        for step, (cams, last, jit, mat) in enumerate(schedules):
            j = step - 8
            start = perf_counter()
            check(dll.render(MODES[args.mode], step % 2, mult, ptr(cams), ptr(last), ptr(jit)))
            check(dll.acquire(handle))
            key = sr(addresses[2], jit) if sr is not None else None
            check(
                dll.reconstruct(
                    mult, ptr(mat), ptr(jit), P(key.data_ptr() if key is not None else 0), handle
                )
            )
            stream.synchronize()
            if args.window:
                check(dll.show(mult))
            elapsed = perf_counter() - start
            if j < 0:
                continue
            check(dll.geometryTime(ct.byref(geometry)))
            times.append((elapsed * 1000, geometry.value))
            if args.output:
                for k in range(mult):
                    check(dll.readFrame((k + 1) * 4 // mult - 1, ptr(pixels)))
                    Image.fromarray(pixels).convert("RGB").save(
                        args.output / f"{mult*j+k:04}.png", compress_level=1
                    )
        ms, geo = np.mean(times, axis=0)
        print(
            f"{args.mode}, {len(ind)//3} triangles, {len(times)} intervals, "
            f"{ms:.3f} ms/interval, visibility {geo:.3f} ms (excludes PNG export)"
        )
    finally:
        check(dll.stopSequence())
        if sr is not None:
            sr.close()
        check(dll.finish())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="low4")
    parser.add_argument("--intervals", type=int, default=48)
    parser.add_argument("--library", type=Path, default=Path("build/Release/quad.dll"))
    parser.add_argument("--modules", type=Path, default=Path("build/sr"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.intervals < 1:
        parser.error("--intervals must be positive")
    if not args.window and not args.output:
        args.output = Path("output")
    run(args)
