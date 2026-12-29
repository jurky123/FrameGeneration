"""Render a moving cable car with analytic visibility and independently moving layers."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image

from .reconstruct import Key, SCALE, Surface, grid, interval

# Coordinates below use a 480 x 270 canvas. Positive y points down.
SIZE = (270, 480)
SPEED = np.array([0, -1, -3, -6, 0, 15, -21], np.float32)
DEPTH = np.array([1500, 900, 720, 420, 230, 205, 55], np.float32)
JITTER = ((0, -1/6), (-.25, 1/6), (.25, -7/18), (-.375, -1/18),
          (.125, 5/18), (-.125, -5/18), (.375, 1/18), (-.4375, 7/18))


def cabin(x, y, t):
    u = x - (203 + 15*t)
    v = y - (103 - 1.8*t)
    return u, v


def visibility(x, y, t):
    ids = np.zeros(x.shape, np.uint8)
    for layer in (1, 2, 3):
        q = x - SPEED[layer]*t
        ridge = 105 + 39*layer - 50*np.abs(np.sin(q*.013 + layer*2.3))
        ridge += 8*np.cos(q*.063 + layer) + 3*np.sin(q*.22)
        if layer == 3:
            ridge -= 18*(1-abs((q % 12)-6)/6)
        ids[y > ridge] = layer
    line = y - 103 + .12*(x - 203)
    ids[(abs(line) < .76) | (abs(line + 7) < .48)] = 4
    u, v = cabin(x, y, t)
    hull = (np.maximum(abs(u)-31, 0)**2 + np.maximum(abs(v-46)-20, 0)**2) < 8**2
    hanger = ((abs(u-.32*(v-18)) < 2) & (v >= -4) & (v < 19))
    wheels = (abs(abs(u+6)-7)**2 + (v+.12*u+3)**2 < 15)
    ids[hull | hanger | wheels | ((abs(u) < 34) & (abs(v-18) < 2))] = 5
    # Thin foreground structure can hide either or both color observations.
    post = x + 21*t - 356
    ids[(abs(post) < 5) | (abs(post-14) < 1.1) |
        ((abs(post-6) < 8) & (abs((y % 24) - 2*post) < 1.6))] = 6
    return Surface(DEPTH[ids], ids)


def shade(x, y, t, surface):
    """Called for real keys only. Return linear light in the controller's units."""
    ids = surface.ids
    sky = np.clip(y/160, 0, 1)[..., None]
    c = (1-sky)*[65, 145, 189] + sky*[255, 231, 180]
    c[(x-372)**2 + (y-49)**2 < 26**2] = [255, 249, 206]
    for k, paint in enumerate(([139, 166, 176], [67, 115, 137],
                                [23, 65, 84], [27, 48, 58]), 1):
        c[ids == k] = paint
    snow = 144 - 50*abs(np.sin((x+t)*.013 + 2.3)) + 4*np.cos(.21*x)
    c[(ids == 1) & (y < snow+13)] = [243, 242, 223]
    u, v = cabin(x, y, t)
    car = ids == 5
    c[car] = [40, 46, 57]
    c[car & (v > 22) & (v < 70)] = [224, 64, 36]
    glass = car & (v > 26) & (v < 49) & (abs(u) < 34) & (abs(abs(u)-11) > 2)
    c[glass] = [27, 64, 83]
    c[glass & (abs(u + .5*v) < 6)] = [69, 119, 141]
    c[car & (abs(v-54) < 1.6)] = [255, 226, 166]
    c[car & (u*u + (v-62)**2 < 14)] = [255, 226, 166]
    c[ids == 6] = [17, 37, 48]
    return (32 * (c / 255)**2.2).astype(np.float32)


def project(x, y, surface, target_time, source_time):
    dt = source_time - target_time
    return (x + dt*SPEED[surface.ids],
            y - dt*1.8*(surface.ids == 5), surface.depth)


def key(t):
    x, y = grid(tuple(int(n/SCALE) for n in SIZE))
    jitter = JITTER[t % len(JITTER)]
    x, y = (x+jitter[0])*SCALE, (y+jitter[1])*SCALE
    geo = visibility(x, y, t)
    return Key(t, jitter, shade(x, y, t, geo), geo)


def display(rgb):
    return Image.fromarray(np.rint(255 * np.clip(rgb / 32, 0, 1)**(1/2.2)).astype("uint8"))


def render(folder, multiple, count, reuse):
    folder.mkdir(exist_ok=True, parents=True)
    history = [key(t) for t in range(-7, 1)]
    for i in range(count):
        history = history[1:] + [key(i+1)]
        for time, rgb in interval(history, visibility, project, multiple, reuse):
            display(rgb).save(folder / f"{round(time*multiple):04d}.png")
    print(f"{count*multiple} frames written to {folder}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--multiple", type=int, choices=(2, 4), default=4)
    parser.add_argument("--intervals", type=int, default=3)
    parser.add_argument("--full", action="store_true", help="Draw endpoint geometry separately")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    render(args.out, args.multiple, args.intervals, not args.full)
