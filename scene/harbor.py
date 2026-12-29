"""A sunset pagoda on a rocky headland. World coordinates are in decimetres."""

import math
from random import Random
import numpy as np


def unit(a):
    return a / np.linalg.norm(a)


def camera(t):
    x = 23 * math.sin(t)
    eye = np.array([x, 61 + 3 * math.cos(t), -148 + 6 * math.cos(t)])
    z = unit(np.array([0, 49, 20]) - eye)
    right = unit(np.cross([0, 1, 0], z))
    axes = np.array([right, np.cross(z, right), z])
    return np.column_stack((axes, -axes @ eye))


def sunlight():
    z = unit(np.array([-0.42, 0.18, 1.0]))
    x = unit(np.cross([0, 1, 0], z))
    axes = np.array([x / 160, np.cross(z, x) / 130, z / 600])
    return np.column_stack((axes, [0, -0.38, 0.45])).astype("f")


def build():
    rng = Random(281)
    rand = rng.uniform
    verts, indices = [], []
    wood, red, trim = 0x612D22, 0xED3D11, 0xFFB841
    roof, tile, wall = 0x18263C, 0x364A5B, 0xFFEDBF
    stone = 0x736E75

    def mesh(points, faces, color, label=0):
        if not label:
            label = 1 + (len(indices) // 3) % 249
        value = label << 24 | (color & 255) << 16 | (color & 65280) | color >> 16
        start = len(verts)
        verts.extend((*v, value) for v in points)
        indices.extend(i + start for i in faces)

    def box(x, y, z, w, h, d, col, tag=0):
        mesh(
            [
                (x + a * w, y + b * h, z + c * d)
                for a in (-0.5, 0.5)
                for b in (-0.5, 0.5)
                for c in (-0.5, 0.5)
            ],
            (
                0,
                1,
                3,
                0,
                3,
                2,
                4,
                6,
                7,
                4,
                7,
                5,
                0,
                4,
                5,
                0,
                5,
                1,
                2,
                3,
                7,
                2,
                7,
                6,
                0,
                2,
                6,
                0,
                6,
                4,
                1,
                5,
                7,
                1,
                7,
                3,
            ),
            col,
            tag,
        )

    def solid(x, y, z, rx, ry, rz, col, n=9, tag=0, rough=0):
        points, faces = [], []
        for j in range(6):
            y0 = math.cos(math.pi * j / 5)
            for i in range(n):
                a = math.tau * i / n
                s = math.sin(math.pi * j / 5) * (1 + rand(-rough, rough))
                points.append((x + rx * s * math.cos(a), y + ry * y0, z + rz * s * math.sin(a)))
                if j:
                    k, m = (j - 1) * n + i, (j - 1) * n + (i + 1) % n
                    faces.extend([k, m, k + n, k + n, m, m + n])
        mesh(points, faces, col, tag)

    def lantern(x, y, z):
        solid(x, y, z, 1.17, 1.67, 1.17, trim, 12, 254)
        for s in (-1, 1):
            box(x, y + s * 1.49, z, 1.52, 0.37, 1.52, wood)
        box(x, y - 2.18, z, 0.24, 1, 0.24, red)

    def rail(x, y, z, n):
        for i in range(n + 1):
            box(x + 4 * i, y + 1.76, z, 0.57, 3.52, 0.57, red)
            box(x + 4 * i, y + 3.6, z, 0.75, 0.3, 0.75, trim)
        for dy in (0.62, 1.48, 3):
            box(x + 2 * n, y + dy, z, n * 4 + 0.6, 0.36, 0.42, red)

    def eaves(x, y, z, size):
        # Four curved roof panels with upturned corners, ribs and a gilt rim.
        for side in range(4):

            def pt(t, u, h):
                a = size * (1 - 0.70 * t)
                b = a * u
                height = y + 7 * t * t + 3.35 * abs(u) ** 4 * (1 - t) ** 2 + h
                return x + (b, a, -b, -a)[side], height, z + (-a, b, a, -b)[side]

            for i in range(40):
                u = i / 20 - 1
                for lo, hi, col, rise in [(u, u + 0.05, roof, 0), (u, u + 0.009, tile, 0.13)]:
                    mesh(
                        [pt(j / 8, v, rise) for j in range(9) for v in (lo, hi)],
                        [2 * j + k for j in range(8) for k in (0, 1, 2, 2, 1, 3)],
                        col,
                        150 + side,
                    )
                for h1, h2, col in [(0, -0.65, tile), (-0.65, -0.87, trim), (-0.87, -1.36, red)]:
                    mesh(
                        [pt(0, v, h) for h in (h1, h2) for v in (u, u + 0.05)],
                        (0, 1, 2, 1, 2, 3),
                        col,
                    )
            a, b, c = pt(0, 1, 0.23)
            solid(a, b, c, 0.55, 0.8, 0.55, trim)
            lantern(a, b - 3.5, c)

    box(0, -2, 200, 3200, 2, 3000, 0x205090, 255)
    # Small lateen sails and dark hulls give the water a sense of scale.
    for x, z, size in [(-67, 70, 0.94), (-112, 118, 0.64), (-144, 122, 0.44)]:
        solid(x, 0, z, 10 * size, 2 * size, 2.3 * size, wood)
        box(x, 10 * size, z, 0.34, 21 * size, 0.34, wood)
        mesh(
            [(x - 0.4, 20 * size, z), (x - 0.4, 3 * size, z), (x - 8 * size, 4 * size, z)],
            (0, 1, 2),
            0xFFE4B1,
        )
        mesh(
            [(x + 0.4, 16 * size, z), (x + 0.4, 3 * size, z), (x + 6 * size, 4 * size, z)],
            (0, 1, 2),
            0xE55329,
        )
    # Layered island silhouettes, each a distinct surface in the depth buffer.
    for level in range(3):
        for i in range(-11, 12):
            z = 250 + level * 151 + rand(-36, 36)
            solid(
                i * 66,
                0,
                z,
                rand(60, 130),
                rand(18, 55) + level * 19,
                57,
                [0x243451, 0x324569, 0x5E5773][level],
                16,
                230 + level,
                0.29,
            )
    for i in range(180):
        a = rand(0, math.tau)
        solid(
            37 + math.cos(a) * rand(30, 60),
            rand(1, 12),
            32 + math.sin(a) * rand(29, 63),
            rand(4, 17),
            rand(8, 22),
            rand(6, 15),
            rng.choice([0x44434E, 0x51464B, 0x283448, 0x7A625C]),
            7,
            0,
            0.29,
        )
    box(39, 16, 24, 76, 28, 75, stone)
    box(39, 30, 24, 80, 2, 79, 0xBFB1A2)
    for i in range(5):
        box(39, 31 + i, 24, 51 - i * 1.5, 1, 51 - i * 1.5, 0xA69282)
    for level in range(4):
        y, x, z = 36 + level * 16, 39, 24
        r = 16 - 1.85 * level
        box(x, y + 5, z, 2 * r, 10, 2 * r, wall)
        box(x, y, z, 2 * r + 8, 1.8, 2 * r + 8, wood)
        for face in range(4):

            def panel(i, h, d, w, b, k, col):
                dx, dz = (i, d, -i, -d)[face], (-d, i, d, -i)[face]
                box(x + dx, y + h, z + dz, k if face % 2 else w, b, w if face % 2 else k, col)

            for j in range(-4, 5):
                pos = j * r / 4
                panel(pos, 5, r + 0.5, 0.72, 11, 0.84, red)
                if j < 4:
                    panel(pos + r / 8, 5, r + 0.1, r / 4 - 0.6, 5.8, 0.26, wood)
                    for k in range(3):
                        panel(
                            pos + r / 8, 3.4 + 1.6 * k, r + 0.32, r / 4 - 0.8, 1.28, 0.22, 0xFFC25A
                        )
                    panel(pos + r / 8, 5, r + 0.5, 0.16, 6, 0.2, wood)
                panel(pos, 10, r + 2.3, 1.1, 1.3, 5.4, red)
                panel(pos, 10, r + 5, 1.2, 0.96, 0.35, trim)
            for b in (1, 8.7, 10.1):
                panel(0, b, r + 0.8, 2 * r + 2, 0.71, 1, red)
            for i in range(-6, 7):
                panel(i * (r + 3) / 6, 2, r + 3.4, 0.36, 2.65, 0.39, red)
            panel(0, 3, r + 3.4, 2 * r + 6.6, 0.53, 0.56, red)
        eaves(x, y + 10.85, z, r + 8.8)
    box(39, 108, 24, 0.78, 21, 0.78, trim)
    for i in range(8):
        solid(39, 102 + i * 1.53, 24, 3 - 0.28 * i, 0.51, 3 - 0.28 * i, trim, 16)
    solid(39, 117, 24, 1.35, 2, 1.35, trim)
    rail(-1, 31, -14, 20)

    # Gate, stone stairs and a foreground walkway.
    for i in range(31):
        box(11, 30.5 - 0.6 * i, -16 - 2 * i, 19, 1.4, 2.2, stone)
    for i in range(15):
        for x in (1, 21):
            y = 30.5 - 1.2 * i
            z = -16 - 4 * i
            box(x, y + 1.32, z, 0.66, 4.5, 0.66, red)
            box(x, y + 3.58, z, 0.76, 0.28, 0.76, trim)
            for dy in (1.0, 2.9):
                mesh(
                    [(x, y + dy + a - b * 1.2, z - b * 4) for b in (0, 1) for a in (0, 0.38)],
                    (0, 1, 2, 1, 2, 3),
                    red,
                )
    for x in (2, 20):
        box(x, 42, -16, 1.7, 23, 1.7, red)
        box(x, 32, -16, 2.3, 4, 2.3, roof)
    for y, w, d, col in [(48, 24, 1.1, red), (53, 30, 2, red), (54.6, 32, 1, roof)]:
        box(11, y, -16, w, d, 2.7, col)
    box(11, 50.5, -17, 3.4, 4.4, 0.7, wood)
    for i in range(5):
        lantern(4 + i * 3.5, 45, -16)
    box(0, 14, -73, 205, 1.4, 16, wood)
    rail(-98, 14.6, -66, 49)
    for x in range(-96, 97, 18):
        box(x, 9, -68, 2, 19, 2, wood)

    def tree(x, y, z, h, autumn):
        box(x, y + h * 0.44, z, h * 0.088, h * 0.92, h * 0.088, wood)
        palette = (
            [0xD92F08, 0xFF5412, 0xFF881A, 0x9A1516, 0xF35519]
            if autumn
            else [0x284834, 0x345E43, 0x386655]
        )
        for i in range(57):
            a = rand(0, math.tau)
            radius = rand(0.06, 0.42) * h
            u = x + radius * math.sin(a)
            v = z + radius * math.cos(a)
            b = y + h * (1.08 - rand(0.15, 0.38)) - radius * 0.45
            solid(u, b, v, h * 0.158, h * 0.103, h * 0.14, rng.choice(palette), 7, 0, 0.36)
            if autumn:
                for _ in range(16):
                    solid(
                        u + rand(-0.22, 0.22) * h,
                        b + rand(-0.14, 0.14) * h,
                        v - h * 0.15,
                        0.026 * h,
                        0.019 * h,
                        0.024 * h,
                        rng.choice(palette),
                        4,
                        0,
                        0.3,
                    )

    for k in range(18):
        tree(rand(56, 104), 23, rand(-15, 48), rand(9, 29), k % 3 == 0)
    for i in range(9):
        tree(rand(-8, 10), 24, rand(2, 62), rand(10, 26), i % 3 == 0)
    tree(-62, 14, -68, 59, True)
    tree(67, 14, -63, 41, True)
    for x in (-38, 47):
        box(x, 31, -70, 1.4, 35, 1.4, wood)
        box(x, 48, -70, 9, 0.95, 1, wood)
        for u in (-3, 3):
            lantern(x + u, 45, -70)
    data = np.array(verts, dtype="f")
    data.view("I")[:, 3] = np.fromiter((v[3] for v in verts), dtype="I")
    return data, np.array(indices, dtype="I")
