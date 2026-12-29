"""Fixed 720p -> 1080p temporal backbone. The caller supplies trained tensors."""

import ctypes as ct
import struct
import numpy as np
import torch

P = ct.c_void_p
WIDTHS = (64, 96, 128, 128, 128, 128, 128, 128, 96, 64)
PROJECTIONS = dict(
    embed=(64, 128), d0=(96, 256), d1=(128, 384), u8=(384, 128), u9=(256, 96), pred=(128, 64)
)


def check(code):
    if code:
        raise RuntimeError(f"CUDA driver error {code}")


def tile(w):
    # Output groups of 8, K groups of 32, then the MMA lane layout.
    n, k = w.shape
    return w.reshape(n // 8, 8, k // 32, 2, 2, 4, 2).permute(0, 2, 1, 5, 4, 3, 6).contiguous()


def weights(path):
    with np.load(path, allow_pickle=False) as data:

        def load(name, shape, kind="e"):
            a = data[name]
            if a.dtype != np.dtype(kind) or a.shape != shape:
                raise ValueError(f"{name} needs {shape} {np.dtype(kind)}")
            x = torch.from_numpy(a).contiguous().cuda()
            return tile(x) if kind == "B" else x

        blocks = []
        for i, c in enumerate(WIDTHS):
            h = 2 if c == 64 else 4
            f = c * (2 if i else 4)
            shapes = dict(
                scale=(c,),
                qkv=(64 * h, c),
                proj=(c, 32 * h),
                bias=(c,),
                pos=(256 * h,),
                scale2=(c,),
                up=(f, c),
                bu=(f,),
                down=(c, f),
                bd=(c,),
            )
            blocks.append(
                [load(f"b{i}.{k}", s, "B" if len(s) == 2 else "e") for k, s in shapes.items()]
            )
        projs = {
            k: [load(k + ".weight", s, "B"), load(k + ".bias", (s[0],))]
            for k, s in PROJECTIONS.items()
        }
        return blocks, projs, load("phase", (8, 256), "H")


def buf(*shape, kind=torch.uint8):
    return torch.empty(shape, dtype=kind, device="cuda")


def pointers(xs):
    return [x.data_ptr() for x in xs]


class Texture(ct.Structure):
    _fields_ = [("array", P), ("tex", ct.c_uint64), ("surf", ct.c_uint64)]


class TemporalSR:
    """One instance per sequence. Calls and close use the creating CUDA stream."""

    def __init__(self, dll, folder, path):
        self.blocks, self.projs, self.phase = weights(path)
        self.dll = dll
        self.stream = P(torch.cuda.current_stream().cuda_stream)
        self.driver = ct.WinDLL("nvcuda.dll")
        self.modules = []
        self.kernels = {}
        for stem, names in [
            ("front", "firstIn"),
            ("wide", "fullTail"),
            ("warp", "d0 d1 u8"),
            ("s2", "s2warp96 s2warp128 s2up96"),
            ("dual", "dualInputs dualDecode"),
            ("resolve", "meterM bridgeMap tiled"),
        ]:
            ptx = (folder / (stem + ".ptx")).read_bytes()
            # PTX 8.7 introduced the E4M3 x E4M3 -> FP16 MMA spelling.
            if b"e4m3.e4m3" in ptx:
                ptx = ptx.replace(b".version 8.5", b".version 8.7")
            module = P()
            check(self.driver.cuModuleLoadData(ct.byref(module), ptx))
            self.modules.append(module)
            for name in names.split():
                fn = P()
                check(self.driver.cuModuleGetFunction(ct.byref(fn), module, name.encode()))
                self.kernels[name] = fn

        self.textures = []

        def tex(c=4, kind=0, linear=False, w=1280, h=720):
            t = Texture()
            check(dll.newTexture(ct.byref(t), w, h, c, kind, int(linear)))
            self.textures.append(t)
            return t

        self.rgb, self.z, self.mv = tex(), tex(1, 1), tex(2)
        self.ev = [tex(1, w=1, h=1) for _ in range(2)]
        self.hist = [tex(linear=True, w=2880, h=1620) for _ in range(2)]
        self.hidden = [tex(4, 3, True) for _ in range(2)]
        self.vel = [tex(2, 0, True) for _ in range(2)]
        self.near, self.far, self.mid = tex(2), tex(2), tex(2, 0, True)
        self.low = tex(4, 4, True, 1440, 810)
        self.linear = tex(4, 1, True, 1440, 810)
        self.maps = [tex(4, 2), tex(4, 2), tex()]
        self.encoded = [buf(1620, 2880, 4, kind=torch.half) for _ in range(2)]
        for i, m in enumerate(self.encoded):
            check(dll.bindMap(i, P(m.data_ptr()), ct.c_uint64(self.ev[i].tex)))
        self.sums = buf(518400 + 1013, kind=torch.float32)
        self.out = buf(1080, 1920, 4, kind=torch.float32)
        self.j = 0
        self.last = (0.0, 0.0)

    def launch(self, name, grid, block, fmt, *args):
        arg = ct.create_string_buffer(struct.pack("<" + fmt, *args))
        params = (P * 1)(ct.addressof(arg))
        check(
            self.driver.cuLaunchKernel(
                self.kernels[name], *grid, 1, *block, 1, 0, self.stream, params, None
            )
        )

    def project(self, name, x, w, h, c, groups, skip=None):
        up = skip is not None
        out = buf(2 * h, 2 * w, c, kind=torch.half) if up else buf(h, w, c)
        self.launch(
            name,
            ((w * h + 63) // 64, groups),
            (128, 1),
            "5Q3i4x",
            *pointers([x, *self.projs[name], out]),
            skip.data_ptr() if up else 0,
            w,
            h,
            self.j % 2,
        )
        return out

    def backbone(self, x):
        odd = self.j % 2
        skips = []
        for i, c in enumerate(WIDTHS):
            if i == 8:
                x = self.project("u8", x, 160 + 2 * odd, 92, 96, 8, skips.pop())
            py = 2 if i < 2 or (i < 8 and i % 2 == 0) else 0
            px = (2 - py if odd else py) if i < 8 else 0
            extra = []
            if i == 0:
                h, w = 368, 640
                kernel = "firstIn"
                extra = self.projs["embed"]
                out = buf(h, w, c)
            elif i == 9:
                h, w = 368, 640 + 4 * odd
                kernel = "fullTail"
                extra = [*self.projs["pred"], *self.projs["u9"], skips.pop()]
                out = buf(3, 736, 1280, 8)
            else:
                h, w, _ = x.shape
                kernel = ("s2up" if i == 8 else "s2warp") + str(c)
                out = buf(h, w, c)
            windows = (h + 2 * py) * (w + 2 * px) // 16
            self.launch(
                kernel,
                ((windows + 3) // 4, 1),
                (128, 1),
                f"12Q5i4x{len(extra)}Q",
                *pointers([x, out, *self.blocks[i]]),
                windows,
                w,
                h,
                odd if i == 9 else px,
                py,
                *pointers(extra),
            )
            if i < 2:
                skips.append(out)
                x = self.project("d" + str(i), out, w // 2, h // 2, WIDTHS[i + 1], 2)
            elif i == 8 and odd:
                x = out[:, 2:-2].contiguous()
            else:
                x = out
        return x

    def __call__(self, base, jitter):
        j = self.j
        c, p = j % 2, 1 - j % 2
        now = tuple(-jitter)
        for t, off, size in [(self.rgb, 0, 8), (self.z, 8, 4), (self.mv, 12, 4)]:
            check(
                self.dll.copyTexture(
                    ct.byref(t), P(base + off * 1280 * 720), size * 1280, 720, self.stream
                )
            )
        a = self.sums.data_ptr()
        b = a + 518400 * 4
        for n, w in [(0, 2025), (518400, 1013), (1013, 2), (2, 1)]:
            self.launch(
                "meterM",
                (w, 1),
                (256, 1),
                "4Qi4x",
                0 if n else self.rgb.tex,
                b,
                a,
                self.ev[c].surf if w == 1 else 0,
                n,
            )
            a, b = b, a
        inputs = buf(5, 736, 1280, kind=torch.int32)
        self.launch(
            "dualInputs",
            (80, 46),
            (16, 16),
            "14Q4fi4x",
            self.rgb.tex,
            self.z.tex,
            self.mv.tex,
            self.ev[c].tex,
            self.ev[p].tex,
            self.vel[p].tex,
            self.low.tex,
            self.hidden[p].tex,
            self.vel[c].surf,
            self.far.surf,
            self.mid.surf,
            self.near.surf,
            self.phase[j % 8].data_ptr(),
            inputs.data_ptr(),
            *now,
            *self.last,
            int(not j),
        )
        pred = self.backbone(inputs)
        self.launch(
            "dualDecode",
            (80, 45),
            (16, 16),
            "7Q4fi4x",
            pred.data_ptr(),
            self.near.tex,
            self.hidden[p].tex,
            self.hidden[c].surf,
            *(t.surf for t in self.maps),
            *now,
            *self.last,
            int(not j),
        )
        self.launch(
            "bridgeMap",
            (180, 51),
            (16, 16),
            "13Q2fi4xQ",
            self.rgb.tex,
            self.ev[c].tex,
            self.ev[p].tex,
            *(t.tex for t in self.maps),
            self.hist[p].tex,
            self.near.tex,
            self.far.tex,
            self.mid.tex,
            self.hist[c].surf,
            self.encoded[c].data_ptr(),
            self.linear.surf,
            *now,
            int(not j),
            self.low.surf,
        )
        self.launch(
            "tiled",
            (120, 68),
            (16, 16),
            "4Q2f",
            self.encoded[c].data_ptr(),
            self.ev[c].tex,
            self.rgb.tex,
            self.out.data_ptr(),
            *now,
        )
        self.j += 1
        self.last = now
        return self.out

    def close(self):
        torch.cuda.synchronize()
        for t in self.textures:
            check(self.dll.freeTexture(ct.byref(t)))
        for m in self.modules:
            check(self.driver.cuModuleUnload(m))
