"""Score matched PNG sequences with the phase split used for the 4x study."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def compare(reference, candidate, multiple):
    names = sorted(p.name for p in reference.glob("*.png"))
    if (
        not names
        or len(names) % multiple
        or names != sorted(p.name for p in candidate.glob("*.png"))
    ):
        raise ValueError("Provide two complete sequences with matching filenames")
    rows = []
    previous = None
    for name in names:
        with Image.open(reference / name) as source, Image.open(candidate / name) as image:
            if image.size != source.size:
                raise ValueError(f"Image size differs for {name}")
            gray = source.convert("L")
            edge = (
                np.asarray(gray.filter(ImageFilter.MaxFilter(3)), dtype=np.int16)
                - np.asarray(gray.filter(ImageFilter.MinFilter(3)))
            ) >= 30
            delta = np.asarray(image.convert("RGB"), dtype=np.int16) - np.asarray(
                source.convert("RGB")
            )
        err = np.abs(delta)
        rows.append(
            [
                np.mean(delta.astype("f") ** 2),
                err.mean(),
                err[edge].mean() if edge.any() else np.nan,
                100 * (err.max(axis=2) > 32).mean(),
                np.abs(delta - previous).mean() if previous is not None else np.nan,
            ]
        )
        previous = delta
    return np.array(rows)


def report(rows, multiple):
    print("phase,frames,psnr,mae,edge_mae,pct_gt32,temporal")
    for phase in range(multiple + 1):
        subset = rows[phase - 1 :: multiple] if phase else rows
        means = [np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in subset.T]
        means[0] = 10 * np.log10(255**2 / means[0]) if means[0] else np.inf
        print(
            "all" if not phase else f"{phase}/{multiple}",
            len(subset),
            *(f"{m:.5f}" for m in means),
            sep=",",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--multiple", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    report(compare(args.reference, args.candidate, args.multiple), args.multiple)
