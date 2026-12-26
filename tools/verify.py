"""Independent check of the 2012 devkit scoring rules on saved 16-bit PNGs."""
from pathlib import Path
import argparse
import csv
import numpy as np
from PIL import Image


def load(path):
    with Image.open(path) as image:
        assert image.mode in ("I;16", "I")
        return np.asarray(image, dtype=np.int32)


def fill(image):
    # Locate the nearest valid sample to each side on every scanline.
    x = np.arange(image.shape[1])
    left = np.maximum.accumulate(np.where(image > 0, x, -1), axis=1)
    right = np.minimum.accumulate(np.where(image > 0, x, len(x))[:, ::-1], axis=1)[:, ::-1]
    a = np.take_along_axis(image, left.clip(0), axis=1)
    b = np.take_along_axis(image, right.clip(0, len(x)-1), axis=1)
    out = np.where(left < 0, b, np.where(right == len(x), a, np.minimum(a, b)))
    valid = np.flatnonzero(out.any(axis=1))
    if not len(valid):
        raise ValueError("Empty disparity map")
    out[:valid[0]] = out[valid[0]]
    out[valid[-1]+1:] = out[valid[-1]]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("training", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    with (args.results / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 194
    different = 0
    for i, row in enumerate(rows):
        name = f"{i:06d}_10.png"
        assert row["pair"] == name
        raw = load(args.results / "disparity" / name)
        filled = fill(raw)
        if args.compare:
            other = load(args.compare / "disparity" / name)
            different += np.count_nonzero(raw != other)
        for key, folder in [("noc", "disp_noc"), ("all", "disp_occ")]:
            gt = load(args.training / folder / name)
            mask = gt > 0
            error = np.abs(filled[mask] - gt[mask])/256
            valid = raw[mask] > 0
            scores = {"mae": error.mean(), "raw_mae": error[valid].mean(),
                      "coverage": 100*valid.mean()}
            for threshold in range(2, 6):
                scores[f"bad{threshold}"] = 100*(error > threshold).mean()
            for name_key, score in scores.items():
                assert abs(float(row[key+"_"+name_key])-score) < 1e-6, (name, name_key)
    print("Verified all 194 pairs and both masks.")
    if args.compare:
        print(f"Different output pixels across platforms: {different}")


if __name__ == "__main__":
    main()
