"""Write a small synthetic dataset in the same layout as preprocessed ImageCAS, so the
training / inference code can be exercised before the real data arrives (week 0-1).

    python -m hridaymap.phantom.make_dataset --n 6 --out data/synthetic
    python -m hridaymap.seg.train --processed data/synthetic --arch tiny --patch 48 --epochs 2
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..data.io import save_volume
from .synthetic_ct import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--spacing", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out)
    index = []
    for i in range(args.n):
        rng = np.random.default_rng(1000 + i)
        lesions = [{"vessel": v, "at": float(rng.uniform(0.2, 0.7)), "pct": float(rng.uniform(20, 80)),
                    "length_mm": float(rng.uniform(4, 9)),
                    "plaque": str(rng.choice(["noncalcified", "calcified", "mixed"]))}
                   for v in rng.choice(["LAD", "LCX", "RCA"], size=2, replace=False)]
        case = generate(seed=1000 + i, spacing=args.spacing, rotation="random",
                        blood_hu=float(rng.uniform(300, 600)), lesions=lesions)
        d = out / f"synthetic_{i:03d}"
        sp = case["spacing"]
        save_volume(d / "ct.nii.gz", case["ct"], sp)
        save_volume(d / "label.nii.gz", case["label"], sp)
        for k, v in case["masks"].items():
            save_volume(d / f"{k}.nii.gz", v, sp)
        (d / "truth.json").write_text(json.dumps(case["truth"]))
        (d / "meta.json").write_text(json.dumps({"spacing": list(sp), "original_spacing": list(sp),
                                                 "shape": list(case["ct"].shape)}))
        split = "test" if i == args.n - 1 else "val" if i == args.n - 2 else "train"
        index.append({"id": d.name, "split": split, "dir": str(d)})
        print("wrote", d, split)
    (out / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
