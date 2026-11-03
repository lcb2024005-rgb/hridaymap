"""Whole-scan prediction: sliding window + flip test-time augmentation.

Keeps the soft probability map (weeks 5 and 7 need it) and a disagreement map
(std over flipped predictions, used for confidence flags).

    python -m hridaymap.seg.infer --checkpoint runs/unet/best.pt --processed data/processed --split test
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from ..config import DEFAULT
from ..data.io import load_volume, save_volume
from .baseline import keep_aorta_connected
from .metrics import all_metrics
from .model import build_model


def pick_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path, device=None):
    device = device or pick_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt.get("arch", "unet")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def normalise(ct, cfg=DEFAULT):
    return np.clip((ct - cfg.hu_min) / (cfg.hu_max - cfg.hu_min), 0, 1).astype(np.float32)


@torch.no_grad()
def predict_probability(model, ct, cfg=DEFAULT, tta=None):
    """Returns (probability map, disagreement map), both float32 like ct."""
    tta = cfg.tta_flips if tta is None else tta
    device = next(model.parameters()).device
    x = torch.from_numpy(normalise(ct, cfg))[None, None].to(device)
    flips = [()] + ([(2,), (3,), (4,)] if tta else [])
    probs = []
    for f in flips:
        xi = torch.flip(x, f) if f else x
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = sliding_window_inference(xi, cfg.patch_size, cfg.sw_batch_size, model,
                                              overlap=cfg.sw_overlap, mode="gaussian")
        p = torch.softmax(logits.float(), 1)[:, 1:2]
        if f:
            p = torch.flip(p, f)
        probs.append(p[0, 0].cpu().numpy())
    stack = np.stack(probs)
    dis = stack.std(0) if len(probs) > 1 else np.zeros_like(stack[0])
    return stack.mean(0).astype(np.float32), dis.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--processed", required=True, help="folder with index.json from preprocess")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/predictions")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    model = load_checkpoint(args.checkpoint)
    index = [c for c in json.loads((Path(args.processed) / "index.json").read_text())
             if c["split"] == args.split]
    rows = []
    for c in index:
        d = Path(c["dir"])
        ct, sp, _ = load_volume(d / "ct.nii.gz")
        prob, dis = predict_probability(model, ct, tta=not args.no_tta)
        if (d / "aorta.nii.gz").exists():
            prob, mask = keep_aorta_connected(prob, sp, load_volume(d / "aorta.nii.gz")[0] > 0.5)
        else:
            mask = prob > 0.5
        out = Path(args.out) / c["id"]
        save_volume(out / "prob.nii.gz", prob, sp)
        save_volume(out / "disagreement.nii.gz", dis, sp)
        save_volume(out / "mask.nii.gz", mask, sp)
        if (d / "label.nii.gz").exists():
            m = all_metrics(mask, load_volume(d / "label.nii.gz")[0] > 0.5, sp)
            rows.append({"id": c["id"], **m})
            print(c["id"], {k: round(v, 3) for k, v in m.items()})
    if rows:
        with open(Path(args.out) / f"metrics_{args.split}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("mean Dice", np.mean([r["dice"] for r in rows]))


if __name__ == "__main__":
    main()
