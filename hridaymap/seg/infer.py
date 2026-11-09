"""Whole-scan prediction: sliding window + flip test-time augmentation.

Keeps the soft probability map (weeks 5 and 7 need it) and a disagreement map
(std over flipped predictions, used for confidence flags).

    python -m hridaymap.seg.infer --checkpoint runs/unet/best.pt --processed data/processed --split test
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from ..config import DEFAULT
from ..data.datasets import read_index
from ..data.io import load_volume, save_volume
from ..data.packed import case_folder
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


def checkpoint_info(path):
    """What the checkpoint says about itself: validation Dice and epoch (best.pt from train.py)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    dice = ckpt.get("val_dice")
    return {"kind": "unet", "file": Path(path).name, "arch": ckpt.get("arch"), "epoch": ckpt.get("epoch"),
            "val_dice": None if dice is None else round(float(dice), 4)}


def normalise(ct, cfg=DEFAULT):
    return np.clip((ct - cfg.hu_min) / (cfg.hu_max - cfg.hu_min), 0, 1).astype(np.float32)


@torch.no_grad()
def predict_probability(model, ct, cfg=DEFAULT, tta=None):
    """Returns (probability map, disagreement map), both float32 like ct."""
    tta = cfg.tta_flips if tta is None else tta
    device = next(model.parameters()).device
    # load_volume gives [z, y, x]; the network is trained on MONAI's [x, y, z]
    x = torch.from_numpy(normalise(ct, cfg)).permute(2, 1, 0)[None, None].to(device)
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
        probs.append(p[0, 0].permute(2, 1, 0).cpu().numpy())
    stack = np.stack(probs)
    dis = stack.std(0) if len(probs) > 1 else np.zeros_like(stack[0])
    return stack.mean(0).astype(np.float32), dis.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--processed", required=True, nargs="+",
                    help="folder(s) with index.json from preprocess")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/predictions")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--save-cases", type=int, default=-1,
                    help="keep the volumes of only the first N cases (default: all)")
    ap.add_argument("--resume", action="store_true", help="skip cases already in the metrics file")
    ap.add_argument("--time-limit-hours", type=float, default=0.0, help="stop after this long")
    args = ap.parse_args()

    model = load_checkpoint(args.checkpoint)
    index = read_index(args.processed, args.split)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = out_dir / f"metrics_{args.split}.csv"
    rows = []
    if args.resume and metrics.exists():
        with open(metrics, newline="") as f:
            rows = list(csv.DictReader(f))
    scored = {r["id"] for r in rows}
    t0 = time.time()
    for i, c in enumerate(index):
        if c["id"] in scored:
            continue
        if args.time_limit_hours and time.time() - t0 > args.time_limit_hours * 3600:
            print(f"time limit: {len(rows)} of {len(index)} cases scored; carry on with --resume")
            break
        with case_folder(c) as d:
            ct, sp, _ = load_volume(d / "ct.nii.gz")
            prob, dis = predict_probability(model, ct, tta=not args.no_tta)
            if (d / "aorta.nii.gz").exists():
                prob, mask = keep_aorta_connected(prob, sp, load_volume(d / "aorta.nii.gz")[0] > 0.5)
            else:
                mask = prob > 0.5
            if args.save_cases < 0 or i < args.save_cases:
                out = out_dir / c["id"]
                save_volume(out / "prob.nii.gz", prob, sp)
                save_volume(out / "disagreement.nii.gz", dis, sp)
                save_volume(out / "mask.nii.gz", mask, sp)
            if (d / "label.nii.gz").exists():
                m = all_metrics(mask, load_volume(d / "label.nii.gz")[0] > 0.5, sp)
                rows.append({"id": c["id"], **m})
                print(c["id"], {k: round(v, 3) for k, v in m.items()})
                # after every case: a killed session keeps what it has scored
                with open(metrics, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    if rows:
        print("mean Dice", np.mean([float(r["dice"]) for r in rows]))


if __name__ == "__main__":
    main()
