"""Whole-scan prediction: sliding window + flip test-time augmentation.

Keeps the soft probability map (weeks 5 and 7 need it) and a disagreement map
(std over flipped predictions, used for confidence flags).

    python -m hridaymap.seg.infer --checkpoint runs/unet/best.pt --processed data/processed --split test
"""
import argparse
import csv
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from ..config import DEFAULT
from ..data.datasets import read_index
from ..data.io import aligned_mask, load_volume, save_volume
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
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt.get("arch", "unet")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.checkpoint_info = _metadata(ckpt, path)
    return model


def checkpoint_info(path):
    """What the checkpoint says about itself: validation Dice and epoch (best.pt from train.py)."""
    return _metadata(torch.load(path, map_location="cpu", weights_only=True), path)


def _metadata(ckpt, path):
    dice = ckpt.get("val_dice")
    if dice is not None and (not np.isfinite(float(dice)) or not 0 <= float(dice) <= 1):
        raise ValueError("Invalid checkpoint validation Dice")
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


# cleanup settings compared by --sweep: (name, gap bridging in mm, smallest kept piece in mm3)
SWEEP = [("none", None, None)] + [(f"reach{r}_min{m}", r, m) for r in (0, 2, 5) for m in (3, 20, 100)]


def _read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sweep_case(path, case_id, prob, spacing, aorta, label):
    """Replace one case atomically so a retry cannot duplicate or half-write a sweep."""
    rows = [r for r in _read_csv(path) if r["id"] != case_id]
    for name, reach, min_mm3 in SWEEP:
        if reach is None or aorta is None:
            mask = prob > 0.5
        else:
            cfg = replace(DEFAULT, min_component_mm3=float(min_mm3))
            mask = keep_aorta_connected(prob, spacing, aorta, cfg=cfg, reach_mm=float(reach))[1]
        rows.append({"id": case_id, "cleanup": name, **all_metrics(mask, label, spacing)})
    _write_csv(path, rows)


def _evaluation_key(checkpoint, index, tta):
    digest = hashlib.sha256()
    with open(checkpoint, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"checkpoint_sha256": digest.hexdigest(), "tta": tta,
            "ids": [c["id"] for c in index], "config": DEFAULT.to_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--processed", required=True, nargs="+",
                    help="folder(s) with index.json from preprocess")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out", default="results/predictions")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--save-cases", type=int, default=-1,
                    help="keep the volumes of only the first N cases (default: all)")
    ap.add_argument("--resume", action="store_true", help="skip cases already in the metrics file")
    ap.add_argument("--time-limit-hours", type=float, default=0.0, help="stop after this long")
    ap.add_argument("--sweep", action="store_true",
                    help="also score other cleanup settings, written to sweep_<split>.csv")
    args = ap.parse_args()

    index = read_index(args.processed, args.split)
    if not index:
        ap.error(f"No cases in the {args.split} split")
    model = load_checkpoint(args.checkpoint)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = out_dir / f"metrics_{args.split}.csv"
    sweep = out_dir / f"sweep_{args.split}.csv"
    manifest = out_dir / f"evaluation_{args.split}.json"
    key = json.dumps(_evaluation_key(args.checkpoint, index, not args.no_tta), sort_keys=True)
    if args.resume and (metrics.exists() or sweep.exists()):
        if not manifest.exists() or manifest.read_text() != key:
            ap.error("Different or unverified checkpoint, settings or cases. Use a fresh --out.")
    else:
        metrics.unlink(missing_ok=True)
        sweep.unlink(missing_ok=True)
        manifest.write_text(key)
    rows = {r["id"]: r for r in _read_csv(metrics)}
    swept = {}
    if args.sweep:
        for row in _read_csv(sweep):
            swept.setdefault(row["id"], set()).add(row["cleanup"])
    expected = {name for name, _, _ in SWEEP}
    t0 = time.time()
    for i, c in enumerate(index):
        if c["id"] in rows and (not args.sweep or swept.get(c["id"]) == expected):
            continue
        if args.time_limit_hours and time.time() - t0 > args.time_limit_hours * 3600:
            print(f"time limit: {len(rows)} of {len(index)} cases scored; carry on with --resume")
            break
        with case_folder(c) as d:
            ct, sp, ref = load_volume(d / "ct.nii.gz")
            prob, dis = predict_probability(model, ct, tta=not args.no_tta)
            prob_raw = prob
            gt_aorta = aligned_mask(d / "aorta.nii.gz", ref) if (d / "aorta.nii.gz").exists() else None
            if gt_aorta is not None:
                prob, mask = keep_aorta_connected(prob, sp, gt_aorta)
            else:
                mask = prob > 0.5
            if args.save_cases < 0 or i < args.save_cases:
                out = out_dir / c["id"]
                save_volume(out / "prob.nii.gz", prob, sp, ref)
                save_volume(out / "disagreement.nii.gz", dis, sp, ref)
                save_volume(out / "mask.nii.gz", mask, sp, ref)
            if (d / "label.nii.gz").exists():
                label = aligned_mask(d / "label.nii.gz", ref)
                m = all_metrics(mask, label, sp)
                rows[c["id"]] = {"id": c["id"], **m}
                if args.sweep:
                    sweep_case(sweep, c["id"], prob_raw, sp, gt_aorta, label)
                print(c["id"], {k: round(v, 3) for k, v in m.items()})
                # after every case: a killed session keeps what it has scored
                _write_csv(metrics, list(rows.values()))
            else:
                print(c["id"], "unlabelled: prediction only, excluded from metrics")
    if rows:
        print("mean Dice", np.mean([float(r["dice"]) for r in rows.values()]))


if __name__ == "__main__":
    main()
