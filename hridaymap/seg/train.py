"""Train the 3D U-Net on 96^3 patches sampled mostly around arteries.

Week 2 baseline:   python -m hridaymap.seg.train --processed data/processed --out runs/unet
Week 3 improved:   python -m hridaymap.seg.train --processed data/processed --out runs/resunet_cldice \
                       --arch resunet --cldice 0.3
Fine-tune on ASOCA: add --init runs/resunet_cldice/best.pt --processed data/asoca_processed
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.inferers import sliding_window_inference
from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged,
                              RandCropByPosNegLabeld, RandFlipd, RandScaleIntensityd,
                              RandShiftIntensityd, ScaleIntensityRanged, SpatialPadd)

from ..config import DEFAULT
from .losses import SegLoss
from .metrics import dice
from .model import build_model


def transforms(patch, train, cfg=DEFAULT):
    keys = ["image", "label"]
    base = [LoadImaged(keys), EnsureChannelFirstd(keys),
            ScaleIntensityRanged("image", cfg.hu_min, cfg.hu_max, 0.0, 1.0, clip=True)]
    if not train:
        return Compose(base + [EnsureTyped(keys)])
    return Compose(base + [
        SpatialPadd(keys, spatial_size=patch),
        # arteries are a tiny fraction of the volume: 3 of 4 patches centred on them
        RandCropByPosNegLabeld(keys, "label", spatial_size=patch, pos=3, neg=1,
                               num_samples=2, image_key="image", image_threshold=0),
        RandFlipd(keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys, prob=0.5, spatial_axis=2),
        RandScaleIntensityd("image", factors=0.1, prob=0.5),
        RandShiftIntensityd("image", offsets=0.05, prob=0.5),
        EnsureTyped(keys),
    ])


def load_index(processed, split):
    index = json.loads((Path(processed) / "index.json").read_text())
    return [{"image": str(Path(c["dir"]) / "ct.nii.gz"), "label": str(Path(c["dir"]) / "label.nii.gz"),
             "id": c["id"]} for c in index if c["split"] == split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", default="runs/unet")
    ap.add_argument("--arch", default="unet", choices=["unet", "resunet", "tiny"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--cldice", type=float, default=0.0, help="clDice weight (week 3: 0.3)")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    ap.add_argument("--cache-rate", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    patch = (args.patch,) * 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_items, val_items = load_index(args.processed, "train"), load_index(args.processed, "val")
    train_ds = CacheDataset(train_items, transforms(patch, True), cache_rate=args.cache_rate,
                            num_workers=args.workers)
    val_ds = CacheDataset(val_items, transforms(patch, False), cache_rate=args.cache_rate,
                          num_workers=args.workers)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=list_data_collate)
    val_dl = DataLoader(val_ds, batch_size=1, num_workers=args.workers)

    model = build_model(args.arch).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
    loss_fn = SegLoss(cldice_alpha=args.cldice)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(out / "tb")
    except ImportError:
        writer = None

    log = open(out / "log.csv", "w", newline="")
    logw = csv.writer(log)
    logw.writerow(["epoch", "step", "train_loss", "val_dice", "seconds"])
    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_dl:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with torch.autocast(device_type=device.type, enabled=cuda):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        sched.step()
        val_dice = float("nan")
        last = epoch == args.epochs or (args.max_steps and step >= args.max_steps)
        if val_items and (epoch % args.val_every == 0 or last):
            val_dice = validate(model, val_dl, patch, device)
            if val_dice > best:
                best = val_dice
                torch.save({"model": model.state_dict(), "arch": args.arch, "epoch": epoch,
                            "val_dice": val_dice}, out / "best.pt")
        torch.save({"model": model.state_dict(), "arch": args.arch, "epoch": epoch}, out / "last.pt")
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        logw.writerow([epoch, step, mean_loss, val_dice, round(time.time() - t0, 1)])
        log.flush()
        if writer:
            writer.add_scalar("loss/train", mean_loss, epoch)
            if not np.isnan(val_dice):
                writer.add_scalar("dice/val", val_dice, epoch)
        print(f"epoch {epoch} step {step} loss {mean_loss:.4f} val_dice {val_dice:.4f}")
        if last:
            break
    log.close()
    print(f"best val Dice {best:.4f} -> {out / 'best.pt'}")


@torch.no_grad()
def validate(model, loader, patch, device):
    model.eval()
    scores = []
    for batch in loader:
        x = batch["image"].to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = sliding_window_inference(x, patch, 2, model, overlap=0.5)
        pred = logits.argmax(1)[0].cpu().numpy() > 0
        scores.append(dice(pred, batch["label"][0, 0].numpy() > 0.5))
    model.train()
    return float(np.mean(scores))


if __name__ == "__main__":
    main()
