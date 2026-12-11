"""Train the 3D U-Net on 96^3 patches sampled mostly around arteries.

Week 2 baseline:   python -m hridaymap.seg.train --processed data/processed --out runs/unet
Week 3 improved:   python -m hridaymap.seg.train --processed data/processed --out runs/resunet_cldice \
                       --arch resunet --cldice 0.3
Fine-tune on ASOCA: add --init runs/resunet_cldice/best.pt --processed data/asoca_processed

On a machine with session limits (Kaggle), stop before the limit and carry on later:
    ... --out runs/unet --time-limit-hours 8
    ... --out runs/unet --time-limit-hours 8 --resume runs/unet/last.pt
Training continues from the same weights, optimiser, schedule and random state, so a run in
parts follows the same path as one long run. Any other settings or data are refused.
"""
import argparse
import csv
import hashlib
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.inferers import sliding_window_inference
from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, MapTransform,
                              RandCropByPosNegLabeld, RandFlipd, RandScaleIntensityd,
                              RandShiftIntensityd, ScaleIntensityRanged, SpatialPadd)

from ..config import DEFAULT
from ..data.datasets import read_index
from ..data.packed import case_path, is_packed, read_nifti, voxel_count
from .losses import SegLoss
from .metrics import dice
from .model import build_model

# a resumed run must match these, or it would silently become a different experiment
RESUME_MUST_MATCH = ("arch", "patch", "batch_size", "lr", "epochs", "cldice", "val_every",
                     "val_cases", "max_steps", "workers")


class LoadPackedd(MapTransform):
    """LoadImaged + EnsureChannelFirstd for files inside a cases.tar."""

    def __call__(self, data):
        return {**data, **{k: read_nifti(data[k])[None] for k in self.keys}}


def transforms(patch, train, cfg=DEFAULT, packed=False):
    keys = ["image", "label"]
    load = [LoadPackedd(keys)] if packed else [LoadImaged(keys), EnsureChannelFirstd(keys)]
    base = load + [ScaleIntensityRanged("image", cfg.hu_min, cfg.hu_max, 0.0, 1.0, clip=True)]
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
    return [{"image": case_path(c, "ct.nii.gz"), "label": case_path(c, "label.nii.gz"), "id": c["id"], "split": split}
            for c in read_index(processed, split)]


def evenly_spaced(items, n):
    """A fixed subset spread over the list; n=0 keeps everything."""
    if not n or n >= len(items):
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def cache_rate_for(items, gb, sample=20):
    """Share of the cases that fits in gb of RAM. The rest are read from disk each time:
    the same data, only slower. Image and label each load as float32."""
    if not items:
        return 0.0
    picked = evenly_spaced(items, sample)
    voxels = np.mean([voxel_count(c["image"]) for c in picked])
    return float(min(1.0, gb * 1e9 / (len(items) * voxels * 8)))


def data_key(items):
    return hashlib.sha256("\n".join(f"{c['split']}:{c['id']}" for c in items).encode()).hexdigest()


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_atomic(obj, path):
    # a session killed mid-write must not destroy the previous checkpoint
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def check_resume(ckpt, args, key):
    if "optimizer" not in ckpt:
        raise SystemExit("--resume needs a last.pt from this version of train.py; "
                         "use --init to start a new run from these weights")
    changed = [f"{k}: was {ckpt['settings'].get(k)}, now {getattr(args, k)}"
               for k in RESUME_MUST_MATCH if ckpt["settings"].get(k) != getattr(args, k)]
    if changed:
        raise SystemExit("--resume refused, settings changed: " + "; ".join(changed))
    if ckpt["data_key"] != key:
        raise SystemExit("--resume refused: the training or validation cases differ from the "
                         "first session (is a preprocessed folder missing?)")


def open_log(out, resume_dir, epoch):
    """log.csv holding only epochs up to the checkpoint, ready to append to."""
    rows = []
    src = (resume_dir or out) / "log.csv"
    if resume_dir and src.exists():
        with open(src, newline="") as f:
            rows = [r for r in csv.reader(f)][1:]
    log = open(out / "log.csv", "w", newline="")
    logw = csv.writer(log)
    logw.writerow(["epoch", "step", "train_loss", "val_dice", "seconds"])
    logw.writerows(r for r in rows if int(r[0]) <= epoch)
    log.flush()
    return log, logw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True, nargs="+", help="folder(s) with index.json")
    ap.add_argument("--out", default="runs/unet")
    ap.add_argument("--arch", default="unet", choices=["unet", "resunet", "tiny"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--cldice", type=float, default=0.0, help="clDice weight (week 3: 0.3)")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-cases", type=int, default=0,
                    help="validate on this fixed subset during training (default: all)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    ap.add_argument("--resume", help="last.pt of an unfinished run: carry on from it")
    ap.add_argument("--time-limit-hours", type=float, default=0.0,
                    help="stop cleanly before the next epoch would pass this limit")
    ap.add_argument("--seed", type=int, help="fix the random start (default: differs per run)")
    ap.add_argument("--cache-rate", type=float, default=1.0)
    ap.add_argument("--cache-gb", type=float, default=0.0,
                    help="cache as many cases as fit in this much RAM (overrides --cache-rate)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device")
    args = ap.parse_args()
    if min(args.epochs, args.batch_size, args.val_every, args.patch) < 1 or args.workers < 0:
        ap.error("Check epochs, batch size, validation interval, patch size and worker count")
    if not 0 <= args.cldice <= 1 or not 0 <= args.cache_rate <= 1 or args.cache_gb < 0:
        ap.error("Invalid clDice weight or cache settings")
    if args.resume and args.init:
        ap.error("--resume and --init are different things: use one")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    patch = (args.patch,) * 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        seed_everything(args.seed)

    train_items = load_index(args.processed, "train")
    val_items = evenly_spaced(load_index(args.processed, "val"), args.val_cases)
    if not train_items or not val_items:
        ap.error("Training requires nonempty train and val splits. Check the folders and split file.")
    for item in train_items + val_items:
        if not is_packed(item["label"]) and not Path(item["label"]).is_file():
            ap.error(f"Missing label for {item['id']}. Check the train and val splits.")
    key = data_key(train_items + val_items)
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        check_resume(ckpt, args, key)
    cache_rate = cache_rate_for(train_items + val_items, args.cache_gb) if args.cache_gb else args.cache_rate
    # The packed reader can also consume plain NIfTI in a mixed collection.
    packed = any(is_packed(item["image"]) for item in train_items + val_items)
    train_ds = CacheDataset(train_items, transforms(patch, True, packed=packed), cache_rate=cache_rate,
                            num_workers=args.workers)
    val_ds = CacheDataset(val_items, transforms(patch, False, packed=packed), cache_rate=cache_rate,
                          num_workers=args.workers)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=list_data_collate)
    val_dl = DataLoader(val_ds, batch_size=1, num_workers=args.workers)

    model = build_model(args.arch).to(device)
    if args.init:
        initial = torch.load(args.init, map_location="cpu", weights_only=True)
        if initial.get("arch", "unet") != args.arch:
            ap.error(f"--init architecture mismatch. Use --arch {initial.get('arch', 'unet')}")
        model.load_state_dict(initial["model"])
    loss_fn = SegLoss(cldice_alpha=args.cldice)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(out / "tb")
    except ImportError:
        writer = None

    best, step, start_epoch, seconds, resume_dir = -1.0, 0, 0, 0.0, None
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        best, step, start_epoch, seconds = ckpt["best"], ckpt["step"], ckpt["epoch"], ckpt["seconds"]
        resume_dir = Path(args.resume).parent
        if resume_dir.resolve() != out.resolve() and (resume_dir / "best.pt").exists():
            shutil.copy2(resume_dir / "best.pt", out / "best.pt")
        set_rng_state(ckpt["rng"])
        print(f"resumed after epoch {start_epoch} (step {step}, best val Dice {best:.4f})")
    log, logw = open_log(out, resume_dir, start_epoch)

    t0, session_t0, longest = time.time() - seconds, time.time(), 0.0
    settings = {k: getattr(args, k) for k in RESUME_MUST_MATCH}
    for epoch in range(start_epoch + 1, args.epochs + 1):
        epoch_t0 = time.time()
        model.train()
        losses = []
        for batch in train_dl:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with torch.autocast(device_type=device.type, enabled=cuda):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss. Stopping before checkpoint update.")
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
                save_atomic({"model": model.state_dict(), "arch": args.arch, "epoch": epoch,
                             "val_dice": val_dice}, out / "best.pt")
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        logw.writerow([epoch, step, mean_loss, val_dice, round(time.time() - t0, 1)])
        log.flush()
        # after the log: a kill between the two leaves a row that open_log drops on resume
        save_atomic({"model": model.state_dict(), "arch": args.arch, "epoch": epoch, "step": step,
                     "best": best, "seconds": time.time() - t0, "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                     "rng": rng_state(), "settings": settings, "data_key": key}, out / "last.pt")
        if writer:
            writer.add_scalar("loss/train", mean_loss, epoch)
            if not np.isnan(val_dice):
                writer.add_scalar("dice/val", val_dice, epoch)
        print(f"epoch {epoch} step {step} loss {mean_loss:.4f} val_dice {val_dice:.4f}")
        if last:
            break
        longest = max(longest, time.time() - epoch_t0)
        if args.time_limit_hours and time.time() - session_t0 + longest > args.time_limit_hours * 3600:
            print(f"time limit: stopped after epoch {epoch} of {args.epochs}; "
                  f"carry on with --resume {out / 'last.pt'}")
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
