"""Stage 1: resample to equal spacing, get heart / aorta / chamber masks, crop to the heart.

One command preprocesses a whole dataset:
    python -m hridaymap.data.preprocess --dataset imagecas --root D:/ImageCAS --out data/processed

On a machine with session and disk limits (Kaggle), run it in parts: each run stops at
--time-limit-hours or --max-gb, and the next one skips what --done-from already holds.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from ..config import DEFAULT
from .datasets import apply_split, find_cases, read_index
from .io import aligned_mask, load_volume, resample, save_volume, volume_grid
from .masks import CHAMBERS, has_chambers, load_masks, run_totalsegmentator, totalsegmentator_available
from .packed import pack_cases

MAX_FAILURES_IN_A_ROW = 3


def crop_box(mask, spacing, margin_mm):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        raise ValueError("empty heart mask: cannot crop")
    m = np.ceil(margin_mm / np.asarray(spacing)).astype(int)
    lo = np.maximum(idx.min(0) - m, 0)
    hi = np.minimum(idx.max(0) + 1 + m, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def _load_case_masks(mask_dir, image, ct, grid):
    """Restore pre-scanner-space save_case exports only after verifying the CT crop."""
    folder = Path(mask_dir)
    sidecar = folder / "meta.json"
    meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    if ("origin_xyz" in meta or "direction_xyz" in meta
            or Path(image).resolve() == (folder / "ct.nii.gz").resolve()
            or not {"shape", "spacing", "original_spacing", "crop"} <= meta.keys()):
        return load_masks(folder, grid=grid)

    # Old exports stored the CT and all masks in the same local, zero-origin grid.
    old_ct, spacing, local = load_volume(folder / "ct.nii.gz")
    bounds = meta["crop"]
    if (len(bounds) != 3 or any(not 0 <= a < b <= n for (a, b), n in zip(bounds, ct.shape))
            or not np.allclose(spacing, grid.GetSpacing()[::-1], atol=1e-5, rtol=0)
            or not np.allclose(spacing, meta["spacing"], atol=1e-5, rtol=0)):
        raise ValueError("Legacy mask crop does not match the CT grid")
    box = tuple(slice(a, b) for a, b in bounds)
    # Kaggle's --ct-int16 rounds interpolated intensities to whole HU.
    if (list(old_ct.shape) != meta["shape"] or old_ct.shape != ct[box].shape
            or not (np.array_equal(old_ct, ct[box]) or np.array_equal(old_ct, np.rint(ct[box])))):
        raise ValueError("Legacy mask crop does not match the supplied CT")
    masks = load_masks(folder, grid=local)
    for name, mask in masks.items():
        full = np.zeros(ct.shape, dtype=bool)
        full[box] = mask
        masks[name] = full
    return masks


def preprocess_case(image, label=None, masks_dir=None, cfg=DEFAULT, do_resample=True,
                    crop=True, chambers=True, require_chambers=False):
    """Load one scan and return a dict with ct, spacing, label, masks (all cropped)."""
    ct, spacing, ref = load_volume(image)
    orig_spacing = spacing
    if do_resample and not np.allclose(spacing, cfg.target_spacing, atol=1e-5):
        ct, spacing = resample(ct, spacing, cfg.target_spacing, order=1)
    grid = volume_grid(ct.shape, spacing, ref)
    lab = aligned_mask(label, grid) if label else None

    if masks_dir is not None:
        masks = _load_case_masks(masks_dir, image, ct, grid)
    elif totalsegmentator_available():
        with tempfile.TemporaryDirectory() as tmp:
            tmp_img = Path(tmp) / "ct.nii.gz"
            # the real orientation: TotalSegmentator reorients by the header
            save_volume(tmp_img, ct, spacing, reference=ref)
            run_totalsegmentator(tmp_img, Path(tmp) / "seg", chambers=chambers)
            masks = load_masks(Path(tmp) / "seg", grid=grid)
    else:
        raise RuntimeError("Need heart and aorta masks: pass masks_dir or install TotalSegmentator")
    if "heart" not in masks or "aorta" not in masks:
        raise RuntimeError(f"heart/aorta masks missing (found {sorted(masks)})")
    if chambers and require_chambers and not has_chambers(masks):
        raise RuntimeError(f"chamber masks missing (found {sorted(masks)})")

    box = crop_box(masks["heart"], spacing, cfg.crop_margin_mm) if crop else \
        tuple(slice(0, n) for n in ct.shape)
    if not masks["heart"][box].any() or not masks["aorta"][box].any():
        raise ValueError("Empty heart or aorta in the cropped CT")
    cropped = volume_grid(ct[box].shape, spacing, grid, tuple(s.start for s in box))
    out = {
        "reference": cropped,
        "ct": ct[box].astype(np.float32),
        "spacing": tuple(spacing),
        "label": None if lab is None else lab[box],
        "masks": {k: v[box] for k, v in masks.items()},
        "meta": {"image": str(image), "original_spacing": list(orig_spacing),
                 "origin_xyz": list(cropped.GetOrigin()), "direction_xyz": list(cropped.GetDirection()),
                 "spacing": list(spacing), "crop": [[s.start, s.stop] for s in box],
                 "shape": list(ct[box].shape)},
    }
    if lab is not None:
        total = int(lab.sum())
        out["meta"]["label_kept_fraction"] = float(out["label"].sum() / total) if total else 1.0
    return out


def save_case(case, out_dir, ct_int16=False):
    """ct_int16 keeps whole HU, the precision scanners store: about 2.5x smaller on disk."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = case["spacing"]
    ct = np.rint(case["ct"]).astype(np.int16) if ct_int16 else case["ct"]
    ref = case.get("reference")
    save_volume(out_dir / "ct.nii.gz", ct, sp, ref)
    if case["label"] is not None:
        save_volume(out_dir / "label.nii.gz", case["label"], sp, ref)
    for k, v in case["masks"].items():
        save_volume(out_dir / f"{k}.nii.gz", v, sp, ref)
    (out_dir / "meta.json").write_text(json.dumps(case["meta"], indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["imagecas", "asoca", "synthetic"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-file", help="official split CSV (columns id,split)")
    ap.add_argument("--no-chambers", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chambers-splits", nargs="+", help="only these splits get chamber masks "
                    "(training reads the CT and label only; default: all)")
    ap.add_argument("--ct-int16", action="store_true", help="store whole HU to save disk")
    ap.add_argument("--done-from", nargs="*", default=[], help="folders of earlier runs: skip their cases")
    ap.add_argument("--time-limit-hours", type=float, default=0.0, help="stop after this long")
    ap.add_argument("--max-gb", type=float, default=0.0, help="stop when --out reaches this size")
    ap.add_argument("--require-chambers", action="store_true", help="count a scan as failed if its "
                    "chamber masks are missing, instead of falling back to long-axis labelling")
    ap.add_argument("--pack", action="store_true", help="keep all cases in one cases.tar")
    ap.add_argument("--label", default="all", help="name of the part of the dataset under --root")
    ap.add_argument("--all-labels", nargs="*", default=None, help="every part of the dataset")
    args = ap.parse_args()

    cases = apply_split(find_cases(args.dataset, args.root), args.split_file)
    if args.limit:
        cases = cases[:args.limit]
    done = {c["id"] for c in read_index(args.done_from)} if args.done_from else set()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "cases.tar").exists():
        ap.error("Output already contains cases.tar. Use a new --out and pass the old folder to --done-from.")
    if not cases:
        ap.error("No input scans found. Check --root and --dataset.")
    index, failed, used, t0 = [], {}, 0, time.time()
    stopped, in_a_row = None, 0
    for c in cases:
        if c["id"] in done:
            continue
        if args.time_limit_hours and time.time() - t0 > args.time_limit_hours * 3600:
            stopped = "time limit"
        elif args.max_gb and used > args.max_gb * 1e9:
            stopped = "size limit"
        if stopped:
            break
        dst = out / c["id"]
        if (dst / "meta.json").exists():
            print("skip", c["id"])
        else:
            print("preprocess", c["id"])
            chambers = not args.no_chambers and (not args.chambers_splits
                                                 or c["split"] in args.chambers_splits)
            try:
                case = preprocess_case(c["image"], c.get("label"), c.get("masks"), chambers=chambers,
                                       do_resample=args.dataset != "synthetic",
                                       require_chambers=args.require_chambers)
            except Exception as e:      # one bad scan must not lose a long unattended run
                print("FAILED", c["id"], e)
                failed[c["id"]] = str(e)
                in_a_row += 1
                if in_a_row >= MAX_FAILURES_IN_A_ROW:
                    stopped = "repeated failures"
                    break
                continue
            save_case(case, dst, ct_int16=args.ct_int16)
            in_a_row = 0
        used += sum(f.stat().st_size for f in dst.iterdir())
        index.append({"id": c["id"], "split": c["split"], "dir": str(dst)})
        (out / "index.json").write_text(json.dumps(index, indent=2))
    if args.pack and index:
        index = pack_cases(out, index)
    else:
        (out / "index.json").write_text(json.dumps(index, indent=2))
    finished = done | failed.keys() | {c["id"] for c in index}
    (out / "status.json").write_text(json.dumps(
        {"total": len(cases), "done_here": len(index), "done_before": len(done), "failed": failed,
         "stopped": stopped, "remaining": sum(c["id"] not in finished for c in cases),
         "label": args.label, "all_labels": args.all_labels or [args.label]}, indent=2))
    print(f"{len(index)} cases -> {out}/index.json ({len(done) + len(index)} of {len(cases)} done"
          + (f", {len(failed)} failed" if failed else "") + (f", stopped: {stopped}" if stopped else "") + ")")
    if stopped == "repeated failures":
        raise SystemExit(f"{MAX_FAILURES_IN_A_ROW} scans failed in a row, so the setup is probably "
                         f"broken, not the scans: {failed}")


if __name__ == "__main__":
    main()
