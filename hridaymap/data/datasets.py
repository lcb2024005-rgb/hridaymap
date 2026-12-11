"""Find cases in the ImageCAS and ASOCA folders.

ImageCAS: files named "<id>.img.nii.gz" and "<id>.label.nii.gz" (any sub-folder).
ASOCA:    "<Normal|Diseased>/CTCA/<name>.nrrd" with labels in ".../Annotations/<name>.nrrd".
Synthetic: folders written by hridaymap.phantom.make_dataset (ct.nii.gz, label.nii.gz).
"""
import csv
import json
from pathlib import Path, PureWindowsPath


SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}


def imagecas_cases(root):
    root = Path(root)
    cases = []
    for img in sorted(root.rglob("*.img.nii.gz"), key=lambda p: _num(p.name)):
        cid = img.name.split(".")[0]
        lab = img.with_name(f"{cid}.label.nii.gz")
        cases.append({"id": f"imagecas_{cid}", "image": str(img),
                      "label": str(lab) if lab.exists() else None})
    return cases


def asoca_cases(root):
    root = Path(root)
    cases = []
    for img in sorted(root.rglob("*.nrrd")):
        if (img.stem.lower().endswith("_label") or
                any(part.lower() in {"annotations", "annotation", "centrelines", "centerlines"}
                    for part in img.relative_to(root).parts[:-1]) or
                "centerline" in img.stem.lower() or "centreline" in img.stem.lower()):
            continue
        lab = None
        for cand in (img.parent.parent / "Annotations" / img.name,
                     img.parent / img.name.replace(".nrrd", "_label.nrrd")):
            if cand.exists():
                lab = str(cand)
                break
        cases.append({"id": f"asoca_{img.stem}", "image": str(img), "label": lab})
    return cases


def synthetic_cases(root):
    root = Path(root)
    return [{"id": d.name, "image": str(d / "ct.nii.gz"), "label": str(d / "label.nii.gz"),
             "masks": str(d)} for d in sorted(root.iterdir()) if (d / "ct.nii.gz").exists()]


def find_cases(dataset, root):
    return {"imagecas": imagecas_cases, "asoca": asoca_cases,
            "synthetic": synthetic_cases}[dataset](root)


def apply_split(cases, split_file=None, val_frac=0.1, test_frac=0.1):
    """Attach a 'split' key. Use the official ImageCAS split file when you have it
    (CSV with columns id,split - one row per case), otherwise a deterministic split.
    A case the file does not list is an error: guessing could leak test scans into training."""
    seen = set()
    for case in cases:
        if case["id"] in seen:
            raise ValueError(f"Duplicate case id: {case['id']}")
        seen.add(case["id"])
    if split_file:
        table = {}
        with open(split_file, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                cid = row["id"].strip()
                if not cid or cid in table:
                    raise ValueError(f"Duplicate or empty split id: {cid!r}")
                table[cid] = row["split"].strip().lower()
        for c in cases:
            key = c["id"].split("_", 1)[-1]
            if key != c["id"] and key in table and c["id"] in table:
                raise ValueError(f"Ambiguous split for {c['id']}")
            name = table.get(key, table.get(c["id"]))
            if name not in SPLIT_NAMES:
                raise ValueError(f"{c['id']}: split file says {name!r}, expected train, val or test")
            c["split"] = SPLIT_NAMES[name]
        return cases
    n = len(cases)
    n_test, n_val = round(n * test_frac), round(n * val_frac)
    for i, c in enumerate(cases):
        c["split"] = "test" if i >= n - n_test else "val" if i >= n - n_test - n_val else "train"
    return cases


def read_index(processed, split=None):
    """Cases from one or more preprocessed folders. A folder may have moved since it was
    written (Kaggle mounts a notebook's output somewhere else), so each case is looked for
    next to its index.json first."""
    folders = [processed] if isinstance(processed, (str, Path)) else processed
    cases, seen = [], set()
    for folder in map(Path, folders):
        for c in json.loads((folder / "index.json").read_text()):
            cid = c["id"]
            if (not cid or cid in (".", "..") or PureWindowsPath(cid).name != cid
                    or ":" in cid or cid != cid.rstrip(" .")):
                raise ValueError("Unsafe case id in index")
            if c["id"] in seen:
                raise ValueError(f"{c['id']} is in more than one folder (last seen in {folder})")
            seen.add(c["id"])
            moved = folder / c["id"]
            c = dict(c, dir=str(moved if moved.exists() else c["dir"]))
            if "packed" in c:
                c["tar"] = str(folder / "cases.tar")
            cases.append(c)
    return [c for c in cases if split is None or c["split"] == split]


def _num(name):
    head = name.split(".")[0]
    return (0, int(head), "") if head.isdigit() else (1, 0, head)
