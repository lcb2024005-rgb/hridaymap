"""Case folders kept inside one uncompressed .tar file.

A run on a machine with a limit on output files (Kaggle) packs its cases with --pack. Files are
read straight out of the tar by position, so nothing has to be unpacked to disk, and each read
returns exactly the file that was stored.
"""
import gzip
import io
import json
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import nibabel as nib
import numpy as np

TAR = "cases.tar"
SEP = "::"


def pack_cases(folder, index):
    """Move the case folders into folder/cases.tar. Returns index with each file's position."""
    folder = Path(folder)
    if (folder / TAR).exists():
        raise ValueError("Refusing to overwrite cases.tar. Use a new output directory.")
    ids = [c["id"] for c in index]
    if len(ids) != len(set(ids)) or not all(_safe_name(cid) for cid in ids):
        raise ValueError("Invalid or duplicate case id")
    tmp = folder / (TAR + ".tmp")
    with tarfile.open(tmp, "w") as tar:
        for c in index:
            tar.add(folder / c["id"], arcname=c["id"])
    with tarfile.open(tmp, "r") as tar:
        where = {m.name: [m.offset_data, m.size] for m in tar if m.isfile()}
    packed = []
    for c in index:
        files = {n.split("/", 1)[1]: pos for n, pos in where.items() if n.split("/", 1)[0] == c["id"]}
        if not files or not all(_safe_name(name) for name in files):
            raise ValueError(f"Invalid archive contents for {c['id']}")
        packed.append(dict(c, packed=files))
    # Publish both files before deleting the only unpacked copy.
    tmp.replace(folder / TAR)
    manifest = folder / "index.json.tmp"
    manifest.write_text(json.dumps(packed, indent=2))
    manifest.replace(folder / "index.json")
    for c in index:
        shutil.rmtree(folder / c["id"])
    return packed


def _safe_name(name):
    return (bool(name) and name not in (".", "..") and not set("/\\:\x00").intersection(name)
            and name == name.rstrip(" .") and not Path(name).is_reserved())


def _read(tar, offset, size):
    if offset < 0 or size < 0 or offset + size > Path(tar).stat().st_size:
        raise ValueError("Invalid packed file offset or size")
    with open(tar, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    if len(data) != size:
        raise ValueError("Truncated case archive")
    return data


def case_path(case, name):
    """Where a case's file is: an ordinary path, or tar::offset::size for a packed case."""
    if "tar" not in case:
        return str(Path(case["dir"]) / name)
    offset, size = case["packed"][name]
    return SEP.join([case["tar"], str(offset), str(size)])


def is_packed(path):
    return SEP in str(path)


def read_nifti(path):
    """Voxels of a NIfTI file as float32, in stored order."""
    if is_packed(path):
        tar, offset, size = str(path).rsplit(SEP, 2)
        img = nib.Nifti1Image.from_bytes(gzip.decompress(_read(tar, int(offset), int(size))))
    else:
        img = nib.load(path)
    return np.asanyarray(img.dataobj, dtype=np.float32)


def voxel_count(path):
    if not is_packed(path):
        return int(np.prod(nib.load(path).shape))
    tar, offset, size = str(path).rsplit(SEP, 2)
    with gzip.GzipFile(fileobj=io.BytesIO(_read(tar, int(offset), int(size)))) as f:
        return int(np.prod(nib.Nifti1Header.from_fileobj(f).get_data_shape()))


@contextmanager
def case_folder(case):
    """An ordinary folder holding a case's files, unpacked to a temporary one if need be."""
    if "tar" not in case:
        yield Path(case["dir"])
        return
    with tempfile.TemporaryDirectory() as tmp:
        for name, (offset, size) in case["packed"].items():
            if not _safe_name(name):
                raise ValueError("Unsafe archive file name")
            (Path(tmp) / name).write_bytes(_read(case["tar"], offset, size))
        yield Path(tmp)
