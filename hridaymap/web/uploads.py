"""Accept only self-contained, bounded 3D scans from the browser."""
import gzip
import math
import re
import zlib

import SimpleITK as sitk
from fastapi import HTTPException

from ..config import DEFAULT

SUFFIXES = (".nii.gz", ".nii", ".mha", ".nrrd")
MAX_VOXELS = 160_000_000


def check_header(file, suffix):
    """Reject detached data before any native image parser can follow a file reference."""
    file.seek(0)
    try:
        if suffix == ".nii.gz":
            with gzip.GzipFile(fileobj=file, mode="rb") as gz:
                header = gz.read(544)
        else:
            header = file.read(65536)
    except (OSError, EOFError, zlib.error) as exc:
        raise HTTPException(400, "Invalid compressed NIfTI file") from exc
    finally:
        file.seek(0)
    if suffix in (".nii", ".nii.gz"):
        valid = header[344:348] == b"n+1\x00" or header[4:12] == b"n+2\x00\r\n\x1a\n"
    elif suffix == ".nrrd":
        hdr, sep, _ = header.replace(b"\r\n", b"\n").partition(b"\n\n")
        valid = (hdr.startswith(b"NRRD000") and sep
                 and not re.search(rb"(?im)^\s*data\s*file\s*:", hdr))
    else:
        field = re.search(rb"(?im)^[ \t]*ElementDataFile[ \t]*=[ \t]*([^\r\n]+)", header)
        valid = (header.lstrip().startswith(b"ObjectType") and field
                 and field[1].strip().upper() == b"LOCAL")
    if not valid:
        raise HTTPException(400, "Expected a self-contained NIfTI, MHA or NRRD volume")


def check_grid(path, suffix):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.SetImageIO({".mha": "MetaImageIO", ".nrrd": "NrrdImageIO"}.get(suffix, "NiftiImageIO"))
    try:
        reader.ReadImageInformation()
    except RuntimeError as exc:
        raise HTTPException(400, "Cannot read the scan header") from exc
    spacing, size = reader.GetSpacing(), reader.GetSize()
    if (len(size) != 3 or min(size) < 2 or reader.GetNumberOfComponents() != 1
            or any(s <= 0 or not math.isfinite(s) for s in spacing)):
        raise HTTPException(400, "Expected a scalar 3D scan with positive spacing")
    projected = [n * s / DEFAULT.target_spacing for n, s in zip(size, spacing)]
    if (math.prod(size) > MAX_VOXELS or any(not math.isfinite(n) or n > MAX_VOXELS for n in projected)
            or math.prod(max(1, round(n)) for n in projected) > MAX_VOXELS):
        raise HTTPException(413, "Scan exceeds the workstation voxel budget")
