"""Read and write volumes as (array[z, y, x], spacing[z, y, x]) pairs."""
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def load_volume(path):
    """Load a NIfTI / MHA / NRRD file or a DICOM series folder.

    Returns (array float32 [z, y, x], spacing tuple [z, y, x] in mm, sitk reference image).
    The reference image keeps origin and direction so results can be written back
    in scanner space.
    """
    path = Path(path)
    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesIDs(str(path))
        if not series:
            raise ValueError(f"No DICOM series found in {path}")
        if len(series) != 1:
            raise ValueError("Found multiple DICOM series. Select a folder containing one CCTA series.")
        files = reader.GetGDCMSeriesFileNames(str(path), series[0])
        reader.SetFileNames(files)
        img = reader.Execute()
    else:
        img = sitk.ReadImage(str(path))
    if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D volume")
    arr = sitk.GetArrayFromImage(img).astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("Volume must contain only finite intensities")
    spacing = tuple(float(s) for s in reversed(img.GetSpacing()))
    if not all(np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError("Expected finite positive spacing")
    return arr, spacing, img


def aligned_mask(path, grid):
    """Map label voxels onto the CT grid in physical space, including direction and origin."""
    arr, _, source = load_volume(path)
    if source.GetSize() == grid.GetSize() and all(
            np.allclose(a, b, rtol=0, atol=1e-5) for a, b in (
                (source.GetOrigin(), grid.GetOrigin()), (source.GetSpacing(), grid.GetSpacing()),
                (source.GetDirection(), grid.GetDirection()))):
        return arr > 0.5
    result = sitk.Resample(source, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0)
    mask = sitk.GetArrayViewFromImage(result) > 0.5
    if (arr > 0.5).any() and not mask.any():
        raise ValueError(f"{Path(path).name} does not overlap the CT grid")
    return mask


def volume_grid(shape, spacing, reference=None, start=(0, 0, 0)):
    """Construct an output grid. Array indices are zyx and ITK indices are xyz."""
    grid = sitk.Image([int(n) for n in reversed(shape)], sitk.sitkUInt8)
    grid.SetSpacing(tuple(reversed(spacing)))
    if reference is not None:
        grid.SetDirection(reference.GetDirection())
        grid.SetOrigin(reference.GetOrigin())
        grid.SetOrigin(grid.TransformIndexToPhysicalPoint(tuple(reversed(start))))
    return grid


def read_kvp(path):
    """Tube voltage (DICOM tag 0018|0060) of a DICOM series folder or file; None otherwise."""
    path = Path(path)
    if path.is_dir():
        series = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))
        if not series or len(series) != 1:
            return None
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), series[0])
    else:
        files = [path]
    for f in files[:20]:
        try:
            r = sitk.ImageFileReader()
            r.SetFileName(str(f))
            r.ReadImageInformation()
            if r.HasMetaDataKey("0018|0060"):
                return float(r.GetMetaData("0018|0060").strip())
        except Exception:   # not DICOM, or no readable header: kVp unknown
            continue
    return None


def save_volume(path, arr, spacing, reference=None):
    """Write an array as NIfTI (or anything SimpleITK understands from the suffix)."""
    if arr.dtype == bool:
        arr = arr.astype(np.uint8)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(tuple(float(s) for s in reversed(spacing)))
    if reference is not None:
        img.SetOrigin(reference.GetOrigin())
        img.SetDirection(reference.GetDirection())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path), useCompression=True)


def resample(arr, spacing, new_spacing, order=1):
    """Resample to a new spacing. order=0 for label maps, 1 for CT."""
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(tuple(float(s) for s in reversed(spacing)))
    new_spacing = tuple(float(s) for s in np.broadcast_to(new_spacing, 3))
    if any(not np.isfinite(s) or s <= 0 for s in new_spacing):
        raise ValueError("Expected finite positive target spacing")
    size = [max(1, int(round(n * s / ns))) for n, s, ns in
            zip(arr.shape[::-1], spacing[::-1], new_spacing[::-1])]
    interp = sitk.sitkNearestNeighbor if order == 0 else sitk.sitkLinear
    out = sitk.Resample(img, size, sitk.Transform(), interp, img.GetOrigin(),
                        new_spacing[::-1], img.GetDirection(),
                        float(arr.min()) if order else 0.0, img.GetPixelID())
    return sitk.GetArrayFromImage(out), new_spacing
