"""Marching cubes -> glTF meshes. Artery vertices coloured by local % narrowing
(green -> amber -> red). Coordinates are flipped to (x, y, z) mm for three.js."""
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

# % narrowing -> colour; same stops as the viewer legend
STOPS = [(0.0, (47, 158, 68)), (0.25, (148, 196, 52)), (0.5, (245, 159, 0)), (0.7, (224, 49, 49)),
         (1.0, (165, 20, 30))]


def narrowing_colour(pct):
    pct = np.clip(np.asarray(pct, float), 0, 1)
    xs = [p for p, _ in STOPS]
    return np.stack([np.interp(pct, xs, [c[i] for _, c in STOPS]) for i in range(3)], -1).astype(np.uint8)


RISK_RGB = np.array([(150, 178, 160), (245, 159, 0), (174, 62, 201)], np.uint8)


def risk_colour(cls):
    """0 no plaque (muted green), 1 plaque (amber), 2 high-risk plaque (purple)."""
    return RISK_RGB[np.clip(np.rint(cls).astype(int), 0, 2)]


def _mesh(volume, level, spacing, step=1):
    pad = np.pad(volume, 1)
    verts, faces, _, _ = marching_cubes(pad, level=level, spacing=spacing, step_size=step)
    verts = verts - np.asarray(spacing)          # undo the padding
    # (z, y, x) -> (x, y, z) mirrors the space; reverse the winding to keep normals outward
    return verts[:, ::-1].copy(), faces[:, ::-1].copy()


def artery_mesh(prob, keep, spacing, centre_pts_zyx, centre_values, colour=narrowing_colour):
    vol = np.where(ndimage.binary_dilation(keep, iterations=2), prob, 0).astype(np.float32)
    verts, faces = _mesh(vol, 0.5, spacing)
    _, k = cKDTree(np.asarray(centre_pts_zyx)[:, ::-1]).query(verts)
    rgb = colour(np.asarray(centre_values)[k])
    colours = np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], 1)
    return trimesh.Trimesh(verts, faces, vertex_colors=colours, process=False)


def mask_mesh(mask, spacing, rgba, step=2, smooth=1.0):
    vol = ndimage.gaussian_filter(mask.astype(np.float32), smooth)
    verts, faces = _mesh(vol, 0.5, spacing, step)
    m = trimesh.Trimesh(verts, faces, process=False)
    m.visual.vertex_colors = np.tile(np.asarray(rgba, np.uint8), (len(verts), 1))
    return m


def export_glb(mesh, path):
    _ = mesh.vertex_normals          # computed lazily; touch so they are written to the file
    mesh.export(str(path), file_type="glb", include_normals=True)
