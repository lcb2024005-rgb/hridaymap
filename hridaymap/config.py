"""Every tunable number in one place.

Conventions used across the package:
  * volumes are numpy arrays indexed (z, y, x)
  * spacing is a length-3 tuple in mm, same (z, y, x) order
  * points are in mm, same (z, y, x) order, origin at voxel (0, 0, 0)
    so that voxel index = point / spacing
  * anything sent to the browser is flipped to (x, y, z)
"""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ---- stage 1: load and crop ----
    target_spacing: float = 0.4          # mm, isotropic resample target for real scans
    hu_min: float = -200.0               # intensity window used for the network input
    hu_max: float = 1000.0
    crop_margin_mm: float = 10.0         # margin around the heart box

    # ---- stage 2: segmentation ----
    patch_size: tuple = (96, 96, 96)
    sw_batch_size: int = 2
    sw_overlap: float = 0.5
    tta_flips: bool = True               # flip test-time augmentation -> disagreement map
    # Resource guard before skeletonising gross foreground failures. Research heuristic.
    max_tree_volume_mm3: float = 48000.0
    min_component_mm3: float = 3.0       # drop specks smaller than this

    # ---- stage 3: vessel tree ----
    spur_mm: float = 3.0                 # prune terminal skeleton branches shorter than this
    bridge_mm: float = 5.0               # bridge gaps up to this size (and flag them)
    ostium_max_mm: float = 6.0           # a tree root must be this close to the aorta
    min_side_branch_mm: float = 8.0
    spline_smooth: float = 0.35          # smoothing per point, in voxels (rms deviation)

    # ---- stage 4: narrowing ----
    step_mm: float = 0.5                 # spacing of cross-section planes along the artery
    plane_step_mm: float = 0.1           # in-plane sampling grid
    plane_half_mm: float = 6.0           # half-width of each sampled plane
    lesion_drop: float = 0.85            # diameter below this x reference starts a lesion
    healthy_window_mm: float = 10.0      # healthy stretch used for local reference fits
    trim_mm: float = 2.0                 # ignore this much at each end of an artery

    # ---- stage 5: plaque ----
    lap_hu: float = 30.0                 # low-attenuation cut, FIXED (tissue density, not dye)
    fat_floor_hu: float = -30.0          # below this is epicardial fat, not plaque
    fixed_nc_upper_hu: float = 350.0     # fixed-threshold baseline
    fixed_ca_lower_hu: float = 350.0
    # scan-calibrated thresholds as fractions of blood-pool brightness
    # (Autoplaque 2010: ~243 / ~535 HU at a lumen of ~444 HU)
    nc_upper_frac: float = 243.0 / 444.0
    ca_lower_frac: float = 535.0 / 444.0
    aorta_erode_mm: float = 2.0
    calcium_reach_mm: float = 1.0        # calcium may sit this far outside the reference wall
    pv_guard_mm: float = 0.25            # skip the partial-volume rim just inside the reference wall
    poor_contrast_hu: float = 250.0      # aortic mean below this -> "poor contrast"
    contrast_gradient_tol: float = 0.25  # proximal lumen vs aorta mismatch tolerance

    # ---- stage 6: confidence flags ----
    low_prob: float = 0.7                # mean centreline probability below this -> flag
    high_disagreement: float = 0.15      # mean flip-TTA std above this -> flag
    low_label_conf: float = 0.5
    blooming_mm3: float = 1.0            # calcium touching the lumen above this -> flag

    def to_dict(self):
        return asdict(self)


DEFAULT = Config()

DISCLAIMER = "Research prototype - not for diagnosis or treatment decisions."
