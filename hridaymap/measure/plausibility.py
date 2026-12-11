"""Is this result believable? Checks that decide whether the clinical summary (CAD-RADS,
risk markers) may be shown at all (section 6.5).

Four levels:
  hard     the whole result is not reportable (an impossible tree, a model below target)
  artery   one artery cannot be assessed; its segments become non-diagnostic (CAD-RADS N)
  caution  shown to the reader, result still reported
  branch   side path excluded from grading without voting on scan reliability

The limits catch impossible results, not unusual anatomy. They are deliberately loose and
are not validated cut-offs; where a number was set from data, the comment says which.
"""
import numpy as np

from .calibration import centreline_hu

MAINS = ("LAD", "LCX", "RCA")
MODEL_DICE_TARGET = 0.75      # the plan's own week-2 validation target
MAX_MAIN_MM = 250.0           # longer than any coronary artery
MAX_PATH_CHORD = 3.5          # path length / straight distance: a path wandering back on itself
MAX_SIDE_BRANCHES = 20
MAX_BRIDGES_CAUTION, MAX_BRIDGES_HARD = 3, 10
MAX_LUMEN_MM3 = 12000.0       # expert labels of 12 ImageCAS scans: 1.9-9.4 cm3


def check(level, code, message, arteries=()):
    return {"level": level, "code": code, "message": message, "arteries": list(arteries)}


def tree_checks(arts, n_bridges, lumen_mm3):
    out = []
    names = {a["name"] for a in arts}
    for m in MAINS:
        if m not in names:
            out.append(check("artery", "missing_main", f"{m} not found: its territory is not assessed", [m]))
    for a in arts:
        if a["kind"] != "main":
            continue
        length = float(a["s"][-1])
        chord = float(np.linalg.norm(a["points"][-1] - a["points"][0]))
        if length > MAX_MAIN_MM:
            out.append(check("hard", "implausible_length",
                             f"{a['name']} traced over {length:.0f} mm, longer than any coronary artery",
                             [a["name"]]))
        elif chord > 0 and length / chord > MAX_PATH_CHORD:
            out.append(check("hard", "implausible_path",
                             f"{a['name']} path is {length / chord:.1f}x its straight length", [a["name"]]))
        if a["label_conf"] < 0.2:
            out.append(check("artery", "uncertain_label",
                             f"{a['name']} label confidence {a['label_conf']:.2f}", [a["name"]]))
    n_side = sum(a["kind"] == "side" for a in arts)
    if n_side > MAX_SIDE_BRANCHES:
        out.append(check("caution", "many_branches", f"{n_side} side branches traced"))
    if n_bridges > MAX_BRIDGES_HARD:
        out.append(check("hard", "fragmented", f"{n_bridges} gaps bridged: the segmentation is broken up"))
    elif n_bridges > MAX_BRIDGES_CAUTION:
        out.append(check("caution", "fragmented", f"{n_bridges} gaps bridged"))
    if lumen_mm3 > MAX_LUMEN_MM3:
        out.append(check("caution", "large_segmentation",
                         f"{lumen_mm3 / 1000:.1f} cm3 segmented as artery: may include other vessels"))
    return out


def branch_checks(arts, ct, spacing, blood_hu):
    """Flag a side path whose centreline is too dim to grade confidently."""
    # Same half-volume boundary as seg.baseline.intensity_probability. Under linear
    # partial-volume mixing, equal parts aortic blood and fat (-80 HU) give this
    # midpoint. A lumen centre should be blood-dominated. No fit to the test scans.
    midpoint = (blood_hu - 80.0) / 2
    out = []
    for a in arts:
        if a["kind"] != "side":
            continue
        hu = float(centreline_hu(ct, spacing, a["points"]).mean())
        if hu < midpoint:
            name = a["name"]
            out.append(check("branch", "doubtful_branch",
                             f"{name}: could not be assessed (poorly opacified; "
                             "may be a tracing error or a poorly filled vessel)", [name]))
    return out


def lumen_checks(blood_hu, proximal_hu):
    """A main artery whose first centimetre is not contrast-filled is not lumen."""
    out = []
    for name, hu in proximal_hu.items():
        if hu < max(100.0, 0.25 * blood_hu):
            out.append(check("artery", "not_lumen",
                             f"{name} starts at {hu:.0f} HU (aorta {blood_hu:.0f} HU): not contrast-filled lumen",
                             [name]))
    return out


def model_checks(model_info):
    if model_info is None:
        return []
    if model_info.get("kind") == "baseline":
        return [check("caution", "no_trained_model", "Intensity baseline, not a trained model")]
    dice = model_info.get("val_dice")
    if dice is None:
        return [check("caution", "model_unknown", "Model validation score unknown")]
    if not np.isfinite(dice) or not 0 <= dice <= 1:
        return [check("hard", "model_invalid", "Invalid model validation Dice")]
    if dice < MODEL_DICE_TARGET:
        return [check("hard", "model_below_target",
                      f"Segmentation model validation Dice {dice:.2f}, below the {MODEL_DICE_TARGET} target")]
    return []


def descendants(arts, names):
    """names plus every branch hanging off them (a branch of an unusable artery is unusable)."""
    out, grew = set(names), True
    parent = {a["name"]: (a["parent"] if a["parent"] != "LM" else "LAD") for a in arts}
    while grew:
        grew = False
        for a, p in parent.items():
            if p in out and a not in out:
                out.add(a)
                grew = True
    return out


def verdict(checks, nondiagnostic_mm, analysed_mm):
    hard = [c for c in checks if c["level"] == "hard"]
    lost = {a for c in checks if c["level"] == "artery" for a in c["arteries"] if a in MAINS}
    frac = nondiagnostic_mm / analysed_mm if analysed_mm > 0 else 0.0
    if hard or len(lost) >= 2:
        v = "unreliable"
    elif lost or frac > 0.3 or any(c["level"] == "caution" for c in checks):
        v = "limited"
    else:
        v = "usable"
    order = {"hard": 0, "artery": 1, "caution": 2, "branch": 3}
    reasons = [c["message"] for c in sorted(checks, key=lambda c: order[c["level"]])]
    if frac > 0.3:
        reasons.append(f"{100 * frac:.0f}% of the analysed length is non-diagnostic")
    return {"verdict": v, "reportable": v != "unreliable", "reasons": reasons, "checks": checks,
            "nondiagnostic_fraction": round(frac, 3)}
