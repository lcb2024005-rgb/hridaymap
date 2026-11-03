"""Confidence flags: the system says where it is unsure (section 6.5).

Each flag tells the reader to check the CPR view. Flagged on any segment with a bridged
gap, low or disagreeing model probability, calcium blooming next to the lumen, poor
contrast, or an uncertain artery label.
"""
from ..config import DEFAULT

CHECK = "Low confidence: check the CPR view"


def segment_flags(seg, artery, plaque_seg, scan_flags, artery_flags, cfg=DEFAULT):
    """seg: dict with s0, s1, mean_prob, mean_disagreement. Returns a list of flag dicts."""
    out = []
    bridged = [s for s in artery.get("bridged_s", []) if seg["s0"] <= s <= seg["s1"]]
    if bridged:
        out.append({"kind": "bridged_gap", "message": f"Gap bridged in the tree at "
                    f"{', '.join(f'{s:.0f} mm' for s in bridged)}"})
    if seg["mean_prob"] < cfg.low_prob:
        out.append({"kind": "low_probability",
                    "message": f"Low model probability along centreline ({seg['mean_prob']:.2f})"})
    if seg["mean_disagreement"] > cfg.high_disagreement:
        out.append({"kind": "model_disagreement",
                    "message": f"Flipped predictions disagree ({seg['mean_disagreement']:.2f})"})
    if plaque_seg and plaque_seg.get("ca_touching_lumen", 0) > cfg.blooming_mm3:
        out.append({"kind": "calcium_blooming",
                    "message": f"Calcium touching the lumen ({plaque_seg['ca_touching_lumen']:.1f} mm3): "
                               "blooming may distort the narrowing"})
    if artery["label_conf"] < cfg.low_label_conf:
        out.append({"kind": "uncertain_label",
                    "message": f"Artery label uncertain (confidence {artery['label_conf']:.2f})"})
    if artery["name"] in artery_flags:
        out.append(artery_flags[artery["name"]])
    out += [dict(f) for f in scan_flags]
    for f in out:
        f["check"] = CHECK
    return out
