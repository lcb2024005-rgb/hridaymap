"""The six-stage pipeline. Each stage writes its output to disk so it can be checked alone.

    python -m hridaymap.pipeline --demo --out runs/demo
    python -m hridaymap.pipeline --input scan.nii.gz --checkpoint runs/unet/best.pt --out /private/case1
"""
import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .config import DEFAULT, DISCLAIMER
from .data.io import save_volume
from .data.masks import has_chambers
from .measure.calibration import (aortic_blood_pool, contrast_checks, proximal_lumen_hu,
                                  thresholds)
from .measure.cpr import cpr_from_planes, save_cpr_png
from .measure.flags import CHECK, segment_flags
from .measure.plausibility import (branch_checks, check, descendants, lumen_checks, model_checks,
                                   tree_checks, verdict)
from .measure.flow_1d import pressure_ratio
from .measure.plaque import analyse_plaque, per_artery_totals
from .measure.risk import find_plaques, outer_profile, pericoronary_fat
from .measure.risk import summarise as summarise_risk
from .measure.risk import withhold
from .measure.sampling import sample_planes
from .measure.stenosis import analyse_profile, cadrads, reported_pct, soft_profile, worst_lesion
from .seg.baseline import intensity_probability, keep_aorta_connected
from .tree.build import build_tree, tree_to_json
from .viz.mesh import artery_mesh, export_glb, mask_mesh, risk_colour
from .viz.report import render_report

STAGES = ("Load and crop", "Segment arteries", "Vessel tree", "Measure narrowing",
          "Plaque and risk markers", "Present")


def _segments_for(a):
    """(name, s0, s1) per segment: LM, then proximal / mid / distal thirds; side branch = one."""
    L = float(a["s"][-1])
    if a["kind"] == "side":
        return [(a["name"], 0.0, L)]
    out, start = [], 0.0
    if a["lm_mm"] > 2.0:
        out.append(("LM", 0.0, a["lm_mm"]))
        start = a["lm_mm"]
    third = (L - start) / 3
    for k, part in enumerate(("prox", "mid", "dist")):
        out.append((f"{a['name']}-{part}", start + k * third, start + (k + 1) * third))
    return out


def _snapshot(cpr, les, path, row_mm, col_mm, window_mm=10.0):
    i = les["min_idx"]
    half = int(round(window_mm / row_mm))
    a, b = max(i - half, 0), min(i + half + 1, len(cpr))
    crop = cpr[a:b]
    h = int(round(crop.shape[0] * row_mm / 0.1))
    w = int(round(crop.shape[1] * col_mm / 0.1))
    im = Image.fromarray(crop).resize((w, h), Image.BILINEAR).convert("RGB")
    y = int(round((i - a) * row_mm / 0.1))
    d = ImageDraw.Draw(im)
    d.line([(0, y), (12, y)], fill=(230, 50, 50), width=2)
    d.line([(w - 12, y), (w, y)], fill=(230, 50, 50), width=2)
    im.save(path)


def run_pipeline(out_dir, input_path=None, case=None, masks_dir=None, checkpoint=None,
                 cfg=DEFAULT, progress=None, case_id=None, save_volumes=True, kvp=None):
    """kvp: tube voltage of the scan (read from DICOM when possible). Pericoronary fat
    cut-offs are validated at 100 and 120 kVp only."""
    out = Path(out_dir)
    for k in range(1, 7):
        (out / f"stage{k}").mkdir(parents=True, exist_ok=True)
    emit = progress or (lambda e: None)
    timing, t_start = [], time.time()

    @contextlib.contextmanager
    def stage(i):
        info = {"message": ""}
        emit({"type": "stage", "index": i, "stage": STAGES[i], "status": "running"})
        t0 = time.time()
        yield info
        dt = time.time() - t0
        timing.append({"stage": STAGES[i], "seconds": round(dt, 2)})
        emit({"type": "stage", "index": i, "stage": STAGES[i], "status": "done",
              "seconds": round(dt, 2), "message": info["message"]})

    # ---------------- 1. load and crop ----------------
    with stage(0) as st:
        if case is None:
            from .data.io import read_kvp
            from .data.preprocess import preprocess_case
            case = preprocess_case(input_path, masks_dir=masks_dir, cfg=cfg)
            kvp = kvp if kvp is not None else read_kvp(input_path)
        ct, sp, masks = case["ct"], tuple(case["spacing"]), case["masks"]
        if kvp is None:
            kvp = case.get("kvp")
        ref = case.get("reference")
        if not all(k in masks and masks[k].shape == ct.shape and masks[k].any()
                   for k in ("heart", "aorta")):
            raise ValueError("Nonempty heart and aorta masks on the CT grid are required")
        blood = aortic_blood_pool(ct, masks["aorta"], sp, cfg)
        if not np.isfinite(blood["mean"]) or blood["mean"] <= 0:
            raise ValueError("No usable aortic blood pool for contrast calibration")
        if save_volumes:
            save_volume(out / "stage1/ct.nii.gz", ct, sp, ref)
            for k, v in masks.items():
                save_volume(out / f"stage1/{k}.nii.gz", v, sp, ref)
        st["message"] = (f"Heart volume {ct.shape[0]}x{ct.shape[1]}x{ct.shape[2]} at "
                         f"{sp[0]:.2f} mm, aorta {blood['mean']:.0f} HU, "
                         f"chambers {'found' if has_chambers(masks) else 'missing (fallback labels)'}")

    # ---------------- 2. segment arteries ----------------
    with stage(1) as st:
        if checkpoint == "oracle":
            if "oracle_prob" not in case:
                raise ValueError("The oracle segmenter requires a synthetic case")
            prob, dis = case["oracle_prob"], np.zeros_like(case["oracle_prob"])
            segmenter = "oracle (blurred synthetic truth, for testing measurement)"
            model_info = None
        elif checkpoint:
            from .seg.infer import load_checkpoint, predict_probability
            model = load_checkpoint(checkpoint)
            model_info = model.checkpoint_info
            prob, dis = predict_probability(model, ct, cfg)
            del model
            dice = model_info["val_dice"]
            segmenter = f"3D U-Net ({Path(checkpoint).name}, flip TTA, validation Dice " \
                        f"{'unknown' if dice is None else format(dice, '.2f')})"
        else:
            prob = intensity_probability(ct, sp, masks, blood["mean"], cfg)
            dis = np.zeros_like(prob)
            segmenter = "intensity baseline (no trained weights)"
            model_info = {"kind": "baseline"}
        if (prob.shape != ct.shape or dis.shape != ct.shape or not np.isfinite(prob).all()
                or not np.isfinite(dis).all() or prob.min() < 0 or prob.max() > 1):
            raise ValueError("Invalid segmentation probability or disagreement map")
        prob, keep = keep_aorta_connected(prob, sp, masks["aorta"], cfg)
        if save_volumes:
            save_volume(out / "stage2/prob.nii.gz", prob, sp, ref)
            save_volume(out / "stage2/disagreement.nii.gz", dis, sp, ref)
            save_volume(out / "stage2/mask.nii.gz", keep, sp, ref)
        vol = keep.sum() * np.prod(sp)
        st["message"] = f"{segmenter}: {vol:.0f} mm3 of artery"

    # ---------------- 3. vessel tree ----------------
    with stage(2) as st:
        resource_checks = []
        if vol > cfg.max_tree_volume_mm3:
            message = f"Segmentation covers {vol:.0f} mm3. Tree processing skipped to limit memory use."
            resource_checks.append(check("hard", "excessive_segmentation", message))
            tree = {"arteries": [], "bridges": [], "warnings": []}
        else:
            tree = build_tree(keep, sp, masks, cfg)
        tree_to_json(tree, out / "stage3/tree.json")
        names = [a["name"] for a in tree["arteries"]]
        st["message"] = f"{len(names)} branches labelled: {', '.join(names) or 'none'}"
        if tree["bridges"]:
            st["message"] += f"; {len(tree['bridges'])} gap(s) bridged"

    # ---------------- 4. narrowing + CPR ----------------
    arts, lesions, segments = [], [], []
    junctions = _junctions(tree["arteries"])
    by_name = {}
    with stage(3) as st:
        for a in tree["arteries"]:
            meas = soft_profile(prob, sp, a["points"], a["tangents"], cfg)
            # a side branch's first mm still cut through its parent: start measuring once the
            # branch is clear of the parent's lumen (at least 3 mm)
            start = _branch_start(a, by_name) if a["kind"] == "side" else 0.0
            an = analyse_profile(a["s"], meas["diam"], cfg, start_mm=start or None,
                                 junctions=junctions.get(a["name"], ()))
            planes_ct = sample_planes(ct, sp, a["points"], meas["r"], meas["s"],
                                      cfg.plane_half_mm, cfg.plane_step_mm, cval=-1000.0)
            outer = outer_profile(planes_ct, meas["diam"], an["ref"], a["s"], cfg, start,
                                  junctions.get(a["name"], ()))
            views = cpr_from_planes(planes_ct)
            np.save(out / f"stage4/xsec_{a['name']}.npy", views["xsec"])
            cpr_meta = save_cpr_png(views["cpr_r"], out / f"stage4/cpr_{a['name']}.png",
                                    cfg.step_mm, cfg.plane_step_mm)
            idx = (a["points"] / np.asarray(sp)).T
            c_prob = ndimage.map_coordinates(prob, idx, order=1, mode="nearest")
            c_dis = ndimage.map_coordinates(dis, idx, order=1, mode="nearest")
            segs = _segments_for(a)
            seg_arr = np.empty(len(a["s"]), dtype=object)
            for name, s0, s1 in segs:
                seg_arr[(a["s"] >= s0 - 1e-6) & (a["s"] <= s1 + 1e-6)] = name
            a_les = []
            for k, les in enumerate(an["lesions"]):
                seg_name = seg_arr[les["min_idx"]]
                if seg_name == "LM" and a["name"] != "LAD":
                    continue   # the LM is measured once, on the LAD path
                s_lo, s_hi = a["s"][les["start_idx"]] - 2, a["s"][les["end_idx"]] + 2
                at_gap = any(s_lo <= b <= s_hi for b in a["bridged_s"])
                les = dict(les, artery=a["name"], segment=seg_name, at_bridged_gap=at_gap,
                           position_xyz=a["points"][les["min_idx"]][::-1].tolist(),
                           snapshot=f"stage4/lesion_{a['name']}_{k}.png")
                _snapshot(views["cpr_r"], les, out / les["snapshot"], cfg.step_mm, cfg.plane_step_mm)
                a_les.append(les)
            # a "narrowing" across a bridged gap is unmeasurable: keep it, flag it, but do
            # not feed it to the flow estimate
            flow = None
            if a["kind"] == "main":
                d_flow = meas["diam"].copy()
                for l in a_les:
                    if l["at_bridged_gap"]:
                        d_flow[l["start_idx"]:l["end_idx"] + 1] = an["ref"][l["start_idx"]:l["end_idx"] + 1]
                flow = pressure_ratio(a["s"], d_flow, [l for l in a_les if not l["at_bridged_gap"]])
            arts.append({**a, "diam": meas["diam"], "ref": an["ref"], "pct_point": an["pct_point"],
                         "lesions": a_les, "segment_arr": seg_arr, "segments": segs,
                         "c_prob": c_prob, "c_dis": c_dis, "cpr_meta": cpr_meta, "flow": flow,
                         "outer": outer, "start_mm": start})
            by_name[a["name"]] = arts[-1]
            lesions += a_les
        st["message"] = f"Candidate narrowings: {len(lesions)}. Quality checks pending."

    # ---------------- 5. plaque and risk markers ----------------
    with stage(4) as st:
        thr = thresholds(blood["mean"], cfg)
        thr_fixed = thresholds(blood["mean"], cfg, mode="fixed")
        # LAD and LCX share the left main: sample each just past the bifurcation
        proximal = {a["name"]: proximal_lumen_hu(ct, sp, a["points"], a["s"], a["lm_mm"] + 3.0,
                                                 a["lm_mm"] + 15.0)
                    for a in arts if a["kind"] == "main"}
        scan_flags, art_flags = contrast_checks(blood, proximal, cfg)
        lumen = lumen_checks(blood["mean"], proximal)
        for c in lumen:      # a main that is not lumen takes its branches with it
            for name in descendants(arts, c["arteries"]):
                art_flags[name] = {"kind": "not_lumen", "message": c["message"]}
        plaque_in = [{"name": a["name"], "points": a["points"], "tangents": a["tangents"],
                      "d_ref": a["ref"], "segment": a["segment_arr"].astype(str),
                      "r_wall": a["outer"]["r_wall"], "own": _owned_points(a)} for a in arts]
        plaque = analyse_plaque(ct, keep, sp, plaque_in, {a["name"]: thr for a in arts}, masks, cfg)
        plaque_fixed = analyse_plaque(ct, keep, sp, plaque_in, {a["name"]: thr_fixed for a in arts},
                                      masks, cfg)
        if save_volumes:
            save_volume(out / "stage5/plaque_labels.nii.gz", plaque["labels"], sp, ref)
        seg_to_art = {name: a["name"] for a in arts for name, _, _ in a["segments"] if name != "LM"}
        seg_to_art["LM"] = "LM"
        totals = per_artery_totals(plaque["segments"], seg_to_art)
        (out / "stage5/plaque.json").write_text(json.dumps(
            {"thresholds": thr, "fixed_thresholds": thr_fixed, "segments": plaque["segments"],
             "segments_fixed": plaque_fixed["segments"], "per_artery": totals}, indent=1))

        # risk markers: plaques one by one, vessel volume, pericoronary fat
        vox = plaque["voxels"]
        plaques, vessel_by_segment, pcat = [], {}, {}
        for i, a in enumerate(arts):
            sub = None if vox is None else {k: v[vox["artery"] == i] for k, v in vox.items()}
            a["plaques"], _ = find_plaques(a, a["outer"], sub, sp, cfg)
            plaques += a["plaques"]
            o = a["outer"]
            d_vessel = np.where(np.isfinite(o["d_outer"]), o["d_outer"] - 2 * o["pv_offset"], a["ref"])
            d_vessel = np.maximum(d_vessel, a["diam"])
            own = _owned_points(a)
            if a["kind"] == "side":
                own &= a["s"] >= a["start_mm"]
            per_point = np.pi / 4 * d_vessel ** 2 * cfg.step_mm
            for name in np.unique(a["segment_arr"][own].astype(str)):
                sel = own & (a["segment_arr"].astype(str) == name)
                vessel_by_segment[name] = vessel_by_segment.get(name, 0.0) + float(per_point[sel].sum())
            a["d_fat_boundary"] = np.where(np.isfinite(o["d_outer"]), o["d_outer"], a["ref"] + 2 * o["pv_offset"])
            if a["kind"] == "main":
                s0 = 10.0 if a["name"] == "RCA" else a["lm_mm"]      # CRISP-CT segments
                pcat[a["name"]] = pericoronary_fat(ct, sp, a["points"], a["tangents"], a["s"],
                                                   a["d_fat_boundary"], s0, s0 + 40.0, kvp)
        st["message"] = f"{len(plaques)} candidate plaque(s). Checking reliability."

    # ---------------- 6. present ----------------
    with stage(5) as st:
        branch_warnings = branch_checks(arts, ct, sp, blood["mean"])
        doubtful = {c["arteries"][0]: c for c in branch_warnings}
        seg_rows = []
        for a in arts:
            for name, s0, s1 in a["segments"]:
                if name == "LM" and a["name"] != "LAD":
                    continue
                sel = a["segment_arr"] == name
                les_here = [l for l in a["lesions"] if l["segment"] == name]
                # a narrowing with a reference on one side only is shown, not graded
                pct = max([l["stenosis_pct"] for l in les_here if l["graded"]], default=0.0)
                ungraded = max([l["stenosis_pct"] for l in les_here if not l["graded"]], default=None)
                band, cat = cadrads(pct / 100)
                row = {"name": name, "artery": a["name"], "s0": round(s0, 1), "s1": round(s1, 1),
                       "length_mm": round(s1 - s0, 1), "max_stenosis_pct": pct, "band": band,
                       "ungraded_max_pct": ungraded,
                       "cadrads": cat, "plaque": plaque["segments"].get(name),
                       "plaque_fixed": plaque_fixed["segments"].get(name),
                       "mean_prob": round(float(a["c_prob"][sel].mean()), 3) if sel.any() else 0.0,
                       "mean_disagreement": round(float(a["c_dis"][sel].mean()), 3) if sel.any() else 0.0}
                row["flags"] = segment_flags(row, a, row["plaque"], scan_flags, art_flags, cfg)
                if a["name"] in doubtful:
                    warning = doubtful[a["name"]]
                    row["flags"].append({"kind": warning["code"], "check": CHECK, "message": warning["message"]})
                if ungraded is not None and ungraded >= 25:
                    row["flags"].append({"kind": "one_sided_reference", "check": CHECK,
                                         "message": f"{ungraded:.1f}% narrowing with a healthy reference on one "
                                                    "side only (vessel end or branch origin): not graded"})
                seg_rows.append(row)

        # is the whole result believable? (impossible trees, arteries outside contrast,
        # a model below target) - decides whether CAD-RADS and the markers are shown
        # A doubtful side branch is shown for review but gets no vote in the scan verdict.
        retained = [a for a in arts if a["name"] not in doubtful]
        n_bridges = sum(not b.get("arteries") or any(n not in doubtful for n in b["arteries"])
                        for b in tree["bridges"])
        checks = (resource_checks + tree_checks(retained, n_bridges, float(vol)) + lumen
                  + model_checks(model_info) + branch_warnings)
        lost = descendants(arts, {n for c in checks if c["level"] == "artery" for n in c["arteries"]})
        nondiagnostic = ({l["segment"] for l in lesions if l["at_bridged_gap"]}
                         | {r["name"] for r in seg_rows if r["artery"] in lost
                            or any(f["kind"] == "bridged_gap" for f in r["flags"])}
                         | {r["name"] for r in seg_rows if (r["ungraded_max_pct"] or 0) >= 50}
                         | {c["arteries"][0] for c in checks if c["code"] == "missing_main"})
        assessed = [r for r in seg_rows if r["artery"] not in doubtful]
        reliability = verdict(checks, sum(r["length_mm"] for r in assessed if r["name"] in nondiagnostic),
                              sum(r["length_mm"] for r in assessed))
        nondiagnostic.update(doubtful)
        for r in seg_rows:
            r["nondiagnostic"] = r["name"] in nondiagnostic
            if r["nondiagnostic"]:
                # The reliability checks can invalidate earlier provisional grades.
                r["ungraded_max_pct"] = max((l["stenosis_pct"] for l in lesions
                                             if l["segment"] == r["name"]), default=None)
                r.update(max_stenosis_pct=None, band=None, cadrads=None)
        for les in lesions:
            if les["segment"] in nondiagnostic:
                les["graded"] = False
                les["ungraded_reason"] = "non-diagnostic segment"
            if not les["graded"]:
                les.update(band="ungraded", cadrads=None)
        for a in arts:
            invalid = [r for r in seg_rows if r["artery"] == a["name"] and r["nondiagnostic"]]
            a["incomplete"] = bool(invalid)
            if invalid or not reliability["reportable"]:
                a["flow"] = None
            fat = pcat.get(a["name"])
            if fat and any(r["s0"] < fat["s1"] and r["s1"] > fat["s0"] for r in invalid):
                fat.update(reliable=False, kvp_note="non-diagnostic segment in sampled interval")
        risk = summarise_risk(seg_rows, plaques, plaque["segments"], vessel_by_segment, pcat,
                              nondiagnostic, excluded_branches=doubtful)
        if not reliability["reportable"]:
            risk = withhold(risk, reliability["reasons"])
            for p in plaques:
                p["scored"], p["unscored_reason"] = False, "result unreliable"
        (out / "stage5/risk.json").write_text(json.dumps(risk, indent=1, default=_json_default, allow_nan=False))

        # 3D meshes for the workstation: coloured by narrowing, and by plaque risk
        # the left main is coloured from the LAD path only (the LCX path repeats it)
        all_pts = np.concatenate([a["points"][_owned_points(a)] for a in arts]) if arts else np.zeros((0, 3))
        all_pct = np.concatenate([a["pct_point"][_owned_points(a)] for a in arts]) if arts else np.zeros(0)
        if len(all_pts):
            export_glb(artery_mesh(prob, keep, sp, all_pts, all_pct), out / "stage6/arteries.glb")
            risk_class = np.concatenate([_risk_class(a)[_owned_points(a)] for a in arts])
            export_glb(artery_mesh(prob, keep, sp, all_pts, risk_class, colour=risk_colour),
                       out / "stage6/arteries_risk.glb")
        export_glb(mask_mesh(masks["aorta"], sp, (200, 80, 80, 255)), out / "stage6/aorta.glb")
        export_glb(mask_mesh(masks["heart"], sp, (190, 120, 110, 255), step=3, smooth=1.5),
                   out / "stage6/heart.glb")

        art_rows = []
        for a in arts:
            w = worst_lesion(a["lesions"])
            art_rows.append({"name": a["name"], "kind": a["kind"], "side": a["side"],
                             "parent": a["parent"], "label_conf": a["label_conf"],
                             "label_method": a["label_method"], "length_mm": a["length_mm"],
                             "lm_mm": a["lm_mm"], "incomplete": a["incomplete"], "worst": w, "n_lesions": len(a["lesions"]),
                             "plaque_total": totals.get(a["name"]),
                             "proximal_lumen_hu": proximal.get(a["name"]),
                             "flow": None if a["flow"] is None else
                             {"distal": a["flow"]["distal"], "experimental": True,
                              "note": a["flow"].get("note")}})

        viewer = {"disclaimer": DISCLAIMER, "arteries": [{
            "name": a["name"], "kind": a["kind"], "parent": a["parent"],
            "points_xyz": np.round(a["points"][:, ::-1], 2).tolist(),
            "s": np.round(a["s"], 2).tolist(), "diam": np.round(a["diam"], 3).tolist(),
            "ref": np.round(a["ref"], 3).tolist(), "pct": [reported_pct(p) for p in a["pct_point"]],
            "segment_at": a["segment_arr"].tolist(),
            "segments": [{"name": n, "s0": s0, "s1": s1} for n, s0, s1 in a["segments"]],
            "lesions": [{k: l[k] for k in ("min_idx", "s_mm", "stenosis_pct", "band", "segment",
                                           "position_xyz", "d_min_mm", "d_ref_mm", "at_bridged_gap",
                                           "graded", "reference_sides")}
                        | {"ungraded_reason": l.get("ungraded_reason")}
                        for l in a["lesions"]],
            "cpr": {"file": f"stage4/cpr_{a['name']}.png", **a["cpr_meta"], "row_mm": cfg.step_mm},
            "n_xsec": int(len(a["s"])), "xsec_mm": cfg.plane_half_mm * 2,
            "flags": sorted({f["kind"] for r in seg_rows if r["artery"] == a["name"] for f in r["flags"]}),
            "plaques": [{k: p[k] for k in ("start_idx", "end_idx", "centre_idx", "high_risk",
                                           "n_features", "features", "composition", "segment")}
                        | {"remodelling_index": p.get("remodelling_index"), "scored": p.get("scored", True),
                           "unscored_reason": p.get("unscored_reason")} for p in a["plaques"]],
        } for a in arts], "meshes": {"arteries": "stage6/arteries.glb" if len(all_pts) else None, "aorta": "stage6/aorta.glb",
                                    "heart": "stage6/heart.glb",
                                    "arteries_risk": "stage6/arteries_risk.glb" if len(all_pts) and reliability["reportable"] else None},
            "risk": {"disclaimer": risk["disclaimer"], "cadrads": risk["cadrads"],
                     "summary": risk["summary"], "markers": risk["markers"],
                     "sleeves": _pcat_sleeves(arts, pcat) if risk["reportable"] else []},
            "reliability": reliability}
        (out / "stage6/viewer.json").write_text(json.dumps(viewer, default=_json_default, allow_nan=False))
        st["message"] = f"3D map, straightened views and report ready; CAD-RADS {risk['cadrads']}"

    results = {
        "disclaimer": DISCLAIMER,
        "case": {"origin_xyz": list(ref.GetOrigin()) if ref is not None else [0, 0, 0],
                 "direction_xyz": list(ref.GetDirection()) if ref is not None else np.eye(3).ravel().tolist(),
                 "id": case_id or Path(str(input_path or "synthetic")).name, "segmenter": segmenter,
                 "model": model_info, "spacing": list(sp), "shape": list(ct.shape),
                 "chambers": has_chambers(masks)},
        "reliability": reliability,
        "calibration": {"aorta": blood, "thresholds": thr, "fixed_thresholds": thr_fixed,
                        "proximal_lumen_hu": proximal},
        "scan_flags": scan_flags, "arteries": art_rows, "segments": seg_rows,
        "lesions": [{k: v for k, v in l.items() if k not in ("start_idx", "end_idx")} for l in lesions],
        "risk": risk, "warnings": tree["warnings"],
        "bridges": {"count": len(tree["bridges"]),
                    "total_gap_mm": round(float(sum(b.get("gap_mm", 0) for b in tree["bridges"])), 1)},
        "timing": timing,
        "total_seconds": round(time.time() - t_start, 2),
    }
    if case.get("truth"):
        results["truth_lesions"] = _match_truth(case["truth"]["lesions"], lesions)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=_json_default, allow_nan=False))
    render_report(results, out / "report.html", out)
    emit({"type": "done", "total_seconds": results["total_seconds"]})
    return results


def _branch_start(a, by_name):
    """Where a side branch is clear of its parent: the parent's radius plus 1.5 mm, at least 3."""
    parent = by_name.get(a["parent"] if a["parent"] != "LM" else "LAD")
    if parent is None:
        return 3.0
    i = int(np.argmin(np.linalg.norm(parent["points"] - a["points"][0], axis=1)))
    return float(max(3.0, parent["ref"][i] / 2 + 1.5))


def _junctions(arteries):
    """Arc positions (mm) on each artery where a branch leaves it: outer-wall bulges there
    are the branch, not remodelling. A side branch's own origin counts too."""
    out = {a["name"]: [a["lm_mm"]] if a["lm_mm"] > 0 else [] for a in arteries}
    for a in arteries:
        if a["kind"] == "side":
            out[a["name"]].append(0.0)
    by_name = {a["name"]: a for a in arteries}
    for a in arteries:
        parent = by_name.get(a["parent"]) if a["parent"] != "LM" else by_name.get("LAD")
        if parent is None:
            continue
        i = int(np.argmin(np.linalg.norm(parent["points"] - a["points"][0], axis=1)))
        out[parent["name"]].append(float(parent["s"][i]))
    return out


def _owned_points(a):
    """Centreline points that belong to this artery: the left main stretch of the LCX path
    duplicates the LAD path, so only the LAD owns it (plaque voxels, volumes, colours)."""
    return a["s"] >= (a["lm_mm"] if a["name"] != "LAD" else 0.0)


def _risk_class(a):
    """Per centreline point: 0 no plaque, 1 plaque, 2 high-risk plaque."""
    cls = np.zeros(len(a["s"]))
    for p in a["plaques"]:
        high = p["high_risk"] and p.get("scored", True)    # an unscored plaque is not shown as high-risk
        cls[p["start_idx"]:p["end_idx"] + 1] = np.maximum(cls[p["start_idx"]:p["end_idx"] + 1],
                                                          2 if high else 1)
    return cls


def _pcat_sleeves(arts, pcat):
    """Centreline pieces and radii for drawing the pericoronary-fat region in 3D."""
    out = []
    for a in arts:
        p = pcat.get(a["name"])
        cut = {"RCA": -70.1, "LAD": -79.1}.get(a["name"])
        if not p or p.get("fai_hu") is None or cut is None:   # no published cut-off: no sleeve
            continue
        sel = (a["s"] >= p["s0"]) & (a["s"] <= p["s1"])
        out.append({"artery": a["name"], "points_xyz": np.round(a["points"][sel][:, ::-1], 2).tolist(),
                    "radius_mm": round(float(np.nanmean(a["d_fat_boundary"][sel])) / 2
                                       + p["vessel_diameter_mm"], 2),
                    "fai_hu": p["fai_hu"], "cutoff_hu": cut, "reliable": p["reliable"],
                    "high": bool(p["reliable"] and p["fai_hu"] >= cut)})
    return out


def _match_truth(truth, lesions):
    out = []
    for t in truth:
        cands = [l for l in lesions if l["artery"] == t["vessel"]]
        row = {k: t[k] for k in ("vessel", "pct", "plaque", "s_mm")}
        if cands:
            p = np.asarray(t["point"])[::-1]
            best = min(cands, key=lambda l: np.linalg.norm(np.asarray(l["position_xyz"]) - p))
            if np.linalg.norm(np.asarray(best["position_xyz"]) - p) < 8:
                row["measured_pct"] = best["stenosis_pct"]
        out.append(row)
    return out


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="CCTA scan (NIfTI / MHA / NRRD / DICOM folder)")
    ap.add_argument("--masks", help="folder with heart/aorta(/chamber) masks; else TotalSegmentator")
    ap.add_argument("--checkpoint", help="trained U-Net; omit for the intensity baseline; "
                                         "'oracle' (demo only) uses the blurred synthetic truth")
    source.add_argument("--demo", action="store_true", help="run on a synthetic heart CT")
    ap.add_argument("--rotation", default=None, help="demo: 'random' to rotate the heart")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kvp", type=float, help="tube voltage, if not readable from DICOM")
    ap.add_argument("--healthy-fat", action="store_true",
                    help="demo: do not add inflamed fat around the proximal RCA")
    ap.add_argument("--out", help="new or empty output directory for scans, defaults to runs/demo for demos")
    args = ap.parse_args()
    if args.demo:
        args.out = args.out or "runs/demo"
    else:
        if not args.out:
            ap.error("--input requires --out pointing to a private, new or empty directory")
        if args.checkpoint == "oracle":
            ap.error("the oracle checkpoint is only available with --demo")
        dest = Path(args.out)
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            ap.error("choose a new or empty --out directory to avoid mixing scans")
    log = lambda e: print(e["stage"], e["status"], e.get("seconds", ""), e.get("message", "")) \
        if e["type"] == "stage" else print("done in", e["total_seconds"], "s")
    if args.demo:
        from .phantom.synthetic_ct import generate
        case = generate(args.seed, rotation=args.rotation, gap=True, inflamed=not args.healthy_fat)
        run_pipeline(args.out, case=case, checkpoint=args.checkpoint, progress=log,
                     case_id=f"synthetic-{args.seed}")
    else:
        run_pipeline(args.out, input_path=args.input, masks_dir=args.masks,
                     checkpoint=args.checkpoint, progress=log, kvp=args.kvp)
    print("report:", Path(args.out) / "report.html")


if __name__ == "__main__":
    main()
