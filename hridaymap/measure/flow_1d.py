"""EXPERIMENTAL simplified 1D pressure-drop estimate along an artery.

Viscous (Poiseuille) loss along the whole artery plus a Young-Tsai expansion loss at
each narrowing, under an assumed hyperaemic flow scaled by proximal size (Murray's law).
No public pressure-wire data exists to validate this: it is labelled experimental
everywhere it appears and must never be read as an FFR measurement.
"""
import numpy as np

MU = 0.0035      # blood viscosity, Pa s
RHO = 1060.0     # blood density, kg/m^3
K_EXP = 1.52     # Young-Tsai expansion coefficient
MMHG = 133.322


def pressure_ratio(s_mm, diam_mm, lesions, pa_mmhg=93.0, q_ref_ml_s=2.5, d_ref_mm=3.5):
    if (not np.isfinite(diam_mm).all() or np.any(np.asarray(diam_mm) <= 0)
            or any(not np.isfinite(les[k]) or les[k] <= 0
                   for les in lesions for k in ("d_min_mm", "d_ref_mm"))):
        return {"ratio": None, "distal": None, "experimental": True,
                "note": "not computed: the lumen or reference is missing"}
    s = np.asarray(s_mm) * 1e-3
    r = np.maximum(np.asarray(diam_mm) * 0.5e-3, 1e-4)
    d0 = float(np.median(diam_mm[: max(5, len(diam_mm) // 10)]))
    q = q_ref_ml_s * 1e-6 * (d0 / d_ref_mm) ** 3
    ds = np.diff(s, prepend=s[0])
    dp = np.cumsum(8 * MU * q * ds / (np.pi * r ** 4))
    for les in lesions:
        a_min = np.pi * (les["d_min_mm"] * 0.5e-3) ** 2
        a_ref = np.pi * (les["d_ref_mm"] * 0.5e-3) ** 2
        loss = K_EXP * RHO / 2 * (q / a_min) ** 2 * (1 - a_min / a_ref) ** 2
        dp[les["end_idx"]:] += loss
    raw = (pa_mmhg * MMHG - dp) / (pa_mmhg * MMHG)
    if raw[-1] < 0:     # a pressure drop above the inlet pressure: the model does not apply
        return {"ratio": None, "distal": None, "experimental": True,
                "note": "not computed: the simplified model breaks down for this artery"}
    ratio = np.clip(raw, 0, 1)
    return {"ratio": ratio, "distal": round(float(ratio[-1]), 3), "experimental": True}
