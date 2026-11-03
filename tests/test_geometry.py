import numpy as np

from hridaymap.measure.frames import rotation_minimising_frames
from hridaymap.measure.stenosis import analyse_profile, cadrads
from hridaymap.tree.splines import fit_spline


def helix(n=400):
    t = np.linspace(0, 4 * np.pi, n)
    p = np.stack([10 * np.cos(t), 10 * np.sin(t), 3 * t], 1)
    tan = np.gradient(p, axis=0)
    return p, tan / np.linalg.norm(tan, axis=1, keepdims=True)


def test_frames_orthonormal():
    p, t = helix()
    r, s = rotation_minimising_frames(p, t)
    assert np.allclose(np.linalg.norm(r, axis=1), 1, atol=1e-6)
    assert np.allclose(np.einsum("ij,ij->i", r, t), 0, atol=1e-6)
    assert np.allclose(np.cross(t, r), s, atol=1e-6)


def test_frames_do_not_twist_on_straight_line():
    p = np.stack([np.zeros(50), np.zeros(50), np.arange(50.0)], 1)
    t = np.tile([0, 0, 1.0], (50, 1))
    r, _ = rotation_minimising_frames(p, t)
    assert np.allclose(r, r[0], atol=1e-9)


def test_frames_minimise_rotation():
    # rotation-minimising: r changes only as much as the tangent forces it to
    p, t = helix()
    r, _ = rotation_minimising_frames(p, t)
    dr = np.linalg.norm(np.diff(r, axis=0), axis=1)
    dt = np.linalg.norm(np.diff(t, axis=0), axis=1)
    assert np.all(dr <= dt * 1.05 + 1e-9)


def test_spline_resample_spacing():
    pts = np.stack([np.arange(0, 30, 0.5), np.sin(np.arange(0, 30, 0.5) / 5), np.zeros(60)], 1)
    noisy = pts + np.random.default_rng(0).normal(0, 0.1, pts.shape)
    sp = fit_spline(noisy, 0.15, step_mm=0.5)
    steps = np.linalg.norm(np.diff(sp["points"], axis=0), axis=1)
    assert np.allclose(steps, 0.5, atol=0.02)
    assert np.allclose(np.linalg.norm(sp["tangents"], axis=1), 1)


def test_profile_finds_known_narrowing():
    s = np.arange(0, 40, 0.5)
    ref = 3.0 - 0.02 * s
    bump = np.where(np.abs(s - 20) < 3, np.cos(np.pi * (s - 20) / 6) ** 2, 0)
    d = ref * (1 - 0.5 * bump)
    an = analyse_profile(s, d)
    assert len(an["lesions"]) == 1
    assert abs(an["lesions"][0]["stenosis_pct"] - 50) < 2
    assert abs(an["lesions"][0]["s_mm"] - 20) <= 0.5


def test_cadrads_bands():
    assert cadrads(0.0)[0] == "0%"
    assert cadrads(0.3)[1] == 2
    assert cadrads(0.55)[0] == "50-69%"
    assert cadrads(0.8)[1] == 4
    assert cadrads(1.0)[1] == 5
