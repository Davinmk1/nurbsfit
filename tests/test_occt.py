import numpy as np
import pytest

from nurbsfit import occt_bridge as occ
from nurbsfit import sphere, torus
from nurbsfit.shapes import airfoil_loft, bicubic_bump, fitted, rational_patch, saddle, waves

FREEFORM = {
    "saddle": lambda: fitted(saddle),
    "bump": lambda: fitted(bicubic_bump),
    "airfoil": lambda: fitted(airfoil_loft),
    "waves": lambda: fitted(waves),
    "rational": rational_patch,
}


@pytest.mark.parametrize("make", [*FREEFORM.values(), sphere, torus])
def test_conversion_is_lossless(make):
    s = make()
    geom = occ.to_occt(s)
    back = occ.from_occt(geom)
    assert occ.max_deviation(s, geom) < 1e-12
    for name in ("knots_u", "knots_v", "control_points", "weights"):
        np.testing.assert_allclose(getattr(back, name), getattr(s, name), rtol=1e-15, atol=1e-14)


def test_second_derivatives_agree_with_occt():
    from nanocct.gp import gp_Pnt, gp_Vec

    s = rational_patch()
    geom = occ.to_occt(s)
    for u, v in np.random.default_rng(0).random((50, 2)):
        P, du, dv, duu, dvv, duv = gp_Pnt(), *(gp_Vec() for _ in range(5))
        geom.D2(u, v, P, du, dv, duu, dvv, duv)
        D = s.derivatives(u, v, 2)
        ours = np.array([D[1, 0], D[0, 1], D[2, 0], D[0, 2], D[1, 1]])
        ref = np.array([[a.X(), a.Y(), a.Z()] for a in (du, dv, duu, dvv, duv)])
        assert np.abs(ours - ref).max() < 1e-11 * np.abs(ref).max()


def test_periodic_occt_surface_is_clamped():
    geom = occ.to_occt(torus())
    geom.SetUPeriodic()
    geom.SetVPeriodic()
    assert occ.max_deviation(occ.from_occt(geom), geom) < 1e-12


@pytest.mark.parametrize("name", FREEFORM)
@pytest.mark.parametrize("thickness", [1.5, -0.4])
def test_step_round_trip(name, thickness, tmp_path):
    surface = FREEFORM[name]()
    r = occ.step_round_trip(surface, tmp_path / f"{name}.step", thickness)
    assert r.valid_before and r.valid_after and r.is_closed
    assert r.max_deviation < 1e-6
    assert r.max_pole_error < 1e-6
    assert r.volume_after == pytest.approx(r.volume_before, rel=1e-9)


@pytest.mark.parametrize("name", FREEFORM)
@pytest.mark.parametrize("t", [1.5, -0.4, 0.01])
def test_thickened_volume_matches_tube_formula(name, t):
    surface = FREEFORM[name]()
    # V = |t A - t^2 int H + t^3/3 int K| holds for any normal offset short of the focal set.
    H = surface.integrate(lambda u, v: surface.curvatures(u, v).H)
    K = surface.integrate(lambda u, v: surface.curvatures(u, v).K)
    tube = abs(t * surface.integrate() - t**2 * H + t**3 / 3 * K)
    X, F = occ.thicken(surface, t).tessellate(0.002, 0.05)
    X, F = np.array([tuple(p) for p in X]), np.array(F)
    volume = np.einsum("ij,ij", X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])) / 6
    # Chordal error of the mesh: 2 um on both faces plus the side walls.
    assert volume == pytest.approx(tube, rel=2e-3, abs=2 * 0.002 * surface.integrate())


def test_impossible_thickness_is_rejected():
    with pytest.raises(ValueError, match="non-zero"):
        occ.thicken(rational_patch(), 0.0)
    with pytest.raises(ValueError, match="centre of curvature"):
        occ.thicken(fitted(waves), 20.0)
    # The wing's nose radius is below 1 mm. BRepCheck accepts this self-intersecting offset.
    with pytest.raises(ValueError, match="centre of curvature"):
        occ.thicken(fitted(airfoil_loft), -1.0)
    with pytest.raises(ValueError, match="closed"):
        occ.thicken(torus(), 0.1)
