import numpy as np
import pytest

from nurbsfit import sphere, torus
from nurbsfit.shapes import airfoil_loft, fitted, rational_patch

RNG = np.random.default_rng(0)
U, V = RNG.random(3000), RNG.uniform(0.02, 0.98, 3000)


@pytest.mark.parametrize("R", [0.5, 1.0, 3.0])
def test_sphere_curvatures(R):
    s = sphere(R)
    assert np.abs(np.linalg.norm(s(U, V), axis=1) - R).max() < 1e-13 * max(R, 1)
    c = s.curvatures(U, V)
    assert np.abs(c.K - 1 / R**2).max() < 1e-11
    assert np.abs(c.H + 1 / R).max() < 1e-11
    assert np.abs(c.k1 + 1 / R).max() < 1e-11  # umbilic everywhere
    assert np.abs(c.k2 + 1 / R).max() < 1e-11
    assert np.abs(s.normal(U, V) - s(U, V) / R).max() < 1e-12


def test_sphere_poles():
    s = sphere(2.0)
    n = s.normal([0.1, 0.7, 0.1, 0.7], [0, 0, 1, 1])
    np.testing.assert_allclose(n, [[0, 0, -1]] * 2 + [[0, 0, 1]] * 2, atol=1e-14)
    assert np.isnan(s.curvatures(0.3, 0.0).K)


def test_torus_curvatures():
    R, r = 2.0, 0.5
    t = torus(R, r)
    P = t(U, V)
    cos = (np.hypot(P[:, 0], P[:, 1]) - R) / r
    c = t.curvatures(U, V)
    assert np.abs(c.K - cos / (r * (R + r * cos))).max() < 1e-11
    assert np.abs(c.H + (R + 2 * r * cos) / (2 * r * (R + r * cos))).max() < 1e-11
    assert np.abs(c.k2 + 1 / r).max() < 1e-11


def test_gauss_bonnet_and_area():
    s, t = sphere(1.7), torus()
    assert s.integrate() == pytest.approx(4 * np.pi * 1.7**2, rel=1e-12)
    assert t.integrate() == pytest.approx(4 * np.pi**2 * 2 * 0.5, rel=1e-12)
    total = s.integrate(lambda u, v: s.curvatures(u, v).K)
    assert total == pytest.approx(4 * np.pi, rel=1e-11)
    assert abs(t.integrate(lambda u, v: t.curvatures(u, v).K)) < 1e-11


def test_partials_match_central_differences():
    s, h = rational_patch(), 1e-5
    u, v = RNG.uniform(0.01, 0.99, (2, 200))
    far = lambda t, k: np.abs(t[:, None] - np.unique(k)).min(axis=1) > 1e-3  # noqa: E731
    keep = far(u, s.knots_u) & far(v, s.knots_v)
    u, v = u[keep], v[keep]
    D = s.derivatives(u, v, 2)
    du = (s.derivatives(u + h, v, 1) - s.derivatives(u - h, v, 1)) / (2 * h)
    dv = (s.derivatives(u, v + h, 1) - s.derivatives(u, v - h, 1)) / (2 * h)
    pairs = [
        (D[1, 0], du[0, 0]), (D[0, 1], dv[0, 0]), (D[2, 0], du[1, 0]),
        (D[1, 1], dv[1, 0]), (D[1, 1], du[0, 1]), (D[0, 2], dv[0, 1]),
    ]  # fmt: skip
    for exact, fd in pairs:
        assert np.abs(exact - fd).max() < 1e-7 * np.abs(exact).max()


def test_curvatures_are_consistent_and_parameter_invariant():
    s = rational_patch()
    c = s.curvatures(U, V)
    assert np.abs(c.k1 * c.k2 - c.K).max() < 1e-12
    assert np.abs(0.5 * (c.k1 + c.k2) - c.H).max() < 1e-12
    refined = s.insert_knot_u(0.37).elevate_degree_v().curvatures(U, V)
    assert np.abs(refined.K - c.K).max() < 1e-11


@pytest.mark.parametrize("surface", [rational_patch(), sphere(), torus()])
def test_refinement_preserves_geometry(surface):
    refined = surface.insert_knot_u(0.3, 2).insert_knot_v(0.21).insert_knot_v(0.8, 2)
    raised = surface.elevate_degree_u().elevate_degree_v()
    reference = surface(U, V)
    assert np.abs(refined(U, V) - reference).max() < 1e-12
    assert np.abs(raised(U, V) - reference).max() < 1e-12


def test_grid_and_scattered_evaluation_agree():
    s = rational_patch()
    u, v = np.linspace(0, 1, 23), np.linspace(0, 1, 31)
    assert np.abs(s.evaluate_grid(u, v) - s(u[:, None], v[None, :])).max() < 1e-13


def test_projection_matches_closed_form():
    X = np.random.default_rng(3).normal(scale=1.5, size=(3000, 3))
    X = np.vstack([X, [[0, 0, 3], [0, 0, -0.5], [1e-9, 0, 2.5], [1e-5, -1e-5, -2.2]]])
    d = sphere(2.0).project_points(X).distances
    assert np.abs(d - np.abs(np.linalg.norm(X, axis=1) - 2)).max() < 1e-12
    d = torus(2.0, 0.5).project_points(X).distances
    exact = np.abs(np.hypot(np.hypot(X[:, 0], X[:, 1]) - 2, X[:, 2]) - 0.5)
    assert np.abs(d - exact).max() < 1e-12


@pytest.mark.parametrize("surface", [rational_patch(), fitted(airfoil_loft)])
def test_projection_beats_dense_sampling(surface):
    lo, hi = np.array([[-10, -10, -20], [60, 70, 20]])
    X = np.random.default_rng(5).uniform(lo, hi, (200, 3))
    t = np.linspace(0, 1, 401)
    dense = surface.evaluate_grid(t, t).reshape(-1, 3)
    nearest = np.array([np.linalg.norm(dense - x, axis=1).min() for x in X])
    hit = surface.project_points(X)
    assert np.all(hit.distances <= nearest + 1e-12)
    np.testing.assert_allclose(surface(hit.u, hit.v), hit.footpoints, atol=1e-13)


def test_projection_refines_given_parameters():
    s = rational_patch()
    uv = RNG.uniform(0.1, 0.9, (500, 2))
    X = s(uv[:, 0], uv[:, 1]) + 0.3 * s.normal(uv[:, 0], uv[:, 1])
    hit = s.project_points(X, uv0=uv + 0.02)
    assert np.abs(hit.distances - 0.3).max() < 1e-12
