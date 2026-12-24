import numpy as np
import pytest

from nurbsfit import NURBSCurve, circular_arc, full_circle

T = np.linspace(0, 1, 1001)


@pytest.fixture
def rational():
    rng = np.random.default_rng(4)
    knots = [0, 0, 0, 0, 0.15, 0.4, 0.4, 0.75, 1, 1, 1, 1]
    return NURBSCurve(3, knots, rng.normal(size=(8, 3)), rng.uniform(0.4, 2.5, 8))


@pytest.mark.parametrize("radius", [0.01, 1.0, 250.0])
def test_circle_is_exact(radius):
    c = full_circle(radius, center=(3 * radius, -radius, 0))
    r = np.linalg.norm(c(T) - [3 * radius, -radius, 0], axis=1)
    assert np.abs(r / radius - 1).max() < 1e-13
    assert np.abs(c.curvature(T) * radius - 1).max() < 1e-11
    assert c.is_closed


@pytest.mark.parametrize("start,end", [(0, 0.3), (0.2, np.pi / 2 + 0.2), (-1, 2.5), (1, 6.9)])
def test_arc_is_exact(start, end):
    c = circular_arc(1.0, start, end)
    P = c(T)
    assert np.abs(np.hypot(P[:, 0], P[:, 1]) - 1).max() < 1e-13
    np.testing.assert_allclose(P[0], [np.cos(start), np.sin(start), 0], atol=1e-15)
    np.testing.assert_allclose(P[-1], [np.cos(end), np.sin(end), 0], atol=1e-15)


def test_derivatives_match_central_differences(rational):
    u, h = np.array([0.05, 0.2, 0.33, 0.6, 0.9]), 1e-5
    D = rational.derivatives(u, 2)
    lo, hi = rational.derivatives(u - h, 1), rational.derivatives(u + h, 1)
    for k in (1, 2):
        fd = (hi[k - 1] - lo[k - 1]) / (2 * h)
        assert np.abs(D[k] - fd).max() < 1e-7 * np.abs(D[k]).max()


def test_scalar_and_array_shapes(rational):
    assert rational(0.3).shape == (3,)
    assert rational.derivatives(np.zeros((2, 5)), 3).shape == (4, 2, 5, 3)


def test_knot_insertion_preserves_geometry(rational):
    refined = rational.insert_knot(0.4).insert_knot(0.6, 3).insert_knot(0.01)
    assert len(refined.control_points) == len(rational.control_points) + 5
    assert np.abs(refined(T) - rational(T)).max() < 1e-12
    # At full multiplicity the curve interpolates a control point.
    assert np.abs(refined.control_points - rational(0.6)).sum(axis=1).min() < 1e-12


def test_knot_insertion_rejects_invalid_requests(rational):
    with pytest.raises(ValueError, match="multiplicity"):
        rational.insert_knot(0.4, 2)
    for u in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            rational.insert_knot(u)


def test_degree_elevation_preserves_geometry(rational):
    for curve in (rational, full_circle(), circular_arc(2.0, 0.1, 1.0)):
        raised = curve.elevate_degree(3)
        assert raised.degree == curve.degree + 3
        assert np.abs(raised(T) - curve(T)).max() < 1e-12
        assert np.array_equal(np.unique(raised.knots), np.unique(curve.knots))


def test_projection_onto_circle_matches_closed_form():
    c = full_circle(2.0)
    rng = np.random.default_rng(0)
    for p in rng.normal(scale=3, size=(60, 3)):
        hit = c.project_point(p)
        expected = np.hypot(np.hypot(*p[:2]) - 2, p[2])
        assert abs(hit.distance - expected) < 1e-12


def test_projection_beats_dense_sampling_and_is_stationary(rational):
    dense = np.linspace(0, 1, 200_001)
    P = rational(dense)
    for p in np.random.default_rng(1).normal(scale=1.5, size=(40, 3)):
        hit = rational.project_point(p)
        assert hit.distance <= np.linalg.norm(P - p, axis=1).min() + 1e-12
        C, d1 = rational.derivatives(hit.u, 1)
        if 0 < hit.u < 1 and abs(hit.u - 0.4) > 1e-6:  # the curve is only C1 at u = 0.4
            assert abs(d1 @ (C - p)) < 1e-9 * np.linalg.norm(d1) * hit.distance


def test_constructor_validation():
    with pytest.raises(ValueError, match="weights"):
        NURBSCurve(1, [0, 0, 1, 1], [[0, 0], [1, 0]], [1, 0])
    with pytest.raises(ValueError):
        circular_arc(1.0, 0.0, 7.0)
