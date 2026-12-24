import numpy as np
import pytest
from scipy.interpolate import BSpline

from nurbsfit.basis import (
    basis_funs,
    centripetal_parameters,
    chord_length_parameters,
    collocation_matrix,
    ders_basis_funs,
    find_span,
    gram_matrix,
    greville_abscissae,
    grid_parameters,
    uniform_knots,
    validate_knots,
)


def graded_knots(p):
    """Non-uniform clamped knots with one repeated interior knot."""
    inner = [0.07, 0.2, 0.55, 0.8] + ([0.55] if p > 1 else [])
    return np.concatenate([np.zeros(p + 1), np.sort(inner), np.ones(p + 1)])


@pytest.mark.parametrize("p", [1, 2, 3, 4, 5])
def test_partition_of_unity_and_positivity(p):
    N = basis_funs(p, graded_knots(p), np.linspace(0, 1, 2001))
    assert np.abs(N.sum(axis=1) - 1).max() < 1e-14
    assert N.min() >= 0


@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_derivatives_sum_to_zero_and_vanish_above_degree(p):
    D = ders_basis_funs(p, graded_knots(p), np.linspace(0, 1, 301), p + 2)
    scale = np.abs(D).max(axis=(0, 2))
    for k in range(1, p + 1):
        assert np.abs(D[:, k].sum(axis=1)).max() < 1e-13 * scale[k]
    assert np.all(D[:, p + 1 :] == 0)


@pytest.mark.parametrize("p", [2, 3, 4, 5])
def test_derivatives_match_central_differences(p):
    U = graded_knots(p)
    u = np.linspace(0.01, 0.99, 197)
    u = u[np.abs(u[:, None] - np.unique(U)).min(axis=1) > 1e-3]
    h = 1e-5
    D = ders_basis_funs(p, U, u, 3)
    lo, hi = ders_basis_funs(p, U, u - h, 3), ders_basis_funs(p, U, u + h, 3)
    for k in (1, 2):
        fd = (hi[:, k - 1] - lo[:, k - 1]) / (2 * h)
        assert np.abs(D[:, k] - fd).max() < 1e-7 * np.abs(D[:, k]).max()


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_matches_scipy_bspline(p):
    U = graded_knots(p)
    u = np.linspace(0, 1, 101)[:-1]
    n = len(U) - p - 1
    for k in range(p + 1):
        ours = collocation_matrix(p, U, u, k).toarray()
        ref = BSpline(U, np.eye(n), p)(u, nu=k)
        assert np.abs(ours - ref).max() < 1e-12 * np.abs(ref).max()


def test_find_span_convention():
    U = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3.0])
    assert find_span(2, U, [0, 0.5, 1, 2, 2.5, 3]).tolist() == [2, 2, 3, 5, 5, 5]
    for bad in (-0.1, 3.1, np.nan):
        with pytest.raises(ValueError):
            find_span(2, U, bad)


def test_knot_validation():
    with pytest.raises(ValueError, match="knots"):
        validate_knots(2, [0, 0, 0, 1, 1], 3)
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_knots(1, [0, 0, 2, 1, 3, 3], 4)
    with pytest.raises(ValueError, match="clamped"):
        validate_knots(2, [0, 1, 2, 3, 4, 5], 3)
    with pytest.raises(ValueError, match="multiplicity"):
        validate_knots(1, [0, 0, 1, 1, 2, 2], 4)


@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_greville_abscissae_reproduce_identity(p):
    U = graded_knots(p)
    u = np.linspace(0, 1, 301)
    g = greville_abscissae(p, U)
    assert np.abs(collocation_matrix(p, U, u) @ g - u).max() < 1e-14


def test_parameterisations():
    Q = np.array([[0, 0], [1, 0], [1, 4], [10, 4.0]])
    np.testing.assert_allclose(chord_length_parameters(Q), [0, 1 / 14, 5 / 14, 1], atol=1e-15)
    np.testing.assert_allclose(centripetal_parameters(Q), [0, 1 / 6, 3 / 6, 1], atol=1e-15)
    with pytest.raises(ValueError):
        chord_length_parameters(np.ones((4, 2)))
    x, y = np.array([0, 1, 4.0]), np.array([0, 3, 4, 5.0])
    s, t = grid_parameters(np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1))
    np.testing.assert_allclose(s, x / 4, atol=1e-15)
    np.testing.assert_allclose(t, y / 5, atol=1e-15)


def test_gram_matrix_is_exact():
    # Energy of f(u) = u^3 on [0, 1]: int f^2 = 1/7, int f'^2 = 9/5, int f''^2 = 12.
    U = uniform_knots(3, 9)
    t = np.linspace(0, 1, 40)
    c = np.linalg.lstsq(collocation_matrix(3, U, t).toarray(), t**3, rcond=None)[0]
    energies = [c @ (gram_matrix(3, U, k) @ c) for k in range(3)]
    np.testing.assert_allclose(energies, [1 / 7, 9 / 5, 12], rtol=1e-12)
