import numpy as np
import pytest

from nurbsfit import NURBSSurface, fit_bspline_surface, fit_with_parameter_correction
from nurbsfit.basis import uniform_knots
from nurbsfit.fitting import design_matrix, thin_plate_matrix
from nurbsfit.shapes import airfoil_loft, bicubic_bump, outside_hole, saddle, sample, waves

G = np.linspace(0, 1, 81)
UU, VV = np.meshgrid(G, G, indexing="ij")
HOLE = ~outside_hole(np.column_stack([UU.ravel(), VV.ravel()]))


def errors(surface, func):
    return np.linalg.norm(surface.evaluate_grid(G, G) - func(UU, VV), axis=-1).ravel()


def test_thin_plate_matrix_matches_direct_quadrature():
    p, q, nu, nv = 3, 2, 7, 6
    ku, kv = uniform_knots(p, nu), uniform_knots(q, nv)
    P = np.random.default_rng(0).normal(size=(nu, nv, 3))
    s = NURBSSurface(p, q, ku, kv, P)
    x, w = np.polynomial.legendre.leggauss(6)
    energy = 0.0
    for a, b in zip(np.unique(ku)[:-1], np.unique(ku)[1:], strict=True):
        for c, d in zip(np.unique(kv)[:-1], np.unique(kv)[1:], strict=True):
            u, v = (a + b + (b - a) * x) / 2, (c + d + (d - c) * x) / 2
            D = s.derivatives(u[:, None], v[None, :], 2)
            f = np.sum(D[2, 0] ** 2 + 2 * D[1, 1] ** 2 + D[0, 2] ** 2, axis=-1)
            energy += (b - a) * (d - c) / 4 * (w @ f @ w)
    flat = P.reshape(-1, 3)
    R = thin_plate_matrix(p, q, ku, kv)
    assert np.sum(flat * (R @ flat)) == pytest.approx(energy, rel=1e-12)


def test_thin_plate_null_space_is_affine():
    ku = kv = uniform_knots(3, 7)
    eigenvalues = np.linalg.eigvalsh(thin_plate_matrix(3, 3, ku, kv).toarray())
    assert np.abs(eigenvalues[:3]).max() < 1e-10 * eigenvalues[-1]
    assert eigenvalues[3] > 1e-8 * eigenvalues[-1]


def test_solution_satisfies_normal_equations():
    uv, X = sample(waves, 800, np.random.default_rng(1), 0.05)
    s = fit_bspline_surface(X, uv, 9, 8, fairing_weight=1e-3)
    B = design_matrix(uv, 3, 3, s.knots_u, s.knots_v)
    R = thin_plate_matrix(3, 3, s.knots_u, s.knots_v)
    P = s.control_points.reshape(-1, 3)
    residual = B.T @ (B @ P - X) + 1e-3 * (R @ P)
    assert np.abs(residual).max() < 1e-9 * np.abs(B.T @ X).max()


@pytest.mark.parametrize("func", [saddle, bicubic_bump])
def test_polynomial_surfaces_are_reproduced(func):
    uv, X = sample(func, 2000, np.random.default_rng(2))
    assert errors(fit_bspline_surface(X, uv, 8, 8, fairing_weight=0), func).max() < 1e-10


def test_airfoil_loft_converges_under_refinement():
    uv, X = sample(airfoil_loft, 6000, np.random.default_rng(2))
    e = [
        errors(fit_bspline_surface(X, uv, n, n, 3, 3, 1e-10), airfoil_loft).max()
        for n in (6, 9, 15)
    ]
    # Halving the knot spacing (3, 6, 12 spans) of a cubic should gain close to 2^4.
    assert e[0] > 8 * e[1] > 64 * e[2]
    assert e[2] < 1e-3


@pytest.mark.parametrize("func", [saddle, bicubic_bump, airfoil_loft, waves])
@pytest.mark.parametrize("n", [10, 14])
def test_fairing_controls_noisy_data_with_missing_patch(func, n):
    uv, X = sample(func, 3000, np.random.default_rng(3), noise=0.05)
    keep = outside_hole(uv, 0.3)
    B = design_matrix(uv[keep], 3, 3, uniform_knots(3, n), uniform_knots(3, n)).toarray()
    # n = 10 still has full rank; n = 14 has basis functions without any data.
    assert (np.linalg.matrix_rank(B) == n * n) == (n == 10)
    plain = errors(fit_bspline_surface(X[keep], uv[keep], n, n, fairing_weight=0), func)
    faired = errors(fit_bspline_surface(X[keep], uv[keep], n, n, fairing_weight=1e-3), func)
    assert faired[HOLE].max() < 0.35
    assert plain[HOLE].max() > 5 * faired[HOLE].max()


@pytest.mark.parametrize("func", [waves, airfoil_loft])
def test_parameter_correction_reduces_objective_and_distance(func):
    rng = np.random.default_rng(4)
    uv, X = sample(func, 2000, rng)
    start = np.clip(uv + rng.normal(scale=0.01, size=uv.shape), 0, 1)
    r = fit_with_parameter_correction(X, start, 12, 12, fairing_weight=1e-4, iterations=5)
    assert len(r.orthogonal_rms) == 6
    assert np.all(np.diff(r.objective) <= 1e-12 * r.objective[0])
    assert r.orthogonal_rms[-1] < 0.35 * r.orthogonal_rms[0]
    assert np.all(np.array(r.orthogonal_rms) <= np.array(r.parametric_rms) + 1e-15)


def test_input_validation():
    uv, X = sample(saddle, 50, np.random.default_rng(0))
    with pytest.raises(ValueError, match="uv"):
        fit_bspline_surface(X, uv[:-1], 5, 5)
    with pytest.raises(ValueError, match="fairing_weight"):
        fit_bspline_surface(X, uv, 5, 5, fairing_weight=-1)
    with pytest.raises(ValueError, match="domain"):
        fit_bspline_surface(X, uv + 1, 5, 5)
