"""B-spline basis functions, knot vectors and parameterisation.

Algorithm numbers refer to Piegl & Tiller, *The NURBS Book* (2nd ed.). Every routine is
vectorised over the evaluation parameters; the only Python loops run over the degree.
"""

from __future__ import annotations

from math import factorial

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

Array = NDArray[np.float64]


def validate_knots(degree: int, knots: ArrayLike, n_ctrl: int) -> Array:
    """Return ``knots`` as a float array after checking it is a valid clamped knot vector."""
    if degree < 1:
        raise ValueError("degree must be >= 1")
    U = np.array(knots, dtype=float)
    if U.ndim != 1 or len(U) != n_ctrl + degree + 1:
        raise ValueError(
            f"expected {n_ctrl + degree + 1} knots for {n_ctrl} control points of degree "
            f"{degree}, got shape {U.shape}"
        )
    if n_ctrl < degree + 1:
        raise ValueError("need at least degree + 1 control points")
    if not np.all(np.isfinite(U)) or np.any(np.diff(U) < 0):
        raise ValueError("knots must be finite and non-decreasing")
    if U[0] != U[degree] or U[-1] != U[-degree - 1] or U[0] == U[-1]:
        raise ValueError("knot vector must be clamped and span a non-empty interval")
    _, mult = np.unique(U[degree + 1 : -degree - 1], return_counts=True)
    if mult.size and mult.max() > degree:
        raise ValueError("interior knot multiplicity must not exceed the degree")
    return U


def uniform_knots(degree: int, n_ctrl: int) -> Array:
    """Clamped knot vector on [0, 1] with equally spaced interior knots."""
    if n_ctrl < degree + 1:
        raise ValueError("need at least degree + 1 control points")
    inner = np.linspace(0.0, 1.0, n_ctrl - degree + 1)
    return np.concatenate([np.zeros(degree), inner, np.ones(degree)])


def find_span(degree: int, knots: Array, u: ArrayLike) -> NDArray[np.intp]:
    """Index ``i`` with ``knots[i] <= u < knots[i+1]`` (A2.1).

    The right end of the domain belongs to the last non-empty span. Parameters outside the
    domain raise ``ValueError``; round-off of 1e-12 of the domain length is tolerated.
    """
    u = np.asarray(u, dtype=float)
    lo, hi = knots[degree], knots[-degree - 1]
    tol = 1e-12 * (hi - lo)
    if not np.all((u >= lo - tol) & (u <= hi + tol)):
        raise ValueError(f"parameter outside knot domain [{lo}, {hi}]")
    n_ctrl = len(knots) - degree - 1
    return np.clip(np.searchsorted(knots, u, side="right") - 1, degree, n_ctrl - 1)


def _basis_triangle(degree: int, knots: Array, u: Array, span: NDArray[np.intp]) -> Array:
    """Basis values (upper triangle) and knot differences (lower triangle) of A2.3."""
    p = degree
    j = np.arange(p + 1)
    left = u[:, None] - knots[span[:, None] + 1 - j]
    right = knots[span[:, None] + j] - u[:, None]
    ndu = np.zeros((len(u), p + 1, p + 1))
    ndu[:, 0, 0] = 1.0
    for j in range(1, p + 1):
        saved = np.zeros(len(u))
        for r in range(j):
            ndu[:, j, r] = right[:, r + 1] + left[:, j - r]
            temp = ndu[:, r, j - 1] / ndu[:, j, r]
            ndu[:, r, j] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        ndu[:, j, j] = saved
    return ndu


def basis_funs(
    degree: int, knots: Array, u: ArrayLike, span: NDArray[np.intp] | None = None
) -> Array:
    """The ``degree + 1`` non-vanishing basis functions at each ``u`` (A2.2), shape (m, p+1)."""
    u = np.atleast_1d(np.asarray(u, dtype=float))
    span = find_span(degree, knots, u) if span is None else np.atleast_1d(span)
    return _basis_triangle(degree, knots, u, span)[:, :, degree]


def ders_basis_funs(
    degree: int, knots: Array, u: ArrayLike, order: int = 2, span: NDArray[np.intp] | None = None
) -> Array:
    """Basis functions and derivatives up to ``order`` (A2.3), shape (m, order+1, p+1).

    ``out[i, k, j]`` is the k-th derivative of ``N_{span[i]-p+j}`` at ``u[i]``. Derivatives of
    order higher than the degree are identically zero.
    """
    p = degree
    u = np.atleast_1d(np.asarray(u, dtype=float))
    span = find_span(p, knots, u) if span is None else np.atleast_1d(span)
    ndu = _basis_triangle(p, knots, u, span)
    ders = np.zeros((len(u), order + 1, p + 1))
    ders[:, 0] = ndu[:, :, p]
    for r in range(p + 1):
        prev = np.zeros((len(u), p + 1))
        prev[:, 0] = 1.0
        for k in range(1, min(order, p) + 1):
            cur = np.zeros_like(prev)
            d = np.zeros(len(u))
            rk, pk = r - k, p - k
            if r >= k:
                cur[:, 0] = prev[:, 0] / ndu[:, pk + 1, rk]
                d += cur[:, 0] * ndu[:, rk, pk]
            for j in range(max(1, -rk), min(k - 1, p - r) + 1):
                cur[:, j] = (prev[:, j] - prev[:, j - 1]) / ndu[:, pk + 1, rk + j]
                d += cur[:, j] * ndu[:, rk + j, pk]
            if r <= pk:
                cur[:, k] = -prev[:, k - 1] / ndu[:, pk + 1, r]
                d += cur[:, k] * ndu[:, r, pk]
            ders[:, k, r] = d * (factorial(p) // factorial(pk))
            prev = cur
    return ders


def collocation_matrix(degree: int, knots: Array, u: ArrayLike, order: int = 0) -> sparse.csr_array:
    """Sparse (m, n_ctrl) matrix of the ``order``-th derivative of every basis function."""
    u = np.atleast_1d(np.asarray(u, dtype=float))
    span = find_span(degree, knots, u)
    values = ders_basis_funs(degree, knots, u, order, span)[:, order]
    cols = span[:, None] - degree + np.arange(degree + 1)
    indptr = np.arange(len(u) + 1) * (degree + 1)
    shape = (len(u), len(knots) - degree - 1)
    return sparse.csr_array((values.ravel(), cols.ravel(), indptr), shape=shape)


def gauss_legendre_spans(knots: Array, n_gauss: int) -> tuple[Array, Array]:
    """Gauss-Legendre nodes and weights on every non-empty knot span, concatenated."""
    x, w = np.polynomial.legendre.leggauss(n_gauss)
    breaks = np.unique(knots)
    half = 0.5 * np.diff(breaks)
    mid = 0.5 * (breaks[1:] + breaks[:-1])
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


def gram_matrix(degree: int, knots: Array, order: int) -> sparse.csr_array:
    """Exact ``integral N_i^(order) N_j^(order) du``.

    The integrand has degree at most ``2p`` on each span, so ``p + 1`` Gauss points integrate it
    without quadrature error.
    """
    u, w = gauss_legendre_spans(knots, degree + 1)
    B = collocation_matrix(degree, knots, u, order)
    return sparse.csr_array(B.T @ sparse.diags_array(w) @ B)


def greville_abscissae(degree: int, knots: Array) -> Array:
    """Knot averages ``(U[i+1] + ... + U[i+p]) / p``.

    Control points placed at these abscissae reproduce the linear function ``x(u) = u``.
    """
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(knots, float)[1:-1], degree)
    return windows.sum(axis=1) / degree


def parameterize(points: ArrayLike, alpha: float = 1.0) -> Array:
    """Parameters in [0, 1] with increments proportional to ``|Q_k - Q_{k-1}|**alpha``.

    ``alpha=1`` is chord length (eq. 9.5), ``alpha=0.5`` is centripetal (eq. 9.6) and ``alpha=0``
    is uniform.
    """
    Q = np.asarray(points, dtype=float)
    if Q.ndim != 2 or len(Q) < 2:
        raise ValueError("points must have shape (m >= 2, dim)")
    steps = np.linalg.norm(np.diff(Q, axis=0), axis=1) ** alpha
    total = steps.sum()
    if total == 0:
        raise ValueError("all points coincide")
    t = np.concatenate([[0.0], np.cumsum(steps) / total])
    t[-1] = 1.0
    return t


def chord_length_parameters(points: ArrayLike) -> Array:
    """Chord-length parameterisation of an ordered point sequence."""
    return parameterize(points, 1.0)


def centripetal_parameters(points: ArrayLike) -> Array:
    """Centripetal parameterisation of an ordered point sequence."""
    return parameterize(points, 0.5)


def grid_parameters(grid: ArrayLike, alpha: float = 1.0) -> tuple[Array, Array]:
    """Averaged row/column parameters of an ordered (nu, nv, dim) grid (A9.3)."""
    Q = np.asarray(grid, dtype=float)

    def averaged(lines: Array) -> Array:
        usable = [c for c in lines if np.any(c != c[0])]  # skip lines collapsed to a pole
        if not usable:
            raise ValueError("every grid line is degenerate")
        return np.mean([parameterize(c, alpha) for c in usable], axis=0)

    return averaged(np.swapaxes(Q, 0, 1)), averaged(Q)
