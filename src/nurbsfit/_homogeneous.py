"""Operations on homogeneous control points shared by curves and surfaces.

Each function acts on axis 0 of an ``(n, ...)`` control array, so a surface direction is handled
by moving that direction to the front.
"""

from __future__ import annotations

from math import comb

import numpy as np

from .basis import Array, find_span


def to_homogeneous(points: Array, weights: Array) -> Array:
    return np.concatenate([points * weights[..., None], weights[..., None]], axis=-1)


def from_homogeneous(Pw: Array) -> tuple[Array, Array]:
    return Pw[..., :-1] / Pw[..., -1:], Pw[..., -1].copy()


def _expand(a: Array, ndim: int) -> Array:
    return a.reshape(a.shape + (1,) * (ndim - a.ndim))


def insert_knot(p: int, U: Array, Pw: Array, u: float, times: int) -> tuple[Array, Array]:
    """Boehm insertion of ``u`` applied ``times`` times (A5.1, one level per pass)."""
    if times < 0:
        raise ValueError("times must be >= 0")
    lo, hi = U[p], U[-p - 1]
    nearest = U[np.argmin(np.abs(U - u))]
    if abs(nearest - u) <= 1e-12 * (hi - lo):
        u = float(nearest)
    if not lo < u < hi:
        raise ValueError("inserted knot must lie strictly inside the domain")
    if np.count_nonzero(U == u) + times > p:
        raise ValueError(f"resulting multiplicity of knot {u} would exceed the degree {p}")
    for _ in range(times):
        k = int(find_span(p, U, u))
        i = np.arange(1, len(Pw))
        alpha = np.where(i <= k - p, 1.0, 0.0)
        blend = np.arange(k - p + 1, k - np.count_nonzero(U == u) + 1)
        alpha[blend - 1] = (u - U[blend]) / (U[blend + p] - U[blend])
        a = _expand(alpha, Pw.ndim)
        Pw = np.concatenate([Pw[:1], a * Pw[1:] + (1.0 - a) * Pw[:-1], Pw[-1:]])
        U = np.insert(U, k + 1, u)
    return U, Pw


def _blossom(p: int, U: Array, Pw: Array, span: Array, args: Array) -> Array:
    """Polar form of the polynomial segment on ``span`` at the rows of ``args`` (m, p)."""
    d = Pw[span[:, None] - p + np.arange(p + 1)]
    for r in range(1, p + 1):
        i = span[:, None] - p + np.arange(r, p + 1)
        a = _expand((args[:, r - 1 : r] - U[i]) / (U[i + p - r + 1] - U[i]), d.ndim)
        d = (1.0 - a) * d[:, :-1] + a * d[:, 1:]
    return d[:, 0]


def elevate_degree(p: int, U: Array, Pw: Array) -> tuple[int, Array, Array]:
    """Raise the degree by one through the polar form.

    The degree ``p+1`` blossom is ``F(t_1..t_{p+1}) = mean_j f(t_1.. omit t_j ..t_{p+1})`` and the
    new control points are ``F`` at consecutive new knots. This is the same spline as A5.9
    computes, without decomposing into Bezier segments and removing knots afterwards.
    """
    q = p + 1
    breaks, mult = np.unique(U, return_counts=True)
    V = np.repeat(breaks, mult + 1)
    n_new = len(V) - q - 1
    args = np.lib.stride_tricks.sliding_window_view(V[1:-1], q)[:n_new]
    # Any non-empty span in the support is valid; the central one keeps the affine factors small.
    centre = 0.5 * (V[np.arange(n_new)] + V[np.arange(n_new) + q + 1])
    span = find_span(p, U, centre)
    Q = sum(_blossom(p, U, Pw, span, np.delete(args, j, axis=1)) for j in range(q)) / q
    Q[0], Q[-1] = Pw[0], Pw[-1]
    return q, V, Q


def curve_quotient(Aw: Array) -> Array:
    """Derivatives of ``A/w`` from homogeneous derivatives of shape (k+1, ..., d+1) (A4.2)."""
    A, w = Aw[..., :-1], Aw[..., -1:]
    C = np.zeros_like(A)
    for k in range(len(A)):
        v = A[k].copy()
        for i in range(1, k + 1):
            v -= comb(k, i) * w[i] * C[k - i]
        C[k] = v / w[0]
    return C


def surface_quotient(Aw: Array) -> Array:
    """Partial derivatives of ``A/w`` for ``k + l <= order`` (A4.4); other entries stay zero."""
    A, w = Aw[..., :-1], Aw[..., -1:]
    order = len(A) - 1
    S = np.zeros_like(A)
    for k in range(order + 1):
        for m in range(order - k + 1):
            v = A[k, m].copy()
            for i in range(k + 1):
                for j in range(m + 1):
                    if i or j:
                        v -= comb(k, i) * comb(m, j) * w[i, j] * S[k - i, m - j]
            S[k, m] = v / w[0, 0]
    return S
