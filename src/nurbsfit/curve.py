"""Rational B-spline curves."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import _homogeneous as hom
from .basis import Array, ders_basis_funs, find_span, validate_knots


class CurveProjection(NamedTuple):
    u: float
    point: Array
    distance: float


class NURBSCurve:
    """Curve ``C(u) = sum N_i(u) w_i P_i / sum N_i(u) w_i`` on a clamped knot vector."""

    def __init__(
        self,
        degree: int,
        knots: ArrayLike,
        control_points: ArrayLike,
        weights: ArrayLike | None = None,
    ):
        P = np.array(control_points, dtype=float)
        if P.ndim != 2:
            raise ValueError("control_points must have shape (n, dim)")
        w = np.ones(len(P)) if weights is None else np.array(weights, dtype=float)
        if w.shape != (len(P),) or not np.all(w > 0):
            raise ValueError("weights must be positive with one entry per control point")
        self.degree = int(degree)
        self.knots = validate_knots(self.degree, knots, len(P))
        self.control_points = P
        self.weights = w
        self._Pw = hom.to_homogeneous(P, w)

    @classmethod
    def _from_homogeneous(cls, degree: int, knots: Array, Pw: Array) -> NURBSCurve:
        return cls(degree, knots, *hom.from_homogeneous(Pw))

    @property
    def domain(self) -> tuple[float, float]:
        return float(self.knots[0]), float(self.knots[-1])

    @property
    def is_closed(self) -> bool:
        a, b = self.control_points[0], self.control_points[-1]
        return bool(np.linalg.norm(a - b) <= 1e-12 * np.ptp(self.control_points, axis=0).max())

    def derivatives(self, u: ArrayLike, order: int = 2) -> Array:
        """``out[k]`` is the k-th derivative at ``u``; shape (order+1, *u.shape, dim)."""
        u = np.asarray(u, dtype=float)
        flat = u.ravel()
        span = find_span(self.degree, self.knots, flat)
        N = ders_basis_funs(self.degree, self.knots, flat, order, span)
        ctrl = self._Pw[span[:, None] - self.degree + np.arange(self.degree + 1)]
        C = hom.curve_quotient(np.einsum("mkj,mjd->kmd", N, ctrl))
        return C.reshape(order + 1, *u.shape, -1)

    def evaluate(self, u: ArrayLike) -> Array:
        return self.derivatives(u, 0)[0]

    __call__ = evaluate

    def curvature(self, u: ArrayLike) -> Array:
        """Unsigned curvature ``|C' x C''| / |C'|^3`` in any dimension."""
        _, d1, d2 = self.derivatives(u, 2)
        s2 = np.sum(d1 * d1, axis=-1)
        normal = d2 - (np.sum(d1 * d2, axis=-1) / s2)[..., None] * d1
        return np.linalg.norm(normal, axis=-1) / s2

    def insert_knot(self, u: float, times: int = 1) -> NURBSCurve:
        """Same curve with ``u`` inserted ``times`` times into the knot vector."""
        U, Pw = hom.insert_knot(self.degree, self.knots, self._Pw, u, times)
        return self._from_homogeneous(self.degree, U, Pw)

    def elevate_degree(self, times: int = 1) -> NURBSCurve:
        """Same curve with the degree raised by ``times``."""
        p, U, Pw = self.degree, self.knots, self._Pw
        for _ in range(times):
            p, U, Pw = hom.elevate_degree(p, U, Pw)
        return self._from_homogeneous(p, U, Pw)

    def project_point(
        self, p: ArrayLike, *, n_seeds: int = 5, max_iter: int = 50, tol: float = 1e-14
    ) -> CurveProjection:
        """Closest point on the curve.

        Newton's method on ``f(u) = |C(u) - p|^2 / 2`` with ``f' = C'.(C - p)`` and
        ``f'' = C'.C' + C''.(C - p)``, started from the best ``n_seeds`` local minima of a dense
        sampling. Where ``f'' <= 0`` the Gauss-Newton term ``C'.C'`` replaces it, and steps are
        halved until ``f`` does not increase beyond round-off.
        """
        p = np.asarray(p, dtype=float)
        breaks = np.unique(self.knots)
        n_sub = 8 * (self.degree + 1)
        s = np.linspace(0.0, 1.0, n_sub, endpoint=False)
        samples = np.append((breaks[:-1, None] + np.diff(breaks)[:, None] * s).ravel(), breaks[-1])
        d = np.linalg.norm(self.evaluate(samples) - p, axis=1)
        padded = np.pad(d, 1, constant_values=np.inf)
        minima = np.flatnonzero((d <= padded[:-2]) & (d <= padded[2:]))
        minima = minima[np.argsort(d[minima], kind="stable")][:n_seeds]
        best = min((self._newton(p, samples[i], max_iter, tol) for i in minima), key=lambda t: t[1])
        u = best[0]
        C = self.evaluate(u)
        return CurveProjection(u, C, float(np.linalg.norm(C - p)))

    def _newton(self, p: Array, u: float, max_iter: int, tol: float) -> tuple[float, float]:
        lo, hi = self.domain
        closed = self.is_closed

        def wrap(t: float) -> float:
            if closed:
                return lo + (t - lo) % (hi - lo)
            return min(max(t, lo), hi)

        u = float(u)
        C, d1, d2 = self.derivatives(u, 2)
        f = 0.5 * np.dot(C - p, C - p)
        # Accept changes of f at round-off level, otherwise u stalls at sqrt(eps) accuracy.
        slack = (4e-16 * max(np.abs(self.control_points).max(), np.abs(p).max())) ** 2
        for _ in range(max_iter):
            grad = np.dot(d1, C - p)
            gn = np.dot(d1, d1)
            hess = gn + np.dot(d2, C - p)
            step = -grad / (hess if hess > 1e-8 * gn else max(gn, 1e-300))
            for _ in range(40):
                trial = wrap(u + step)
                T, t1, t2 = self.derivatives(trial, 2)
                ft = 0.5 * np.dot(T - p, T - p)
                if ft <= f * (1 + 1e-15) + slack:
                    break
                step *= 0.5
            else:
                break
            moved = abs(trial - u)
            u, C, d1, d2, f = trial, T, t1, t2, ft
            if moved <= tol * (hi - lo):
                break
        return u, f


def circular_arc(
    radius: float = 1.0,
    start: float = 0.0,
    end: float = 2.0 * np.pi,
    center: ArrayLike = (0.0, 0.0, 0.0),
    x_axis: ArrayLike = (1.0, 0.0, 0.0),
    y_axis: ArrayLike = (0.0, 1.0, 0.0),
) -> NURBSCurve:
    """Exact quadratic rational arc from angle ``start`` to ``end`` (A7.1).

    One segment is used per started quarter turn, which keeps all weights at or above
    ``cos(pi/4)``. ``x_axis`` and ``y_axis`` must be orthonormal.
    """
    sweep = end - start
    if radius <= 0 or not 0 < sweep <= 2 * np.pi * (1 + 1e-15):
        raise ValueError("need radius > 0 and 0 < end - start <= 2*pi")
    X, Y = np.asarray(x_axis, float), np.asarray(y_axis, float)
    if not np.allclose([X @ X, Y @ Y, X @ Y], [1, 1, 0], rtol=0, atol=1e-12):
        raise ValueError("x_axis and y_axis must be orthonormal")
    n = max(1, int(np.ceil(sweep / (np.pi / 2) - 1e-12)))
    half = 0.5 * sweep / n
    angles = start + half * np.arange(2 * n + 1)
    weights = np.where(np.arange(2 * n + 1) % 2 == 1, np.cos(half), 1.0)
    rho = (radius / weights)[:, None]
    P = np.asarray(center, float) + rho * (
        np.cos(angles)[:, None] * X + np.sin(angles)[:, None] * Y
    )
    if np.isclose(sweep, 2 * np.pi, rtol=1e-14, atol=0):
        P[-1] = P[0]
    knots = np.concatenate([[0.0], np.repeat(np.arange(n + 1) / n, 2), [1.0]])
    return NURBSCurve(2, knots, P, weights)


def full_circle(radius: float = 1.0, center: ArrayLike = (0.0, 0.0, 0.0), **axes) -> NURBSCurve:
    """Exact nine-point rational circle."""
    return circular_arc(radius, 0.0, 2.0 * np.pi, center, **axes)
