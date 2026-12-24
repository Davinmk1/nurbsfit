"""Tensor-product rational B-spline surfaces and their differential geometry."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import _homogeneous as hom
from .basis import (
    Array,
    collocation_matrix,
    ders_basis_funs,
    find_span,
    gauss_legendre_spans,
    validate_knots,
)
from .curve import NURBSCurve, circular_arc, full_circle


class FundamentalForms(NamedTuple):
    E: Array
    F: Array
    G: Array
    L: Array
    M: Array
    N: Array


class Curvatures(NamedTuple):
    """Gaussian, mean and principal curvatures, with ``k1 >= k2``."""

    K: Array
    H: Array
    k1: Array
    k2: Array


class SurfaceProjection(NamedTuple):
    u: Array
    v: Array
    footpoints: Array
    distances: Array


def _dot(a: Array, b: Array) -> Array:
    return np.einsum("...i,...i->...", a, b)


class NURBSSurface:
    """Surface ``S(u, v)`` with control net ``(nu, nv, 3)`` and clamped knots in both directions."""

    def __init__(
        self,
        degree_u: int,
        degree_v: int,
        knots_u: ArrayLike,
        knots_v: ArrayLike,
        control_points: ArrayLike,
        weights: ArrayLike | None = None,
    ):
        P = np.array(control_points, dtype=float)
        if P.ndim != 3 or P.shape[2] != 3:
            raise ValueError("control_points must have shape (nu, nv, 3)")
        w = np.ones(P.shape[:2]) if weights is None else np.array(weights, dtype=float)
        if w.shape != P.shape[:2] or not np.all(w > 0):
            raise ValueError("weights must be positive with shape (nu, nv)")
        self.degree_u, self.degree_v = int(degree_u), int(degree_v)
        self.knots_u = validate_knots(self.degree_u, knots_u, P.shape[0])
        self.knots_v = validate_knots(self.degree_v, knots_v, P.shape[1])
        self.control_points = P
        self.weights = w
        self._Pw = hom.to_homogeneous(P, w)

    @property
    def domain(self) -> tuple[tuple[float, float], tuple[float, float]]:
        U, V = self.knots_u, self.knots_v
        return (float(U[0]), float(U[-1])), (float(V[0]), float(V[-1]))

    @property
    def is_rational(self) -> bool:
        return bool(np.ptp(self.weights) > 1e-14 * self.weights.max())

    def _closed(self, axis: int) -> bool:
        Pw = np.moveaxis(self._Pw, axis, 0)
        scale = np.ptp(self.control_points.reshape(-1, 3), axis=0).max()
        return bool(np.abs(Pw[0] - Pw[-1]).max() <= 1e-12 * scale)

    @property
    def is_closed_u(self) -> bool:
        return self._closed(0)

    @property
    def is_closed_v(self) -> bool:
        return self._closed(1)

    # -- evaluation ---------------------------------------------------------------------------

    def derivatives(self, u: ArrayLike, v: ArrayLike, order: int = 2) -> Array:
        """Partial derivatives at broadcast ``(u, v)``; ``out[k, l] = d^(k+l)S / du^k dv^l``.

        The result has shape (order+1, order+1, *shape, 3); entries with ``k + l > order`` are 0.
        """
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        shape, u, v = u.shape, u.ravel(), v.ravel()
        p, q = self.degree_u, self.degree_v
        su, sv = find_span(p, self.knots_u, u), find_span(q, self.knots_v, v)
        Nu = ders_basis_funs(p, self.knots_u, u, order, su)
        Nv = ders_basis_funs(q, self.knots_v, v, order, sv)
        rows = su[:, None, None] - p + np.arange(p + 1)[:, None]
        cols = sv[:, None, None] - q + np.arange(q + 1)
        half = np.einsum("mki,mijd->mkjd", Nu, self._Pw[rows, cols])
        S = hom.surface_quotient(np.einsum("mlj,mkjd->klmd", Nv, half))
        return S.reshape(order + 1, order + 1, *shape, 3)

    def evaluate(self, u: ArrayLike, v: ArrayLike) -> Array:
        return self.derivatives(u, v, 0)[0, 0]

    __call__ = evaluate

    def evaluate_grid(self, u: ArrayLike, v: ArrayLike) -> Array:
        """Points on the tensor grid ``u x v``, shape (len(u), len(v), 3)."""
        Bu = collocation_matrix(self.degree_u, self.knots_u, u).toarray()
        Bv = collocation_matrix(self.degree_v, self.knots_v, v).toarray()
        Sw = np.einsum("ai,ijd,bj->abd", Bu, self._Pw, Bv, optimize=True)
        return Sw[..., :3] / Sw[..., 3:]

    # -- differential geometry ----------------------------------------------------------------

    def _normal(self, D: Array, u: ArrayLike, v: ArrayLike) -> Array:
        Su, Sv, Suv = D[1, 0], D[0, 1], D[1, 1]
        n = np.cross(Su, Sv)
        scale = np.ptp(self.control_points.reshape(-1, 3), axis=0).max()
        (u0, u1), (v0, v1) = self.domain
        flat_u = np.linalg.norm(Su, axis=-1) * (u1 - u0) <= 1e-10 * scale
        flat_v = np.linalg.norm(Sv, axis=-1) * (v1 - v0) <= 1e-10 * scale
        if np.any(flat_u | flat_v):
            # On a collapsed edge S_u = 0 and S_u(v0 + h) = h S_uv + O(h^2), so the limit of the
            # normal from inside the domain is S_uv x S_v (sign flipped at the far edge).
            side_v = np.where(np.asarray(v) > 0.5 * (v0 + v1), -1.0, 1.0)[..., None]
            side_u = np.where(np.asarray(u) > 0.5 * (u0 + u1), -1.0, 1.0)[..., None]
            n = np.where(flat_u[..., None], side_v * np.cross(Suv, Sv), n)
            n = np.where((flat_v & ~flat_u)[..., None], side_u * np.cross(Su, Suv), n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def normal(self, u: ArrayLike, v: ArrayLike) -> Array:
        """Unit normal along ``S_u x S_v``, including the limit on edges collapsed to a pole."""
        return self._normal(self.derivatives(u, v, 2), u, v)

    def fundamental_forms(self, u: ArrayLike, v: ArrayLike) -> FundamentalForms:
        """Coefficients of the first (E, F, G) and second (L, M, N) fundamental forms."""
        D = self.derivatives(u, v, 2)
        n = self._normal(D, u, v)
        Su, Sv = D[1, 0], D[0, 1]
        return FundamentalForms(
            _dot(Su, Su), _dot(Su, Sv), _dot(Sv, Sv),
            _dot(D[2, 0], n), _dot(D[1, 1], n), _dot(D[0, 2], n),
        )  # fmt: skip

    def curvatures(self, u: ArrayLike, v: ArrayLike) -> Curvatures:
        """Gaussian, mean and principal curvatures (NaN where the parameterisation is singular).

        Signs follow the normal ``S_u x S_v``: a sphere with outward normal has ``H = -1/R``.
        The principal curvatures are eigenvalues of the shape operator in an orthonormal tangent
        frame; this avoids the cancellation in ``sqrt(H^2 - K)`` near umbilic points.
        """
        E, F, G, L, M, N = self.fundamental_forms(u, v)
        with np.errstate(invalid="ignore", divide="ignore"):
            det = E * G - F * F
            det = np.where(det > 1e-20 * (E + G) ** 2, det, np.nan)
            K = (L * N - M * M) / det
            H = (E * N - 2 * F * M + G * L) / (2 * det)
            t = F / E
            h2 = det / E
            a = L / E
            b = (M - t * L) / np.sqrt(det)
            c = (N - 2 * t * M + t * t * L) / h2
            radius = np.hypot(0.5 * (a - c), b)
        return Curvatures(K, H, H + radius, H - radius)

    def integrate(self, func=None, n_gauss: int = 12) -> float:
        """Integral of ``func(u, v)`` over the surface area (area itself by default)."""
        u, wu = gauss_legendre_spans(self.knots_u, n_gauss)
        v, wv = gauss_legendre_spans(self.knots_v, n_gauss)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        D = self.derivatives(uu, vv, 1)
        dA = np.linalg.norm(np.cross(D[1, 0], D[0, 1]), axis=-1)
        values = 1.0 if func is None else func(uu, vv)
        return float(np.einsum("i,j,ij->", wu, wv, dA * values))

    # -- exact refinement ---------------------------------------------------------------------

    def _refined(self, axis: int, operation, *args) -> NURBSSurface:
        p, U = (self.degree_u, self.knots_u) if axis == 0 else (self.degree_v, self.knots_v)
        *head, U, Pw = operation(p, U, np.moveaxis(self._Pw, axis, 0), *args)
        p = head[0] if head else p
        P, w = hom.from_homogeneous(np.moveaxis(Pw, 0, axis))
        if axis == 0:
            return NURBSSurface(p, self.degree_v, U, self.knots_v, P, w)
        return NURBSSurface(self.degree_u, p, self.knots_u, U, P, w)

    def insert_knot_u(self, u: float, times: int = 1) -> NURBSSurface:
        """Same surface with ``u`` inserted ``times`` times into ``knots_u``."""
        return self._refined(0, hom.insert_knot, u, times)

    def insert_knot_v(self, v: float, times: int = 1) -> NURBSSurface:
        """Same surface with ``v`` inserted ``times`` times into ``knots_v``."""
        return self._refined(1, hom.insert_knot, v, times)

    def elevate_degree_u(self) -> NURBSSurface:
        return self._refined(0, hom.elevate_degree)

    def elevate_degree_v(self) -> NURBSSurface:
        return self._refined(1, hom.elevate_degree)

    # -- closest points -----------------------------------------------------------------------

    def project_points(
        self,
        pts: ArrayLike,
        uv0: ArrayLike | None = None,
        *,
        n_seeds: int = 3,
        max_iter: int = 60,
        tol: float = 1e-13,
    ) -> SurfaceProjection:
        """Closest points on the surface for an (m, 3) array.

        Without ``uv0`` the solver starts from the ``n_seeds`` best local minima of a sampled
        grid and keeps the best result. With ``uv0`` of shape (m, 2) it refines those parameters
        only, and never increases a distance beyond round-off.
        """
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
            raise ValueError("pts must be a finite (m, 3) array")
        if uv0 is None:
            owner, uv = self._seed(pts, n_seeds)
        else:
            owner, uv = np.arange(len(pts)), np.array(uv0, dtype=float).reshape(-1, 2)
            if len(uv) != len(pts):
                raise ValueError("uv0 must have one row per point")
        uv, dist = self._levenberg_marquardt(pts[owner], uv, max_iter, tol)
        order = np.lexsort((dist, owner))
        uv = uv[order[np.unique(owner[order], return_index=True)[1]]]
        foot = self.evaluate(uv[:, 0], uv[:, 1])
        return SurfaceProjection(uv[:, 0], uv[:, 1], foot, np.linalg.norm(foot - pts, axis=1))

    def _seed(self, pts: Array, n_seeds: int) -> tuple[Array, Array]:
        def samples(degree: int, knots: Array, axis: int) -> Array:
            breaks = np.unique(knots)
            n = max(2 * degree, int(np.ceil(24 / (len(breaks) - 1))))
            s = np.arange(n) / n
            t = np.append((breaks[:-1, None] + np.diff(breaks)[:, None] * s).ravel(), breaks[-1])
            # All samples on a collapsed edge coincide, so they cannot tell which meridian the
            # footpoint is on. Sampling just inside the edge keeps that information.
            edges = np.moveaxis(self.control_points, axis, 0)[[0, -1]]
            size = np.ptp(self.control_points.reshape(-1, 3), axis=0).max()
            first, last = np.ptp(edges, axis=1).max(axis=1) <= 1e-12 * size
            t[0] += 0.01 * first * (t[1] - t[0])
            t[-1] -= 0.01 * last * (t[-1] - t[-2])
            return t

        gu = samples(self.degree_u, self.knots_u, 0)
        gv = samples(self.degree_v, self.knots_v, 1)
        grid = self.evaluate_grid(gu, gv)
        chunk = max(1, 4_000_000 // (len(gu) * len(gv)))
        owners, seeds = [], []
        for start in range(0, len(pts), chunk):
            block = pts[start : start + chunk]
            d2 = np.zeros((len(block), len(gu), len(gv)))
            for k in range(3):
                d2 += (block[:, k, None, None] - grid[None, :, :, k]) ** 2
            pad = np.pad(d2, ((0, 0), (1, 1), (1, 1)), constant_values=np.inf)
            is_min = np.ones(d2.shape, bool)
            for i, j in ((0, 1), (2, 1), (1, 0), (1, 2)):
                is_min &= d2 <= pad[:, i : i + len(gu), j : j + len(gv)]
            flat = np.where(is_min, d2, np.inf).reshape(len(block), -1)
            k = min(n_seeds, flat.shape[1])
            idx = np.argpartition(flat, k - 1, axis=1)[:, :k]
            row = np.repeat(np.arange(len(block)), k)
            keep = np.isfinite(flat[row, idx.ravel()])
            iu, iv = np.unravel_index(idx.ravel()[keep], (len(gu), len(gv)))
            owners.append(start + row[keep])
            seeds.append(np.stack([gu[iu], gv[iv]], axis=1))
        return np.concatenate(owners), np.concatenate(seeds)

    def _levenberg_marquardt(
        self, pts: Array, uv: Array, max_iter: int, tol: float
    ) -> tuple[Array, Array]:
        """Vectorised box-constrained LM on ``|S(u, v) - p|^2 / 2``.

        The Gauss-Newton matrix ``J^T J`` is completed with the ``r . S_xy`` terms whenever the
        full Hessian is positive semi-definite. Plain Gauss-Newton converges only linearly for
        points off the surface, and arbitrarily slowly near a centre of curvature.
        """
        lo, hi = np.array(self.domain).T
        size = hi - lo
        closed = np.array([self.is_closed_u, self.is_closed_v])

        def confine(x: Array) -> Array:
            return np.where(closed, lo + (x - lo) % size, np.clip(x, lo, hi))

        uv = confine(uv)
        D = self.derivatives(uv[:, 0], uv[:, 1], 2)
        cost = np.sum((D[0, 0] - pts) ** 2, axis=1)
        mu = np.full(len(pts), 1e-6)
        slack = (4e-16 * max(np.abs(self.control_points).max(), np.abs(pts).max())) ** 2
        active = np.arange(len(pts))
        for _ in range(max_iter):
            if not len(active):
                break
            d = D[:, :, active]
            r = d[0, 0] - pts[active]
            J = np.stack([d[1, 0], d[0, 1]], axis=1)
            g = np.einsum("mij,mj->mi", J, r)
            A = np.einsum("mij,mkj->mik", J, J)
            curv = np.stack([_dot(r, d[2, 0]), _dot(r, d[1, 1]), _dot(r, d[0, 2])], axis=1)
            full = A + curv[:, [0, 1, 1, 2]].reshape(-1, 2, 2)

            # Parameters on a boundary whose gradient points outwards are held fixed.
            x = uv[active]
            held = ~closed & (((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0)))
            g = np.where(held, 0.0, g)
            diag = np.einsum("mii->mi", A)
            floor = 1e-12 * diag.max(axis=1, keepdims=True) + 1e-300
            for mat in (A, full):
                mat[:, 0, 1] = mat[:, 1, 0] = np.where(held.any(axis=1), 0.0, mat[:, 0, 1])
            # Trace and determinant of the Hessian scaled by the Gauss-Newton diagonal decide
            # whether it is positive semi-definite up to round-off.
            scaled = np.einsum("mii->mi", full) / (diag + floor)
            trace = scaled.sum(axis=1)
            det = scaled.prod(axis=1) - full[:, 0, 1] ** 2 / (diag + floor).prod(axis=1)
            newton = (trace > 1e-10) & (det >= -1e-14 * trace)
            h = np.where(newton[:, None, None], full, A)
            h[:, [0, 1], [0, 1]] += mu[active, None] * diag + floor
            det = h[:, 0, 0] * h[:, 1, 1] - h[:, 0, 1] ** 2
            step = -np.stack(
                [
                    (h[:, 1, 1] * g[:, 0] - h[:, 0, 1] * g[:, 1]) / det,
                    (h[:, 0, 0] * g[:, 1] - h[:, 0, 1] * g[:, 0]) / det,
                ],
                axis=1,
            )
            trial = confine(x + np.clip(step, -0.25 * size, 0.25 * size))
            T = self.derivatives(trial[:, 0], trial[:, 1], 2)
            new = np.sum((T[0, 0] - pts[active]) ** 2, axis=1)
            ok = new <= cost[active] * (1 + 1e-15) + slack
            won = active[ok]
            uv[won], cost[won] = trial[ok], new[ok]
            D[:, :, won] = T[:, :, ok]
            mu[active] = np.where(ok, np.maximum(mu[active] * 0.1, 1e-9), mu[active] * 10 + 1e-6)
            small = np.all(np.abs(step) <= tol * size, axis=1)
            active = active[~(small | (mu[active] > 1e12))]
        return uv, np.sqrt(cost)


def surface_of_revolution(profile: NURBSCurve, sweep: float = 2.0 * np.pi) -> NURBSSurface:
    """Revolve a profile in the xz-plane (x >= 0) about the z-axis (A8.1).

    ``u`` is the rotation direction and ``v`` follows the profile.
    """
    P = profile.control_points
    if P.shape[1] != 3 or np.any(P[:, 1] != 0) or np.any(P[:, 0] < 0):
        raise ValueError("profile must lie in the xz-plane with x >= 0")
    unit = circular_arc(1.0, 0.0, sweep)
    c = unit.control_points
    net = np.empty((len(c), len(P), 3))
    net[..., :2] = c[:, None, :2] * P[None, :, :1]
    net[..., 2] = P[:, 2]
    weights = unit.weights[:, None] * profile.weights[None, :]
    return NURBSSurface(2, profile.degree, unit.knots, profile.knots, net, weights)


def sphere(radius: float = 1.0) -> NURBSSurface:
    """Exact sphere with outward normals; the edges ``v = 0`` and ``v = 1`` are the poles."""
    arc = circular_arc(radius, -np.pi / 2, np.pi / 2, y_axis=(0.0, 0.0, 1.0))
    P = arc.control_points
    P[[0, -1], 0] = 0.0
    P[[1, -2], 2] = [-radius, radius]
    return surface_of_revolution(NURBSCurve(2, arc.knots, P, arc.weights))


def torus(major: float = 2.0, minor: float = 0.5) -> NURBSSurface:
    """Exact ring torus with outward normals."""
    if not major > minor > 0:
        raise ValueError("need major > minor > 0")
    return surface_of_revolution(full_circle(minor, (major, 0.0, 0.0), y_axis=(0.0, 0.0, 1.0)))
