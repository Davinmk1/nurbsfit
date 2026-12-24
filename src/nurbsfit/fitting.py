"""Thin-plate-regularised least-squares fitting of B-spline surfaces."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .basis import Array, collocation_matrix, gram_matrix, uniform_knots
from .surface import NURBSSurface


def thin_plate_matrix(
    degree_u: int, degree_v: int, knots_u: Array, knots_v: Array
) -> sparse.csr_array:
    """Matrix ``R`` with ``p^T R p = integral S_uu^2 + 2 S_uv^2 + S_vv^2 du dv``.

    Control points are ordered with ``v`` fastest. The integrand is a tensor product, so the
    integral separates into Kronecker products of 1-D Gram matrices, each integrated exactly.
    """
    U = [gram_matrix(degree_u, knots_u, k) for k in range(3)]
    V = [gram_matrix(degree_v, knots_v, k) for k in range(3)]
    R = sparse.kron(U[2], V[0]) + 2.0 * sparse.kron(U[1], V[1]) + sparse.kron(U[0], V[2])
    return sparse.csr_array(R)


def design_matrix(
    uv: Array, degree_u: int, degree_v: int, knots_u: Array, knots_v: Array
) -> sparse.csr_array:
    """Sparse (m, nu*nv) matrix of tensor-product basis values at scattered ``uv``."""
    Bu = collocation_matrix(degree_u, knots_u, uv[:, 0])
    Bv = collocation_matrix(degree_v, knots_v, uv[:, 1])
    m, p1, q1 = len(uv), degree_u + 1, degree_v + 1
    nv = Bv.shape[1]
    data = Bu.data.reshape(m, p1, 1) * Bv.data.reshape(m, 1, q1)
    cols = Bu.indices.reshape(m, p1, 1) * nv + Bv.indices.reshape(m, 1, q1)
    indptr = np.arange(m + 1) * p1 * q1
    return sparse.csr_array((data.ravel(), cols.ravel(), indptr), shape=(m, Bu.shape[1] * nv))


@dataclass
class FitResult:
    """Fitted surface with its data parameters and per-iteration history.

    Entry ``i`` of each history list describes the surface after ``i`` parameter corrections.
    """

    surface: NURBSSurface
    uv: Array
    parametric_rms: list[float] = field(default_factory=list)
    """RMS of ``|S(u_i, v_i) - X_i|`` at the parameters used for the solve."""
    orthogonal_rms: list[float] = field(default_factory=list)
    """RMS distance from the data to its footpoints on the surface."""
    objective: list[float] = field(default_factory=list)
    """``sum |S(u_i, v_i) - X_i|^2 + fairing_weight * bending energy``."""


class _Problem:
    def __init__(self, points, uv, nu, nv, degree_u, degree_v, fairing_weight):
        self.X = np.asarray(points, dtype=float)
        self.uv = np.array(uv, dtype=float)
        if self.X.ndim != 2 or self.X.shape[1] != 3 or self.uv.shape != (len(self.X), 2):
            raise ValueError("points must be (m, 3) and uv (m, 2)")
        if not (np.all(np.isfinite(self.X)) and np.all(np.isfinite(self.uv))):
            raise ValueError("points and uv must be finite")
        if not fairing_weight >= 0:
            raise ValueError("fairing_weight must be >= 0")
        self.shape = (nu, nv)
        self.degrees = (degree_u, degree_v)
        self.knots = (uniform_knots(degree_u, nu), uniform_knots(degree_v, nv))
        self.weight = float(fairing_weight)
        self.R = thin_plate_matrix(*self.degrees, *self.knots)

    def solve(self, uv: Array) -> tuple[NURBSSurface, float, float]:
        B = design_matrix(uv, *self.degrees, *self.knots)
        # Solving for offsets from the centroid removes a common translation from the round-off.
        centre = self.X.mean(axis=0)
        X = self.X - centre
        if self.weight > 0:
            A = sparse.csc_array(B.T @ B + self.weight * self.R)
            P = np.asarray(spsolve(A, B.T @ X))
            if not np.all(np.isfinite(P)):
                raise np.linalg.LinAlgError("singular system: data do not fix the affine part")
        else:
            # Without fairing, gaps in the data can make B rank deficient; take the minimum norm.
            P = np.linalg.lstsq(B.toarray(), X, rcond=None)[0]
        sq = float(np.sum((B @ P - X) ** 2))
        energy = float(np.sum(P * (self.R @ P)))
        net = (P + centre).reshape(*self.shape, 3)
        surface = NURBSSurface(*self.degrees, *self.knots, net)
        return surface, np.sqrt(sq / len(X)), sq + self.weight * energy


def fit_bspline_surface(
    points: ArrayLike,
    uv: ArrayLike,
    nu: int,
    nv: int,
    degree_u: int = 3,
    degree_v: int = 3,
    fairing_weight: float = 1e-3,
) -> NURBSSurface:
    """Fit a ``nu x nv`` B-spline surface to scattered points at fixed parameters in [0, 1]^2.

    Solves ``(B^T B + fairing_weight * R) P = B^T X`` with ``R`` from :func:`thin_plate_matrix`.
    The bending energy is measured in parameter space and the data term is a plain sum, so a
    given ``fairing_weight`` smooths less as the number of points grows. ``fairing_weight=0``
    gives the minimum-norm unregularised least-squares solution.
    """
    problem = _Problem(points, uv, nu, nv, degree_u, degree_v, fairing_weight)
    return problem.solve(problem.uv)[0]


def fit_with_parameter_correction(
    points: ArrayLike,
    uv: ArrayLike,
    nu: int,
    nv: int,
    degree_u: int = 3,
    degree_v: int = 3,
    fairing_weight: float = 1e-3,
    iterations: int = 5,
    rtol: float = 0.0,
) -> FitResult:
    """Alternate the regularised solve with footpoint projection of the data (Hoschek).

    Each half-step minimises the same objective over one block of unknowns, so
    ``FitResult.objective`` is non-increasing. Stops early once the orthogonal RMS changes by
    less than ``rtol`` relative to the previous iteration.
    """
    if iterations < 0:
        raise ValueError("iterations must be >= 0")
    problem = _Problem(points, uv, nu, nv, degree_u, degree_v, fairing_weight)
    result = FitResult(None, problem.uv)
    current = problem.uv
    for i in range(iterations + 1):
        result.surface, rms, objective = problem.solve(current)
        foot = result.surface.project_points(problem.X, uv0=current)
        current = np.column_stack([foot.u, foot.v])
        result.uv = current
        result.parametric_rms.append(float(rms))
        result.objective.append(objective)
        result.orthogonal_rms.append(float(np.sqrt(np.mean(foot.distances**2))))
        if i and abs(result.orthogonal_rms[-2] - result.orthogonal_rms[-1]) <= (
            rtol * result.orthogonal_rms[-2]
        ):
            break
    return result
