"""Analytic freeform surfaces and samplers used by the tests and benchmarks (units: mm)."""

from __future__ import annotations

import numpy as np

from .basis import Array, uniform_knots
from .fitting import fit_bspline_surface
from .surface import NURBSSurface


def saddle(u, v) -> Array:
    x, y = 40 * u - 20, 40 * v - 20
    return np.stack([x, y, (x**2 - y**2) / 50], axis=-1)


def bicubic_bump(u, v) -> Array:
    """Bicubic polynomial patch; a cubic B-spline reproduces it exactly."""
    x, y = 40 * u - 20, 40 * v - 20
    return np.stack([x, y, 12 * 16 * u * (1 - u) * v * (1 - v) * (0.6 + 0.8 * u)], axis=-1)


def airfoil_loft(u, v) -> Array:
    """Upper side of a tapered, swept and twisted wing with a NACA 4-digit thickness law.

    ``u = sqrt(x / chord)`` removes the square-root singularity at the leading edge.
    """
    chord = 40 - 16 * v
    s = np.asarray(u, dtype=float)
    t = 0.15 * 5 * (0.2969 * s - 0.1260 * s**2 - 0.3516 * s**4 + 0.2843 * s**6 - 0.1015 * s**8)
    x, z, twist = chord * s**2, chord * t, np.deg2rad(-6) * v
    return np.stack(
        [
            x * np.cos(twist) + z * np.sin(twist) + 14 * v,
            60 * v,
            z * np.cos(twist) - x * np.sin(twist),
        ],
        axis=-1,
    )


def waves(u, v) -> Array:
    x, y = 40 * u - 20, 40 * v - 20
    return np.stack([x, y, 3 * np.sin(2 * np.pi * u) * np.cos(1.5 * np.pi * v)], axis=-1)


def rational_patch() -> NURBSSurface:
    """Biquadratic-by-cubic rational surface with strongly varying weights."""
    nu, nv = 6, 7
    x, y = np.meshgrid(np.linspace(0, 50, nu), np.linspace(0, 60, nv), indexing="ij")
    z = 6 * np.sin(x / 14) * np.cos(y / 17)
    w = 1 + 0.6 * np.cos(1.7 * np.arange(nu))[:, None] * np.sin(1.1 * np.arange(nv))[None, :]
    return NURBSSurface(
        2, 3, uniform_knots(2, nu), uniform_knots(3, nv), np.stack([x, y, z], axis=-1), w
    )


def sample(func, m: int, rng: np.random.Generator, noise: float = 0.0) -> tuple[Array, Array]:
    """``m`` uniformly random ``uv`` and the noisy points ``func(u, v)``."""
    uv = rng.random((m, 2))
    X = func(uv[:, 0], uv[:, 1])
    return uv, X + rng.normal(scale=noise, size=X.shape) if noise else X


def outside_hole(uv: Array, area: float = 0.3) -> Array:
    """Mask that removes a centred square covering ``area`` of the parameter domain."""
    return np.max(np.abs(uv - 0.5), axis=1) > 0.5 * np.sqrt(area)


def fitted(func, n: int = 12, m: int = 60) -> NURBSSurface:
    """Bicubic ``n x n`` fit of a dense clean sample of ``func``."""
    t = np.linspace(0, 1, m)
    u, v = (a.ravel() for a in np.meshgrid(t, t, indexing="ij"))
    return fit_bspline_surface(func(u, v), np.column_stack([u, v]), n, n, fairing_weight=1e-9)
