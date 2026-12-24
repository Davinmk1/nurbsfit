"""Tessellated JSON export for a Three.js mesh viewer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .basis import Array
from .surface import NURBSSurface


def tessellate(surface: NURBSSurface, nu: int = 60, nv: int = 60) -> tuple[Array, Array, Array]:
    """Vertices, triangles and ``(u, v)`` of a regular ``nu x nv`` vertex grid.

    Triangles are wound along ``S_u x S_v``.
    """
    if nu < 2 or nv < 2:
        raise ValueError("need at least a 2 x 2 grid")
    (u0, u1), (v0, v1) = surface.domain
    u, v = np.linspace(u0, u1, nu), np.linspace(v0, v1, nv)
    vertices = surface.evaluate_grid(u, v).reshape(-1, 3)
    uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (i * nv + j).ravel()
    b, c, d = a + nv, a + nv + 1, a + 1
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    return vertices, faces, uv


def control_net_edges(surface: NURBSSurface) -> Array:
    """Index pairs of neighbouring control points, with ``v`` varying fastest."""
    ids = np.arange(surface.weights.size).reshape(surface.weights.shape)
    along_u = np.stack([ids[:-1].ravel(), ids[1:].ravel()], axis=1)
    along_v = np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()], axis=1)
    return np.concatenate([along_u, along_v])


def _compact(values: ArrayLike, n: int) -> list[float]:
    values = np.asarray(values, dtype=float)
    if values.shape != (n,):
        raise ValueError("scalar needs one value per vertex")
    if not np.all(np.isfinite(values)):
        raise ValueError("scalar is not finite everywhere (collapsed edge?)")
    return [float(f"{x:.6g}") for x in values]


def surface_payload(
    surface: NURBSSurface,
    scalar: str | ArrayLike = "gaussian",
    scalar_name: str | None = None,
    meta: dict | None = None,
    nu: int = 60,
    nv: int = 60,
    fields: dict[str, ArrayLike] | None = None,
) -> dict:
    """JSON-ready dictionary with ``vertices``, ``faces``, ``scalar``, ``control_net``, ``meta``.

    ``scalar`` is ``"gaussian"``, ``"mean"`` or one value per vertex in :func:`tessellate`
    order, for example a fitting residual. ``fields`` adds further named per-vertex arrays.
    """
    vertices, faces, uv = tessellate(surface, nu, nv)
    if isinstance(scalar, str):
        names = {
            "gaussian": ("K", "Gaussian curvature (1/mm^2)"),
            "mean": ("H", "Mean curvature (1/mm)"),
        }
        if scalar not in names:
            raise ValueError(f"unknown scalar {scalar!r}")
        attribute, default_name = names[scalar]
        values = getattr(surface.curvatures(uv[:, 0], uv[:, 1]), attribute)
    else:
        values, default_name = np.asarray(scalar, dtype=float), "Scalar"
    info = {"V": len(vertices), "F": len(faces), "degree": [surface.degree_u, surface.degree_v],
            "control_points": list(surface.weights.shape)}  # fmt: skip
    return {
        "vertices": np.round(vertices, 4).tolist(),
        "faces": faces.tolist(),
        "scalar": _compact(values, len(vertices)),
        "scalar_name": scalar_name or default_name,
        "fields": {k: _compact(v, len(vertices)) for k, v in (fields or {}).items()},
        "control_net": {
            "vertices": np.round(surface.control_points.reshape(-1, 3), 4).tolist(),
            "edges": control_net_edges(surface).tolist(),
        },
        "meta": info | (meta or {}),
    }


def export_json(path: str | Path, surface: NURBSSurface, **kwargs) -> Path:
    """Write :func:`surface_payload` to ``path`` as compact strict JSON."""
    path = Path(path)
    text = json.dumps(surface_payload(surface, **kwargs), separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return path
