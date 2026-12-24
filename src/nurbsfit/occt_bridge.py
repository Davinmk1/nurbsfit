"""Conversion to and from OpenCASCADE ``Geom_BSplineSurface`` and STEP B-Rep solids.

``build123d`` 0.15 gets its OpenCASCADE bindings from the ``nanocct`` package; earlier releases
used ``OCP``. Class and method names are those of OCCT in both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import build123d as bd
import numpy as np
from nanocct.BRep import BRep_Tool
from nanocct.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from nanocct.BRepCheck import BRepCheck_Analyzer
from nanocct.BRepLib import BRepLib
from nanocct.BRepOffset import BRepOffset_MakeOffset, BRepOffset_Mode
from nanocct.Geom import Geom_BSplineSurface
from nanocct.GeomAbs import GeomAbs_JoinType
from nanocct.gp import gp_Pnt
from nanocct.NCollection import NCollection_Array1, NCollection_Array2

from .basis import Array
from .surface import NURBSSurface


def _array1(kind, values):
    out = NCollection_Array1[kind](1, len(values))
    for i, value in enumerate(values, 1):
        out.SetValue(i, kind(value))
    return out


def to_occt(surface: NURBSSurface) -> Geom_BSplineSurface:
    """Exact copy of the surface as an OCCT ``Geom_BSplineSurface``."""
    nu, nv = surface.weights.shape
    poles = NCollection_Array2[gp_Pnt](1, nu, 1, nv)
    weights = NCollection_Array2[float](1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            poles.SetValue(i + 1, j + 1, gp_Pnt(*map(float, surface.control_points[i, j])))
            weights.SetValue(i + 1, j + 1, float(surface.weights[i, j]))
    ku, mu = np.unique(surface.knots_u, return_counts=True)
    kv, mv = np.unique(surface.knots_v, return_counts=True)
    knots = (_array1(float, ku), _array1(float, kv), _array1(int, mu), _array1(int, mv))
    degrees = (surface.degree_u, surface.degree_v)
    if surface.is_rational:
        return Geom_BSplineSurface(poles, weights, *knots, *degrees)
    return Geom_BSplineSurface(poles, *knots, *degrees)


def from_occt(geom: Geom_BSplineSurface) -> NURBSSurface:
    """Exact copy of an OCCT B-spline surface. Periodic or unclamped input is clamped first."""
    clamped = (
        geom.UMultiplicity(1) == geom.UMultiplicity(geom.NbUKnots()) == geom.UDegree() + 1
        and geom.VMultiplicity(1) == geom.VMultiplicity(geom.NbVKnots()) == geom.VDegree() + 1
    )
    if geom.IsUPeriodic() or geom.IsVPeriodic() or not clamped:
        geom = geom.Copy()
        geom.Segment(*geom.Bounds())  # SetUNotPeriodic() alone leaves the knots unclamped
    nu, nv = geom.NbUPoles(), geom.NbVPoles()
    P, w = np.empty((nu, nv, 3)), np.empty((nu, nv))
    for i in range(nu):
        for j in range(nv):
            pole = geom.Pole(i + 1, j + 1)
            P[i, j] = pole.X(), pole.Y(), pole.Z()
            w[i, j] = geom.Weight(i + 1, j + 1)
    ku = np.repeat(
        [geom.UKnot(i) for i in range(1, geom.NbUKnots() + 1)],
        [geom.UMultiplicity(i) for i in range(1, geom.NbUKnots() + 1)],
    )
    kv = np.repeat(
        [geom.VKnot(i) for i in range(1, geom.NbVKnots() + 1)],
        [geom.VMultiplicity(i) for i in range(1, geom.NbVKnots() + 1)],
    )
    return NURBSSurface(geom.UDegree(), geom.VDegree(), ku, kv, P, w)


def evaluate_occt(geom: Geom_BSplineSurface, u: Array, v: Array) -> Array:
    """Points on the tensor grid ``u x v`` computed by OCCT's own evaluator."""
    out = np.empty((len(u), len(v), 3))
    for i, a in enumerate(u):
        for j, b in enumerate(v):
            p = geom.Value(float(a), float(b))
            out[i, j] = p.X(), p.Y(), p.Z()
    return out


def max_deviation(surface: NURBSSurface, geom: Geom_BSplineSurface, samples: int = 41) -> float:
    """Largest distance between NumPy and OCCT evaluations at equal parameters."""
    (u0, u1), (v0, v1) = surface.domain
    u, v = np.linspace(u0, u1, samples), np.linspace(v0, v1, samples)
    gap = surface.evaluate_grid(u, v) - evaluate_occt(geom, u, v)
    return float(np.linalg.norm(gap, axis=-1).max())


def is_valid(shape: bd.Shape) -> bool:
    """Result of ``BRepCheck_Analyzer`` including geometric checks."""
    return bool(BRepCheck_Analyzer(shape.wrapped, True).IsValid())


def to_face(surface: NURBSSurface) -> bd.Face:
    return bd.Face(BRepBuilderAPI_MakeFace(to_occt(surface), 1e-7).Face())


def thicken(surface: NURBSSurface, thickness: float) -> bd.Solid:
    """Closed solid between the surface and its normal offset at signed distance ``thickness``.

    Positive ``thickness`` offsets along ``S_u x S_v``. One face of the solid carries the input
    surface unchanged. The surface must be open in both directions. An offset that reaches a
    centre of curvature folds over itself, which ``BRepCheck_Analyzer`` does not detect, so
    ``1 - thickness * k > 0`` is checked on a sampled grid.
    """
    if thickness == 0:
        raise ValueError("thickness must be non-zero")
    if surface.is_closed_u or surface.is_closed_v:
        raise ValueError("closed surfaces cannot be thickened")
    (u0, u1), (v0, v1) = surface.domain
    c = surface.curvatures(np.linspace(u0, u1, 101)[:, None], np.linspace(v0, v1, 101)[None, :])
    if np.any(thickness * c.k1 >= 1) or np.any(thickness * c.k2 >= 1):
        raise ValueError("thickness reaches a centre of curvature of the surface")
    builder = BRepOffset_MakeOffset()
    builder.Initialize(
        to_face(surface).wrapped,
        thickness,
        1e-6,
        BRepOffset_Mode.BRepOffset_Skin,
        True,
        False,
        GeomAbs_JoinType.GeomAbs_Intersection,
        True,
    )
    builder.MakeOffsetShape()
    if not builder.IsDone():
        raise RuntimeError(f"OCCT offset failed: {builder.Error()}")
    solids = bd.Compound(builder.Shape()).solids()
    if len(solids) != 1 or not is_valid(solids[0]):
        raise RuntimeError("OCCT offset did not produce one valid solid")
    BRepLib.OrientClosedSolid_s(solids[0].wrapped)
    return solids[0]


def bspline_faces(shape: bd.Shape) -> list[Geom_BSplineSurface]:
    """Geometry of every face whose underlying surface is a B-spline."""
    geoms = [BRep_Tool.Surface_s(face.wrapped) for face in shape.faces()]
    return [g for g in geoms if isinstance(g, Geom_BSplineSurface)]


@dataclass(frozen=True)
class StepRoundTrip:
    valid_before: bool
    valid_after: bool
    is_closed: bool
    n_faces: int
    volume_before: float
    volume_after: float
    """OCCT mass properties. Its fixed-order quadrature can be off by about 1 % on curved faces,
    so the two volumes are meaningful relative to each other only."""
    max_deviation: float
    """Largest distance (mm) from the NumPy surface to the reloaded OCCT face."""
    max_pole_error: float
    """Largest control-point displacement (mm) after converting the reloaded face back."""


def step_round_trip(
    surface: NURBSSurface, path: str | Path, thickness: float = 1.0, samples: int = 41
) -> StepRoundTrip:
    """Thicken, write STEP, read it back and compare the reloaded face with the input surface."""
    solid = thicken(surface, thickness)
    if not bd.export_step(solid, str(path)):
        raise RuntimeError(f"STEP export to {path} failed")
    solids = bd.import_step(str(path)).solids()
    if len(solids) != 1:
        raise RuntimeError(f"expected one solid in {path}, found {len(solids)}")
    loaded = solids[0]

    shape = surface.weights.shape
    degrees = (surface.degree_u, surface.degree_v)
    candidates = [
        g
        for g in bspline_faces(loaded)
        if (g.NbUPoles(), g.NbVPoles()) == shape and (g.UDegree(), g.VDegree()) == degrees
    ]
    if not candidates:
        raise RuntimeError("no reloaded face has the degrees and pole counts of the input surface")
    deviation, geom = min(
        ((max_deviation(surface, g, samples), g) for g in candidates), key=lambda t: t[0]
    )
    pole_error = np.linalg.norm(from_occt(geom).control_points - surface.control_points, axis=-1)
    return StepRoundTrip(
        valid_before=is_valid(solid),
        valid_after=is_valid(loaded),
        is_closed=all(BRep_Tool.IsClosed_s(shell.wrapped) for shell in loaded.shells()),
        n_faces=len(loaded.faces()),
        volume_before=float(solid.volume),
        volume_after=float(loaded.volume),
        max_deviation=deviation,
        max_pole_error=float(pole_error.max()),
    )
