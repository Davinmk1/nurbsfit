"""NURBS curves and surfaces, regularised surface fitting and STEP exchange.

``nurbsfit.occt_bridge`` is not imported here because loading OpenCASCADE takes seconds.
"""

from .curve import NURBSCurve, circular_arc, full_circle
from .fitting import FitResult, fit_bspline_surface, fit_with_parameter_correction
from .surface import NURBSSurface, sphere, surface_of_revolution, torus

__version__ = "0.1.0"

__all__ = [
    "FitResult",
    "NURBSCurve",
    "NURBSSurface",
    "circular_arc",
    "fit_bspline_surface",
    "fit_with_parameter_correction",
    "full_circle",
    "sphere",
    "surface_of_revolution",
    "torus",
]
