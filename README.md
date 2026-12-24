# nurbsfit

NURBS curves and surfaces in NumPy, B-spline surface fitting with thin-plate regularisation, and
lossless exchange with OpenCASCADE through STEP. The kernel follows Piegl & Tiller, *The NURBS
Book*; algorithm numbers are cited in the source.

![Benchmark figure](figures/nurbsfit_benchmark.png)

## Install

Requires Python 3.12 or newer.

```sh
pip install -e ".[dev]"
```

## Use

```python
import numpy as np
from nurbsfit import fit_with_parameter_correction
from nurbsfit.occt_bridge import step_round_trip

rng = np.random.default_rng(0)
uv = rng.random((3000, 2))
x, y = 40 * uv.T
points = np.column_stack([x, y, 3 * np.sin(x / 6) * np.cos(y / 8)])
points += rng.normal(scale=0.02, size=points.shape)

fit = fit_with_parameter_correction(points, uv, nu=12, nv=12, fairing_weight=1e-3, iterations=5)
curvature = fit.surface.curvatures(0.5, 0.5)  # K, H, k1, k2
hit = fit.surface.project_points([[20, 20, 5]])  # u, v, footpoints, distances
report = step_round_trip(fit.surface, "part.step", thickness=1.5)
print(fit.orthogonal_rms, curvature, hit.distances, report, sep="\n")
```

| Module | Contents |
|---|---|
| `basis` | Spans, basis functions and derivatives (A2.1-A2.3), Greville abscissae, chord-length and centripetal parameters |
| `curve` | Rational evaluation and derivatives, knot insertion, degree elevation, exact arcs and circles, point projection |
| `surface` | Partial derivatives, fundamental forms, curvatures, knot insertion, degree elevation, point projection, surfaces of revolution |
| `fitting` | Regularised least squares, iterative parameter correction |
| `occt_bridge` | `Geom_BSplineSurface` conversion, thickened solids, STEP round trip |
| `export` | Triangle mesh with per-vertex scalars and control net as JSON |

## Method

**Fitting** solves `(BᵀB + λR) P = BᵀX` with a sparse direct solver. `R` is the matrix of
`∫∫ S_uu² + 2 S_uv² + S_vv² du dv`. The integrand is a tensor product, so `R` is a sum of
Kronecker products of 1-D Gram matrices, and `p + 1` Gauss points per knot span integrate those
exactly. `λ = 0` returns the minimum-norm least-squares solution.

**Parameter correction** alternates that solve with projection of every data point onto the
current surface. Both steps lower the same objective, so it cannot increase.

**Point projection** is a box-constrained Levenberg-Marquardt iteration started from the local
minima of a sampled grid. It adds the second-derivative terms to `JᵀJ` whenever the full Hessian
is positive semi-definite, because plain Gauss-Newton converges only linearly for points off the
surface.

**Principal curvatures** are eigenvalues of the shape operator in an orthonormal tangent frame.
The usual `H ± sqrt(H² - K)` loses half the digits near umbilic points.

## Results

`python benchmarks/run_benchmarks.py` regenerates the figure and `benchmarks/results.json`, and
fails if an accuracy bound is violated. The numbers below are from Windows, Python 3.14, NumPy 2.5
and build123d 0.15.0. The last digits of the round-off figures depend on the platform.

### Exactness

| Quantity | Maximum absolute error |
|---|---|
| Unit circle radius | 3.3e-16 |
| Curve after knot insertion / degree elevation 2 to 5 | 3.3e-16 / 5.6e-16 |
| 50 x 60 mm rational surface after knot insertion / degree elevation | 3.6e-14 / 3.6e-14 mm |
| Sphere (R = 2) K / H | 8.7e-15 / 8.8e-15 |
| Torus (2, 0.5) K | 5.3e-15 |
| Distance of 5000 points to the sphere | 9.0e-16 |

### Missing data

3000 random samples of a 40 mm part, 0.05 mm Gaussian noise per axis, and a centred square
covering 30 % of the parameter domain removed. The table gives the largest error inside the hole
in mm, as the median over five seeds. `λ = 1e-3` throughout, not tuned per surface.

| Control net | Rank deficiency of B | Surface | λ = 0 | λ = 1e-3 |
|---|---|---|---|---|
| 8 x 8 | 0 | saddle | 0.188 | **0.064** |
| | | bicubic bump | **0.188** | 0.510 |
| | | airfoil loft | 0.184 | **0.123** |
| | | waves | **0.183** | 0.236 |
| 10 x 10 | 0 | saddle | 2.255 | **0.055** |
| | | bicubic bump | 2.255 | **0.290** |
| | | airfoil loft | 2.257 | **0.057** |
| | | waves | 2.257 | **0.183** |
| 14 x 14 | 4 | saddle | 9.500 | **0.057** |
| | | bicubic bump | 10.206 | **0.255** |
| | | airfoil loft | 9.478 | **0.055** |
| | | waves | 9.461 | **0.236** |

Regularisation matters once the net is fine enough that the hole leaves some control points
poorly determined; there it wins on every seed. On the 8 x 8 net the plain problem is well
conditioned, and the bias of the penalty makes the fit worse on two of the four surfaces. Inside
the hole the fairing term extrapolates smoothly; it does not recover shape that was never measured.

### Parameter correction

Starting parameters are the true ones plus Gaussian errors of 0.01. 2500 points, 12 x 12 net,
`λ = 1e-4`.

| Surface | Noise per axis (mm) | Orthogonal RMS, start (mm) | After 5 corrections (mm) |
|---|---|---|---|
| waves | 0 | 0.0265 | 0.0046 |
| airfoil loft | 0 | 0.0298 | 0.0031 |
| waves | 0.02 | 0.0304 | 0.0204 |
| airfoil loft | 0.02 | 0.0281 | 0.0200 |

With noise, the RMS levels off at the noise standard deviation. Convergence is linear.

### STEP round trip

Each surface is thickened by 1.5 mm, written to STEP, read back and evaluated by OpenCASCADE on a
41 x 41 grid. All solids pass `BRepCheck_Analyzer` before and after, and are closed with six faces.

| Surface | Largest deviation from the NumPy surface (mm) |
|---|---|
| saddle | 1.6e-11 |
| bicubic bump | 1.9e-11 |
| airfoil loft | 2.1e-11 |
| waves | 1.7e-11 |
| rational patch | 2.2e-12 |

## Limitations

- Fitted surfaces are non-rational with uniform knots. There is no adaptive knot placement and no
  automatic choice of `λ`. The data term is a sum, so a given `λ` smooths less as points are added.
- Fitting needs initial `(u, v)` values. Parameter correction repairs moderate errors in them; it
  does not parameterise an unorganised cloud.
- The bending energy is measured in parameter space, which approximates physical bending only when
  the parameterisation is close to uniform.
- `thicken` handles single open patches. It rejects offsets that reach a centre of curvature on a
  sampled grid, because `BRepCheck_Analyzer` accepts such self-intersecting solids. It does not
  detect collisions between distant parts of a surface.
- The volumes in `StepRoundTrip` come from OpenCASCADE's fixed-order quadrature, which was 0.9 %
  off on an exact sphere. The tests check volume with a mesh and the tube formula instead.
- `build123d` 0.15 provides OpenCASCADE through `nanocct`, not `OCP`, and the bridge imports from
  there. Earlier `build123d` releases are not supported.

## JSON export

`nurbsfit.export.export_json` writes `vertices`, `faces`, `scalar`, `scalar_name`, `fields`
(further per-vertex arrays), `control_net` (`vertices`, `edges`) and `meta`. The benchmark writes
an example to `benchmarks/nurbsfit_surface.json`; `--copy-to DIR` also copies it to a viewer.

## Licence

MIT, Davin Kaufmann.
