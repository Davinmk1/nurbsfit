"""Reproduce every number and the figure quoted in the README.

Writes ``benchmarks/results.json``, ``benchmarks/nurbsfit_surface.json`` and
``figures/nurbsfit_benchmark.png``. Exits with status 1 if an accuracy bound is violated.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from nurbsfit import (
    fit_bspline_surface,
    fit_with_parameter_correction,
    full_circle,
    shapes,
    sphere,
    torus,
)
from nurbsfit.export import export_json, tessellate
from nurbsfit.fitting import design_matrix
from nurbsfit.occt_bridge import step_round_trip

ROOT = Path(__file__).resolve().parents[1]
FAIRING = 1e-3  # library default, used for every surface and grid size without tuning
NOISE = 0.05  # mm
HOLE = 0.3  # fraction of the parameter domain
FREEFORM = {
    "saddle": shapes.saddle,
    "bicubic bump": shapes.bicubic_bump,
    "airfoil loft": shapes.airfoil_loft,
    "waves": shapes.waves,
}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def exactness() -> dict:
    t = np.linspace(0, 1, 20_001)
    rng = np.random.default_rng(0)
    u, v = rng.random(20_000), rng.uniform(0.02, 0.98, 20_000)
    circle = full_circle()
    refined_circle = circle.insert_knot(0.1).insert_knot(0.33, 2).insert_knot(0.8)
    patch = shapes.rational_patch()
    refined = patch.insert_knot_u(0.3, 2).insert_knot_v(0.21).insert_knot_v(0.8, 2)
    raised = patch.elevate_degree_u().elevate_degree_v()
    s, r = sphere(2.0), torus(2.0, 0.5)
    c = s.curvatures(u, v)
    rho = np.hypot(*r(u, v).T[:2])
    X = rng.normal(scale=1.5, size=(5000, 3))
    exact_distance = np.abs(np.linalg.norm(X, axis=1) - 2)
    return {
        "circle_radius": np.abs(np.linalg.norm(circle(t), axis=1) - 1).max(),
        "curve_knot_insertion": np.abs(refined_circle(t) - circle(t)).max(),
        "curve_degree_elevation": np.abs(circle.elevate_degree(3)(t) - circle(t)).max(),
        "surface_knot_insertion": np.abs(refined(u, v) - patch(u, v)).max(),
        "surface_degree_elevation": np.abs(raised(u, v) - patch(u, v)).max(),
        "sphere_K": np.abs(c.K - 0.25).max(),
        "sphere_H": np.abs(c.H + 0.5).max(),
        "torus_K": np.abs(r.curvatures(u, v).K - (rho - 2) / 0.5 / (0.5 * rho)).max(),
        "sphere_projection": np.abs(s.project_points(X).distances - exact_distance).max(),
    }


def holey_sample(func, seed: int):
    uv, X = shapes.sample(func, 3000, np.random.default_rng(seed), NOISE)
    keep = shapes.outside_hole(uv, HOLE)
    return uv[keep], X[keep]


def missing_patch(seeds=range(5)) -> list[dict]:
    g = np.linspace(0, 1, 101)
    uu, vv = np.meshgrid(g, g, indexing="ij")
    hole = ~shapes.outside_hole(np.column_stack([uu.ravel(), vv.ravel()]), HOLE)
    rows = []
    for name, func in FREEFORM.items():
        truth = func(uu, vv)
        for n in (8, 10, 14):
            errors, deficiency = {0.0: [], FAIRING: []}, []
            for seed in seeds:
                uv, X = holey_sample(func, seed)
                for weight, collected in errors.items():
                    s = fit_bspline_surface(X, uv, n, n, fairing_weight=weight)
                    e = np.linalg.norm(s.evaluate_grid(g, g) - truth, axis=-1).ravel()
                    collected.append(e[hole].max())
                B = design_matrix(uv, 3, 3, s.knots_u, s.knots_v).toarray()
                deficiency.append(n * n - int(np.linalg.matrix_rank(B)))
            plain, faired = np.array(errors[0.0]), np.array(errors[FAIRING])
            rows.append(
                {
                    "surface": name,
                    "n_ctrl": n,
                    "rank_deficiency": int(np.median(deficiency)),
                    "plain_max_mm": np.median(plain),
                    "faired_max_mm": np.median(faired),
                    "faired_wins": int(np.sum(faired < plain)),
                    "seeds": len(plain),
                }
            )
    return rows


def parameter_correction() -> list[dict]:
    rows = []
    for name in ("waves", "airfoil loft"):
        for noise in (0.0, 0.02):
            rng = np.random.default_rng(3)
            uv, X = shapes.sample(FREEFORM[name], 2500, rng, noise)
            start = np.clip(uv + rng.normal(scale=0.01, size=uv.shape), 0, 1)
            fit = fit_with_parameter_correction(X, start, 12, 12, 3, 3, 1e-4, iterations=5)
            rows.append(
                {
                    "surface": name,
                    "noise_mm": noise,
                    "orthogonal_rms_mm": fit.orthogonal_rms,
                    "objective_monotone": bool(np.all(np.diff(fit.objective) <= 0)),
                }
            )
    return rows


def step_exchange() -> list[dict]:
    surfaces = {name: shapes.fitted(func) for name, func in FREEFORM.items()}
    surfaces["rational patch"] = shapes.rational_patch()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, surface in surfaces.items():
            r = step_round_trip(surface, Path(tmp) / "part.step", thickness=1.5)
            rows.append(
                {
                    "surface": name,
                    "valid": r.valid_before and r.valid_after and r.is_closed,
                    "faces": r.n_faces,
                    "max_deviation_mm": r.max_deviation,
                    "max_pole_error_mm": r.max_pole_error,
                }
            )
    return rows


def figure(correction: list[dict], step: list[dict], path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
            "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "axes.titlesize": 10.5,
            "axes.titleweight": "bold", "axes.titlelocation": "left",
            "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
            "axes.spines.top": False, "axes.spines.right": False,
        }
    )  # fmt: skip
    fig = plt.figure(figsize=(12.5, 9.6), dpi=200)
    left, right, top, bottom, w, h = 0.075, 0.585, 0.575, 0.065, 0.385, 0.345

    # (a) fitted surface and control net
    func, n = shapes.waves, 10
    uv, X = holey_sample(func, 0)
    faired = fit_bspline_surface(X, uv, n, n, fairing_weight=FAIRING)
    plain = fit_bspline_surface(X, uv, n, n, fairing_weight=0)
    ax = fig.add_axes([0.03, top - 0.025, 0.44, 0.39], projection="3d", computed_zorder=False)
    g = np.linspace(0, 1, 60)
    S = faired.evaluate_grid(g, g)
    normal = faired.normal(g[:, None], g[None, :])
    shade = 0.72 + 0.28 * np.clip(normal @ np.array([-0.5, -0.4, 0.77]), 0, 1)
    ax.plot_surface(*np.moveaxis(S, -1, 0), facecolors=shade[..., None] * to_rgb("#cce3fd"),
                    rstride=1, cstride=1, lw=0, antialiased=False, shade=False,
                    zorder=1)  # fmt: skip
    ax.scatter(*X[::3].T, s=3, color="#0e3d7e", lw=0, depthshade=False, zorder=2,
               label="data (every 3rd point)")  # fmt: skip
    P = faired.control_points
    for k, line in enumerate([*P, *np.swapaxes(P, 0, 1)]):
        label = "control net" if k == 0 else None
        ax.plot(*line.T, color=ORANGE, lw=0.8, marker="o", ms=2.6, zorder=3, label=label)
    ax.set(xlabel="x (mm)", ylabel="y (mm)", zlim=(-9, 9), zticks=[-5, 0, 5])
    ax.set(xticks=[-20, -10, 0, 10, 20], yticks=[-20, -10, 0, 10, 20])
    ax.set_box_aspect((1, 1, 0.5), zoom=1.05)
    ax.view_init(38, -58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis._axinfo["grid"].update(color=GRID, linewidth=0.6)
    ax.legend(
        loc="upper right", frameon=False, fontsize=8.5, bbox_to_anchor=(1.08, 1.0), markerscale=1.5
    )
    fig.text(left, 0.9576, "(a) Bicubic 10 x 10 fit to noisy data with a 30 % hole",
             fontsize=10.5, weight="bold")  # fmt: skip

    # (b) section through the hole
    ax = fig.add_axes([right, top, w, h])
    g = np.linspace(0, 1, 401)
    half = 0.5 * np.sqrt(HOLE)
    ax.axvspan(0.5 - half, 0.5 + half, color="#f3f3f3", lw=0)
    ax.text(0.5, 0.975, "no data", color=MUTED, ha="center", va="top",
            transform=ax.get_xaxis_transform())  # fmt: skip
    mid = np.full_like(g, 0.5)
    ax.plot(g, plain(g, mid)[:, 2], color=ORANGE, lw=2, label="fairing weight 0")
    ax.plot(g, faired(g, mid)[:, 2], color=BLUE, lw=2, label="fairing weight 1e-3")
    ax.plot(g, func(g, mid)[:, 2], color=INK, lw=1.2, ls=(0, (4, 3)), label="true surface")
    ax.set(xlim=(0, 1), xlabel="u  (section at v = 0.5)", ylabel="z (mm)")
    ax.margins(y=0.18)
    ax.set_title("(b) Section through the hole", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, fontsize=8.5,
              borderaxespad=0.1)  # fmt: skip
    ax.grid(axis="y", color=GRID, lw=0.7)

    # (c) parameter correction
    ax = fig.add_axes([left, bottom, w, h])
    colors = {"waves": BLUE, "airfoil loft": ORANGE}
    for row in correction:
        noisy = row["noise_mm"] > 0
        label = f"{row['surface']}, " + ("noise 0.02 mm" if noisy else "no noise")
        style = {"ls": (0, (2.5, 1.5)), "marker": "s"} if noisy else {"ls": "-", "marker": "o"}
        color = colors[row["surface"]]
        ax.plot(row["orthogonal_rms_mm"], color=color, lw=2, ms=5, label=label, **style)
    ax.axhline(0.02, color=MUTED, lw=1, ls=":")
    ax.text(5.15, 0.0187, "noise sigma", color=MUTED, ha="right", va="top", fontsize=8)
    ax.set(yscale="log", xlabel="parameter corrections", ylabel="orthogonal RMS (mm)")
    ax.set(xlim=(-0.2, 5.2), xticks=range(6), ylim=(2.5e-3, 4e-2))
    ax.set_yticks([0.003, 0.005, 0.01, 0.02, 0.03], ["0.003", "0.005", "0.01", "0.02", "0.03"])
    ax.minorticks_off()
    ax.set_title("(c) Hoschek parameter correction", pad=40)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=8.5,
              handlelength=3.6, borderaxespad=0.1)  # fmt: skip
    ax.grid(axis="y", color=GRID, lw=0.7)

    # (d) STEP round trip
    ax = fig.add_axes([right + 0.03, bottom, w - 0.03, h])
    y = np.arange(len(step))[::-1]
    values = [row["max_deviation_mm"] for row in step]
    ax.scatter(values, y, s=70, color=BLUE, zorder=3)
    for yi, value, row in zip(y, values, step, strict=True):
        status = "valid solid" if row["valid"] else "INVALID"
        ax.annotate(f"{value:.1e} mm, {status}", (value, yi), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=8.5)  # fmt: skip
    ax.axvline(1e-6, color=MUTED, lw=1, ls=":")
    ax.text(0.8e-6, len(step) - 0.45, "required: 1e-6 mm", color=MUTED, fontsize=8, ha="right",
            va="center")  # fmt: skip
    ax.set_yticks(y, [row["surface"] for row in step], color=INK)
    ax.set(xscale="log", xlim=(1e-13, 1e-5), ylim=(-0.6, len(step) - 0.2))
    ax.set_xlabel("max |S_numpy - S_occt| after STEP reload (mm)")
    ax.set_title("(d) OpenCASCADE STEP round trip", pad=40)
    ax.grid(axis="x", color=GRID, lw=0.7)

    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def export_surface(path: Path) -> None:
    func = shapes.waves
    uv, X = holey_sample(func, 0)
    s = fit_bspline_surface(X, uv, 10, 10, fairing_weight=FAIRING)
    vertices, _, grid = tessellate(s)
    deviation = np.linalg.norm(vertices - func(grid[:, 0], grid[:, 1]), axis=1)
    export_json(
        path,
        s,
        fields={"Deviation from the true surface (mm)": deviation},
        meta={
            "name": "waves, 10 x 10 bicubic fit",
            "noise_mm": NOISE,
            "missing_patch": HOLE,
            "fairing_weight": FAIRING,
            "max_deviation_mm": round(float(deviation.max()), 4),
        },
    )


def checks(results: dict) -> dict[str, bool]:
    e = results["exactness"]
    invariance = [v for k, v in e.items() if "insertion" in k or "elevation" in k]
    return {
        "circle radius error < 1e-13": e["circle_radius"] < 1e-13,
        "knot insertion and degree elevation < 1e-12": max(invariance) < 1e-12,
        "sphere and torus curvature < 1e-11": max(e["sphere_K"], e["sphere_H"], e["torus_K"])
        < 1e-11,
        "projection onto sphere < 1e-12": e["sphere_projection"] < 1e-12,
        "fairing wins on every seed for n >= 10": all(
            r["faired_wins"] == r["seeds"] for r in results["missing_patch"] if r["n_ctrl"] >= 10
        ),
        "parameter correction lowers orthogonal RMS": all(
            r["objective_monotone"] and r["orthogonal_rms_mm"][5] < r["orthogonal_rms_mm"][0]
            for r in results["parameter_correction"]
        ),
        "STEP solids valid, deviation < 1e-6 mm": all(
            r["valid"] and r["max_deviation_mm"] < 1e-6 for r in results["step_round_trip"]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=ROOT.parent / "brepbench" / "docs" / "data",
        help="viewer data directory that receives nurbsfit_surface.json if it exists",
    )
    args = parser.parse_args()

    results = {
        "exactness": exactness(),
        "missing_patch": missing_patch(),
        "parameter_correction": parameter_correction(),
        "step_round_trip": step_exchange(),
    }
    out = ROOT / "benchmarks"
    text = json.dumps(results, indent=2, default=lambda x: x.item())
    (out / "results.json").write_text(text + "\n", encoding="utf-8")
    figure(
        results["parameter_correction"],
        results["step_round_trip"],
        ROOT / "figures" / "nurbsfit_benchmark.png",
    )
    export_surface(out / "nurbsfit_surface.json")
    if args.copy_to.is_dir():
        shutil.copy(out / "nurbsfit_surface.json", args.copy_to)
        print(f"copied nurbsfit_surface.json to {args.copy_to}")

    print("\n(a) exactness, maximum absolute error")
    for key, value in results["exactness"].items():
        print(f"  {key:26s} {value:.1e}")
    print("\n(b) 30 % hole, 0.05 mm noise: median over seeds of the max error inside the hole (mm)")
    for r in results["missing_patch"]:
        print(
            f"  {r['surface']:13s} n={r['n_ctrl']:2d} rank deficiency {r['rank_deficiency']}  "
            f"plain {r['plain_max_mm']:9.3f}  faired {r['faired_max_mm']:.3f}  "
            f"faired better on {r['faired_wins']}/{r['seeds']} seeds"
        )
    print("\n(c) orthogonal RMS (mm) after 0..5 parameter corrections")
    for r in results["parameter_correction"]:
        series = " ".join(f"{x:.5f}" for x in r["orthogonal_rms_mm"])
        print(f"  {r['surface']:13s} noise {r['noise_mm']:.2f}  {series}")
    print("\n(d) STEP round trip")
    for r in results["step_round_trip"]:
        print(
            f"  {r['surface']:15s} valid={r['valid']}  faces={r['faces']}  "
            f"deviation {r['max_deviation_mm']:.1e} mm  poles {r['max_pole_error_mm']:.1e} mm"
        )
    print()
    status = checks(results)
    for name, ok in status.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
