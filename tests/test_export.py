import json

import numpy as np
import pytest

from nurbsfit import sphere
from nurbsfit.export import control_net_edges, export_json, tessellate
from nurbsfit.shapes import rational_patch


def test_json_schema(tmp_path):
    s = rational_patch()
    path = export_json(tmp_path / "s.json", s, meta={"name": "patch"}, nu=20, nv=15)
    d = json.loads(path.read_text())
    assert len(d["vertices"]) == len(d["scalar"]) == 300
    assert len(d["faces"]) == 2 * 19 * 14
    assert np.min(d["faces"]) == 0 and np.max(d["faces"]) == 299
    assert d["meta"]["name"] == "patch" and d["meta"]["V"] == 300
    assert d["scalar_name"].startswith("Gaussian")
    assert len(d["control_net"]["vertices"]) == 42
    assert len(d["control_net"]["edges"]) == 5 * 7 + 6 * 6


def test_triangles_follow_surface_normal():
    s = rational_patch()
    X, F, uv = tessellate(s, 30, 30)
    normal = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    mid = uv[F].mean(axis=1)
    assert np.all(np.sum(normal * s.normal(mid[:, 0], mid[:, 1]), axis=1) > 0)


def test_net_edges_connect_grid_neighbours():
    edges = control_net_edges(rational_patch())
    step = np.abs(np.diff(edges, axis=1)).ravel()
    assert set(step) == {1, 7}


def test_invalid_scalars_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="per vertex"):
        export_json(tmp_path / "x.json", rational_patch(), scalar=[1.0])
    with pytest.raises(ValueError, match="finite"):
        export_json(tmp_path / "x.json", sphere())
