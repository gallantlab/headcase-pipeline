import os
import zipfile

import numpy as np
import pytest

pytest.importorskip("manifold3d")
import carve  # noqa: E402
from test_qc_report import fake_head, icosphere, write_stl  # noqa: E402

CASE = "stls/s32.stl"
CUSTOMIZATIONS = "stls/default_customizations.stl"


def volume(tris):
    return np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6


def open_sphere():
    """A unit sphere without the triangles around its south pole."""
    tris = icosphere(3)
    return tris[tris[:, :, 1].max(1) > -0.9]


def test_weld_and_cap_holes():
    vertices, faces = carve.weld(icosphere(2))
    assert len(vertices) == 162
    assert len(carve.boundary_edges(faces)) == 0
    assert carve.cap_holes(vertices, faces)[2] == 0

    vertices, faces = carve.weld(open_sphere())
    assert len(carve.boundary_edges(faces)) > 0
    vertices, faces, n_holes = carve.cap_holes(vertices, faces)
    assert n_holes == 1
    assert len(carve.boundary_edges(faces)) == 0
    # closed and oriented outwards: the volume is a bit less than the full sphere
    assert 0.9 * 4 / 3 * np.pi < volume(vertices[faces]) < 4 / 3 * np.pi

    # Two holes sharing a pinch vertex are capped as separate cycles without
    # creating a non-manifold edge.
    v_s, f_s = carve.weld(icosphere(2))
    inc0 = np.where(np.any(f_s == 0, axis=1))[0]
    f_pinch = np.delete(f_s, [inc0[0], inc0[2]], axis=0)
    v_cap, f_cap, n_holes = carve.cap_holes(v_s, f_pinch)
    assert n_holes == 2
    assert len(carve.boundary_edges(f_cap)) == 0
    all_edges = f_cap[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, counts = np.unique(np.sort(all_edges, axis=1), axis=0, return_counts=True)
    assert np.all(counts == 2)


def test_weld_removes_duplicate_and_back_to_back_faces():
    tris = icosphere(1)
    # Add a back-to-back opposite-winding pair and a same-winding duplicate
    fin = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    dirty = np.concatenate([tris, tris[:1], fin, fin[:, ::-1]])
    vertices, faces = carve.weld(dirty)
    assert len(faces) == len(tris)
    assert len(carve.boundary_edges(faces)) == 0


@pytest.mark.parametrize("casetype", ["s32", "s64", "n32", "meg_ctf275"])
def test_shipped_headcoils_are_valid_manifolds(casetype):
    case = "stls/{}.stl".format(casetype)
    manifold = carve._to_manifold(*carve.weld(carve.read_stl(case)), casetype)
    assert manifold.volume() > 0


@pytest.mark.parametrize(
    "name",
    [
        "default_customizations.stl",
        "default_customizations_v1.stl",
        "default_customizations_v2.stl",
        "default_customizations_v3.stl",
        "default_customizations_v4.stl",
    ],
)
def test_shipped_customizations_are_valid_manifolds(name):
    bodies = carve._bodies(carve.read_stl("stls/" + name))
    assert len(bodies) >= 1
    for body in bodies:
        manifold = carve._to_manifold(*carve.weld(body), name)
        assert manifold.volume() > 0


def test_vertex_normals():
    vertices, faces = carve.weld(icosphere(2))
    np.testing.assert_allclose(carve.vertex_normals(vertices, faces), vertices, atol=0.02)


def test_head_is_expanded(tmp_path):
    write_stl(tmp_path / "head.stl", 50 * open_sphere())
    head, n_holes = carve.head_manifold(str(tmp_path / "head.stl"), 0.0)
    assert n_holes == 1
    expanded, _ = carve.head_manifold(str(tmp_path / "head.stl"), 1.0)
    # the area of the sphere is about 4 pi r^2
    np.testing.assert_allclose(
        expanded.volume() - head.volume(), 4 * np.pi * 50**2, rtol=0.05
    )


def test_invalid_head_model(tmp_path):
    # a surface with its faces inside out
    write_stl(tmp_path / "bad.stl", icosphere(1)[:, ::-1])
    with pytest.raises(ValueError, match="head model"):
        carve.head_manifold(str(tmp_path / "bad.stl"))


@pytest.mark.parametrize("nparts", [2, 4])
def test_generate_parts(tmp_path, nparts):
    head = fake_head()
    # open the head model at the bottom, as in a real scan
    head = head[head[:, :, 1].max(1) > head[:, :, 1].min() + 10]
    write_stl(tmp_path / "head.stl", head)
    scan = str(tmp_path / "head.stl")

    carved = carve.carve_headcase(scan, CASE, CUSTOMIZATIONS, verbose=False)
    block = carve._to_manifold(*carve.weld(carve.read_stl(CASE)), "block")
    without_custom = carve.carve_headcase(scan, CASE, None, verbose=False)
    assert 0 < carved.volume() < without_custom.volume() < block.volume()

    paths = carve.generate_parts(
        scan, CASE, str(tmp_path), CUSTOMIZATIONS, nparts=nparts, verbose=False
    )
    assert sorted(paths) == sorted(name + ".stl" for name in carve.PARTS[nparts])
    total = 0
    for name, path in paths.items():
        vertices, faces = carve.weld(carve.read_stl(path))
        assert len(carve.boundary_edges(faces)) == 0, name  # closed surface
        assert volume(vertices[faces]) > 0, name
        total += volume(vertices[faces])
    # only the thin slabs between the parts are lost
    assert 0.98 * carved.volume() < total < carved.volume()

    if nparts == 4:
        # the bottom parts lie on their cut face (z = 0.1 after the rotation), the
        # top parts on the plane that separates them from the bottom parts
        for name in ("front_bottom", "back_bottom", "front_top"):
            tris = carve.read_stl(paths[name + ".stl"])
            axis = 1 if name == "front_top" else 2
            expected = 80.1 if name == "front_top" else 0.1
            np.testing.assert_allclose(tris[:, :, axis].min(), expected, atol=1e-3)


def test_gen_case_manifold_backend(tmp_path):
    import make_headcase

    write_stl(tmp_path / "head.stl", fake_head())
    out = str(tmp_path / "case.zip")
    summary = make_headcase.gen_case(
        str(tmp_path / "head.stl"), out, backend="manifold",
        report=str(tmp_path / "qc.html"),
    )
    assert len(zipfile.ZipFile(out).namelist()) == 4
    assert summary["warnings"] == []
    assert os.path.isfile(tmp_path / "qc.html")
    with pytest.raises(ValueError, match="backend"):
        make_headcase.gen_case(str(tmp_path / "head.stl"), out, backend="other")
