import os
import zipfile

import numpy as np
import pytest

from conftest import fake_head, icosphere, stl_path, write_stl  # noqa: E402

pytest.importorskip("manifold3d")
import carve  # noqa: E402

CASE = stl_path("s32.stl")
CUSTOMIZATIONS = stl_path("default_customizations.stl")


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

    # Signed float32 zeros (-0.0 vs +0.0) weld to the same vertex
    neg_zero = tris.astype(np.float32).copy()
    neg_zero[neg_zero == 0.0] = -0.0
    pos_zero = tris.astype(np.float32).copy()
    pos_zero[pos_zero == 0.0] = +0.0
    v_nz, _ = carve.weld(neg_zero)
    v_pz, _ = carve.weld(pos_zero)
    assert len(v_nz) == len(v_pz)
    np.testing.assert_array_equal(
        np.unique(v_nz, axis=0), np.unique(tris.astype(np.float32).reshape(-1, 3), axis=0)
    )


@pytest.mark.parametrize("casetype", ["s32", "s64", "n32", "meg_ctf275"])
def test_shipped_headcoils_are_valid_manifolds(casetype):
    case = stl_path("{}.stl".format(casetype))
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
    c_verts, c_faces = carve.weld(carve.read_stl(stl_path(name)))
    bodies = carve.split_welded_bodies(c_verts, c_faces)
    assert len(bodies) >= 1
    for b_verts, b_faces in bodies:
        manifold = carve._to_manifold(b_verts, b_faces, name)
        assert manifold.volume() > 0


def test_customizations_debris_and_pinch_vertex(tmp_path):
    # Two spheres touching at a single pinch vertex (x = 0) plus a stray degenerate
    # triangle and a back-to-back fin pair: weld + split_welded_bodies cleans all of it.
    s1 = icosphere(1) * 10.0 + [-10.0, 0.0, 0.0]
    s2 = icosphere(1) * 10.0 + [10.0, 0.0, 0.0]
    # Force exact pinch vertex at (0, 0, 0)
    s1[np.isclose(s1[:, :, 0], 0.0, atol=1e-6)] = [0.0, 0.0, 0.0]
    s2[np.isclose(s2[:, :, 0], 0.0, atol=1e-6)] = [0.0, 0.0, 0.0]
    fin = np.array([[[50.0, 0.0, 0.0], [51.0, 0.0, 0.0], [50.0, 1.0, 0.0]]])
    degen = np.ones((1, 3, 3)) * 99.0
    dirty = np.concatenate([s1, s2, fin, fin[:, ::-1], degen])
    c_verts, c_faces = carve.weld(dirty)
    bodies = carve.split_welded_bodies(c_verts, c_faces)
    assert len(bodies) == 2
    for b_verts, b_faces in bodies:
        assert carve._to_manifold(b_verts, b_faces, "pinch").volume() > 0

    # write_stl handles empty face list cleanly
    carve.write_stl(tmp_path / "empty.stl", np.zeros((0, 3)), [])
    assert len(carve.read_stl(tmp_path / "empty.stl")) == 0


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
        back_top = carve.read_stl(paths["back_top.stl"])
        np.testing.assert_allclose(back_top[:, :, 1].max(), 279.9, atol=1e-3)
        np.testing.assert_allclose(back_top[:, :, 2].min(), -199.9, atol=1e-3)
    else:
        front = carve.read_stl(paths["front.stl"])
        back = carve.read_stl(paths["back.stl"])
        np.testing.assert_allclose(front[:, :, 1].min(), -199.9, atol=1e-3)
        np.testing.assert_allclose(back[:, :, 1].max(), 199.9, atol=1e-3)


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
    # pipeline() also fails fast on invalid backend before running model_clean
    with pytest.raises(ValueError, match="backend"):
        make_headcase.pipeline(str(tmp_path / "missing.zip"), out, backend="other")
    with pytest.raises(ValueError, match="nparts"):
        carve.split_headcase(
            carve._to_manifold(*carve.weld(icosphere(1)), "sphere"), nparts=3
        )


@pytest.mark.parametrize("casetype", ["s32", "s64"])
def test_smaller_head_removes_stray_front_fragments(tmp_path, casetype):
    # On smaller heads with a slender neck, the chin/throat plus the left/right neck
    # and front mouth customization boxes isolate a ~4 cm3 floating block under the
    # chin (and s64.stl also carries a stray 12-triangle speck below the block).
    # Verify that carving and splitting leave a single connected body per part.
    import manifold3d

    small_head = manifold3d.Manifold(
        manifold3d.Mesh(
            *map(
                lambda a, dt: np.ascontiguousarray(a, dtype=dt),
                carve.weld(fake_head(scale=0.88)),
                (np.float32, np.uint32),
            )
        )
    )
    slender_neck = manifold3d.Manifold(
        manifold3d.Mesh(
            *map(
                lambda a, dt: np.ascontiguousarray(a, dtype=dt),
                carve.weld(icosphere(2) * [42, 85, 36] + [0, -80, -8]),
                (np.float32, np.uint32),
            )
        )
    )
    combined = small_head + slender_neck
    v_h, f_h = carve._from_manifold(combined)
    scan_path = str(tmp_path / "small_head.stl")
    carve.write_stl(scan_path, v_h, f_h)

    casefile = stl_path("{}.stl".format(casetype))
    carved = carve.carve_headcase(scan_path, casefile, CUSTOMIZATIONS, verbose=False)
    assert len(carved.decompose()) == 1

    for nparts in (2, 4):
        outdir = tmp_path / "{}_{}".format(casetype, nparts)
        outdir.mkdir()
        paths = carve.generate_parts(
            scan_path, casefile, str(outdir), CUSTOMIZATIONS, nparts=nparts, verbose=False
        )
        for name, path in paths.items():
            pv, pf = carve.weld(carve.read_stl(path))
            bodies = carve.split_welded_bodies(pv, pf)
            assert len(bodies) == 1, (casetype, nparts, name, len(bodies))

    # Also verify split_headcase drops small cutting-plane slivers (< 5% of part volume)
    # while keeping large structural pieces (>= 5%).
    main_box = manifold3d.Manifold.cube([60, 60, 60], True).translate((0, -20, 100))
    tiny_sliver = manifold3d.Manifold.cube([8, 8, 8], True).translate((50, -20, 100))
    parts = carve.split_headcase(main_box + tiny_sliver, nparts=4)
    fb_v, fb_f = parts["front_bottom"]
    assert len(carve.split_welded_bodies(fb_v, fb_f)) == 1
