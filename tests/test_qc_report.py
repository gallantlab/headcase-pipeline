import json
import re

import numpy as np
import pytest

from conftest import fake_head, icosphere, stl_path, write_stl

pytest.importorskip("matplotlib")
import qc_report  # noqa: E402

CASE = stl_path("s32.stl")
CUSTOMIZATIONS = stl_path("default_customizations.stl")


def test_read_stl_binary_and_ascii(tmp_path):
    assert qc_report.split_bodies(np.zeros((0, 3, 3))) == []
    tris = icosphere(1)
    write_stl(tmp_path / "binary.stl", tris)
    np.testing.assert_allclose(qc_report.read_stl(tmp_path / "binary.stl"), tris, atol=1e-6)
    lines = ["solid test"]
    for tri in tris:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += ["vertex {:e} {:e} {:e}".format(*v) for v in tri]
        lines += ["endloop", "endfacet"]
    (tmp_path / "ascii.stl").write_text("\n".join(lines + ["endsolid test"]))
    np.testing.assert_allclose(qc_report.read_stl(tmp_path / "ascii.stl"), tris, atol=1e-5)
    (tmp_path / "empty_ascii.stl").write_text("SOLID empty\nENDSOLID empty\n")
    assert len(qc_report.read_stl(tmp_path / "empty_ascii.stl")) == 0


def test_signed_distance_sphere():
    rng = np.random.RandomState(0)
    distance = qc_report.SignedDistance(100 * icosphere(), rng, n_samples=100000)
    radii = np.array([20.0, 80.0, 95.0, 105.0, 150.0])
    directions = rng.randn(len(radii), 3)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    np.testing.assert_allclose(
        distance(radii[:, None] * directions), radii - 100, atol=1.5
    )
    np.testing.assert_allclose(
        distance(radii[:, None] * directions, k=1), radii - 100, atol=1.5
    )


def test_render_view_fills_pinholes_without_bleeding_edges():
    # A dense front patch at z = 50 with a single 1-pixel pinhole at (ix=30, iy=30),
    # where a far backface sample at z = -50 sits.
    xs, ys = np.meshgrid(np.linspace(-10, 10, 120), np.linspace(-10, 10, 120))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 50.0)])
    in_hole = (pts[:, 0] >= 0) & (pts[:, 0] < 1) & (pts[:, 1] > -1) & (pts[:, 1] <= 0)
    pts = np.vstack([pts[~in_hole], [[0.5, -0.5, -50.0]]])
    normals = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
    normals[-1] = [0.0, 0.0, -1.0]
    rgb = np.tile([0.2, 0.5, 0.9], (len(pts), 1))
    rgb[-1] = [0.0, 0.0, 0.0]
    img, zbuf = qc_report.render_view(
        pts, normals, rgb, "Front", center=np.zeros(3), half_size=30.0, pixels=60
    )
    assert zbuf[30, 30] > 40.0
    assert img[30, 30, 2] > 0.5
    # Pixels immediately adjacent to the patch boundary ([20..40, 20..40]) do not bleed
    assert not np.isfinite(zbuf[30, 19])
    assert not np.isfinite(zbuf[19, 30])

    # Pre-projected shading matches render_view for both per-sample and uniform 1D RGB
    proj = qc_report._project_view(pts, "Front", np.zeros(3), 30.0, pixels=60)
    img_p, zbuf_p = qc_report._shade_projected_view(proj, normals, rgb, pixels=60)
    np.testing.assert_allclose(img_p, img, atol=1e-12)
    np.testing.assert_array_equal(zbuf_p, zbuf)
    uniform = np.array([0.3, 0.6, 0.8])
    img_u1, z_u1 = qc_report._shade_projected_view(proj, normals, uniform, pixels=60)
    img_u2, z_u2 = qc_report.render_view(
        pts, normals, np.tile(uniform, (len(pts), 1)), "Front", np.zeros(3), 30.0, pixels=60
    )
    np.testing.assert_allclose(img_u1, img_u2, atol=1e-12)
    np.testing.assert_array_equal(z_u1, z_u2)

    # 1D packed rounded-vertex deduplication matches np.unique(..., axis=0)
    u_fast, inv_fast = qc_report._unique_rounded_vertices(pts, decimals=4)
    u_ref, inv_ref = np.unique(pts.round(4), axis=0, return_inverse=True)
    np.testing.assert_allclose(u_fast[inv_fast], u_ref[inv_ref], atol=1e-12)
    assert len(u_fast) == len(u_ref)


def _boundary_edges(faces):
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return np.sum(counts == 1)


def test_decimate_sphere():
    tris = 100 * icosphere(5)  # 20480 triangles
    verts, faces = qc_report.decimate(tris, 2000)
    assert 500 < len(faces) <= 2000
    np.testing.assert_allclose(np.linalg.norm(verts, axis=1), 100, atol=1.0)
    # closed manifold surface: no holes torn by decimation
    assert _boundary_edges(faces) == 0
    # all the triangles still face outwards
    corners = verts[faces]
    normals, _ = qc_report.triangle_normals_areas(corners)
    assert np.all((normals * corners.mean(1)).sum(1) > 0)
    # small meshes are not changed
    verts, faces = qc_report.decimate(tris[:100], 2000)
    assert len(faces) == 100


def test_decimate_keeps_sharp_edges():
    tris = qc_report.read_stl(CASE)
    verts, faces = qc_report.decimate(tris, 3000)
    assert len(faces) <= 3000
    assert _boundary_edges(faces) == 0
    original = tris.reshape(-1, 3)
    # the corners of the block are kept (vertices are placed on the planes of the
    # original triangles, not averaged)
    np.testing.assert_allclose(verts.min(0), original.min(0), atol=1.0)
    np.testing.assert_allclose(verts.max(0), original.max(0), atol=1.0)
    rng = np.random.RandomState(0)
    distance = qc_report.SignedDistance(tris, rng, n_samples=200000)
    assert np.percentile(np.abs(distance(verts)), 99) < 1.5

    # Aggressive low target on meg_ctf275.stl (127,432 triangles) reaches max_triangles
    meg_tris = qc_report.read_stl(stl_path("meg_ctf275.stl"))
    meg_verts, meg_faces = qc_report.decimate(meg_tris, 1000)
    assert len(meg_faces) <= 1000
    assert _boundary_edges(meg_faces) == 0
    meg_orig = meg_tris.reshape(-1, 3)
    np.testing.assert_allclose(meg_verts.min(0), meg_orig.min(0), atol=1.5)
    np.testing.assert_allclose(meg_verts.max(0), meg_orig.max(0), atol=1.5)


def test_encode_mesh_roundtrip():
    verts, faces = qc_report.index_mesh(100 * icosphere(2))
    colors = np.random.RandomState(0).random_sample((len(verts), 3))
    mesh = qc_report.encode_mesh(verts, faces, colors)
    json.dumps(mesh)
    new_verts, new_faces, new_colors = qc_report.decode_mesh(mesh)
    np.testing.assert_array_equal(new_faces, faces)
    np.testing.assert_allclose(new_verts, verts, atol=0.01)
    np.testing.assert_allclose(new_colors, colors, atol=0.5 / 255 + 1e-9)
    assert qc_report.decode_mesh(qc_report.encode_mesh(verts, faces))[2] is None


def _blender_parts(case_tris, nparts):
    """Parts of the headcase block (not carved), turned and moved like Blender does."""
    # cube center, half-size, rotation angle around -x (about the cube center), and
    # extra translation along z, copied independently from blender_code.py
    moves = {
        2: dict(
            front=((0, 0, 200), 199.9, np.pi / 2, 0),
            back=((0, 0, -200), 199.9, np.pi / 2, 0),
        ),
        4: dict(
            front_bottom=((0, -20, 100), 99.9, np.pi / 2, 0),
            back_bottom=((0, -20, -100), 99.9, np.pi / 2, 200),
            front_top=((0, 180, 100), 99.9, 0, 0),
            back_top=((0, 180, -100), 99.9, np.pi, 0),
        ),
    }[nparts]
    parts, truth = {}, {}
    for name, (center, half, angle, shift) in moves.items():
        inside = np.all(np.abs(case_tris - center) < half, axis=(1, 2))
        tris = case_tris[inside].reshape(-1, 3)
        c, s = np.cos(-angle), np.sin(-angle)
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        moved = (tris - center) @ rotation.T + center + [0, 0, shift]
        parts[name + ".stl"] = moved.reshape(-1, 3, 3)
        truth[name + ".stl"] = tris.reshape(-1, 3, 3)
    return parts, truth


@pytest.mark.parametrize("nparts", [2, 4])
def test_place_part(nparts):
    case_tris = qc_report.read_stl(CASE)
    case_verts = case_tris.reshape(-1, 3)
    case_bounds = (case_verts.min(0), case_verts.max(0))
    parts, truth = _blender_parts(case_tris, nparts)
    for name, tris in parts.items():
        verts = tris.reshape(-1, 3)
        rotation, translation = qc_report.place_part(name, verts, case_bounds)
        placed = verts @ rotation.T + translation
        np.testing.assert_allclose(placed, truth[name].reshape(-1, 3), atol=1e-6)
        # even a heavily cropped subset of the part is placed identically
        cropped = verts[verts[:, 0] > 0]
        rot_crop, trans_crop = qc_report.place_part(name, cropped, case_bounds)
        np.testing.assert_allclose(rot_crop, rotation, atol=1e-12)
        np.testing.assert_allclose(trans_crop, translation, atol=1e-12)
        # a part shifted away from where Blender saves it is rejected
        assert qc_report.place_part(name, verts + [0, 50, 0], case_bounds) is None
    # unknown parts and parts that are not cut from this headcase are not placed
    head_verts = fake_head().reshape(-1, 3)
    assert qc_report.place_part("front.stl", head_verts, case_bounds) is None
    assert qc_report.place_part("custom.stl", head_verts, case_bounds) is None


def test_parts_viewer_assembled():
    rng = np.random.RandomState(0)
    case_tris = qc_report.read_stl(CASE)
    case_verts = case_tris.reshape(-1, 3)
    case_bounds = (case_verts.min(0), case_verts.max(0))
    parts, truth = _blender_parts(case_tris, 4)
    head = qc_report.index_mesh(fake_head())
    html, assembled = qc_report.parts_viewer_html(
        parts, rng, head=head, center=np.zeros(3), case_bounds=case_bounds
    )
    assert assembled
    config = _viewer_config(html, "viewer-parts")
    assert not config["exclusive"] and config["explode"]["distance"] > 0
    assert [layer["name"] for layer in config["layers"]] == ["Head model"] + list(parts)
    for layer in config["layers"][1:]:
        verts, faces, _ = qc_report.decode_mesh(layer["mesh"])
        # the parts are shown where they were cut from the headcase
        original = truth[layer["name"]].reshape(-1, 3)
        np.testing.assert_allclose(verts.min(0), original.min(0), atol=1.5)
        np.testing.assert_allclose(verts.max(0), original.max(0), atol=1.5)
        assert np.linalg.norm(layer["explode"]) == pytest.approx(1)
    # unknown or mismatched parts fall back to one-at-a-time printing orientation
    html, assembled = qc_report.parts_viewer_html({"custom.stl": fake_head()}, rng)
    assert not assembled and _viewer_config(html, "viewer-parts")["exclusive"]
    html, assembled = qc_report.parts_viewer_html(
        {"front.stl": fake_head()}, rng, case_bounds=case_bounds
    )
    assert not assembled and _viewer_config(html, "viewer-parts")["exclusive"]


def _viewer_config(text, element_id):
    match = re.search(
        r"<script type='application/json' id='{}-data'>(.*?)</script>".format(element_id),
        text,
        flags=re.DOTALL,
    )
    assert match is not None
    return json.loads(match.group(1))


def test_head_measurements():
    rng = np.random.RandomState(0)
    points, _ = qc_report.sample_surface(fake_head(), 200000, rng)
    measures = qc_report.head_measurements(points)
    # the widest slab that is considered is 100 mm below the top (15 mm above the
    # equator of the ellipsoid), so the values are slightly smaller than the axes
    assert 145 < measures["breadth"] <= 150
    assert 183 < measures["length"] <= 190
    assert 515 < measures["circumference"] < 540


def test_report_good_fit(tmp_path):
    write_stl(tmp_path / "head.stl", fake_head())
    # Include a disconnected zero-area triangle in customizations to verify robustness
    custom_tris = np.concatenate([qc_report.read_stl(CUSTOMIZATIONS), np.ones((1, 3, 3)) * 50])
    write_stl(tmp_path / "custom.stl", custom_tris)
    alignment = dict(
        final_score=2.5, untrimmed_score=7.5, inlier_fraction=0.66,
        min_inlier_fraction=0.25, suspect=False, suspect_threshold=6.0, n_starts=25,
        selected_start="identity",
        candidates=[dict(start="identity", coarse_score=2.5), dict(start="bad", coarse_score=None)],
    )
    parts = {
        name + ".stl": str(tmp_path / "head.stl")
        for name in qc_report.PART_ORIENTATIONS
    }
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "head.stl"), CASE,
        str(tmp_path / "custom.stl"), parts=parts,
        params={"input": "<Model & co>.zip"}, alignment=alignment,
    )
    assert summary["warnings"] == []
    assert summary["poke_area_mm2"] == 0
    assert summary["thinnest_back_wall_mm"] > 2
    text = (tmp_path / "qc.html").read_text(encoding="utf-8")
    assert "No problems detected" in text
    assert "66% head inliers" in text
    assert "&lt;Model &amp; co&gt;.zip" in text
    assert text.count("data:image/png;base64,") == 4  # overview, slices, wall thickness, parts
    # interactive 3D views, with simplified models stored in the page
    assert qc_report.VIEWER_JS in text
    scene = _viewer_config(text, "viewer-headcase")
    names = [layer["name"] for layer in scene["layers"]]
    assert names == ["Head model", "Customizations (removed)", "Headcase block"]
    head_verts, _, head_colors = qc_report.decode_mesh(scene["layers"][0]["mesh"])
    assert head_colors.shape == head_verts.shape
    for layer in scene["layers"]:
        assert layer["mesh"]["faces"] <= max(qc_report.VIEWER_TRIANGLES.values())
    parts_view = _viewer_config(text, "viewer-parts")
    assert parts_view["exclusive"]
    assert len(parts_view["layers"]) == len(parts)
    for layer in parts_view["layers"]:
        assert layer["mesh"]["faces"] <= qc_report.VIEWER_TRIANGLES["part"]
        assert [p["name"] for p in layer["view"]["presets"]] == ["Carved side", "Outside"]


@pytest.mark.parametrize("casetype", ["s32", "s64"])
def test_report_neck_is_not_flagged(tmp_path, casetype):
    # The neck leaves the headcase through the opening at the bottom, and this is
    # not a problem. s64.stl has stray vertices 50 mm below the actual bottom of the
    # model, which must not move the bottom used by the check.
    neck = icosphere() * [45, 90, 50] + [0, -80, -5]
    write_stl(tmp_path / "head.stl", np.concatenate([fake_head(), neck]))
    case = stl_path("{}.stl".format(casetype))
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "head.stl"), case, CUSTOMIZATIONS
    )
    assert summary["poke_area_mm2"] == 0
    assert not any("sticks out" in w for w in summary["warnings"])


def test_report_flags_problems(tmp_path):
    # head shifted 30 mm towards the back: it sticks out of the headcase
    write_stl(tmp_path / "shifted.stl", fake_head(shift_z=-30))
    write_stl(tmp_path / "empty.stl", np.zeros((0, 3, 3)))
    # a part with triangles but no surface (all degenerate) and a part with NaN vertices
    write_stl(tmp_path / "flat.stl", np.ones((2, 3, 3)))
    write_stl(tmp_path / "nan.stl", np.full((2, 3, 3), np.nan))
    write_stl(
        tmp_path / "two_pieces.stl",
        np.concatenate([icosphere(1) * 20, icosphere(1) * 20 + [80, 0, 0]]),
    )
    alignment = dict(final_score=9.0, suspect=True, suspect_threshold=6.0)
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "shifted.stl"), CASE, None,
        parts={
            "empty.stl": str(tmp_path / "empty.stl"),
            "flat.stl": str(tmp_path / "flat.stl"),
            "nan.stl": str(tmp_path / "nan.stl"),
            "two_pieces.stl": str(tmp_path / "two_pieces.stl"),
        },
        alignment=alignment,
    )
    warnings = " ".join(summary["warnings"])
    assert "sticks out" in warnings
    assert "alignment score" in warnings
    assert "empty.stl is empty" in warnings
    assert "flat.stl is empty" in warnings
    assert "nan.stl is empty" in warnings
    assert "two_pieces.stl consists of 2 disconnected pieces" in warnings
    assert "None (of None)" not in (tmp_path / "qc.html").read_text(encoding="utf-8")
    assert "Check before printing" in (tmp_path / "qc.html").read_text(encoding="utf-8")

    # Suspect triggered solely by low head-inlier fraction reports the inlier warning
    low_inlier_summary = qc_report.write_qc_report(
        str(tmp_path / "low_inliers.html"), str(tmp_path / "shifted.stl"), CASE, None,
        alignment=dict(
            final_score=4.5, untrimmed_score=25.0, inlier_fraction=0.12,
            min_inlier_fraction=0.25, suspect=True, suspect_threshold=6.0,
        ),
    )
    low_warnings = " ".join(low_inlier_summary["warnings"])
    assert "12% of the scan fits the head model" in low_warnings
    assert "higher than 6" not in low_warnings


def test_report_expand_head_model_and_low_coverage(tmp_path):
    write_stl(tmp_path / "head.stl", fake_head())
    base = qc_report.write_qc_report(
        str(tmp_path / "base.html"), str(tmp_path / "head.stl"), CASE, CUSTOMIZATIONS
    )
    # Expanding the head by 4 mm thins the back wall below MIN_WALL (2 mm)
    thin = qc_report.write_qc_report(
        str(tmp_path / "thin.html"), str(tmp_path / "head.stl"), CASE, CUSTOMIZATIONS,
        expand_head_model=base["thinnest_back_wall_mm"] - 1.0,
    )
    assert any("very thin" in w for w in thin["warnings"])
    # A head shifted completely outside the headcase triggers the low-coverage warning
    write_stl(tmp_path / "outside.stl", fake_head(shift_z=400))
    outside = qc_report.write_qc_report(
        str(tmp_path / "out.html"), str(tmp_path / "outside.stl"), CASE, None
    )
    assert any("inside the headcase" in w for w in outside["warnings"])


def test_report_flags_wrong_scale(tmp_path):
    # a head model in the wrong units (e.g., scaled by 0.5) is flagged
    write_stl(tmp_path / "small.stl", fake_head(scale=0.5))
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "small.stl"), CASE, None,
        interactive=False,
    )
    assert any("circumference" in w for w in summary["warnings"])
    text = (tmp_path / "qc.html").read_text(encoding="utf-8")
    assert "class='viewer'" not in text and "<script" not in text
