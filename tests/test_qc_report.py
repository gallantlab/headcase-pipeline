import struct

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import qc_report  # noqa: E402

CASE = "stls/s32.stl"
CUSTOMIZATIONS = "stls/default_customizations.stl"


def icosphere(subdivisions=4):
    t = (1 + 5**0.5) / 2
    verts = np.array(
        [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)],
        dtype=float,
    )
    faces = np.array(
        [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9),
         (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
         (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    )
    tris = verts[faces]
    for _ in range(subdivisions):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tris = np.concatenate(
            [np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        )
    return tris / np.linalg.norm(tris, axis=2, keepdims=True)


def write_stl(path, tris):
    dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    records = np.zeros(len(tris), dtype=dtype)
    records["v"] = tris
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        f.write(records.tobytes())


def fake_head(shift_z=0.0, scale=1.0):
    """An ellipsoid with the size of a head, where the head should be."""
    return scale * (icosphere() * [75, 115, 95] + [0, 5, -10 + shift_z])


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


def test_signed_distance_sphere():
    rng = np.random.RandomState(0)
    distance = qc_report.SignedDistance(100 * icosphere(), rng, n_samples=100000)
    radii = np.array([20.0, 80.0, 95.0, 105.0, 150.0])
    directions = rng.randn(len(radii), 3)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    np.testing.assert_allclose(
        distance(radii[:, None] * directions), radii - 100, atol=1.5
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
    assert not np.isfinite(zbuf[5, 5])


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
    alignment = dict(
        final_score=2.5, suspect=False, suspect_threshold=6.0, n_starts=25,
        selected_start="identity", candidates=[dict(start="identity", coarse_score=2.5)],
    )
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "head.stl"), CASE, CUSTOMIZATIONS,
        parts={"head.stl": str(tmp_path / "head.stl")},
        params={"input": "<Model & co>.zip"}, alignment=alignment,
    )
    assert summary["warnings"] == []
    assert summary["poke_area_mm2"] == 0
    assert summary["thinnest_back_wall_mm"] > 2
    text = (tmp_path / "qc.html").read_text(encoding="utf-8")
    assert "No problems detected" in text
    assert "&lt;Model &amp; co&gt;.zip" in text
    assert text.count("data:image/png;base64,") == 4  # overview, slices, wall thickness, parts


@pytest.mark.parametrize("casetype", ["s32", "s64"])
def test_report_neck_is_not_flagged(tmp_path, casetype):
    # The neck leaves the headcase through the opening at the bottom, and this is
    # not a problem. s64.stl has stray vertices 50 mm below the actual bottom of the
    # model, which must not move the bottom used by the check.
    neck = icosphere() * [45, 90, 50] + [0, -80, -5]
    write_stl(tmp_path / "head.stl", np.concatenate([fake_head(), neck]))
    case = "stls/{}.stl".format(casetype)
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "head.stl"), case, CUSTOMIZATIONS
    )
    assert summary["poke_area_mm2"] == 0
    assert not any("sticks out" in w for w in summary["warnings"])


def test_report_flags_problems(tmp_path):
    # head shifted 30 mm towards the back: it sticks out of the headcase
    write_stl(tmp_path / "shifted.stl", fake_head(shift_z=-30))
    write_stl(tmp_path / "empty.stl", np.zeros((0, 3, 3)))
    # a part with triangles but no surface (all degenerate)
    write_stl(tmp_path / "flat.stl", np.ones((2, 3, 3)))
    alignment = dict(final_score=9.0, suspect=True, suspect_threshold=6.0)
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "shifted.stl"), CASE, None,
        parts={
            "empty.stl": str(tmp_path / "empty.stl"),
            "flat.stl": str(tmp_path / "flat.stl"),
        },
        alignment=alignment,
    )
    warnings = " ".join(summary["warnings"])
    assert "sticks out" in warnings
    assert "alignment score" in warnings
    assert "empty.stl is empty" in warnings
    assert "flat.stl is empty" in warnings
    assert "Check before printing" in (tmp_path / "qc.html").read_text(encoding="utf-8")


def test_report_flags_wrong_scale(tmp_path):
    # a head model in the wrong units (e.g., scaled by 0.5) is flagged
    write_stl(tmp_path / "small.stl", fake_head(scale=0.5))
    summary = qc_report.write_qc_report(
        str(tmp_path / "qc.html"), str(tmp_path / "small.stl"), CASE, None
    )
    assert any("circumference" in w for w in summary["warnings"])
