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
        str(tmp_path / "qc.html"), str(tmp_path / "small.stl"), CASE, None
    )
    assert any("circumference" in w for w in summary["warnings"])
