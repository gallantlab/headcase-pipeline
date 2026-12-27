"""Run the pipeline on synthetic scans, from the zip file to the parts to print.

The true position of the head is known, so these tests check where the head ends up, and
not only that the pipeline runs. The carving uses the `manifold` backend, or Blender if
it is installed (as in the Docker image).
"""

import functools
import json
import shutil
import zipfile

import numpy as np
import pytest

from synthetic_head import (
    alignment_error,
    make_head,
    make_scan,
    write_ply,
    write_zip,
)

pytest.importorskip("cortex")
pytest.importorskip("autograd")
fmin_autograd = pytest.importorskip("autocase3d.fmin_autograd")

# Largest accepted distance (mm) between the aligned head and its true position. The
# alignment is not expected to be perfect: it moves each head to where it best matches
# the average head, which is 1 to 4 mm away from the true position for a good scan.
MAX_ERROR = 7.0

# Volume (cm3) and size (mm) of the parts made from the good scan for the s32 coil, with
# the default alignment settings
GOOD_PARTS = {
    "back_bottom.stl": (1070.0, [196.1, 114.0, 190.0]),
    "back_top.stl": (121.2, [162.8, 43.4, 96.9]),
    "front_bottom.stl": (998.3, [196.2, 111.8, 190.1]),
    "front_top.stl": (182.8, [164.2, 44.5, 93.2]),
}

# Fewer points and iterations than the default: about four times faster
FAST_ALIGNMENT = dict(coarse_points=300, coarse_maxiter=20, fine_points=2000)


@pytest.fixture
def fast_pipeline(monkeypatch):
    """Speed up the alignment and the QC report without changing what they check."""
    import qc_report

    monkeypatch.setattr(
        fmin_autograd,
        "fit_xfm_autograd",
        functools.partial(fmin_autograd.fit_xfm_autograd, **FAST_ALIGNMENT),
    )
    # The figures need 2 million samples, the checks do not. The figures are tested in
    # test_qc_report.py
    sample_surface = qc_report.sample_surface
    monkeypatch.setattr(
        qc_report,
        "sample_surface",
        lambda tris, n, rng: sample_surface(tris, 100000 if n > 1e6 else n, rng),
    )
    for name in ("overview", "slices", "wall", "parts"):
        monkeypatch.setattr(
            qc_report,
            "figure_" + name,
            lambda *args, **kwargs: qc_report._new_figure((1, 1)),
        )


def run_pipeline(directory, scan, backend="manifold", **kwargs):
    """Run the pipeline and return the alignment error (mm) and the QC warnings."""
    pytest.importorskip("pymeshlab")
    if backend == "manifold":
        pytest.importorskip("manifold3d")
    import make_headcase

    write_zip(directory / "Model.zip", scan)
    summary = make_headcase.pipeline(
        str(directory / "Model.zip"),
        str(directory / "Headcase.zip"),
        workdir=str(directory / "work"),
        report=str(directory / "report.html"),
        backend=backend,
        **kwargs,
    )
    assert summary is not None, "the QC report was not generated"
    with open(directory / "work" / "alignment.json") as f:
        info = json.load(f)
    # The cleaning step scales the scan from meters to mm around the center of its
    # bounding box, whose coordinates (in meters) do not change
    center = (scan.vertices.max(0) + scan.vertices.min(0)) / 2
    cleaning = np.eye(4)
    cleaning[:3, 3] = center / 1000 - center
    error = alignment_error(scan, np.array(info["matrix"]) @ cleaning)
    return error, summary["warnings"]


def check_parts(path, directory):
    """Compare the parts in the zip file with the headcase to GOOD_PARTS."""
    import qc_report

    with zipfile.ZipFile(path) as pkg:
        assert sorted(pkg.namelist()) == sorted(GOOD_PARTS)
        pkg.extractall(directory)
    for name, (expected_volume, expected_size) in GOOD_PARTS.items():
        tris = qc_report.read_stl(str(directory / name))
        a, b, c = tris.transpose(1, 0, 2)
        volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6000
        size = np.ptp(tris.reshape(-1, 3), axis=0)
        # The volume changes by less than 1% with the pose of the scan and the settings
        # of the alignment, and by 6% or more with another head
        np.testing.assert_allclose(volume, expected_volume, rtol=0.02, err_msg=name)
        np.testing.assert_allclose(size, expected_size, atol=1, err_msg=name)


def test_good_scan(tmp_path, fast_pipeline):
    error, warnings = run_pipeline(tmp_path, make_scan("good"))
    assert error < MAX_ERROR
    assert warnings == []
    check_parts(tmp_path / "Headcase.zip", tmp_path)


@pytest.mark.parametrize(
    "name", ["upside_down", "backwards", "shoulders", "debris", "holes"]
)
def test_bad_scan_is_corrected(tmp_path, fast_pipeline, name):
    error, warnings = run_pipeline(tmp_path, make_scan(name))
    assert error < MAX_ERROR
    assert warnings == []


def not_flagged(reason):
    """Mark a problem that the QC report does not detect yet."""
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


@pytest.mark.parametrize(
    "name, options",
    [
        ("no_crown", {}),
        ("no_back", {}),
        ("slipped", {}),
        pytest.param(
            "bumpy", {}, marks=not_flagged("no check of the quality of the surface")
        ),
        # Without the additional starting orientations these heads end up upside down
        # and backwards in the headcase
        ("upside_down", {"alignment_starts": 1}),
        pytest.param(
            "backwards",
            {"alignment_starts": 1},
            marks=not_flagged("the score of a backwards head is below SUSPECT_SCORE"),
        ),
    ],
)
def test_bad_headcase_is_flagged(tmp_path, fast_pipeline, name, options):
    _, warnings = run_pipeline(tmp_path, make_scan(name), **options)
    assert warnings != []


@pytest.mark.parametrize("name", ["good", "upside_down", "backwards"])
def test_single_start(tmp_path, name):
    # Without the additional starting orientations only a scan that is already close to
    # the headcase can be aligned
    scan = make_scan(name)
    write_ply(tmp_path / "scan.ply", scan)
    _, _, info = fmin_autograd.fit_xfm_autograd(
        str(tmp_path / "scan.ply"), n_starts=1, return_info=True, fine_points=2000
    )
    error = alignment_error(scan, info["matrix"])
    if name == "good":
        assert error < MAX_ERROR
    else:
        assert error > 100


@pytest.mark.parametrize("name", ["upside_down", "backwards"])
def test_alignment_is_repeatable(tmp_path, name):
    # The aligned head can be a few mm away from its true position (see MAX_ERROR), but
    # the same head has to end up in the same place wherever it starts from
    head = make_head(seed=0)[0]
    head = np.c_[head, np.ones(len(head))]
    aligned = []
    for scan_name, n_starts in [("good", 1), (name, 25)]:
        scan = make_scan(scan_name, seed=0)
        path = str(tmp_path / (scan_name + ".ply"))
        write_ply(path, scan)
        settings = dict(FAST_ALIGNMENT, fine_points=5000)
        _, _, info = fmin_autograd.fit_xfm_autograd(
            path, n_starts=n_starts, return_info=True, **settings
        )
        # from the true position of the head to the one found by the alignment
        moved = np.array(info["matrix"]) @ np.linalg.inv(scan.to_headcase)
        aligned.append((head @ moved.T)[:, :3])
    difference = np.linalg.norm(aligned[0] - aligned[1], axis=1)
    # about 0.2 mm on average
    assert difference.mean() < 1


@pytest.mark.skipif(shutil.which("blender") is None, reason="Blender is not installed")
def test_good_scan_with_blender(tmp_path):
    error, warnings = run_pipeline(tmp_path, make_scan("good"), backend="blender")
    assert error < MAX_ERROR
    assert warnings == []
    check_parts(tmp_path / "Headcase.zip", tmp_path)

