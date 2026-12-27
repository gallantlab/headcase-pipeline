import zipfile

import numpy as np
import pytest

import qc_report
from synthetic_head import (
    NECK_END,
    SCANS,
    SHOULDERS_END,
    alignment_error,
    make_head,
    make_scan,
    write_ply,
    write_zip,
)


def open_edges(faces):
    """Edges that belong to only one triangle, as sorted pairs of vertices."""
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    assert counts.max() <= 2
    return edges[counts == 1]


@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3])
def test_head_is_plausible(seed):
    vertices, faces = make_head(seed)
    # the only opening is at the neck
    assert vertices[open_edges(faces), 1].max() < NECK_END + 10
    # the triangles are oriented outwards
    a, b, c = vertices[faces].transpose(1, 0, 2)
    assert np.einsum("ij,ij->i", a, np.cross(b - a, c - a)).sum() > 0
    # size of the head, with the ranges used by the QC report
    points = qc_report.sample_surface(
        vertices[faces], 200000, np.random.RandomState(0)
    )[0]
    measures = qc_report.head_measurements(points)
    for key, (low, high) in qc_report.PLAUSIBLE.items():
        assert low <= measures[key] <= high, key
    # there is a nose: the most anterior point is in the middle of the face
    nose = vertices[np.argmax(vertices[:, 2])]
    assert abs(nose[0]) < 15 and -60 < nose[1] < 10


def test_seeds_are_different_people():
    first, second = make_head(0)[0], make_head(1)[0]
    np.testing.assert_array_equal(first, make_head(0)[0])
    difference = np.linalg.norm(first - second, axis=1)
    assert 1 < np.median(difference) < 10


@pytest.mark.parametrize("name", list(SCANS))
def test_scan_and_files(tmp_path, name):
    scan = make_scan(name)
    assert np.all(np.isfinite(scan.vertices))
    assert scan.faces.max() < len(scan.vertices)
    # `to_headcase` is a rigid transformation that brings the head to the headcase
    rotation = scan.to_headcase[:3, :3]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rotation), 1)
    aligned = scan.vertices @ rotation.T + scan.to_headcase[:3, 3]
    if name == "debris":
        aligned = aligned[:10000]  # the pieces are added at the end
    bottom = SHOULDERS_END if name == "shoulders" else NECK_END
    np.testing.assert_allclose(aligned[:, 1].min(), bottom, atol=15)
    assert alignment_error(scan, scan.to_headcase) < 1e-9
    assert alignment_error(scan, np.eye(4)) > 5

    write_zip(tmp_path / "scan.zip", scan)
    assert (tmp_path / "scan.zip").stat().st_size < 500e3
    with zipfile.ZipFile(tmp_path / "scan.zip") as pkg:
        lines = pkg.read("Model.obj").decode().splitlines()
    values = np.array([line.split()[1:] for line in lines if line[0] == "v"], float)
    np.testing.assert_allclose(values * 1000, scan.vertices, atol=1e-3)

    util = pytest.importorskip("autocase3d.util")
    write_ply(tmp_path / "scan.ply", scan)
    points, polys = util.load_ply(str(tmp_path / "scan.ply"))
    np.testing.assert_allclose(points, scan.vertices, atol=1e-3)
    np.testing.assert_array_equal(polys, scan.faces)


def test_unknown_scan():
    with pytest.raises(ValueError, match="name"):
        make_scan("perfect")
