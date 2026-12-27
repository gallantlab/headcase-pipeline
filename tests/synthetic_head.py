"""Synthetic head scans for testing, generated from the head GMM.

The Gaussian mixture used for the alignment (`autocase3d/gmm_params.npz`) describes
where the surface of the head is expected to be. This module turns it back into a head:
the surface is placed where the density of the mixture is highest, so the head has a
nose, a chin and a neck, and it is already in the coordinates of the headcase (mm, x
left-right, y up, z towards the face). No participant data is needed.

`make_scan` breaks this head in the ways real scans are broken (see `SCANS`) and moves
it to an arbitrary pose, which is returned with the scan. A test can then compare the
alignment found by the pipeline with the true one.

To write the scans as the zip files exported by the Scanner app, run

    python tests/synthetic_head.py output_directory [name ...]
"""

import argparse
import io
import os
import zipfile
from collections import namedtuple
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull

GMM_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "autocase3d",
    "gmm_params.npz",
)

# Rays start from an axis inside the head. Above CENTER they fan out over the skull, and
# below it they are horizontal, so that they also reach the neck under the chin.
CENTER = np.array([0.0, 20.0, 0.0])
RADIUS = 100.0  # approximate radius of the skull (mm)
NECK_END = -150.0  # height at which a good scan ends (mm)
SHOULDERS_END = -230.0  # height at which a scan with the shoulders ends (mm)
GRID = (75, 90)  # latitudes and longitudes at which the GMM is evaluated

# Vertices in mm (n, 3), triangles (m, 3), and the 4x4 matrix that maps the vertices
# (as column vectors) to the coordinates of the headcase
Scan = namedtuple("Scan", ["vertices", "faces", "to_headcase"])


# ---------------------------------------------------------------------------
# Head surface
# ---------------------------------------------------------------------------


def _spatial_density(points, batch_size=20000):
    """Density of the GMM at `points` (mm), ignoring the curvature features."""
    params = np.load(GMM_FILE)
    mean, std = params["means"][:3], params["stds"][:3]
    points = (points - mean) / std
    density = np.zeros(len(points))
    for weight, mu, cov in zip(
        params["gmm_weights_"],
        params["gmm_means_"][:, :3],
        params["gmm_covariances_"][:, :3, :3],
    ):
        whiten = np.linalg.inv(np.linalg.cholesky(cov))
        dist2 = (((points - mu) @ whiten.T) ** 2).sum(1)
        density += weight * np.linalg.det(whiten) * np.exp(-0.5 * dist2)
    return density


def _rays(arc, longitude):
    """Origin and direction of the rays.

    `arc` is the distance (mm) from the top of the head, along a line that follows the
    skull down to the height of CENTER and then goes straight down. A longitude of 0 is
    the middle of the face.
    """
    colatitude = np.clip(arc / RADIUS, 0, np.pi / 2)
    origin = np.zeros(np.shape(arc) + (3,)) + CENTER
    origin[..., 1] -= np.maximum(arc - RADIUS * np.pi / 2, 0)
    direction = np.stack(
        [
            np.sin(colatitude) * np.sin(longitude),
            np.cos(colatitude),
            np.sin(colatitude) * np.cos(longitude),
        ],
        axis=-1,
    )
    return origin, direction


def _arc(height):
    """Position along the arc of a point below CENTER."""
    return RADIUS * np.pi / 2 + CENTER[1] - height


def _grid_rays():
    """Rays at which the GMM is evaluated, from the top of the head to NECK_END."""
    arcs = np.linspace(0, _arc(NECK_END), GRID[0])
    longitudes = np.arange(GRID[1]) * 2 * np.pi / GRID[1]
    return _rays(*np.meshgrid(arcs, longitudes, indexing="ij"))


@lru_cache(maxsize=None)
def _radius_maps():
    """Distance of the surface from the axis, and its spread, on a grid of rays.

    Both are moments of the density of the GMM along each ray. The density is raised to
    a power, so that the mean follows its peak without jumping between components.
    """
    radii = np.arange(30, 160, 4.0)
    origin, direction = _grid_rays()
    points = origin[:, :, None] + direction[:, :, None] * radii[:, None]
    density = _spatial_density(points.reshape(-1, 3)).reshape(points.shape[:-1])

    def moments(power):
        weights = density**power
        weights = weights / weights.sum(-1, keepdims=True)
        mean = (weights * radii).sum(-1)
        return mean, np.sqrt((weights * (radii - mean[..., None]) ** 2).sum(-1))

    radius, _ = moments(4)
    _, spread = moments(1)
    # Smooth by a few mm. Longitudes wrap around, latitudes do not.
    radius = gaussian_filter(radius, 0.8, mode=("nearest", "wrap"))
    spread = gaussian_filter(spread, 3, mode=("nearest", "wrap"))
    return radius, spread


def _smooth_noise(points, scale, rng, n_waves=100):
    """Random field with unit variance that varies over about `scale` mm."""
    waves = rng.normal(size=(n_waves, 3)) / scale
    phases = rng.uniform(0, 2 * np.pi, n_waves)
    return np.sqrt(2 / n_waves) * np.cos(points @ waves.T + phases).sum(1)


def _shoulder_radius(longitude, half_width=210.0, half_depth=110.0, power=2.5):
    return (
        np.abs(np.sin(longitude) / half_width) ** power
        + np.abs(np.cos(longitude) / half_depth) ** power
    ) ** (-1 / power)


@lru_cache(maxsize=None)
def _person(seed):
    """Radius map of one person: the average head plus smooth random variations."""
    radius, spread = _radius_maps()
    if seed is None:
        return radius
    origin, direction = _grid_rays()
    points = origin + radius[..., None] * direction
    noise = _smooth_noise(points.reshape(-1, 3), 50, np.random.default_rng(seed))
    # The spread also contains the width of the components of the GMM, so it
    # overestimates how much people differ: use half of it
    change = 0.5 * np.minimum(spread, 8) * noise.reshape(radius.shape)
    # Part of this change only moves or rotates the head. Remove it, otherwise the true
    # position of the head in the headcase would be wrong by a few mm.
    rigid = np.concatenate([direction, np.cross(points, direction) / RADIUS], axis=-1)
    rigid = rigid.reshape(-1, 6)
    area = (radius * np.linalg.norm(direction[..., [0, 2]], axis=-1)).ravel()
    weighted = rigid * area[:, None]
    coefs = np.linalg.solve(weighted.T @ rigid, weighted.T @ change.ravel())
    return radius + change - (rigid @ coefs).reshape(radius.shape)


def _surface(arc, longitude, seed):
    """Points on the head at the given positions. Each seed is a different person."""
    index = [
        np.minimum(arc / _arc(NECK_END), 1) * (GRID[0] - 1),
        longitude / (2 * np.pi) * GRID[1],
    ]
    # Longitudes wrap around, latitudes never leave the grid
    radius = map_coordinates(_person(seed), index, order=1, mode="grid-wrap")
    # Below the neck the GMM is too diffuse to define a surface: use a simple shape
    if arc.max() > _arc(NECK_END) + 1:
        blend = np.clip((arc - _arc(-130)) / (_arc(-220) - _arc(-130)), 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        radius = (1 - blend) * radius + blend * _shoulder_radius(longitude)
    origin, direction = _rays(arc, longitude)
    return origin + radius[:, None] * direction


def _convex_hull(points):
    """Triangles of the convex hull, oriented outwards, and their normals."""
    hull = ConvexHull(points)
    normals = hull.equations[:, :3]
    faces = hull.simplices.astype(np.int64)
    a, b, c = points[faces].transpose(1, 0, 2)
    inwards = np.einsum("ij,ij->i", np.cross(b - a, c - a), normals) < 0
    faces[inwards] = faces[inwards][:, ::-1]
    return faces, normals


def make_head(seed=None, n_vertices=10000, bottom=NECK_END):
    """Surface of a head, open at the neck and aligned to the headcase.

    Parameters
    ----------
    seed : int or None
        Each seed gives a head with a slightly different shape, within the variability
        captured by the GMM. None gives the average head.
    n_vertices : int
        Approximate number of vertices.
    bottom : float
        Height (mm) at which the head is cut. Below NECK_END there are the shoulders.

    Returns
    -------
    vertices : array, shape (n, 3)
    faces : array, shape (m, 3)
        Triangles, oriented outwards.
    """
    # Spread the vertices evenly over the surface: the arc of each vertex comes from the
    # area above it, the longitude from the golden angle (Fibonacci lattice)
    arc_grid = np.linspace(0, _arc(bottom), 200)
    longitudes = np.arange(60) * 2 * np.pi / 60
    rings = _surface(
        np.repeat(arc_grid, len(longitudes)), np.tile(longitudes, len(arc_grid)), seed
    ).reshape(len(arc_grid), len(longitudes), 3)
    perimeter = np.linalg.norm(rings - np.roll(rings, 1, axis=1), axis=2).sum(1)
    step = np.linalg.norm(np.diff(rings, axis=0), axis=2).mean(1)
    area = np.r_[0, np.cumsum(step * (perimeter[1:] + perimeter[:-1]) / 2)]
    index = np.arange(n_vertices)
    arc = np.interp((index + 0.5) / n_vertices * area[-1], area, arc_grid)
    longitude = index * np.pi * (3 - np.sqrt(5)) % (2 * np.pi)

    # The triangles are those of the convex hull of the same lattice on a sphere,
    # without the ones that close the neck
    height = 1 - 1.9 * (index + 0.5) / n_vertices
    ring = np.sqrt(1 - height**2)
    sphere = np.stack(
        [ring * np.sin(longitude), height, ring * np.cos(longitude)], axis=1
    )
    faces, normals = _convex_hull(sphere)
    return _surface(arc, longitude, seed), faces[normals[:, 1] > height[-1]]


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------


def _select(vertices, faces, keep):
    """Keep only the selected vertices and the triangles between them."""
    new_index = np.cumsum(keep) - 1
    return vertices[keep], new_index[faces[keep[faces].all(1)]]


def _with_holes(vertices, faces, rng, n_holes=5, radius=12.0):
    centers = vertices[rng.choice(np.where(vertices[:, 1] > -80)[0], n_holes)]
    distance = np.linalg.norm(vertices[:, None] - centers, axis=2).min(1)
    return _select(vertices, faces, distance > radius)


def _with_debris(vertices, faces, rng, n_pieces=6):
    """Add small closed pieces that float around the head."""
    points = rng.normal(size=(60, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    piece, _ = _convex_hull(points)
    all_vertices, all_faces = [vertices], [faces]
    for ii in range(n_pieces):
        angle = 2 * np.pi * (ii + rng.uniform(0, 0.5)) / n_pieces
        center = [170 * np.sin(angle), rng.uniform(-120, 120), 170 * np.cos(angle)]
        all_faces.append(piece + sum(map(len, all_vertices)))
        all_vertices.append(points * rng.uniform(8, 25, size=3) + center)
    return np.concatenate(all_vertices), np.concatenate(all_faces)


def _bumpy(vertices, faces, rng):
    """Add bumps of a few mm, as when the scanner sees the hood or loses focus."""
    outwards = vertices - vertices.mean(0)
    outwards /= np.linalg.norm(outwards, axis=1, keepdims=True)
    bumps = 3 * _smooth_noise(vertices, 6, rng) + rng.normal(size=len(vertices))
    return vertices + bumps[:, None] * outwards, faces


def _slipped(vertices, faces, rng, drift=25.0):
    """Shift the head while walking around it, leaving a step behind one ear."""
    turn = (np.arctan2(vertices[:, 0], vertices[:, 2]) - 2.2) % (2 * np.pi)
    turn /= 2 * np.pi
    crossing = np.ptp(turn[faces], axis=1) > 0.5
    # the surface is torn where the end of the turn meets its start
    shift = drift * (turn - 0.5)[:, None] * np.array([0.6, 0.5, 0.6])
    return vertices + shift, faces[~crossing]


# What is wrong with each scan. test_end_to_end.py shows how the pipeline copes with it
SCANS = {
    "good": "head and neck, a few degrees and centimeters away from the headcase",
    "upside_down": "good scan, turned upside down",
    "backwards": "good scan, facing the back of the headcase",
    "shoulders": "scan that includes the shoulders and the upper chest",
    "debris": "good scan, with small pieces floating around the head",
    "holes": "good scan, with small holes",
    "no_crown": "the scanner never saw the top of the head",
    "no_back": "the scanner never saw the back of the head",
    "bumpy": "rough surface, with bumps of a few mm",
    "slipped": "the head moved during the scan, so the surface does not join up",
}


def _rotation(degrees):
    """Rotation matrix from the angles around x, y, and z."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    )


def make_scan(name="good", seed=0, n_vertices=10000):
    """Make one of the scans listed in SCANS.

    Parameters
    ----------
    name : str
        One of the keys of SCANS.
    seed : int
        Shape of the head, pose, and position of the defects.
    n_vertices : int
        Approximate number of vertices.

    Returns
    -------
    scan : Scan
        `scan.vertices` (mm), `scan.faces`, and `scan.to_headcase`, the 4x4 matrix that
        a perfect alignment would find.
    """
    if name not in SCANS:
        raise ValueError("name must be one of {}, not {!r}".format(list(SCANS), name))
    rng = np.random.default_rng([seed, list(SCANS).index(name)])
    bottom = SHOULDERS_END if name == "shoulders" else NECK_END
    vertices, faces = make_head(seed, n_vertices, bottom)
    if name == "debris":
        vertices, faces = _with_debris(vertices, faces, rng)
    elif name == "holes":
        vertices, faces = _with_holes(vertices, faces, rng)
    elif name == "no_crown":
        vertices, faces = _select(vertices, faces, vertices[:, 1] < 85)
    elif name == "no_back":
        vertices, faces = _select(vertices, faces, vertices[:, 2] > -10)
    elif name == "bumpy":
        vertices, faces = _bumpy(vertices, faces, rng)
    elif name == "slipped":
        vertices, faces = _slipped(vertices, faces, rng)
    # noise of the sensor
    vertices = vertices + rng.normal(scale=0.2, size=vertices.shape)

    rotation = _rotation(rng.uniform(-10, 10, 3))
    if name == "upside_down":
        rotation = _rotation([0, 0, 180]) @ rotation
    elif name == "backwards":
        rotation = _rotation([0, 180, 0]) @ rotation
    translation = rng.uniform(-30, 30, 3)
    to_headcase = np.eye(4)
    to_headcase[:3, :3] = rotation.T
    to_headcase[:3, 3] = -rotation.T @ translation
    return Scan(vertices @ rotation.T + translation, faces, to_headcase)


def alignment_error(scan, matrix):
    """Mean distance (mm) between the head aligned with `matrix` and the true position.

    Only the vertices that belong in the headcase are used, not the shoulders.
    """
    points = np.c_[scan.vertices, np.ones(len(scan.vertices))]
    true = points @ scan.to_headcase.T
    found = points @ np.asarray(matrix).T
    head = true[:, 1] > NECK_END
    return np.linalg.norm((found - true)[head, :3], axis=1).mean()


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def write_ply(path, scan):
    """Write the scan in mm, like the output of the cleaning step (01cleaned.ply)."""
    vertex = np.zeros(len(scan.vertices), dtype=[(axis, "<f4") for axis in "xyz"])
    for axis, values in zip("xyz", scan.vertices.T):
        vertex[axis] = values
    face = np.zeros(len(scan.faces), dtype=[("n", "u1"), ("vertex_indices", "<i4", 3)])
    face["n"] = 3
    face["vertex_indices"] = scan.faces
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "element vertex {}\nproperty float x\nproperty float y\nproperty float z\n"
        "element face {}\nproperty list uchar int vertex_indices\nend_header\n"
    ).format(len(vertex), len(face))
    with open(path, "wb") as f:
        f.write(header.encode() + vertex.tobytes() + face.tobytes())


def write_zip(path, scan):
    """Write the scan in meters as Model.obj in a zip file, like the Scanner app."""
    obj = io.StringIO()
    np.savetxt(obj, scan.vertices / 1000, fmt="v %.6f %.6f %.6f")
    np.savetxt(obj, scan.faces + 1, fmt="f %d %d %d")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as pkg:
        pkg.writestr("Model.obj", obj.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write synthetic head scans.")
    parser.add_argument("directory", help="where to write the scans (<name>.zip)")
    parser.add_argument("names", nargs="*", help="scans to write: " + ", ".join(SCANS))
    parser.add_argument("--seed", type=int, default=0, help="shape and pose of the head")
    args = parser.parse_args()
    os.makedirs(args.directory, exist_ok=True)
    for scan_name in args.names or SCANS:
        out = os.path.join(args.directory, scan_name + ".zip")
        write_zip(out, make_scan(scan_name, args.seed))
        print("{}: {}".format(out, SCANS[scan_name]))
