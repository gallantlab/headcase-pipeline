# The presence of this file makes pytest add the repository root to sys.path.
import os
import struct

import numpy as np

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def stl_path(name):
    return os.path.join(REPO_ROOT, "stls", name)


def icosphere(subdivisions=4):
    t = (1 + 5**0.5) / 2
    verts = np.array(
        [
            (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
            (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
        ],
        dtype=float,
    )
    faces = np.array(
        [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9),
            (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
            (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
            (8, 6, 7), (9, 8, 1),
        ]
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
