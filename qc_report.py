"""Quality-control report for a generated headcase.

The report is a single self-contained HTML file showing how the aligned head model
sits inside the headcase, together with some automatic checks (alignment score, head
size, head poking through the headcase, thin walls). It is meant to be looked at
*before* starting a 3D print.

Coordinate system of the headcase models (mm): x is left-right, y points towards the
top of the head, z points towards the face.
"""

import base64
import datetime
import html
import io
import os
import re
import sys

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

# Colors
INK = "#191919"
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#c2c2c2"
CRITICAL = "#dc3c3d"
SEQUENTIAL = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]

# Checks
MAX_WALL_SHOWN = 15.0  # mm, upper limit of the wall thickness color scale
MIN_WALL = 2.0  # mm, thinner walls behind the head are flagged
MIN_POKE_AREA = 100.0  # mm^2, smaller areas of head outside the headcase are ignored
BOTTOM_MARGIN = 40.0  # mm, ignore this much above the bottom (the neck exits there)
# Plausible ranges for an adult head measured with swim cap (mm). Values outside
# these ranges usually mean that the scan has the wrong scale or was badly cropped.
PLAUSIBLE = dict(circumference=(480, 660), breadth=(125, 185), length=(160, 230))

# name -> (image right, image up, towards the viewer)
VIEWS = {
    "Front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "Back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "Side (+x)": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "Side (-x)": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "Top": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "Bottom": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}


def read_stl(path):
    """Read a binary or ASCII STL file. Returns triangles with shape (n, 3, 3)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if len(data) == 84 + 50 * n:
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data[84:], dtype=dtype)["v"].astype(float)
    number = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    text = data.decode("ascii", "ignore")
    verts = re.findall(
        r"vertex\s+" + r"\s+".join([number] * 3), text, flags=re.IGNORECASE
    )
    if len(verts) == 0:
        if re.match(r"^\s*solid\b", text, flags=re.IGNORECASE) and re.search(
            r"\bendsolid\b", text, flags=re.IGNORECASE
        ):
            return np.zeros((0, 3, 3))
        raise ValueError("Cannot read {} as an STL file".format(path))
    if len(verts) % 3:
        raise ValueError("Cannot read {} as an STL file".format(path))
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def triangle_normals_areas(tris):
    """Unit normals (n, 3) and areas (n,) of triangles."""
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = norm / 2.0
    normals = cross / np.maximum(norm, 1e-12)[:, None]
    return normals, areas


def sample_surface(tris, n_samples, rng):
    """Sample points uniformly on a triangle mesh. Returns points and normals."""
    normals, areas = triangle_normals_areas(tris)
    if not (areas.sum() > 0):
        raise ValueError("The mesh has no surface")
    index = rng.choice(len(tris), n_samples, p=areas / areas.sum())
    uv = rng.random_sample((n_samples, 2))
    flip = uv.sum(1) > 1
    uv[flip] = 1 - uv[flip]
    t = tris[index]
    points = (
        t[:, 0]
        + uv[:, :1] * (t[:, 1] - t[:, 0])
        + uv[:, 1:] * (t[:, 2] - t[:, 0])
    )
    return points, normals[index]


class SignedDistance:
    """Approximate signed distance to a closed mesh (negative inside).

    The mesh is densely sampled; the distance is the distance to the closest sample,
    and the sign is given by the normals of the closest samples. Accuracy is about
    the spacing of the samples (less than 1 mm with the default settings).
    """

    def __init__(self, tris, rng, n_samples=400000):
        self.points, self.normals = sample_surface(tris, n_samples, rng)
        self.tree = cKDTree(self.points)

    def __call__(self, query, k=6):
        dist, index = self.tree.query(query, k=k, workers=-1)
        if k == 1:
            dist, index = dist[:, None], index[:, None]
        offset = query[:, None, :] - self.points[index]
        side = np.einsum("nkj,nkj->nk", offset, self.normals[index])
        # closest samples count more
        weight = 1.0 / np.maximum(dist, 1e-6) ** 2
        sign = np.where((side * weight).sum(1) < 0, -1.0, 1.0)
        return sign * dist[:, 0]


def split_bodies(tris):
    """Split triangles (n, 3, 3) into connected bodies (triangles sharing vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(tris) == 0:
        return []
    _, index = np.unique(tris.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    n = index.max() + 1
    rows = np.concatenate([index[:, 0], index[:, 1]])
    cols = np.concatenate([index[:, 1], index[:, 2]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    tri_labels = labels[index[:, 0]]
    return [tris[tri_labels == label] for label in np.unique(tri_labels)]


def _hex_to_rgb(color):
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0


def render_view(points, normals, rgb, view, center, half_size, pixels=340):
    """Orthographic shaded rendering of surface samples.

    Returns an image (pixels, pixels, 3) and a depth buffer (larger is closer to the
    viewer, -inf where nothing was drawn). `view` is the name of one of the VIEWS
    or a tuple (image right, image up, towards the viewer).
    """
    if isinstance(view, str):
        view = VIEWS[view]
    right, up, near = [np.array(v, dtype=float) for v in view]
    rel = points - center
    ix = np.floor((rel @ right + half_size) / (2 * half_size) * pixels).astype(int)
    iy = np.floor((half_size - rel @ up) / (2 * half_size) * pixels).astype(int)
    depth = rel @ near
    light = near + 0.35 * up + 0.25 * right
    light /= np.linalg.norm(light)
    shade = 0.4 + 0.6 * np.clip(normals @ light, 0, 1)

    ok = (ix >= 0) & (ix < pixels) & (iy >= 0) & (iy < pixels)
    order = np.argsort(depth[ok])  # the closest sample is written last
    ix, iy = ix[ok][order], iy[ok][order]
    image = np.ones((pixels, pixels, 3))
    zbuf = np.full((pixels, pixels), -np.inf)
    image[iy, ix] = (rgb[ok] * shade[ok][:, None])[order]
    zbuf[iy, ix] = depth[ok][order]

    # Fill isolated 1-2 pixel sampling pinholes (where samples missed the front
    # surface and fell through to a far backface or background) without blurring
    # silhouettes or step edges (which have at most 3-5 closer neighbors).
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for _ in range(2):
        center_z = zbuf[1:-1, 1:-1]
        nbr_z = np.stack(
            [
                zbuf[1 + dy : pixels - 1 + dy, 1 + dx : pixels - 1 + dx]
                for dy, dx in offsets
            ]
        )
        nbr_img = np.stack(
            [
                image[1 + dy : pixels - 1 + dy, 1 + dx : pixels - 1 + dx]
                for dy, dx in offsets
            ]
        )
        closer = np.isfinite(nbr_z) & (nbr_z > center_z[None] + 5.0)
        n_closer = closer.sum(0)
        fill = n_closer >= 6
        if not fill.any():
            break
        safe_count = np.maximum(n_closer, 1)
        image[1:-1, 1:-1][fill] = (
            (nbr_img * closer[..., None]).sum(0)[fill] / safe_count[fill, None]
        )
        zbuf[1:-1, 1:-1][fill] = (
            np.where(closer, nbr_z, 0.0).sum(0)[fill] / safe_count[fill]
        )
    return image, zbuf


def head_measurements(points):
    """Approximate head size from surface samples of the aligned head model.

    The head circumference is the largest perimeter of the convex hull of horizontal
    slabs of the head, between 30 and 100 mm below the top of the head (a tape
    measure follows the convex hull). Breadth and length are the extent of that slab.
    """
    top = np.percentile(points[:, 1], 99.9)
    best = None
    for below in np.arange(30.0, 100.1, 5.0):
        slab = points[np.abs(points[:, 1] - (top - below)) < 2.5][:, [0, 2]]
        if len(slab) < 20:
            continue
        try:
            hull = ConvexHull(slab)
        except Exception:
            continue
        ring = slab[hull.vertices]
        perimeter = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum()
        if best is None or perimeter > best["circumference"]:
            best = dict(
                circumference=float(perimeter),
                breadth=float(np.ptp(slab[:, 0])),
                length=float(np.ptp(slab[:, 1])),
                mm_below_top=float(below),
            )
    return best


def analyze_fit(
    head_points, case_tris, customization_tris, rng, expand_head_model=0.0
):
    """Classify surface samples of the head with respect to the headcase.

    Returns
    -------
    wall : array (n,)
        Thickness (mm) of headcase material between the head and the closest outer
        surface of the headcase. NaN where the head is not covered by the headcase.
    poke : boolean array (n,)
        True where the head sticks out of the back half of the headcase.
    back : boolean array (n,)
        True for the samples in the back half of the headcase, above the neck.
    """
    case_distance = SignedDistance(case_tris, rng)
    signed = case_distance(head_points) + float(expand_head_model)
    removed = np.zeros(len(head_points), dtype=bool)
    if customization_tris is not None and (
        triangle_normals_areas(customization_tris)[1].sum() > 0
    ):
        # only the points inside the bounding box can be inside the customizations
        corners = customization_tris.reshape(-1, 3)
        inside_box = np.all(
            (head_points >= corners.min(0)) & (head_points <= corners.max(0)), axis=1
        )
        if inside_box.any():
            # The customizations are several closed bodies that overlap. The sign of
            # the distance to the closest surface is only valid for one closed body,
            # so each body is tested on its own.
            inside = np.zeros(inside_box.sum(), dtype=bool)
            for body in split_bodies(customization_tris):
                if not (triangle_normals_areas(body)[1].sum() > 0):
                    continue
                distance = SignedDistance(body, rng, n_samples=100000)
                inside |= distance(head_points[inside_box]) < 0
            removed[inside_box] = inside
    covered = (signed < 0) & ~removed
    wall = np.where(covered, -signed, np.nan)
    # In the back half of the headcase the only opening is at the bottom (neck).
    # A head that sticks out anywhere else is too big or misaligned.
    # The bottom is taken from a low percentile of the surface samples and not from
    # the vertices: stray tiny/zero-area components far below the model (as in
    # s64.stl) are ignored deterministically.
    bottom = float(np.percentile(case_distance.points[:, 1], 0.01))
    back = (head_points[:, 2] < 0) & (head_points[:, 1] > bottom + BOTTOM_MARGIN)
    poke = back & (signed > 0.5) & ~removed
    return wall, poke, back


def _new_figure(figsize):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def _figure_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor="white")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _grid(images):
    fig = _new_figure((10.5, 7.3))
    axes = fig.subplots(2, 3)
    for ax, (name, image) in zip(axes.ravel(), images.items()):
        ax.imshow(np.clip(image, 0, 1), interpolation="bilinear")
        ax.set_title(name, fontsize=11, color=INK)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.12, wspace=0.03)
    return fig


def figure_overview(head, case, center, half_size):
    """Head model (gray) seen through the translucent headcase block (blue)."""
    images = {}
    head_rgb = np.tile(_hex_to_rgb("#b9b9b9"), (len(head[0]), 1))
    case_rgb = np.tile(_hex_to_rgb(BLUE), (len(case[0]), 1))
    for view in VIEWS:
        h_img, h_z = render_view(head[0], head[1], head_rgb, view, center, half_size)
        c_img, c_z = render_view(case[0], case[1], case_rgb, view, center, half_size)
        in_front = (c_z > h_z)[..., None]
        images[view] = np.where(in_front, 0.3 * c_img + 0.7 * h_img, h_img)
    fig = _grid(images)
    fig.text(
        0.5,
        0.04,
        "Gray: aligned head model. Blue: headcase block before carving (translucent).\n"
        "The face should look out of the opening at the front, the top of the head "
        "should point up.",
        ha="center",
        fontsize=10,
        color="#666666",
    )
    return fig


def figure_wall(head, wall, poke, center, half_size):
    """Head model colored by the thickness of the headcase wall around it."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Patch

    cmap = LinearSegmentedColormap.from_list("wall", SEQUENTIAL)
    norm = Normalize(0, MAX_WALL_SHOWN)
    rgb = cmap(norm(np.nan_to_num(wall)))[:, :3]
    rgb[np.isnan(wall)] = _hex_to_rgb(GRAY)
    rgb[poke] = _hex_to_rgb(CRITICAL)
    images = {
        view: render_view(head[0], head[1], rgb, view, center, half_size)[0]
        for view in VIEWS
    }
    fig = _grid(images)
    cax = fig.add_axes([0.08, 0.075, 0.38, 0.022])
    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
    )
    cbar.set_label(
        "Headcase wall thickness around the head (mm, {:g} or more is lightest)".format(
            MAX_WALL_SHOWN
        ),
        fontsize=9,
        color="#666666",
    )
    cbar.ax.tick_params(labelsize=8, colors="#666666")
    cbar.outline.set_visible(False)
    fig.legend(
        handles=[
            Patch(color=GRAY, label="Not covered (openings, customizations)"),
            Patch(color=CRITICAL, label="Head sticks out of the headcase"),
        ],
        loc="lower right",
        bbox_to_anchor=(0.97, 0.02),
        fontsize=9,
        frameon=False,
        labelcolor="#666666",
    )
    return fig


# Blender rotates the parts before saving them, so that they lie flat on the print bed
# (see blender_code.py). For each part: the directions, in the coordinates of the saved
# file, that point to the top of the head, to the face, and out of the carved side
# (towards a viewer looking into the head cavity).
PART_ORIENTATIONS = dict(
    front=((0, 0, -1), (0, 1, 0), (0, -1, 0)),
    back=((0, 0, -1), (0, 1, 0), (0, 1, 0)),
    front_bottom=((0, 0, -1), (0, 1, 0), (0, -1, 0)),
    back_bottom=((0, 0, -1), (0, 1, 0), (0, 1, 0)),
    front_top=((0, 1, 0), (0, 0, 1), (0, -1, 0)),
    back_top=((0, -1, 0), (0, 0, -1), (0, 1, 0)),
)


def figure_parts(parts_tris, rng):
    """The generated parts as they will be printed, each seen from its two sides.

    Every part is shown along its thinnest dimension: once looking at the flat face
    where it was cut from the other parts (the carved side, where the head sits), and
    once from the opposite side (the outside, which touches the head coil).
    """
    if not parts_tris:
        return _new_figure((10.5, 1.0))
    images = []
    for name, tris in parts_tris.items():
        points, normals = sample_surface(tris, 1200000, rng)
        low, high = points.min(0), points.max(0)
        center, extent = (low + high) / 2, high - low
        head_up, head_front, carved_near = PART_ORIENTATIONS.get(
            os.path.splitext(os.path.basename(name))[0], (None, None, None)
        )
        if carved_near is not None:
            near = np.array(carved_near, dtype=float)
            thin = int(np.argmax(np.abs(near)))
        else:
            thin = int(np.argmin(extent))
            # fallback for custom part names: the cut face is usually flat
            at_low = np.mean(points[:, thin] < low[thin] + 0.5)
            at_high = np.mean(points[:, thin] > high[thin] - 0.5)
            near = np.zeros(3)
            near[thin] = -1.0 if at_low > at_high else 1.0
        others = [axis for axis in range(3) if axis != thin]
        up_axis = max(others, key=lambda axis: extent[axis])
        up = np.zeros(3)
        up[up_axis] = 1.0
        # show the part with the top of the head up (or the face up, when looking
        # along the vertical axis of the head)
        for direction in (head_up, head_front):
            if direction is not None and direction[thin] == 0:
                up = np.array(direction, dtype=float)
                break
        rgb = np.tile(_hex_to_rgb(BLUE), (len(points), 1))
        for label, direction in (("carved side", near), ("outside", -near)):
            view = (np.cross(up, direction), up, direction)
            image, _ = render_view(
                points, normals, rgb, view, center, 0.53 * extent.max(), pixels=300
            )
            images.append(("{}: {}".format(name, label), image))

    ncols = 4 if len(images) > 4 else 2
    nrows = int(np.ceil(len(images) / ncols))
    fig = _new_figure((10.5, 10.5 / ncols * nrows + 0.3))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, image) in zip(axes.ravel(), images):
        ax.imshow(np.clip(image, 0, 1), interpolation="bilinear")
        ax.set_title(title, fontsize=11 if ncols == 2 else 9, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.03)
    return fig


def figure_slices(head_points, case_points, custom_points, center):
    """Outlines of head, headcase and customizations on three orthogonal planes."""
    planes = [
        ("Midline slice (x = 0)", 0, 0.0, 2, 1, "z (back - front)", "y (bottom - top)"),
        (
            "Slice across the ears (z = {:.0f})".format(center[2] + 0.0),
            2,
            center[2],
            0,
            1,
            "x (left - right)",
            "y (bottom - top)",
        ),
        (
            "Horizontal slice (y = {:.0f})".format(center[1] + 0.0),
            1,
            center[1],
            0,
            2,
            "x (left - right)",
            "z (back - front)",
        ),
    ]
    series = [("Headcase block", case_points, BLUE), ("Head model", head_points, INK)]
    if custom_points is not None:
        series.insert(1, ("Customizations (removed)", custom_points, ORANGE))
    fig = _new_figure((10.5, 4.3))
    axes = fig.subplots(1, 3)
    for ax, (title, axis, value, a, b, xlabel, ylabel) in zip(axes, planes):
        for label, points, color in series:
            sel = np.abs(points[:, axis] - value) < 1.0
            ax.scatter(
                points[sel, a], points[sel, b], s=1.5, color=color, linewidths=0,
                label=label, rasterized=True,
            )
        ax.set_aspect("equal")
        ax.set_xlim(-150, 150)
        ax.set_ylim(-150, 150)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xlabel(xlabel + " (mm)", fontsize=9, color="#666666")
        ax.set_ylabel(ylabel + " (mm)", fontsize=9, color="#666666")
        ax.tick_params(labelsize=8, colors="#666666")
        ax.grid(color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(GRAY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(series), frameon=False,
        fontsize=9, markerscale=6, labelcolor="#666666",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def _table(rows):
    cells = "".join(
        "<tr><th>{}</th><td>{}</td></tr>".format(html.escape(str(k)), v)
        for k, v in rows
    )
    return "<table>{}</table>".format(cells)


CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
  color: #191919; background: #f9f9f9; margin: 0; }
main { max-width: 1000px; margin: 0 auto; padding: 24px; }
h1 { font-size: 24px; margin-bottom: 4px; }
h2 { font-size: 18px; margin-top: 36px; }
p.sub { color: #666666; margin-top: 0; }
.banner { border-radius: 8px; padding: 14px 18px; margin: 18px 0; background: #fff;
  border: 1px solid #c2c2c2; border-left-width: 8px; }
.banner.ok { border-left-color: #0aac23; }
.banner.check { border-left-color: #dc3c3d; }
.banner strong { font-size: 17px; }
.banner ul { margin: 8px 0 0 0; padding-left: 20px; }
table { border-collapse: collapse; background: #fff; }
th, td { text-align: left; padding: 6px 14px; border: 1px solid #e7e7e7;
  font-size: 14px; vertical-align: top; }
th { font-weight: 600; white-space: nowrap; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
img { max-width: 100%; background: #fff; border: 1px solid #e7e7e7;
  border-radius: 8px; }
.note { color: #666666; font-size: 14px; max-width: 760px; }
code { background: #efefef; padding: 1px 4px; border-radius: 3px; }
"""


def write_qc_report(
    report_path,
    scanfile,
    casefile,
    customizations=None,
    parts=None,
    params=None,
    alignment=None,
    seed=0,
    expand_head_model=0.0,
):
    """Write the QC report (HTML) for a headcase.

    Parameters
    ----------
    report_path : str
        Path of the HTML file to write.
    scanfile : str
        Cleaned and aligned head model (stl).
    casefile : str
        Model of the headcase block for the head coil (stl).
    customizations : str or None
        Customizations file (stl).
    parts : dict or None
        Name -> path of the generated parts of the headcase (stl).
    params : dict or None
        Parameters of the pipeline, shown in the report.
    alignment : dict or None
        Information on the automatic alignment (as stored in `alignment.json`).

    Returns
    -------
    summary : dict
        Measurements and list of warnings (`summary["warnings"]`).
    """
    rng = np.random.RandomState(seed)
    head_tris = read_stl(scanfile)
    case_tris = read_stl(casefile)
    custom_tris = read_stl(customizations) if customizations else None
    if custom_tris is not None and not (
        triangle_normals_areas(custom_tris)[1].sum() > 0
    ):
        custom_tris = None

    head = sample_surface(head_tris, 2000000, rng)
    case = sample_surface(case_tris, 2000000, rng)
    custom_points = None
    if custom_tris is not None:
        custom_points = sample_surface(custom_tris, 400000, rng)[0]

    warnings = []
    summary = dict(warnings=warnings)

    # --- alignment
    if alignment is not None and alignment.get("suspect"):
        score = alignment["final_score"]
        threshold = alignment["suspect_threshold"]
        inlier_frac = alignment.get("inlier_fraction")
        min_frac = alignment.get("min_inlier_fraction", 0.25)
        low_inliers = inlier_frac is not None and not (inlier_frac >= min_frac)
        if not (score <= threshold) or not low_inliers:
            warnings.append(
                "The alignment score ({:.2f}) is higher than {:g}: the head model is "
                "probably not aligned correctly.".format(score, threshold)
            )
        if low_inliers:
            warnings.append(
                "Only {:.0f}% of the scan fits the head model (expected at least "
                "{:.0f}%): check the alignment and scale of the head model.".format(
                    100 * inlier_frac, 100 * min_frac
                )
            )

    # --- size of the head
    measures = head_measurements(head[0])
    summary["measurements"] = measures
    if measures is None:
        warnings.append("Could not measure the head model.")
    else:
        for key, (low, high) in PLAUSIBLE.items():
            if not low <= measures[key] <= high:
                warnings.append(
                    "Head {} is {:.0f} mm, outside the expected range ({}-{} mm). "
                    "Check the scale and the alignment of the head model.".format(
                        key, measures[key], low, high
                    )
                )

    # --- fit of the head in the headcase
    # computed on a subset of the samples to keep the report fast
    n_fit = 300000
    fit_points = head[0][:n_fit]
    wall, poke, back = analyze_fit(
        fit_points,
        case_tris,
        custom_tris,
        rng,
        expand_head_model=expand_head_model,
    )
    _, head_areas = triangle_normals_areas(head_tris)
    area_per_sample = head_areas.sum() / len(fit_points)
    poke_area = float(poke.sum() * area_per_sample)
    covered_fraction = float(np.mean(~np.isnan(wall)))
    back_wall = wall[back & ~np.isnan(wall)]
    thinnest = float(np.percentile(back_wall, 0.1)) if len(back_wall) else None
    summary.update(
        poke_area_mm2=poke_area, covered_fraction=covered_fraction,
        thinnest_back_wall_mm=thinnest,
    )
    if covered_fraction < 0.2:
        warnings.append(
            "Only {:.0f}% of the head model is inside the headcase.".format(
                100 * covered_fraction
            )
        )
    if poke_area > MIN_POKE_AREA:
        warnings.append(
            "The head model sticks out of the back half of the headcase "
            "({:.1f} cm², shown in red). The head is too big for this head coil or "
            "it is not aligned correctly.".format(poke_area / 100)
        )
    elif thinnest is not None and thinnest < MIN_WALL:
        warnings.append(
            "The headcase wall behind the head is very thin ({:.1f} mm). It may "
            "break or the head may not fit in the head coil.".format(thinnest)
        )

    # --- generated parts
    part_rows = []
    parts_tris = {}
    for name, path in sorted((parts or {}).items()):
        try:
            tris = read_stl(path)
        except Exception as e:  # report unreadable parts instead of crashing
            tris = np.zeros((0, 3, 3))
            print("Cannot read {}: {}".format(path, e), file=sys.stderr)
        if (
            len(tris) == 0
            or not np.all(np.isfinite(tris))
            or not (triangle_normals_areas(tris)[1].sum() > 0)
        ):
            # no triangles, or only degenerate ones
            warnings.append("The part {} is empty.".format(name))
            part_rows.append((name, 0, "-"))
        else:
            parts_tris[name] = tris
            bodies = [
                b for b in split_bodies(tris) if triangle_normals_areas(b)[1].sum() > 0
            ]
            if len(bodies) > 1:
                warnings.append(
                    "The part {} consists of {} disconnected pieces.".format(
                        name, len(bodies)
                    )
                )
            size = np.ptp(tris.reshape(-1, 3), axis=0)
            part_rows.append((name, len(tris), "{:.0f} × {:.0f} × {:.0f}".format(*size)))

    # --- figures
    # robust bounds of the surface samples: ignore stray tiny/zero-area components
    center = (
        np.percentile(case[0], 0.01, axis=0) + np.percentile(case[0], 99.99, axis=0)
    ) / 2
    center = np.round(center)
    half_size = 150.0
    # every rendered sample takes the values of the closest analyzed sample
    nearest = cKDTree(fit_points).query(head[0], workers=-1)[1]
    figures = [
        (
            "Head model inside the headcase",
            figure_overview(head, case, center, half_size),
            "",
        ),
        (
            "Slices",
            figure_slices(head[0], case[0], custom_points, center),
            "The head model is carved out of the headcase block wherever the two "
            "overlap. The customizations are removed as well.",
        ),
        (
            "Wall thickness",
            figure_wall(head, wall[nearest], poke[nearest], center, half_size),
            "Distance between the surface of the head model and the closest outer "
            "surface of the headcase. Thin walls are expected around the openings "
            "(face, neck, ears), not at the back or at the top of the head.",
        ),
    ]

    if parts_tris:
        figures.append(
            (
                "Parts to print",
                figure_parts(parts_tris, rng),
                "The generated parts, shown with the top of the head up (for the top "
                "parts of a four-part headcase: with the face up). The carved "
                "side shows the imprint of the head and the removed customizations; "
                "the outside is the surface that touches the head coil.",
            )
        )

    # --- html
    def esc(value):
        return html.escape(str(value))

    out = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"]
    out.append("<title>Headcase QC report</title><style>{}</style></head>".format(CSS))
    out.append("<body><main><h1>Headcase QC report</h1>")
    out.append(
        "<p class='sub'>{} &middot; {}</p>".format(
            esc(os.path.basename(str((params or {}).get("output") or scanfile))),
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        )
    )
    if warnings:
        items = "".join("<li>{}</li>".format(esc(w)) for w in warnings)
        out.append(
            "<div class='banner check'><strong>&#9888; Check before printing"
            "</strong><ul>{}</ul></div>".format(items)
        )
    else:
        out.append(
            "<div class='banner ok'><strong>&#10003; No problems detected</strong>"
            "<br>The automatic checks passed. Please still look at the images below "
            "before printing.</div>"
        )

    rows = []
    if measures is not None:
        rows += [
            ("Head circumference", "{:.0f} mm".format(measures["circumference"])),
            ("Head breadth (left-right)", "{:.0f} mm".format(measures["breadth"])),
            ("Head length (back-front)", "{:.0f} mm".format(measures["length"])),
        ]
    rows += [
        ("Head surface inside the headcase", "{:.0f}%".format(100 * covered_fraction)),
        ("Head sticking out at the back", "{:.1f} cm²".format(poke_area / 100)),
        (
            "Thinnest wall behind the head",
            "-" if thinnest is None else "{:.1f} mm".format(thinnest),
        ),
    ]
    if alignment is not None:
        if "inlier_fraction" in alignment and "untrimmed_score" in alignment:
            score_text = (
                "{:.2f} ({:.0f}% head inliers; all vertices: {:.2f}; "
                "flagged above {:g})".format(
                    alignment["final_score"],
                    100 * alignment["inlier_fraction"],
                    alignment["untrimmed_score"],
                    alignment["suspect_threshold"],
                )
            )
        else:
            score_text = "{:.2f} (flagged above {:g})".format(
                alignment["final_score"], alignment["suspect_threshold"]
            )
        rows.append(("Alignment score (lower is better)", score_text))
        if alignment.get("selected_start") is not None:
            rows.append(
                (
                    "Alignment start",
                    "{} (of {})".format(
                        esc(alignment.get("selected_start")),
                        esc(alignment.get("n_starts")),
                    ),
                )
            )
    else:
        rows.append(("Alignment score", "not available (alignment was not run)"))
    out.append("<h2>Checks</h2>" + _table(rows))
    out.append(
        "<p class='note'>The head size is measured on the head model at the level "
        "where the head is largest, and includes swim cap and hair. Compare it with "
        "a tape measure or caliper measurement of the participant: a difference of "
        "more than a few mm means that the scan has the wrong scale.</p>"
    )

    for title, fig, note in figures:
        out.append("<h2>{}</h2>".format(esc(title)))
        out.append(
            "<img alt='{}' src='data:image/png;base64,{}'>".format(
                esc(title), _figure_to_base64(fig)
            )
        )
        if note:
            out.append("<p class='note'>{}</p>".format(esc(note)))

    if part_rows:
        out.append("<h2>Generated parts</h2><table><tr><th>Part</th>")
        out.append("<th>Triangles</th><th>Size (mm)</th></tr>")
        for name, n_tris, size in part_rows:
            out.append(
                "<tr><td>{}</td><td class='num'>{}</td><td class='num'>{}</td>"
                "</tr>".format(esc(name), n_tris, size)
            )
        out.append("</table>")

    if params:
        out.append("<h2>Parameters</h2>")
        out.append(_table([(k, esc(v)) for k, v in params.items()]))
    if alignment is not None and alignment.get("candidates"):
        out.append("<h2>Alignment starts</h2><details><summary>Scores of all the ")
        out.append("starting orientations</summary><table>")
        out.append("<tr><th>Start</th><th>Coarse score</th></tr>")
        for cand in alignment["candidates"]:
            cscore = cand["coarse_score"]
            cscore_str = "-" if cscore is None else "{:.3f}".format(cscore)
            out.append(
                "<tr><td>{}</td><td class='num'>{}</td></tr>".format(
                    esc(cand["start"]), cscore_str
                )
            )
        out.append("</table></details>")
    out.append("</main></body></html>")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return summary
