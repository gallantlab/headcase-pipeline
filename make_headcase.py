"""Generate an MRI-compatible headcase from a 3D head model acquired with a Structure Sensor."""

import argparse
import json
import os
import shutil
import subprocess as sp
import sys
import zipfile
from importlib.metadata import version as package_version
from tempfile import NamedTemporaryFile as Temp
from tempfile import mkdtemp

from packaging.version import Version

from blender_code import blender_carve_model_template

cwd, _ = os.path.split(__file__)
DEFAULT_CUSTOMIZATIONS = os.path.join(cwd, "stls", "default_customizations.stl")
BACKENDS = ("blender", "manifold")


def _call_blender(code):
    """Call blender, while running the given code.

    Raises a RuntimeError if Blender cannot be run or if the code fails.
    """
    with Temp(mode="w", suffix=".py") as tf:
        tf.write(code)
        tf.flush()
        # --python-exit-code makes blender return an error if the script fails
        # (otherwise blender returns 0 even when the script raises an exception)
        cmd = ["blender", "-b", "--python-exit-code", "1", "-P", tf.name]
        try:
            returncode = sp.call(cmd)
        except FileNotFoundError:
            raise RuntimeError(
                "Cannot find the `blender` executable. Blender 2.79 needs to be "
                "installed and available in the PATH."
            )
    if returncode != 0:
        raise RuntimeError(
            "Blender failed while generating the headcase (exit code {}). See the "
            "messages printed by Blender above.".format(returncode)
        )


def _check_file(path, description):
    if not os.path.isfile(path):
        raise FileNotFoundError("{} not found: {}".format(description, path))


def _check_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(
            "backend must be one of {}, not {!r}".format(BACKENDS, backend)
        )
    if backend == "manifold":
        try:
            import manifold3d  # noqa: F401
        except ImportError:
            raise RuntimeError(
                "The `manifold` backend requires the `manifold3d` Python package "
                "(install it with `pip install manifold3d`, or use `--backend blender`)."
            )


def _find_obj(directory):
    """Find the obj file of the head model in an unzipped directory."""
    objs = []
    for root, _, files in os.walk(directory):
        if "__MACOSX" in os.path.relpath(root, directory).split(os.sep):
            continue
        objs += [
            os.path.join(root, f)
            for f in files
            if f.lower().endswith(".obj") and not f.startswith(".")
        ]
    if len(objs) == 0:
        raise FileNotFoundError("The zip file does not contain any .obj file")
    model_objs = [o for o in objs if os.path.basename(o) == "Model.obj"]
    if len(model_objs) == 1:
        return model_objs[0]
    if len(objs) > 1:
        raise ValueError(
            "The zip file contains more than one .obj file: {}".format(
                [os.path.relpath(o, directory) for o in sorted(objs)]
            )
        )
    return objs[0]


def meshlab_filter(ms):
    """Apply mesh filters to clean and process a 3D model using PyMeshLab."""
    import pymeshlab

    # PyMeshLab >= 2023.12 renamed Percentage/AbsoluteValue to PercentageValue/PureValue
    percentage = getattr(pymeshlab, "PercentageValue", None) or pymeshlab.Percentage
    pure_value = getattr(pymeshlab, "PureValue", None) or pymeshlab.AbsoluteValue

    # "Transform: Move, Translate, Center"
    ms.apply_filter(filter_name="compute_matrix_from_translation")
    # "Transform: Rotate"
    ms.apply_filter(
        filter_name="compute_matrix_from_rotation",
        rotaxis="Z axis",
        rotcenter="barycenter",
        angle=0,
    )
    ms.apply_filter(
        filter_name="compute_matrix_from_scaling_or_normalization",
        axisx=1000,
        scalecenter="barycenter",
        unitflag=False,
    )
    # "Merge Close Vertices"
    ms.apply_filter(
        filter_name="meshing_merge_close_vertices", threshold=percentage(0.5)
    )
    # "Remove Isolated pieces (wrt Diameter)"
    ms.apply_filter(
        filter_name="meshing_remove_connected_component_by_diameter",
        mincomponentdiag=pure_value(150),
        removeunref=True,
    )
    # "Remove Faces from Non Manifold Edges"
    ms.apply_filter(
        filter_name="meshing_repair_non_manifold_edges", method="Remove Faces"
    )
    # "Close Holes"
    ms.apply_filter(
        filter_name="meshing_close_holes",
        maxholesize=100,
        newfaceselected=False,
    )
    # "Surface Reconstruction: Poisson"
    # threads=1 avoids a multithreaded marching-cubes loop-closing exit in newer
    # PyMeshLab builds on macOS/ARM and OpenMP contention under x86_64 emulation.
    ms.apply_filter(
        filter_name="generate_surface_reconstruction_screened_poisson",
        depth=11,
        fulldepth=2,
        samplespernode=1,
        # pointweight=0,
        preclean=True,
        threads=1,
    )
    # "Vertex Attribute Transfer"
    ms.apply_filter(
        filter_name="transfer_attributes_per_vertex",
        sourcemesh=1,
        targetmesh=0,
        geomtransfer=True,
        colortransfer=False,
        upperbound=percentage(8.631),
    )
    return ms


def meshlab_filter_pre2022(ms):
    """Apply mesh filters to clean and process a 3D model using PyMeshLab (pre-2022)."""
    # "Transform: Move, Translate, Center"
    ms.apply_filter(filter_name="transform_translate_center_set_origin")
    # "Transform: Rotate"
    ms.apply_filter(
        filter_name="transform_rotate",
        rotaxis="Z axis",
        rotcenter="barycenter",
        angle=0,
    )
    ms.apply_filter(
        filter_name="transform_scale_normalize",
        axisx=1000,
        scalecenter="barycenter",
        unitflag=False,
    )
    # "Merge Close Vertices"
    ms.apply_filter(filter_name="merge_close_vertices", threshold=0.5)
    # "Remove Isolated pieces (wrt Diameter)"
    ms.apply_filter(
        filter_name="remove_isolated_pieces_wrt_diameter",
        mincomponentdiag=150,
        removeunref=True,
    )
    # "Remove Faces from Non Manifold Edges"
    ms.apply_filter(filter_name="repair_non_manifold_edges_by_removing_faces")
    # "Close Holes"
    ms.apply_filter(
        filter_name="close_holes",
        maxholesize=100,
        newfaceselected=False,
    )
    # "Surface Reconstruction: Poisson"
    ms.apply_filter(
        filter_name="surface_reconstruction_screened_poisson",
        depth=11,
        fulldepth=2,
        samplespernode=1,
        # pointweight=0,
        preclean=True,
    )
    # "Vertex Attribute Transfer"
    ms.apply_filter(
        filter_name="vertex_attribute_transfer",
        sourcemesh=1,
        targetmesh=0,
        geomtransfer=True,
        colortransfer=False,
        upperbound=8.631,
    )
    return ms


def model_clean(infile, outfile):
    """
    Clean and process a 3D model file.

    Parameters
    ----------
    infile : str
        The input file path of the 3D model. It can be a zip file containing the model
        or a direct path to the model file.
    outfile : str
        The output file path to save the cleaned and processed 3D model.

    Notes
    -----
    This function cleans and processes a 3D model file using PyMeshLab.
    If the input file is a zip file, it will be extracted to a temporary directory
    before processing. The cleaned and processed model will be saved to the specified
    output file.

    The function checks the version of PyMeshLab installed and applies the appropriate
    mesh filters accordingly.

    If the input file is a zip file, the temporary directory will be deleted after
    processing.

    Examples
    --------
    >>> model_clean("input.zip", "output.ply")
    """

    import pymeshlab

    path = None
    try:
        if infile.lower().endswith(".zip"):
            _check_file(infile, "Input head model")
            path = mkdtemp()
            with zipfile.ZipFile(infile) as pkg:
                pkg.extractall(path)
            infile = _find_obj(path)
        else:
            infile = os.path.abspath(infile)
            _check_file(infile, "Input head model")
        ms = pymeshlab.MeshSet(verbose=True)
        ms.load_new_mesh(infile)

        PYMESHLAB_VERSION = pymeshlab_version()
        if PYMESHLAB_VERSION >= Version("2022.2"):
            ms = meshlab_filter(ms)
        else:
            ms = meshlab_filter_pre2022(ms)

        ms.save_current_mesh(outfile)
        _check_file(outfile, "Cleaned head model")
    finally:
        if path is not None:
            shutil.rmtree(path)


def align_scan(infile, outfile, n_starts=25, info_file=None):
    """
    Automatically aligns a head scan and saves the aligned scan as an STL file.

    Parameters
    ----------
    infile : str
        The path to the input scan file.
    outfile : str
        The path to save the aligned scan as an STL file.
    n_starts : int, optional
        Number of starting orientations tried by the alignment (1 to 25). With 1,
        only the original orientation of the scan is used. Default is 25.
    info_file : str, optional
        If given, store the transformation and the alignment scores in this json
        file.

    Returns
    -------
    info : dict
        Alignment scores and 4x4 transformation matrix (`info["matrix"]`) mapping
        the coordinates of `infile` to the coordinates of `outfile`.
    """
    from cortex import formats

    from autocase3d.fmin_autograd import fit_xfm_autograd

    new_pts, new_polys, info = fit_xfm_autograd(
        infile, n_starts=n_starts, return_info=True
    )
    print("Final params: ", info["opt_params"])
    formats.write_stl(outfile, new_pts, new_polys)
    if info_file is not None:
        with open(info_file, "w") as f:
            json.dump(info, f, indent=2)
        print(f"Alignment transformation stored in {info_file}")
    return info


def default_report_path(outfile):
    """Path of the QC report for a given output file."""
    return os.path.splitext(outfile)[0] + "_qc.html"


def gen_case(
    scanfile,
    outfile,
    workdir=None,
    casetype="s32",
    nparts=4,
    customizations=DEFAULT_CUSTOMIZATIONS,
    expand_head_model=0.1,
    report=None,
    alignment=None,
    params=None,
    backend="blender",
):
    """
    Generate a headcase.

    Parameters
    ----------
    scanfile : str
        Path to the cleaned and aligned head model.
    outfile : str
        Path to the output file where the generated head case will be saved.
    workdir : str, optional
        Path to the working directory. If not provided, a temporary directory will be
        created and deleted after processing.
    casetype : str, optional
        Type of head case to generate.
        Possible values are 's32', 's64', 'n32', 'meg_ctf275'.
        Default is 's32'.
    nparts : int, optional
        Number of parts to divide the head case into. Possible values are 2 or 4.
        Default is 4.
    customizations : str, optional
        Path to the customizations file to remove additional parts from the headcase.
        Default is `default_customizations.stl` in the `stls` folder. If None, no
        customizations are applied.
    expand_head_model : float, optional
        Factor (in mm) to expand the head model by. Default is 0.1.
    report : str, optional
        Path where the QC report (html) is stored. If None, no report is generated.
    alignment : dict, optional
        Information on the alignment returned by `align_scan`, shown in the report.
    params : dict, optional
        Additional parameters shown in the QC report.
    backend : str, optional
        Program used to carve the headcase: "blender" (default, requires Blender
        2.79) or "manifold" (requires the python package `manifold3d`).

    Returns
    -------
    summary : dict or None
        Summary of the QC report (`summary["warnings"]` lists detected problems),
        or None if the report was not generated.

    Examples
    --------
    >>> gen_case("02aligned.stl", "head_case.zip", casetype="s64", nparts=2)
    """

    if nparts not in (2, 4):
        raise ValueError("nparts must be 2 or 4, not {!r}".format(nparts))
    _check_backend(backend)
    scanfile = os.path.abspath(scanfile)
    _check_file(scanfile, "Aligned head model")
    if customizations is not None:
        customizations = os.path.abspath(customizations)
        _check_file(customizations, "Customizations file")
    casefile = dict(
        s32="s32.stl", s64="s64.stl", n32="n32.stl", meg_ctf275="meg_ctf275.stl"
    )
    casefile = os.path.join(cwd, "stls", casefile[casetype])
    _check_file(casefile, "Headcase model")

    cleanup = False
    if workdir is None:
        workdir = mkdtemp()
        cleanup = True
    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)

    pieces = {
        2: ["back.stl", "front.stl"],
        4: ["back_bottom.stl", "back_top.stl", "front_bottom.stl", "front_top.stl"],
    }
    parts = {fn: os.path.join(workdir, fn) for fn in pieces[nparts]}
    summary = None
    try:
        # remove parts from previous runs, so that they cannot end up in the output
        for path in parts.values():
            if os.path.exists(path):
                os.remove(path)

        if backend == "manifold":
            from carve import generate_parts

            print("Generating headcase with manifold3d")
            generate_parts(
                scanfile,
                casefile,
                workdir,
                customizations=customizations,
                nparts=nparts,
                expand_head_model=float(expand_head_model),
            )
        else:
            blender_params = dict(
                preview=casefile,
                scan=scanfile,
                customizations=customizations,
                tempdir=workdir,
                nparts=nparts,
                shrinking_factor=float(expand_head_model),
            )
            print("Generating headcase by calling Blender with the following parameters:")
            print(blender_params)
            _call_blender(blender_carve_model_template.format(**blender_params))

        missing = [fn for fn, path in parts.items() if not os.path.isfile(path)]
        if missing:
            raise RuntimeError(
                "The following parts of the headcase were not generated: {}. See "
                "the messages printed above.".format(missing)
            )
        if backend == "blender":
            from carve import clean_part_stl

            for path in parts.values():
                clean_part_stl(path)
        with zipfile.ZipFile(outfile, mode="w") as pkg:
            for fn, path in parts.items():
                pkg.write(path, fn)
        print(f"Headcase stored in {outfile}")

        if report is not None:
            summary = _make_report(
                report,
                scanfile,
                casefile,
                customizations,
                parts,
                alignment,
                dict(
                    params or {},
                    output=outfile,
                    headcoil=casetype,
                    nparts=nparts,
                    customizations=customizations,
                    expand_head_model=expand_head_model,
                    backend=backend,
                ),
            )
    finally:
        if cleanup:
            shutil.rmtree(workdir)
    return summary


def _make_report(report, scanfile, casefile, customizations, parts, alignment, params):
    """Generate the QC report. Problems with the report never stop the pipeline."""
    try:
        from qc_report import write_qc_report

        print("Generating QC report")
        summary = write_qc_report(
            report,
            scanfile,
            casefile,
            customizations=customizations,
            parts=parts,
            params=params,
            alignment=alignment,
            expand_head_model=float((params or {}).get("expand_head_model", 0.0)),
        )
    except Exception as e:
        print(f"WARNING: could not generate the QC report: {e!r}", file=sys.stderr)
        return None
    print(f"QC report stored in {report}")
    if summary["warnings"]:
        print("\nWARNING: CHECK THE HEADCASE BEFORE PRINTING IT", file=sys.stderr)
        for warning in summary["warnings"]:
            print(f" - {warning}", file=sys.stderr)
        print(f"See {report}\n", file=sys.stderr)
    else:
        print("The automatic checks did not detect any problem.")
    return summary


def pymeshlab_version():
    """Return the version of PyMeshLab installed."""
    return Version(package_version("pymeshlab"))


def pipeline(
    infile,
    outfile,
    casetype="s32",
    nparts=4,
    workdir=None,
    customizations=DEFAULT_CUSTOMIZATIONS,
    expand_head_model=0.1,
    report=None,
    alignment_starts=25,
    backend="blender",
):
    """
    Run the pipeline to generate a head case from a head model.

    Parameters
    ----------
    infile : str
        Path to the input file containing the head model. It can either be a zip file
        generated by the Structure Sensor or an obj file containing the head model.
    outfile : str
        Path to the output file containing the generated head case.
    casetype : str, optional
        Type of head case, default is "s32" (Siemens 32ch). Possible values are
        "s32", "s64", "n32", "meg_ctf275".
    nparts : int, optional
        Number of parts, default is 4.
    workdir : str, optional
        Path to the working directory, default is None.
    customizations : str or None, optional
        Customizations for the head case, default is `default_customizations.stl`.
    expand_head_model : float, optional
        Factor (in mm) to expand the head model by, default is 0.1.
    report : str, optional
        Path where the QC report (html) is stored. If None, no report is generated.
    alignment_starts : int, optional
        Number of starting orientations tried by the alignment, default is 25.
    backend : str, optional
        Program used to carve the headcase, "blender" (default) or "manifold".

    Returns
    -------
    summary : dict or None
        Summary of the QC report, or None if the report was not generated.

    Notes
    -----
    This function performs the following steps:
    1. If `workdir` is provided, creates the working directory if it does not exist.
    2. Cleans the head model by calling `model_clean` function.
    3. Aligns the cleaned head model by calling `align_scan` function.
    4. Generates the head case by calling `gen_case` function.
    5. If `workdir` is not provided, removes the working directory.

    Examples
    --------
    >>> pipeline("Model.zip", "Headcase.zip", casetype="s32", nparts=4)
    """

    if nparts not in (2, 4):
        raise ValueError("nparts must be 2 or 4, not {!r}".format(nparts))
    _check_backend(backend)
    if workdir is not None:
        working_dir = os.path.abspath(workdir)
        os.makedirs(working_dir, exist_ok=True)
        print(f"Intermediate files will be stored in in {working_dir}")
    else:
        working_dir = mkdtemp()
    try:
        cleaned = os.path.join(working_dir, "01cleaned.ply")
        aligned = os.path.join(working_dir, "02aligned.stl")
        alignment_file = os.path.join(working_dir, "alignment.json")
        print("Cleaning head model")
        model_clean(infile, cleaned)
        print("Aligning head model")
        alignment = align_scan(
            cleaned,
            aligned,
            n_starts=alignment_starts,
            info_file=alignment_file,
        )
        print("Making head case")
        return gen_case(
            aligned,
            outfile,
            working_dir,
            casetype=casetype,
            nparts=nparts,
            customizations=customizations,
            expand_head_model=expand_head_model,
            report=report,
            alignment=alignment,
            params=dict(input=infile),
            backend=backend,
        )
    finally:
        if workdir is None:
            shutil.rmtree(working_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "infile",
        type=str,
        help="Input head model generated by the Structure Sensor (.zip or .obj). "
        "Alternatively, if the flag --generate-headcase-only is passed, the input "
        "file should be an stl file containing a cleaned and aligned head model.",
    )
    parser.add_argument(
        "outfile",
        type=str,
        help="output headcase model (*.zip)",
    )
    parser.add_argument(
        "--headcoil",
        "-c",
        type=str,
        default="s32",
        help="Type of headcoil: s32 (siemens 32ch), s64 (siemens 64ch), "
        "n32 (nova 32ch), or meg_ctf275 (MEG CTF275). Default: s32",
        choices=["s32", "s64", "n32", "meg_ctf275"],
    )
    parser.add_argument(
        "--nparts",
        "-p",
        type=int,
        default=4,
        required=False,
        choices=[2, 4],
        help="Split the headcase model into 4 (default) or 2 parts. Four parts require "
        "less support material when 3d printing the headcase.",
    )
    parser.add_argument(
        "--workdir",
        type=str,
        required=False,
        default=None,
        help="Working directory to use. If this flag is not used, "
        "then a temporary directory is created and deleted at the end. "
        "If this flag is used, the intermediate models are stored "
        "in the working directory and not deleted. "
        "This option is useful for manual tuning of the alignment, "
        "in combination with the flag --generate-headcase-only",
    )
    parser.add_argument(
        "--generate-headcase-only",
        action="store_true",
        help="Only generate the headcase given the input stl file. This assumes that "
        "the input stl contains a head model that is already cleaned and aligned.",
    )
    parser.add_argument(
        "--customizations-file",
        type=str,
        default=DEFAULT_CUSTOMIZATIONS,
        help="File containing additional shapes that will be removed from the headcase "
        "after carving out the head model. For example, this file is used to carve out "
        "space near the ears and the nose bridge. This customization file can be edited "
        f"to fine-tune the headcase. The default file is {DEFAULT_CUSTOMIZATIONS}",
    )
    parser.add_argument(
        "--expand-head-model",
        type=float,
        default=0.1,
        help="Expand the head model by this amount (in mm) before generating the "
        "headcase. The default (0.1 mm) should work for most cases. If the resulting "
        "headcase is too tight, one can try increasing this value. If the resulting "
        "headcase is too loose, one can try passing a negative value to shrink the head"
        "model. It is not recommended to pass a value greater than 1 mm or less than "
        "-1 mm.",
    )
    parser.add_argument(
        "--alignment-starts",
        type=int,
        default=25,
        help="Number of starting orientations tried by the automatic alignment "
        "(between 1 and 25). The orientation with the best score is used. With the "
        "default (25), the alignment can recover from head models that are upside "
        "down or flipped. Pass 1 to use only the original orientation of the head "
        "model (faster; this was the behavior of previous versions).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=BACKENDS,
        default="blender",
        help="Program used to carve the headcase. `blender` (default) requires "
        "Blender 2.79. `manifold` uses the python package manifold3d instead: it "
        "does not need Blender and takes a few seconds. The two give the same "
        "parts up to small differences; `manifold` is new and has been tested on "
        "fewer head models.",
    )
    qc_group = parser.add_mutually_exclusive_group()
    qc_group.add_argument(
        "--qc-report",
        type=str,
        default=None,
        help="Path of the QC report (*.html). The report shows the head model "
        "inside the headcase and the results of some automatic checks. By default "
        "it is stored next to the output file (e.g., Headcase_qc.html).",
    )
    qc_group.add_argument(
        "--no-qc-report",
        action="store_true",
        help="Do not generate the QC report.",
    )
    args = parser.parse_args()
    if not 1 <= args.alignment_starts <= 25:
        parser.error("--alignment-starts must be between 1 and 25")
    infile = os.path.abspath(args.infile)
    outfile = os.path.abspath(args.outfile)
    casetype = args.headcoil
    nparts = args.nparts
    workdir = args.workdir
    customizations = args.customizations_file
    generate_headcase_only = args.generate_headcase_only
    expand_head_model = args.expand_head_model
    if args.no_qc_report:
        report = None
    elif args.qc_report is not None:
        report = os.path.abspath(args.qc_report)
    else:
        report = default_report_path(outfile)

    if generate_headcase_only:
        print("Making head case")
        gen_case(
            infile,
            outfile,
            casetype=casetype,
            nparts=nparts,
            workdir=workdir,
            customizations=customizations,
            expand_head_model=expand_head_model,
            report=report,
            params=dict(input=infile),
            backend=args.backend,
        )
    else:
        pipeline(
            infile,
            outfile,
            casetype=casetype,
            nparts=nparts,
            workdir=workdir,
            customizations=customizations,
            expand_head_model=expand_head_model,
            report=report,
            alignment_starts=args.alignment_starts,
            backend=args.backend,
        )
