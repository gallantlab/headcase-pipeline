import os
import stat
import sys
import zipfile

import pytest

from blender_code import blender_carve_model_template
from conftest import fake_head, icosphere, stl_path, write_stl


def _format(**kwargs):
    params = dict(
        preview="/a/s32.stl", scan="/a/scan.stl", customizations="/a/custom.stl",
        tempdir="/a/work", nparts=4, shrinking_factor=0.1,
    )
    params.update(kwargs)
    return blender_carve_model_template.format(**params)


def test_blender_script_is_valid_python():
    compile(_format(), "blender_script", "exec")
    compile(_format(customizations=None, nparts=2), "blender_script", "exec")


def test_blender_script_paths_are_escaped():
    weird = "/data/O'Brien \"scan\"\\x/model.stl"
    code = _format(scan=weird, tempdir=weird)
    compile(code, "blender_script", "exec")
    namespace = {}
    assignments = [l for l in code.splitlines() if l.startswith(("scan_file", "tempdir"))]
    exec("\n".join(assignments), namespace)
    assert namespace["scan_file"] == weird
    assert namespace["tempdir"] == weird


FAKE_BLENDER = """#!{python}
# Stand-in for blender: runs the script with a fake `bpy` that writes the parts
import sys, os, types
script = sys.argv[sys.argv.index("-P") + 1]
if os.environ.get("FAKE_BLENDER_FAIL"):
    sys.exit(1)
class Anything:
    def __getattr__(self, name): return Anything()
    def __getitem__(self, name): return Anything()
    def __setattr__(self, name, value): pass
    def __call__(self, *args, **kwargs):
        path = kwargs.get("filepath", "")
        skip = os.environ.get("FAKE_BLENDER_SKIP", "-")
        if "use_selection" in kwargs and skip not in path:
            import shutil
            shutil.copy(os.environ["FAKE_BLENDER_PART"], path)
        return Anything()
bpy = Anything()
sys.modules["bpy"] = bpy
sys.modules["bpy.ops"] = bpy
exec(compile(open(script).read(), script, "exec"), {{"__name__": "__main__"}})
"""


@pytest.fixture
def make_headcase(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import make_headcase

    bindir = tmp_path / "bin"
    bindir.mkdir()
    blender = bindir / "blender"
    blender.write_text(FAKE_BLENDER.format(python=sys.executable))
    blender.chmod(blender.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    fake_part = tmp_path / "fake_part.stl"
    write_stl(fake_part, fake_head())
    monkeypatch.setenv("FAKE_BLENDER_PART", str(fake_part))
    return make_headcase


def _head(tmp_path):
    write_stl(tmp_path / "02aligned.stl", fake_head())
    return str(tmp_path / "02aligned.stl")


@pytest.mark.parametrize("nparts", [2, 4])
def test_gen_case(make_headcase, tmp_path, nparts):
    out = str(tmp_path / "case.zip")
    report = make_headcase.default_report_path(out)
    assert report == str(tmp_path / "case_qc.html")
    summary = make_headcase.gen_case(_head(tmp_path), out, nparts=nparts, report=report)
    assert len(zipfile.ZipFile(out).namelist()) == nparts
    assert os.path.isfile(report)
    assert summary["warnings"] == []


def test_gen_case_removes_stray_part_fragments(make_headcase, tmp_path, monkeypatch):
    import carve
    import numpy as np

    # Simulate Blender exporting a main part plus a small detached stray piece (< 5%
    # volume) and a zero-area back-to-back 2-triangle flap.
    main = fake_head()
    stray = icosphere(1) * 12.0 + [250.0, 0.0, 0.0]
    flap = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    dirty_part = tmp_path / "dirty_part.stl"
    write_stl(dirty_part, np.concatenate([main, stray, flap, flap[:, ::-1]]))
    monkeypatch.setenv("FAKE_BLENDER_PART", str(dirty_part))

    out = str(tmp_path / "cleaned_case.zip")
    report = str(tmp_path / "cleaned_qc.html")
    summary = make_headcase.gen_case(_head(tmp_path), out, nparts=2, report=report)
    assert summary["warnings"] == []
    with zipfile.ZipFile(out) as zf:
        zf.extract("front.stl", tmp_path)
    pv, pf = carve.weld(carve.read_stl(tmp_path / "front.stl"))
    assert len(carve.split_welded_bodies(pv, pf)) == 1


def test_gen_case_fails_loudly(make_headcase, tmp_path, monkeypatch):
    out = str(tmp_path / "case.zip")
    head = _head(tmp_path)
    with pytest.raises(ValueError, match="nparts"):
        make_headcase.gen_case(head, out, nparts=3)
    with pytest.raises(FileNotFoundError, match="Customizations file"):
        make_headcase.gen_case(head, out, customizations=str(tmp_path / "nope.stl"))
    with pytest.raises(FileNotFoundError, match="Aligned head model"):
        make_headcase.gen_case(str(tmp_path / "nope.stl"), out)

    # a part left by a previous run must not end up in a new headcase
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "front_top.stl").write_text("old")
    monkeypatch.setenv("FAKE_BLENDER_SKIP", "front_top")
    with pytest.raises(RuntimeError, match="front_top.stl"):
        make_headcase.gen_case(head, out, workdir=str(workdir))

    monkeypatch.setenv("FAKE_BLENDER_FAIL", "1")
    with pytest.raises(RuntimeError, match="Blender failed"):
        make_headcase.gen_case(head, out)
    assert not os.path.exists(out)


def test_find_obj(make_headcase, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "Scan 1.OBJ").write_text("")
    assert make_headcase._find_obj(str(tmp_path)).endswith("Scan 1.OBJ")
    (tmp_path / "Model.obj").write_text("")
    assert make_headcase._find_obj(str(tmp_path)).endswith("Model.obj")
    (tmp_path / "Model.obj").unlink()
    (tmp_path / "other.obj").write_text("")
    with pytest.raises(ValueError):
        make_headcase._find_obj(str(tmp_path))
    # Two Model.obj files in different subdirectories is also ambiguous
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "Model.obj").write_text("")
    (tmp_path / "b" / "Model.obj").write_text("")
    with pytest.raises(ValueError):
        make_headcase._find_obj(str(tmp_path))
