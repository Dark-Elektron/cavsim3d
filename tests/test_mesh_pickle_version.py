"""Mesh pickles from before NGSolve 6.2.2608 are refused, never unpickled.

NGSolve 6.2.2608 cannot read a mesh of a curved geometry pickled by an older
version (MemoryError, or memory taken without bound), so the version record
at the end of the file is checked first.  An "old" pickle is made here from a
current one by rewriting that record.
"""
import pickle

import numpy as np
import pytest

from cavsim3d.core import persistence
from cavsim3d.core.em_project import EMProject
from cavsim3d.core.persistence import (MESH_ARCHIVE_CHANGE, MeshVersionError,
                                       load_ngsolve_pickle, pickle_version,
                                       running_ngsolve_version)
from cavsim3d.geometry.primitives import RectangularWaveguide

RUNNING = running_ngsolve_version()
needs_new_ngsolve = pytest.mark.skipif(
    RUNNING is None or RUNNING < MESH_ARCHIVE_CHANGE,
    reason="the refusal concerns NGSolve 6.2.2608 or newer")
CFG = dict(fmin=1.8, fmax=2.4, nsamples=3, nportmodes=1, order=1)


def _as_written_by(path, version="6.2.2506"):
    """Rewrite every version record of the pickle at ``path`` to ``version``,
    each to its own length ('v6.2.2607-149' -> 'v6.2.2506-000')."""
    import re

    def old(m):
        text = "v" + version
        rest = len(m.group(0)) - len(text)
        return (text + ("-" + "0" * (rest - 1) if rest > 0 else "")).encode()
    path.write_bytes(re.sub(rb"v\d+\.\d+\.\d+(-\d+)?", old, path.read_bytes()))


def _mesh_pickle(tmp_path):
    from ngsolve import Mesh
    from netgen.occ import Box, OCCGeometry, Pnt
    path = tmp_path / "mesh.pkl"
    mesh = Mesh(OCCGeometry(Box(Pnt(0, 0, 0), Pnt(0.1, 0.05, 0.2))).GenerateMesh(maxh=0.05))
    with open(path, "wb") as f:
        pickle.dump(mesh, f)
    return path


def test_pickle_version_is_the_writers(tmp_path):
    path = _mesh_pickle(tmp_path)
    assert pickle_version(path)[:3] == RUNNING[:3]
    assert load_ngsolve_pickle(path).ne > 0


@needs_new_ngsolve
def test_old_mesh_pickle_is_refused_unread(tmp_path, monkeypatch):
    path = _mesh_pickle(tmp_path)
    _as_written_by(path)

    def never(*_a, **_k):
        raise AssertionError("an old mesh pickle was unpickled")
    monkeypatch.setattr(persistence.pickle, "load", never)
    with pytest.raises(MeshVersionError, match=r"saved with NGSolve 6\.2\.2506.*"
                                               r"pip install ngsolve==6\.2\.2506"):
        load_ngsolve_pickle(path)


@needs_new_ngsolve
def test_old_project_opens_without_its_mesh_and_solves_again(tmp_path):
    proj = EMProject("old", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = RectangularWaveguide(a=0.1, L=0.06667, maxh=0.06)
    res = proj.fds.solve(config=CFG)
    proj.fds.fom.reduce(tol=1e-9)
    mesh_file = tmp_path / "old" / "mesh" / "mesh.pkl"
    _as_written_by(mesh_file)

    again = EMProject("old", base_dir=str(tmp_path))
    assert again.mesh is None                      # refused, not loaded
    np.testing.assert_allclose(again.fds.solve(config=CFG)["S"], res["S"])   # stored
    assert again.fds.fom.rom.solve(fmin=1.8, fmax=2.4, nsamples=5)["S"].shape == (5, 2, 2)

    resolved = again.fds.solve(config=CFG, rerun=True)    # meshes and solves anew
    np.testing.assert_allclose(resolved["S"], res["S"], atol=1e-8)
    assert pickle_version(mesh_file)[:3] == RUNNING[:3]
    assert EMProject("old", base_dir=str(tmp_path)).mesh is not None
