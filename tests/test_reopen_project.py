"""A reopened single-solid project behaves like the one that was solved.

    proj = EMProject(name, base_dir)          # reopen, no overwrite
    proj.fds.solve(<same request>)            # returns the stored S and Z
    proj.fds.fom.reduce(tol)                  # writes a complete ROM
"""
import json
import warnings

import numpy as np
import pytest

from cavsim3d.core.em_project import EMProject
from cavsim3d.geometry.primitives import CircularWaveguide, RectangularWaveguide
from cavsim3d.utils.io_utils import strip_keys

CFG = dict(fmin=1.8, fmax=2.4, nsamples=4, nportmodes=1, order=2)


def _solved(tmp_path, name="reopen"):
    proj = EMProject(name, base_dir=str(tmp_path), overwrite=True)
    proj.geometry = RectangularWaveguide(a=0.1, L=0.06667, maxh=0.06)
    res = proj.fds.solve(config=CFG)
    proj.fds.fom.reduce(tol=1e-9)
    return res


def test_reopened_solve_returns_stored_results(tmp_path):
    res = _solved(tmp_path)
    proj = EMProject("reopen", base_dir=str(tmp_path))
    again = proj.fds.solve(config=CFG)
    assert again["S"] is not None and again["Z"] is not None
    np.testing.assert_allclose(again["S"], res["S"])
    np.testing.assert_allclose(again["Z"], res["Z"])


def test_reopened_solve_with_per_port_mode_counts_is_not_rerun(tmp_path, monkeypatch):
    cfg = dict(CFG, nportmodes={'port1': 2, 'port2': 1})
    proj = EMProject("perport", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = RectangularWaveguide(a=0.1, L=0.06667, maxh=0.06)
    res = proj.fds.solve(config=cfg)

    again = EMProject("perport", base_dir=str(tmp_path))
    assert again.fds._compare_loaded_config(
        cfg['fmin'], cfg['fmax'], cfg['nsamples'], cfg['order'],
        cfg['nportmodes']) == []

    def _no_recompute(*_a, **_k):
        raise AssertionError("the stored sweep was discarded and solved again")
    monkeypatch.setattr(again.fds, "_clear_results", _no_recompute)
    stored = again.fds.solve(config=cfg)
    np.testing.assert_allclose(stored["S"], res["S"])


def test_reopened_mesh_is_curved_to_the_order_it_reached(tmp_path, monkeypatch):
    import cavsim3d.geometry.base as gb
    real, calls = gb._curve_with_fallback, []

    def cad_curves_to_2(mesh, order, known=None, **kw):  # a CAD model that fails above 2
        calls.append((order, known))
        return real(mesh, 2, known=known, **kw)

    monkeypatch.setattr(gb, "_curve_with_fallback", cad_curves_to_2)
    proj = EMProject("curved", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = RectangularWaveguide(a=0.1, L=0.06667, maxh=0.06)
    proj.generate_mesh(maxh=0.06, curve_order=4)
    assert proj.geometry.curve_order == 2 and proj.geometry.curve_order_requested == 4
    res = proj.fds.solve(config=CFG)

    calls.clear()
    again = EMProject("curved", base_dir=str(tmp_path))
    # the recorded mesh is curved straight to order 2 (the primitive's own
    # constructor meshes once before, at its default order)
    assert (4, 2) in calls and (4, None) not in calls
    monkeypatch.setattr(again.fds, "_clear_results", lambda *a, **k: pytest.fail("re-solved"))
    np.testing.assert_allclose(again.fds.solve(config=CFG)["S"], res["S"])

    # a project saved before the reached order was recorded: not solved again either
    conf = tmp_path / "curved" / "fds" / "config.json"
    data = json.loads(conf.read_text())
    for entry in data.get("geometry_history", []):
        entry.pop("curve_order_reached", None)
    conf.write_text(json.dumps(data))
    old = EMProject("curved", base_dir=str(tmp_path))
    monkeypatch.setattr(old.fds, "_clear_results", lambda *a, **k: pytest.fail("re-solved"))
    old.fds.solve(config=CFG)


@pytest.mark.parametrize("guide, arguments", [
    (RectangularWaveguide, dict(a=0.1, L=0.06667, maxh=0.06)),
    (CircularWaveguide, dict(radius=0.05, length=0.08, maxh=0.05)),
])
def test_a_waveguide_is_recorded_as_in_projects_saved_before(guide, arguments):
    # solve() compares this record with the saved one (for a part of a chain, its hash).
    # It keeps the entry of the removed compute_method option: without it, every project
    # saved with a waveguide would be solved again.
    record = strip_keys(guide(**arguments).get_history(), {"timestamp", "curve_order_reached"})
    assert record == [
        {"op": "generate_mesh", "maxh": arguments["maxh"], "curve_order": 3, "curvaturesafety": 2},
        {"op": "__init__", **arguments, "compute_method": "numeric"},
    ]


def test_reopened_rom_keeps_port_modes(tmp_path):
    _solved(tmp_path)
    proj = EMProject("reopen", base_dir=str(tmp_path))
    rom = proj.fds.fom.rom
    assert rom.port_modes is not None
    assert rom.get_reduced_structure().n_full > rom.get_reduced_structure().r


def test_forced_remesh_discards_old_results(tmp_path):
    proj = EMProject("remesh", base_dir=str(tmp_path), overwrite=True)
    proj.create_primitive("rwg", name="g", a=0.1, b=0.05, L=0.1, maxh=0.06)
    coarse = proj.fds.solve(config=CFG)["S"]
    proj.generate_mesh(maxh=0.03, force=True)
    fine = proj.fds.solve(config=CFG)["S"]
    assert not np.allclose(fine, coarse, rtol=0, atol=1e-12)


def test_reopened_chain_has_its_mesh(tmp_path):
    proj = EMProject("glued", base_dir=str(tmp_path), overwrite=True)
    for name in ("a", "b"):
        proj.create_primitive("rwg", name=name, a=0.1, b=0.05, L=0.05, maxh=0.03)
    proj.generate_mesh(maxh=0.03)
    again = EMProject("glued", base_dir=str(tmp_path))
    assert again.geometry.mesh is not None
    assert again.geometry.mesh.ne == proj.mesh.ne


def test_chain_edits_persist_through_generate_mesh(tmp_path):
    proj = EMProject("chain", base_dir=str(tmp_path), overwrite=True)
    for name in ("a", "b", "c"):
        proj.create_primitive("rwg", name=name, a=0.1, b=0.05, L=0.05, maxh=0.03)
    proj.geometry.remove("c")
    proj.geometry.set_mesh_strategy("coupled")   # no project-level mesh
    proj.generate_mesh(maxh=0.03)
    again = EMProject("chain", base_dir=str(tmp_path))
    assert list(again.parts) == ["a", "b"]
    assert again.geometry.resolved_mesh_strategy()[0] == "coupled"


def test_reopened_reduce_writes_complete_rom(tmp_path):
    _solved(tmp_path)
    proj = EMProject("reopen", base_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        proj.fds.fom.reduce(tol=1e-9)
    meta = json.loads((proj.project_path / "fds" / "fom" / "rom"
                       / "structures.json").read_text())
    assert [s["domain"] for s in meta["structures"]] == ["global"]
