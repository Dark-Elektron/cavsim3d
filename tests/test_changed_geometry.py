"""solve() belongs to the current geometry: it reuses the results of an unchanged one
and solves a changed one, in the same session, in a script run again and after reopening."""
import numpy as np
import pytest

from cavsim3d import EMProject
from cavsim3d.geometry.assembly import Assembly
from cavsim3d.geometry.axisymmetric import Pillbox
from cavsim3d.geometry.base import BaseGeometry
from cavsim3d.geometry.importers import OCCImporter
from cavsim3d.geometry.primitives import Box, RectangularWaveguide
from cavsim3d.solvers.frequency_domain import FrequencyDomainSolver
from netgen.occ import Box as OCCBox, Pnt, Z

CFG = dict(fmin=2.0, fmax=2.6, nsamples=2, nportmodes=1, order=1, per_domain=False)


def guide(a=0.1, maxh=0.05):
    return RectangularWaveguide(a=a, L=0.07, maxh=maxh)


class Own(BaseGeometry):
    """A user's own class: it records nothing about its shape."""

    def __init__(self, a=0.1):
        super().__init__()
        self.a = a
        self.build()
        self.generate_mesh(maxh=0.05)

    def build(self):
        self.geo = OCCBox(Pnt(0, 0, 0), Pnt(self.a, 0.05, 0.07))
        self.geo.mat("vacuum")
        for face in self.geo.faces:
            face.name = "default"
        self.geo.faces.Min(Z).name, self.geo.faces.Max(Z).name = "port1", "port2"
        self.bc = "default"


@pytest.fixture
def sweeps(monkeypatch):
    """Counts the full-order sweeps."""
    count = []
    for name in ("_solve_global_coupled", "_solve_per_domain"):
        real = getattr(FrequencyDomainSolver, name)

        def spy(self, *args, _real=real, **kwargs):
            count.append(1)
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(FrequencyDomainSolver, name, spy)
    return count


def project(tmp_path, name, geometry=None, new=False):
    proj = EMProject(name, base_dir=str(tmp_path), overwrite=new)
    if geometry is not None:
        proj.geometry = geometry
    return proj


def solved(proj, **changes):
    return np.asarray(proj.fds.solve(config=dict(CFG, **changes))["S"])


def chain(position=(0, 0, 0.05), a=0.1):
    asm = Assembly(main_axis="Z")
    asm.add("a", RectangularWaveguide(a=a, L=0.05, maxh=0.05))
    asm.add("b", RectangularWaveguide(a=a, L=0.05, maxh=0.05), position=position)
    asm.generate_mesh(maxh=0.05)
    return asm


MODELS = [
    (guide, lambda: guide(a=0.085)),
    (guide, lambda: guide(maxh=0.03)),
    (lambda: Box(dimensions=(0.1, 0.05, 0.07)), lambda: Box(dimensions=(0.085, 0.05, 0.07))),
    (lambda: Box(dimensions=np.array([0.1, 0.05, 0.07])), None),
    (chain, lambda: chain(a=0.09)),
    (lambda: Pillbox(1, [40, 60, 48, 0, 20], beampipe="both", maxh=0.05),
     lambda: Pillbox(1, [40, 70, 48, 0, 20], beampipe="both", maxh=0.05)),
    (Own, lambda: Own(a=0.085)),
]


@pytest.mark.parametrize("same, changed", MODELS, ids=[
    "size", "mesh", "box", "box_array", "assembly", "revolved", "own_class"])
def test_a_script_run_again(tmp_path, sweeps, same, changed):
    first = solved(project(tmp_path, "p", same(), new=True))
    sweeps.clear()
    np.testing.assert_array_equal(solved(project(tmp_path, "p", same())), first)
    assert not sweeps, "the unchanged geometry was solved again"
    if changed is None:
        return
    expected = solved(project(tmp_path, "expected", changed(), new=True))
    np.testing.assert_allclose(solved(project(tmp_path, "p", changed())), expected, atol=1e-8)
    if same is not Own:          # its class cannot be rebuilt when reopening
        sweeps.clear()
        np.testing.assert_allclose(solved(project(tmp_path, "p")), expected, atol=1e-8)
        assert not sweeps


def test_changes_in_the_same_session(tmp_path, sweeps):
    proj = project(tmp_path, "p", guide(), new=True)
    solved(proj)
    proj.fds.fom.reduce(tol=1e-9)
    sweeps.clear()
    proj.geometry = guide(a=0.085)
    np.testing.assert_allclose(
        solved(proj), solved(project(tmp_path, "b", guide(a=0.085), new=True)), atol=1e-8)
    assert not (proj.fds_path / "fom" / "rom").exists()
    proj.geometry.generate_mesh(maxh=0.03)
    np.testing.assert_allclose(
        solved(proj), solved(project(tmp_path, "c", guide(0.085, 0.03), new=True)), atol=1e-8)
    assert proj.mesh is proj.geometry.mesh and len(sweeps) == 4


def test_a_change_that_was_not_solved_is_solved_after_reopening(tmp_path):
    old = solved(project(tmp_path, "p", guide(), new=True))
    project(tmp_path, "p", guide(a=0.085))
    new = solved(project(tmp_path, "p"))
    assert np.abs(new - old).max() > 1e-3


def test_project_mesh_in_a_script_run_again(tmp_path, sweeps):
    def script(a, new=False):
        proj = project(tmp_path, "p", guide(a), new)
        proj.generate_mesh(maxh=0.03)
        return solved(proj)
    first = script(0.1, new=True)
    np.testing.assert_array_equal(script(0.1), first)
    assert len(sweeps) == 1
    assert np.abs(script(0.085) - first).max() > 1e-3
    assert len(sweeps) == 2


def test_another_cad_file_with_the_same_import_is_solved(tmp_path, sweeps):
    for name, a in (("one", 0.1), ("two", 0.085)):
        guide(a).save_step(str(tmp_path / f"{name}.step"))
    (tmp_path / "copy.step").write_bytes((tmp_path / "one.step").read_bytes())

    def script(name, new=False):
        proj = project(tmp_path, "p", OCCImporter(str(tmp_path / f"{name}.step")), new)
        proj.generate_mesh(maxh=50)
        return solved(proj)
    first = script("one", new=True)
    np.testing.assert_array_equal(script("copy"), first)
    assert len(sweeps) == 1
    script("two")
    assert len(sweeps) == 2


def test_part_replaced_by_one_with_other_walls(tmp_path):
    proj = project(tmp_path, "p", new=True)
    proj.create_primitive("rwg", name="g", a=0.1, L=0.07, maxh=0.05)
    solved(proj)
    cwg = dict(radius=0.05, L=0.07, maxh=0.05)
    proj.create_primitive("cwg", name="g", force=True, **cwg)
    fresh = project(tmp_path, "q", new=True)
    fresh.create_primitive("cwg", name="g", **cwg)
    np.testing.assert_allclose(solved(proj), solved(fresh), atol=1e-8)


def test_port_mode_counts_as_a_tuple_are_reused(tmp_path, sweeps):
    solved(project(tmp_path, "p", guide(), new=True), nportmodes=(2, 1))
    solved(project(tmp_path, "p"), nportmodes=(2, 1))
    assert len(sweeps) == 1


def test_reopened_materials_reach_the_reduced_model(tmp_path):
    eps = {"*": {"eps_r": 1.3}}

    def reduced(proj):
        proj.geometry.set_materials(eps)
        solved(proj)
        return np.asarray(proj.fds.fom.reduce(tol=1e-10).solve(
            fmin=2.0, fmax=2.6, nsamples=2)["S"])
    solved(project(tmp_path, "p", guide(), new=True))
    np.testing.assert_allclose(reduced(project(tmp_path, "p")),
                               reduced(project(tmp_path, "q", guide(), new=True)), atol=1e-6)
