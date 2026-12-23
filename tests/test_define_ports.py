"""geo.define_ports(): the flat ends of a geometry become its ports, the rest its walls."""
from pathlib import Path

import numpy as np
import pytest

import cavsim3d
from cavsim3d import EMProject
from cavsim3d.geometry.assembly import Assembly
from cavsim3d.geometry.base import BaseGeometry
from cavsim3d.geometry.importers import OCCImporter
from cavsim3d.geometry.microstrip import MicrostripLine
from cavsim3d.geometry.primitives import Box, RectangularWaveguide, Sphere
from cavsim3d.solvers.frequency_domain import FrequencyDomainSolver
from netgen.occ import Box as OCCBox, Glue, Pnt, Z

STEP = str(Path(__file__).parents[1] / "docs" / "example_models" / "rectangular_waveguide.step")


class Plain(BaseGeometry):
    """A user's own class that names nothing."""

    def build(self):
        self.geo = OCCBox(Pnt(0, 0, 0), Pnt(0.1, 0.05, 0.07))
        self.geo.mat("vacuum")


def guide():
    return RectangularWaveguide(a=0.1, b=0.05, L=0.07, maxh=0.05)


def names(geo):
    return {tuple(round(v, 4) + 0.0 for v in f.center): f.name for f in geo.geo.faces}


def S(solver, **changes):
    cfg = dict(dict(fmin=2.0, fmax=2.6, nsamples=2, nportmodes=1, order=1), **changes)
    return np.asarray(solver.solve(config=cfg)["S"])


def test_the_advice_of_the_warnings_works(tmp_path):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    geo = Plain()
    geo.generate_mesh(maxh=0.05)
    proj.geometry = geo
    with pytest.warns(cavsim3d.CavsimWarning) as said:
        proj.fds
    text = " ".join(str(w.message) for w in said)
    assert "no ports" in text and "conducting wall" in text
    geo.define_ports(zmin=True, zmax=True)
    geo.generate_mesh(maxh=0.05)
    assert geo.ports == ["port1", "port2"] and geo.bc == "default"
    box = Box(dimensions=(0.1, 0.05, 0.07), maxh=0.05)
    np.testing.assert_allclose(S(proj.fds), S(FrequencyDomainSolver(box)), atol=1e-8)


def test_other_ports_after_a_solve(tmp_path):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = guide()
    S(proj.fds)
    proj.geometry.define_ports(xmin=True, xmax=True)
    with pytest.raises(RuntimeError, match="no new mesh"):
        S(proj.fds)
    proj.generate_mesh(maxh=0.02)
    band = dict(fmin=2.4, fmax=2.9, order=2)
    got = S(proj.fds, **band)
    box = Box(dimensions=(0.1, 0.05, 0.07), port_faces=("Min(X)", "Max(X)"), maxh=0.02)
    np.testing.assert_allclose(np.abs(got), np.abs(S(FrequencyDomainSolver(box), **band)),
                               atol=0.01)
    again = EMProject("p", base_dir=str(tmp_path))
    assert names(again.geometry) == names(proj.geometry)
    np.testing.assert_array_equal(S(again.fds, **band), got)


def test_names_and_former_ports():
    geo = guide()
    geo.define_ports(xmin="port_in", zmax=True)
    face = names(geo)
    assert face[(0, 0.025, 0.035)] == "port_in" and face[(0.05, 0.025, 0.07)] == "port1"
    assert face[(0.05, 0.025, 0)] == "default" and geo.bc.endswith("|default")
    assert geo.mesh is None


def test_the_same_ports_keep_the_mesh():
    for geo in (guide(), MicrostripLine(maxh=2e-3)):
        mesh, record = geo.mesh, geo.get_history()
        assert geo.define_ports(zmin=True, zmax=True).mesh is mesh
        assert geo.define_ports().mesh is mesh and geo.get_history() == record


def test_microstrip_keeps_its_port_parts_and_open_sides():
    geo = MicrostripLine(maxh=2e-3)
    geo.define_ports(zmin="portA", zmax="portB")
    assert {n for n in names(geo).values() if n.startswith("port")} == {
        "portA_air", "portA_substrate", "portB_air", "portB_substrate"}
    assert "walls" in names(geo).values() and geo.bc == "ground|strip"


def test_cad_import_and_its_cuts(tmp_path):
    geo = OCCImporter(STEP, unit="m", auto_build=False)
    geo.add_splitting_plane_at_z(0.1)
    geo.split()
    geo.define_ports(zmin="portA", zmax="portB")
    assert {n for n in names(geo).values() if n.startswith("port")} == {"portA", "port2", "portB"}
    geo.generate_mesh(maxh=0.05)
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = geo
    again = EMProject("p", base_dir=str(tmp_path))
    assert names(again.geometry) == names(geo)
    assert sorted(again.fds.external_ports) == ["portA", "portB"]


def test_separate_openings_in_one_plane():
    class Two(BaseGeometry):
        def build(self):
            self.geo = Glue([OCCBox(Pnt(x, 0, 0), Pnt(x + 1, 1, 1)) for x in (0, 2)])
    geo = Two().define_ports(zmin=True)
    assert geo.geo.faces.Min(Z).name.startswith("port")
    assert sorted(n for n in names(geo).values() if n != "default") == ["port1", "port2"]
    with pytest.raises(ValueError, match="2 separate openings"):
        Two().define_ports(zmin="portA")


@pytest.mark.parametrize("sides, error, says", [
    (dict(top=True), TypeError, "unknown side"),
    (dict(zmin="in"), ValueError, "starts with 'port'"),
    (dict(zmin="port1", zmax="port1"), ValueError, "twice"),
])
def test_mistakes_change_nothing(sides, error, says):
    geo = guide()
    before, mesh = names(geo), geo.mesh
    with pytest.raises(error, match=says):
        geo.define_ports(**sides)
    assert names(geo) == before and geo.mesh is mesh


def test_no_flat_face_and_assembly():
    with pytest.raises(ValueError, match="no flat face at zmin"):
        Sphere(radius=0.1).define_ports(zmin=True)
    with pytest.raises(TypeError, match="those of its parts"):
        Assembly().define_ports(zmin=True)
