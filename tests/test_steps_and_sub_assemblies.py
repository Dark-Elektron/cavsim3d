"""Chains whose parts have different cross-sections, or are assemblies themselves; and
results that must not outlive the materials or the beam they were computed with."""
import json
import re

import numpy as np
import pytest

from cavsim3d import EMProject
from cavsim3d.geometry import MicrostripLine
from cavsim3d.geometry.assembly import Assembly
from cavsim3d.geometry.base import BaseGeometry
from cavsim3d.geometry.primitives import CircularWaveguide, RectangularWaveguide
from netgen.occ import Box, Cylinder, Pnt, Sphere, X, Z

BAND = dict(fmin=2.0, fmax=2.6, nsamples=2)
CFG = dict(BAND, nportmodes=1, order=2, solver_type="direct")


def guide(L=0.05, b=0.05):
    return RectangularWaveguide(a=0.1, b=b, L=L, maxh=0.05)


def inner(*parts, **options):
    asm = Assembly(main_axis="Z")
    for i, part in enumerate(parts):
        asm.add(f"q{i}", part, **options)
    return asm


def project(tmp_path, *parts, name="p", maxh=0.03, mesh=True):
    proj = EMProject(name, base_dir=str(tmp_path), overwrite=True)
    proj.create_assembly(main_axis="Z")
    for key, part, options in parts:
        proj.add(key, part, **options)
    if mesh:
        proj.generate_mesh(maxh=maxh)
    return proj


def one_piece(proj, **changes):
    return proj.fds.solve(**{**CFG, **changes}, per_domain=False)["S"]


def joined(proj, **changes):
    proj.fds.solve(**{**CFG, **changes}, per_domain=True)
    return proj.fds.foms.reduce(tol=1e-9).concatenate().solve(**BAND)["S"]


def ports(asm):
    return {p: (i["type"], round(i["position"], 4)) for p, i in asm._port_info.items()}


def step_reflection(f, a=0.1, b1=0.05, b2=0.03, y0=0.01, n2=40):
    """|S11| of TE10 at a step in height, by mode matching."""
    n1, n2 = np.arange(int(n2 * b1 / b2)), np.arange(n2)
    k, kx = 2 * np.pi * f / 299792458.0, np.pi / a

    def gamma(b, n):
        return np.sqrt(kx ** 2 + (n * np.pi / b) ** 2 - k ** 2 + 0j)

    def modes(b, n, y):
        return (np.sqrt(np.where(n == 0, 1, 2) / b)[:, None]
                * np.cos(n[:, None] * np.pi * y / b))

    x, w = np.polynomial.legendre.leggauss(400)
    y = y0 + b2 * (x + 1) / 2
    M = (modes(b1, n1, y) * w * b2 / 2) @ modes(b2, n2, y - y0).T
    Y1, Y2 = 1 / gamma(b1, n1), 1 / gamma(b2, n2)
    c = np.linalg.solve(M.T @ np.diag(Y1) @ M + np.diag(Y2), 2 * M[0] * Y1[0])
    return abs((M @ c)[0] - 1)


# --- a change of the cross-section

def test_a_step_reflects_as_mode_matching_says(tmp_path, capsys):
    proj = project(tmp_path, ("a", guide(), {}), ("b", guide(b=0.03), {}), maxh=0.02)
    assert ports(proj.geometry) == {"port1": ("external", 0.0), "port2": ("interface", 0.05),
                                    "port3": ("external", 0.1)}
    assert "The cross-section changes at a joint" in capsys.readouterr().out
    whole, parts = one_piece(proj), joined(proj)
    assert proj.fds.external_ports == ["port1", "port3"]
    expected = [step_reflection(f) for f in (2.0e9, 2.6e9)]
    for S in (whole, parts):
        assert np.allclose(abs(S[:, 0, 0]), expected, atol=0.012)
        assert np.allclose(np.sum(abs(S[:, :, 0]) ** 2, axis=1), 1, atol=1e-3)


def test_parts_of_one_cross_section_say_nothing_about_a_step(capsys):
    inner(guide(), guide()).build()
    assert "cross-section" not in capsys.readouterr().out


class Coupler(BaseGeometry):
    """A guide with a pipe on its +x side, and a coaxial line beside its last port."""

    def __init__(self):
        super().__init__()
        self._record("__init__")

    def build(self):
        shape = Box(Pnt(0, 0, 0), Pnt(0.1, 0.05, 0.1))
        shape = shape + Cylinder(Pnt(0.09, 0.025, 0.05), X, r=0.01, h=0.05)
        shape.faces.name = "default"
        shape.faces.Min(Z).name, shape.faces.Max(Z).name = "port1", "port2"
        shape.faces.Max(X).name = "port3"
        shape.mat("vacuum")
        self.geo, self.bc = shape, "default"


class Cap(BaseGeometry):
    """Half a sphere: one flat end, at z = 0."""

    def __init__(self):
        super().__init__()
        self._record("__init__")

    def build(self):
        shape = Sphere(Pnt(0, 0, 0), 0.05) * Box(Pnt(-1, -1, -1), Pnt(1, 1, 0))
        shape.faces.name = "default"
        shape.faces.Max(Z).name = "port1"
        shape.mat("vacuum")
        self.geo, self.bc = shape, "default"


def test_parts_meet_at_their_ports_not_at_the_middle_of_their_boxes():
    asm = inner(Coupler(), guide())
    asm.build()
    lo, hi = asm._components["q1"].placed_bounds
    assert np.allclose((lo[0], hi[0]), (0, 0.1), atol=1e-5)
    assert ports(asm) == {"port1": ("external", 0.0), "port2": ("external", 0.05),
                          "port3": ("interface", 0.1), "port4": ("external", 0.15)}
    assert asm._steps == []


def test_a_part_with_one_flat_end_has_its_length():
    asm = inner(Cap(), CircularWaveguide(radius=0.05, L=0.05, maxh=0.03))
    asm.build()
    lo, hi = asm._components["q0"].placed_bounds
    assert np.isclose(hi[2] - lo[2], 0.05, atol=1e-5)
    assert [kind for kind, _ in ports(asm).values()] == ["interface", "external"]


# --- an assembly as a part

def two():
    return inner(guide(), guide())


def three():
    return inner(guide(), n=3)


@pytest.mark.parametrize("sub, length", [(two, 0.1), (three, 0.15)])
def test_a_sub_assembly_is_one_domain_of_a_glued_chain(tmp_path, sub, length):
    proj = project(tmp_path, ("a", guide(), {}), ("s", sub(), {}))
    assert ports(proj.geometry) == {"port1": ("external", 0.0), "port2": ("interface", 0.05),
                                    "port3": ("external", round(0.05 + length, 4))}
    plain = project(tmp_path, ("g", guide(L=0.05 + length), {}), name="plain")
    expected = plain.fds.solve(**CFG)["S"]
    assert np.allclose(one_piece(proj), expected, atol=0.04)
    assert np.allclose(joined(proj), expected, atol=0.04)


def test_the_solids_of_a_part_are_counted_once(tmp_path):
    proj = project(tmp_path, ("a", guide(), {}), ("s", three(), {}), maxh=0.05)
    assert proj.geometry._domain_materials["s"] == ["s/q0/vacuum"]
    proj.fds.solve(**{**CFG, "order": 1}, per_domain=True)
    # an older version did not say so in config.json: its domains are left out
    file = proj.project_path / "fds" / "config.json"
    config = json.loads(file.read_text())
    assert EMProject("p", base_dir=str(tmp_path)).fds._foms_cache is not None
    del config["solids_once"]
    file.write_text(json.dumps(config))
    with pytest.warns(UserWarning, match="leave out the domains"):
        again = EMProject("p", base_dir=str(tmp_path))
    assert again.fds._foms_cache is None


def step_part():
    return inner(guide(), guide(b=0.03), guide())


def test_a_step_inside_a_part_of_a_coupled_chain(tmp_path):
    proj = project(tmp_path, ("cell", guide(), dict(n=2)), ("st", step_part(), {}))
    S = joined(proj)
    flat = project(tmp_path, *[(f"p{i}", guide(b=b), {}) for i, b in
                               enumerate((0.05, 0.05, 0.05, 0.03, 0.05))], name="flat")
    assert np.allclose(S, one_piece(flat), atol=0.05)
    again = EMProject("p", base_dir=str(tmp_path))
    assert np.allclose(again.fds.foms.roms.concat.solve(**BAND)["S"], S)
    plan = again.fds._netlist_plan(again.geometry, dict(CFG))[0]
    assert {base: action for base, (_kind, action, _why) in plan.items()} == {
        "cell": "reuse", "st": "reuse"}


def test_a_beam_through_a_sub_assembly(tmp_path):
    z = []
    for part in (guide(), inner(guide())):
        proj = project(tmp_path, ("cell", guide(), dict(n=2)), ("st", part, {}), mesh=False)
        proj.add_beam("beam", x=0.05, y=0.025)
        proj.generate_mesh(maxh=0.05)
        proj.fds.solve(**{**CFG, "order": 1})
        z.append(proj.fds.foms.concatenate().beam_impedance())
    assert np.allclose(*z, rtol=1e-6)


def test_an_imported_project_inside_a_sub_assembly_is_refused(tmp_path):
    source = project(tmp_path, ("g", guide(), {}), name="source", maxh=0.05)
    with pytest.raises(ValueError, match="imported project"):
        inner(guide(), inner(source.project_path)).build()


def test_coupled_parts_must_have_the_same_cross_section(tmp_path):
    proj = project(tmp_path, ("cell", guide(), dict(n=2)), ("s", guide(b=0.03), {}), maxh=0.05)
    proj.fds.solve(**{**CFG, "order": 1})
    with pytest.raises(ValueError, match="The cross-section changes from cell_2 to s"):
        proj.fds.foms.reduce(tol=1e-6).concatenate()


def test_a_default_written_out_is_the_same_request_for_a_chain(tmp_path):
    proj = project(tmp_path, ("cell", guide(), dict(n=2)), maxh=0.05)
    proj.fds.solve(**BAND, order=1)

    def action(**options):
        return proj.fds._netlist_plan(proj.geometry, dict(BAND, order=1, **options))[0]["cell"][1]

    assert action(nedelec="first", nportmodes=1, mode_source="analytic",
                  impedance_reference="line", store_snapshots=True) == "reuse"
    assert action(nedelec="second") == action(nportmodes=2) == "compute"


# --- drawing

def test_drawing_a_chain_does_not_change_its_mesh(monkeypatch):
    monkeypatch.setattr("cavsim3d.geometry.assembly.Draw", lambda *a, **k: None)
    asm = inner(guide(), guide())
    asm.show()
    mesh = asm.generate_mesh(maxh=0.05)
    assert set(mesh.GetMaterials()) == {"q0/vacuum", "q1/vacuum"}
    assert set(mesh.GetBoundaries()) == {"port1", "port2", "port3", "default"}


def test_a_drawing_shows_every_copy():
    asm = Assembly(main_axis="Z")
    asm.add("cell", guide(), n=2)
    asm.add("st", step_part())
    lo, hi = asm.build_chain_geometry().bounding_box
    assert np.isclose(hi[2] - lo[2], 0.25, atol=1e-5)


# --- microstrips

def test_microstrips_are_not_glued():
    line = MicrostripLine(maxh=5e-3)
    with pytest.raises(ValueError, match=re.escape("set_mesh_strategy('coupled')")):
        inner(line, line).build()


# --- projects of an older version

def test_a_mesh_with_other_ports_is_not_used(tmp_path):
    proj = project(tmp_path, ("a", guide(), {}), ("b", guide(b=0.03), {}), maxh=0.05)
    proj.fds.solve(**{**CFG, "order": 1})
    ngmesh = proj.mesh.ngmesh
    first = proj.mesh.GetBoundaries().index("default")
    ngmesh.SetBCName(first, "port4")                # as the rest of the end face was called
    from cavsim3d.core.persistence import ProjectManager
    ProjectManager(tmp_path).save_ngs_mesh(proj.mesh_path, proj.mesh)
    with pytest.warns(UserWarning, match="The saved mesh is not used"):
        again = EMProject("p", base_dir=str(tmp_path))
    assert again.mesh is None and again.fds._foms_cache is None
    again.fds.solve(**{**CFG, "order": 1})
    assert again.fds.external_ports == ["port1", "port3"]


# --- results of earlier materials, or of an earlier beam

@pytest.mark.parametrize("reopened", [False, True])
def test_resonances_follow_the_materials(tmp_path, reopened):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = guide()
    proj.generate_mesh(maxh=0.05)
    cfg = {**CFG, "order": 1}
    proj.fds.solve(**cfg)
    before = proj.fds.get_resonant_frequencies(n_modes=2)
    if reopened:
        proj = EMProject("p", base_dir=str(tmp_path))
        assert np.allclose(proj.fds.get_resonant_frequencies(n_modes=2), before)
    proj.geometry.set_materials({"*": {"eps_r": 4.0}})
    for ask in (proj.fds.get_resonant_frequencies, proj.fds.get_eigenvectors,
                lambda: proj.fds._eigenpair(0, "global")):
        with pytest.raises(RuntimeError, match="The materials changed"):
            ask()
    if reopened:
        proj.fds.assemble_matrices()
        assert not proj.fds._has_valid_results()
    else:
        proj.fds.solve(**cfg)
    assert np.isclose(proj.fds._eigenpair(0, "global")[0], before[0] / 2, rtol=1e-6)
    assert np.allclose(proj.fds.get_resonant_frequencies(n_modes=2), before / 2, rtol=1e-6)


def test_a_reduced_model_does_not_keep_an_earlier_beam(tmp_path, capsys):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = guide()
    proj.generate_mesh(maxh=0.05)
    proj.add_beam("beam", x=0.05, y=0.025)
    proj.fds.solve(**CFG)
    S = proj.fds.fom.reduce(tol=1e-9).solve(**BAND)["S"]
    proj.add_beam("beam", x=0.03, y=0.025)
    proj.fds.solve(**CFG)
    assert "The reduced model no longer has the beam" in capsys.readouterr().out
    for p in (proj, EMProject("p", base_dir=str(tmp_path))):
        assert not p.fds.fom.rom.has_beam
        assert np.allclose(p.fds.fom.rom.solve(**BAND)["S"], S)
        with pytest.raises(RuntimeError, match="reduce"):
            p.fds.fom.rom.beam_impedance()
    rom = proj.fds.fom.reduce(tol=1e-9)
    rom.solve(**BAND)
    assert np.allclose(rom.beam_impedance(), proj.fds.fom.beam_impedance(), rtol=1e-3)


def test_a_failed_reduction_leaves_no_folder(tmp_path, recwarn):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = guide()
    proj.generate_mesh(maxh=0.05)
    proj.fds.solve(**{**CFG, "order": 1}, store_snapshots=False)
    with pytest.raises(Exception, match="no field snapshots"):
        proj.fds.fom.reduce(tol=1e-6)
    folder = proj.project_path / "fds" / "fom" / "rom"
    assert not folder.exists()
    folder.mkdir()                                  # as an older version left it
    (folder / "reduce.log").write_text("failed")
    recwarn.clear()
    assert EMProject("p", base_dir=str(tmp_path)).fds._fom_cache._rom_cache is None
    assert not [w for w in recwarn if "Could not load" in str(w.message)]
