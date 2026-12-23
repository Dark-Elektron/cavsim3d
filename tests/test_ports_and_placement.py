"""Things a script asks for that must reach the model: the ports of a CAD import, the
place of an assembly's parts, and a warning where a port holds several materials."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import cavsim3d
from cavsim3d import EMProject
from cavsim3d.geometry.assembly import Assembly
from cavsim3d.geometry.base import BaseGeometry
from cavsim3d.geometry.importers import OCCImporter, _lies_in
from cavsim3d.geometry.primitives import RectangularWaveguide
from cavsim3d.solvers.frequency_domain import FrequencyDomainSolver
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shell
from netgen.occ import Box as OCCBox, Glue, Pnt, Sphere as OCCSphere

STEP = str(Path(__file__).parents[1] / "docs" / "example_models" / "rectangular_waveguide.step")
CFG = dict(fmin=2.0, fmax=2.6, nsamples=2, nportmodes=1, order=1, per_domain=False)


def guide(L=0.05):
    return RectangularWaveguide(a=0.1, b=0.05, L=L, maxh=0.05)


def size(geo):
    lo, hi = geo.geo.bounding_box
    return tuple(round(hi[i] - lo[i], 4) for i in range(3))


# --- name_faces_by_position

def port_faces(geo):
    return sorted((f.name, tuple(round(v, 6) + 0.0 for v in f.center))
                  for f in geo.geo.faces if (f.name or "").startswith("port"))


def test_ports_named_by_position_replace_the_former_ones(tmp_path):
    geo = OCCImporter(STEP, unit="mm")
    geo.build()
    before = port_faces(geo)
    used = set()
    for axis in "XYZ":
        geo.name_faces_by_position(axis=axis)
        faces = port_faces(geo)
        assert [name for name, _ in faces] == ["port1", "port2"]
        used.add(tuple(faces))
    assert len(used) == 3 and len(before) == 2
    with pytest.raises(ValueError, match="Invalid axis"):
        geo.name_faces_by_position(axis="W")

    geo.name_faces_by_position(axis="X", port_prefix="port_x")
    assert [name for name, _ in port_faces(geo)] == ["port_x1", "port_x2"]
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = geo
    proj.save()
    assert port_faces(EMProject("p", base_dir=str(tmp_path)).geometry) == port_faces(geo)


# --- a port across several dielectrics

class Half(BaseGeometry):
    """A guide with a dielectric in its lower half; each port has one name."""

    def __init__(self, eps):
        super().__init__()
        self.build()
        self.set_materials({"lower": {"eps_r": eps}})
        self.generate_mesh(maxh=0.03)

    def build(self):
        a, b, L = 0.1, 0.05, 0.05
        lower, upper = OCCBox(Pnt(0, 0, 0), Pnt(a, b / 2, L)), OCCBox(Pnt(0, b / 2, 0), Pnt(a, b, L))
        lower.mat("lower")
        upper.mat("upper")
        self.geo = Glue([lower, upper])
        self._domain_materials = {"guide": ["lower", "upper"]}
        for face in self.geo.faces:
            z = face.center[2]
            face.name = ("port1" if abs(z) < 1e-6 else "port2" if abs(z - L) < 1e-6
                         else "interface" if abs(face.center[1] - b / 2) < 1e-6 else "default")
        self.bc = "default"


@pytest.mark.parametrize("eps, warned", [(2.2, True), (1.0, False)])
def test_a_port_with_several_materials_is_reported(eps, warned, recwarn):
    solver = FrequencyDomainSolver(Half(eps))
    S = np.asarray(solver.solve(config=dict(CFG, order=2))["S"])
    said = [str(w.message) for w in recwarn if issubclass(w.category, cavsim3d.CavsimWarning)
            and "several materials" in str(w.message)]
    assert len(said) == (2 if warned else 0)
    if not warned:
        np.testing.assert_allclose(np.abs(S[:, 1, 0]), 1, atol=1e-3)


@pytest.mark.parametrize("eps", [1.0, 2.2])
def test_solids_side_by_side_share_an_external_port(tmp_path, eps, recwarn):
    """A port over two solids of a CAD file was taken for one between two domains: the
    model had no external port and S was empty."""
    path = str(tmp_path / "half.step")
    own = Half(eps)
    own.geo.WriteStep(path)
    geo = OCCImporter(path, unit="m")
    geo.build()
    geo.name_faces_by_position("Z")
    geo.set_materials({"lower": {"eps_r": eps}})
    geo.generate_mesh(maxh=0.03)
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = geo
    cfg = dict(CFG, order=2)
    got = np.asarray(proj.fds.solve(config=cfg)["S"])
    assert proj.fds.external_ports == ["port1", "port2"] and not proj.fds.internal_ports
    assert any("several materials" in str(w.message) for w in recwarn) == (eps > 1)
    want = np.asarray(FrequencyDomainSolver(own).solve(config=cfg)["S"])
    np.testing.assert_allclose(np.abs(got), np.abs(want), atol=0.02)
    proj.fds.fom.reduce(tol=1e-8)
    rom = np.asarray(proj.fds.fom.rom.solve(2.0, 2.6, 2)["S"])
    np.testing.assert_allclose(np.abs(rom), np.abs(got), atol=1e-3)


def test_named_conductor_edges_make_it_quasi_tem():
    solver = FrequencyDomainSolver(Half(2.2))
    solver._qtem_conductor_bbnd = "edges"
    kwargs = solver._build_qtem_solve_kwargs()
    assert sorted(kwargs["qtem_ports"]) == ["port1", "port2"]
    eps = kwargs["port_eps_bnd"]["port1"]
    mesh = solver.mesh
    from ngsolve import BND
    assert eps(mesh(0.05, 0.01, 0, BND)) == 2.2 and eps(mesh(0.05, 0.04, 0, BND)) == 1.0


@pytest.mark.parametrize("eps, modes, warned", [(2.2, 1, True), (2.2, 5, False), (1.0, 1, False)])
def test_a_cut_through_several_materials_needs_enough_modes(tmp_path, eps, modes, warned, recwarn):
    path = str(tmp_path / "half.step")
    Half(eps).geo.WriteStep(path)
    geo = OCCImporter(path, unit="m", auto_build=False)
    geo.add_splitting_plane_at_z(0.025)
    geo.split(port_axis="Z")
    geo.set_materials({s.name: {"eps_r": eps} for s in geo.geo.solids if "lower" in s.name})
    geo.generate_mesh(maxh=0.03)
    solver = FrequencyDomainSolver(geo)
    solver.solve(config=dict(CFG, order=2, per_domain=True, global_method=None,
                             nportmodes={"port2": modes, "default": 1}))
    solver.foms.reduce(tol=1e-8).concatenate()
    said = [str(w.message) for w in recwarn if "at a cut" in str(w.message)]
    assert len(said) == (1 if warned else 0)
    if warned:
        assert "1 of 5" in said[0] and "'port2': 5" in said[0]


def _with_port_shells(path, solids, size):
    """A STEP file as CST writes it: the solids, and a surface 'Ports|portN' per opening."""
    a, b, L = size
    writer = STEPControl_Writer()
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    for lo, hi in solids:
        builder.Add(compound, BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape())
    writer.Transfer(compound, STEPControl_AsIs)
    for z in (0.0, L):
        plane = gp_Pln(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1))
        shell = TopoDS_Shell()
        builder.MakeShell(shell)
        builder.Add(shell, BRepBuilderAPI_MakeFace(plane, 0, a, 0, b).Face())
        writer.Transfer(shell, STEPControl_AsIs)
    writer.Write(str(path))
    text = Path(path).read_text()
    for entity in ("SHELL_BASED_SURFACE_MODEL", "MANIFOLD_SURFACE_SHAPE_REPRESENTATION"):
        number = iter((1, 2))
        text = re.sub(entity + r"\('[^']*'", lambda m: f"{entity}('Ports|port{next(number)}'", text)
    Path(path).write_text(text)
    return str(path)


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("solids", [
    [((0, 0, 0), (100, 25, 200)), ((0, 25, 0), (100, 50, 200))],       # side by side
    [((30, 20, 0), (70, 30, 200)), ((0, 0, 0), (100, 50, 200))],       # a rod in a vacuum box
])
def test_a_port_of_the_file_covers_its_whole_opening(tmp_path, solids, cut):
    """Only one of the solids' faces in the opening became the port."""
    path = _with_port_shells(tmp_path / "ports.step", solids, (100, 50, 200))
    geo = OCCImporter(path, unit="mm", auto_build=not cut)
    if cut:
        geo.add_splitting_plane_at_z(0.1)
        geo.split()
    for port in ("port1", "port2"):
        assert sum(f.mass for f in geo.geo.faces if f.name == port) == pytest.approx(0.005)
    # a face given by its index is that face only
    index = next(f["index"] for f in geo._geometry_faces
                 if f["is_planar"] and abs(f["center"].Z()) < 1e-9)
    area = next(f["area"] for f in geo._geometry_faces if f["index"] == index)
    geo.assign_ports({"port1": index})
    assert sum(f.mass for f in geo.geo.faces if f.name == "port1") <= area * (1 + 1e-6)


def test_a_sphere_centred_on_the_opening_is_no_port():
    """The poles of a sphere are edges without a curve, which crashed the process."""
    opening = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), -3, 3, -3, 3).Face()
    ball = OCCSphere(Pnt(0, 0, 0), 1)
    assert not any(_lies_in(f, [opening], 1e-4) for f in ball.faces)
    box = OCCBox(Pnt(-1, -1, 0), Pnt(1, 1, 1))
    assert [round(f.center[2], 6) for f in box.faces if _lies_in(f, [opening], 1e-4)] == [0]


def test_results_saved_without_such_ports_are_not_used(tmp_path):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = guide()
    want = np.asarray(proj.fds.solve(config=CFG)["S"])
    path = tmp_path / "p" / "fds" / "config.json"
    config = json.loads(path.read_text())
    config.update(external_ports=[], internal_ports=["port1", "port2"], is_compound=True)
    path.write_text(json.dumps(config))
    with pytest.warns(cavsim3d.CavsimWarning, match="leave out port1 and port2"):
        again = EMProject("p", base_dir=str(tmp_path))
        solver = again.fds
    np.testing.assert_allclose(np.asarray(solver.solve(config=CFG)["S"]), want, atol=1e-10)


# --- the place of an assembly's parts

def chain(**second):
    asm = Assembly(main_axis="Z")
    asm.add("a", guide())
    asm.add("b", guide(), **second)
    return asm


def test_translate_and_rotate_reach_the_mesh():
    asm = chain()
    asm.generate_mesh(maxh=0.05)
    assert size(asm) == (0.1, 0.05, 0.1)
    asm.translate("b", (0.02, 0, 0))
    assert asm.mesh is None
    asm.generate_mesh(maxh=0.05)
    assert size(asm) == (0.12, 0.05, 0.1)
    asm.translate("b", (-0.02, 0, 0.01))          # offsets add up; along the axis: a gap
    asm.build()
    asm.build()
    assert size(asm) == (0.1, 0.05, 0.11)

    asm = chain()
    asm.rotate("b", (0, 0, 90))
    asm.build()
    assert size(asm) == (0.1, 0.1, 0.1)
    asm = chain()
    asm.rotate("b", (90, 0, 0))                   # its height is now along the chain
    asm.add("c", guide())
    asm.build()
    assert size(asm) == (0.1, 0.05, 0.15)


def test_the_first_part_moves_the_chain():
    asm = chain()
    asm.translate("a", (0, 0, 0.03))
    asm.build()
    lo, hi = asm.geo.bounding_box
    assert (round(lo[2], 4), round(hi[2], 4)) == (0.03, 0.13)


def test_a_replaced_part_stays_moved_and_turned():
    asm = chain(flip=True)
    asm.translate("a", (0, 0, 0.03))
    asm.translate("b", (0.02, 0, 0))
    asm.rotate("b", (0, 0, 90))
    asm.replace("a", guide())
    asm.replace("b", guide())                     # no longer flipped, still turned
    asm.build()
    lo, hi = asm.geo.bounding_box
    assert (round(lo[2], 4), round(hi[2], 4)) == (0.03, 0.13)
    assert asm._components["b"].transform.rotation == (0.0, 0.0, 90.0)
    assert asm._components["b"].offset == (0.02, 0.0, 0.0)


@pytest.mark.parametrize("built", [False, True])
def test_a_moved_part_stays_moved_when_it_becomes_the_first(built):
    asm = chain()
    asm.translate("b", (0.02, 0, 0))
    if built:
        asm.build()
    asm.remove("a")
    asm.build()
    lo, hi = asm.geo.bounding_box
    assert (round(lo[0], 4), round(hi[0], 4)) == (0.02, 0.12)


def assemble(*parts):
    """An assembly along z of guides given as (name, length, options of add())."""
    asm = Assembly(main_axis="Z")
    for name, length, options in parts:
        asm.add(name, guide(length), **options)
    return asm


def spans(asm):
    """{part: (start, end)} along z: as the layout says and, the same, as it is built."""
    asm.compute_layout()
    said = {key: tuple(round(bound[2], 5) for bound in entry.placed_bounds)
            for key, entry in asm._components.items()}
    asm.build()
    built = {}
    for solid in asm.geo.solids:
        key = solid.name.split("/")[0]
        assert key not in built, "a part is cut in two"
        built[key] = tuple(round(bound[2], 5) + 0.0 for bound in solid.bounding_box)
    assert built == said
    return said


def told(recwarn):
    said = [str(w.message) for w in recwarn if issubclass(w.category, cavsim3d.CavsimWarning)]
    recwarn.clear()
    return said


def at(z, **options):
    return dict(position=(0, 0, z), **options)


@pytest.mark.parametrize("z, gap", [(0.06, "10 mm"), (0.0505, "0.5 mm"), (0.2, "150 mm")])
def test_a_part_stays_at_its_position(z, gap, recwarn):
    """It was moved to the end of the part before it when that was less than 0.1 m away."""
    asm = assemble(("a", 0.05, {}), ("b", 0.05, at(z)), ("c", 0.05, {}))
    assert spans(asm) == {"a": (0, 0.05), "b": (z, round(z + 0.05, 5)),
                          "c": (round(z + 0.05, 5), round(z + 0.1, 5))}
    said, = told(recwarn)
    assert "leave a gap" in said and f"b  {gap} from a" in said and "overlap" not in said
    assert len(asm.get_external_ports()) == 4 and len(asm.get_interface_ports()) == 1


def test_an_overlap_is_kept_and_reported(recwarn):
    asm = assemble(("a", 0.05, {}), ("b", 0.05, at(0.045)))
    asm.build()
    assert size(asm) == (0.1, 0.05, 0.095)
    said, = told(recwarn)
    assert "overlap" in said and "b  5 mm into a" in said and "gap" not in said.split("\n")[0]
    # one inside the other, and beside it: the ends alone do not tell
    assemble(("a", 0.05, {}), ("b", 0.02, at(0.015))).build()
    assert "b  20 mm into a" in told(recwarn)[0]
    assemble(("a", 0.05, {}), ("b", 0.05, dict(position=(0.2, 0, 0.05)))).build()
    assert "b  100 mm from a" in told(recwarn)[0]


def test_rounding_in_a_position_is_closed(recwarn):
    for z in (0.05, 0.05 + 4e-7, 0.05 - 9e-7):
        asm = assemble(("a", 0.05, {}), ("b", 0.05, at(z)))
        assert spans(asm) == {"a": (0, 0.05), "b": (0.05, 0.1)}
        assert asm.get_interface_ports() == ["port2"]
    third = 0.1 / 3                                 # each a third of a micrometre off
    asm = assemble(*((f"p{i}", third, at(round(i * third, 6))) for i in range(8)))
    asm.build()
    assert len(asm.get_interface_ports()) == 7 and not told(recwarn)


def test_a_gap_asked_for_is_not_reported(recwarn):
    asm = assemble(("a", 0.05, {}), ("b", 0.05, dict(after=("a", 0.01))), ("c", 0.05, {}))
    asm.translate("c", (0, 0, 0.02))
    assert spans(asm) == {"a": (0, 0.05), "b": (0.06, 0.11), "c": (0.13, 0.18)}
    assert not told(recwarn)


def test_parts_join_the_one_placed_by_position(recwarn):
    # before= a part further along, with another part, or none, in front
    asm = assemble(("a", 0.05, {}), ("c", 0.05, at(0.11)), ("b", 0.05, dict(before="c")))
    assert spans(asm) == {"a": (0, 0.05), "b": (0.06, 0.11), "c": (0.11, 0.16)}
    assert "b  10 mm from a" in told(recwarn)[0]
    asm = assemble(("c", 0.05, at(0.2)), ("b", 0.03, dict(before=("c", 0.01))),
                   ("a", 0.05, dict(before="b")), ("d", 0.05, {}))
    assert spans(asm) == {"a": (0.11, 0.16), "b": (0.16, 0.19), "c": (0.2, 0.25), "d": (0.25, 0.3)}
    # a position goes before after=, which then only gives the order
    asm = assemble(("a", 0.05, {}), ("c", 0.05, {}), ("b", 0.05, at(0.3, after="a")))
    assert asm.keys == ["a", "b", "c"]
    assert spans(asm) == {"a": (0, 0.05), "b": (0.3, 0.35), "c": (0.35, 0.4)}
    # the list need not follow the axis
    told(recwarn)
    asm = assemble(("a", 0.05, {}), ("b", 0.05, at(0.1)), ("c", 0.05, at(0.05)))
    assert spans(asm) == {"a": (0, 0.05), "b": (0.1, 0.15), "c": (0.05, 0.1)}
    assert len(asm.get_external_ports()) == 2 and not told(recwarn)


@pytest.mark.parametrize("length", [0.02, 0.03, 0.08])
def test_a_part_put_between_two_pushes_them_apart(length, recwarn):
    """Beyond half the length of its neighbour, it was built into that neighbour."""
    end = round(0.05 + length, 5)
    want = {"a": (0, 0.05), "c": (0.05, end), "b": (end, round(end + 0.05, 5))}
    assert spans(assemble(("a", 0.05, {}), ("b", 0.05, dict(after="a")),
                          ("c", length, dict(after="a")))) == want
    assert spans(assemble(("a", 0.05, {}), ("b", 0.05, dict(after="a")),
                          ("c", length, dict(before="b")))) == want
    assert not told(recwarn)


def test_removing_a_part_closes_the_chain(recwarn):
    asm = assemble(("p", 0.05, at(0.3)), ("x", 0.02, dict(before="p")),
                   ("m", 0.05, dict(before="p")), ("r", 0.03, dict(after="m")))
    asm.remove("m")
    assert spans(asm) == {"x": (0.25, 0.27), "r": (0.27, 0.3), "p": (0.3, 0.35)}
    asm = chain()
    asm.build()
    asm.remove("a")
    assert spans(asm) == {"b": (0, 0.05)} and not told(recwarn)


def test_a_narrow_gap_separates_two_guides():
    """Faces less than 1 mm apart were one port, whose normal could not be found."""
    asm = assemble(("a", 0.05, {}), ("b", 0.05, dict(after=("a", 0.0005))))
    asm.generate_mesh(maxh=0.05)
    solver = FrequencyDomainSolver(asm)
    S = np.abs(np.asarray(solver.solve(config=dict(CFG, order=2))["S"]))
    assert solver.external_ports == ["port1", "port2", "port3", "port4"]
    np.testing.assert_allclose(S[:, [1, 3], [0, 2]], 1, atol=1e-2)
    np.testing.assert_allclose(S[:, 2:, :2], 0, atol=1e-6)


def test_coupled_parts_stand_end_to_end(recwarn):
    asm = Assembly(main_axis="Z")
    asm.add("a", guide())
    asm.add("b", guide(), position=(0, 0, 0.3))
    asm.add("c", guide(), after=("b", 0.01))
    asm.set_mesh_strategy("coupled")
    assert "3. c  z from 0.1 to 0.15 m" in asm.describe_layout()
    asm.generate_mesh(maxh=0.05)
    assert any("The place given for b and c is not used" in said for said in told(recwarn))
    asm.set_mesh_strategy("glued")
    assert "3. c  z from 0.36 to 0.41 m" in asm.describe_layout()


def test_a_named_port_must_be_at_the_joint(recwarn):
    assemble(("a", 0.05, {}), ("b", 0.05, dict(after="a", align_port="port2", flip=True))).build()
    assemble(("a", 0.05, {}), ("b", 0.05, dict(after="a", align_port="port1"))).build()
    assert not told(recwarn)
    asm = assemble(("a", 0.05, {}), ("b", 0.05, dict(after="a", align_port="port2")))
    assert spans(asm) == {"a": (0, 0.05), "b": (0.05, 0.1)}         # b was built into a
    assert "port2 is not at the end that meets a" in told(recwarn)[0]


def test_a_position_is_restored(tmp_path, recwarn):
    asm = assemble(("a", 0.05, {}), ("b", 0.05, at(0.06)), ("c", 0.03, dict(before="b")))
    asm.translate("b", (0, 0, 0.04))
    want = spans(asm)
    assert want == {"a": (0, 0.05), "c": (0.07, 0.1), "b": (0.1, 0.15)} and told(recwarn)
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = asm
    proj.save()
    again = EMProject("p", base_dir=str(tmp_path)).geometry
    assert again.geo is not None and not told(recwarn)           # said when it was built
    again.generate_mesh(maxh=0.05)                               # and for another mesh
    assert "c  20 mm from a" in told(recwarn)[0]
    assert sorted(again.mesh.GetMaterials()) == ["a/vacuum", "b/vacuum", "c/vacuum"]
    again.generate_mesh(maxh=0.04)
    assert not told(recwarn) and spans(again) == want
    asm.replace("b", guide(0.02))
    assert spans(asm) == {"a": (0, 0.05), "c": (0.07, 0.1), "b": (0.1, 0.12)}


def test_three_numbers_are_needed():
    asm = chain()
    with pytest.raises(ValueError, match="three numbers"):
        asm.add("c", guide(), position=(0, 0.1))
    assert asm.keys == ["a", "b"]
    for call in (lambda: asm.translate("b", (0.02, 0)), lambda: asm.rotate("b", 90),
                 lambda: asm.rotate("b", (0, 0, 90), center=(0, 0))):
        with pytest.raises(ValueError, match="three numbers"):
            call()
    assert not any(asm._components["b"].offset) and not asm._components["b"].turned


@pytest.mark.parametrize("nested", [False, True])
def test_flip_builds(nested):
    asm = Assembly(main_axis="Z")
    asm.add("a", guide())
    if nested:
        asm.add("b", chain(), flip=True)
    else:
        asm.add("b", guide(), flip=True)
    asm.add("c", guide())
    asm.generate_mesh(maxh=0.05)
    assert size(asm) == (0.1, 0.05, 0.2 if nested else 0.15)


def test_a_part_added_after_meshing_is_meshed():
    asm = chain()
    asm.generate_mesh(maxh=0.05)
    asm.add("c", guide())
    asm.generate_mesh(maxh=0.05)
    assert size(asm) == (0.1, 0.05, 0.15) and len(asm.mesh.GetMaterials()) == 3


def test_coupled_parts_cannot_be_moved():
    asm = Assembly(main_axis="Z")
    asm.add("a", guide(), n=2)
    with pytest.raises(ValueError, match="coupled"):
        asm.translate("a_1" if "a_1" in asm._components else asm._component_order[0], (0, 0, 1))


def test_a_moved_part_is_solved_again_and_restored(tmp_path):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = chain()
    proj.generate_mesh(maxh=0.05)
    first = np.asarray(proj.fds.solve(config=CFG)["S"])
    proj.geometry.translate("b", (0.02, 0, 0))
    with pytest.raises(RuntimeError, match="no new mesh"):
        proj.fds.solve(config=CFG)
    proj.generate_mesh(maxh=0.05)
    moved = np.asarray(proj.fds.solve(config=CFG)["S"])
    assert moved.shape != first.shape or np.abs(moved - first).max() > 1e-2
    again = EMProject("p", base_dir=str(tmp_path))
    assert size(again.geometry) == (0.12, 0.05, 0.1)
    np.testing.assert_array_equal(np.asarray(again.fds.solve(config=CFG)["S"]), moved)
