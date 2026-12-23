"""A model of several domains has two kinds of full-order results: of the whole model
(proj.fds.fom) and of its domains (proj.fds.foms).  solve() adds the kind that is missing
and keeps the other, and never returns results of another request."""
import json
import shutil

import numpy as np
import pytest

from cavsim3d import CavsimWarning, EMProject
from cavsim3d.geometry import MicrostripLine
from cavsim3d.geometry.base import BaseGeometry
from cavsim3d.geometry.primitives import RectangularWaveguide
from cavsim3d.solvers import sweep_checkpoint as sc
from cavsim3d.solvers.frequency_domain import FrequencyDomainSolver
from netgen.occ import Axes, Cylinder, Glue, Z

CFG = dict(fmin=2.0, fmax=2.6, nsamples=2, nportmodes=1, order=1, solver_type="direct")
BOTH = pytest.mark.parametrize("per_domain", [False, True], ids=["whole", "domains"])


def project(tmp_path, name="p", beam=None):
    """Two guides, one behind the other, glued: the domains a and b."""
    proj = EMProject(name, base_dir=str(tmp_path), overwrite=True)
    chain = proj.create_assembly(main_axis="Z")
    for part in ("a", "b"):
        chain.add(part, RectangularWaveguide(a=0.1, L=0.05, maxh=0.05))
    proj.generate_mesh(maxh=0.05)
    if beam:
        proj.add_beam("beam", **beam)
    return proj


def reopen(tmp_path, name="p"):
    return EMProject(name, base_dir=str(tmp_path))


def solve(proj, per_domain, **changes):
    return proj.fds.solve(config=dict(CFG, per_domain=per_domain, **changes))


def results(proj, per_domain):
    """{domain or 'global': (Z, S, snapshots)} of one kind."""
    foms = proj.fds.foms if per_domain else [proj.fds.fom]
    return {f.domain: (f._Z_matrix, f._S_matrix, proj.fds.snapshots.get(f.domain))
            for f in foms}


def assert_same(got, want, rtol=1e-9):
    assert got.keys() == want.keys()
    for key in want:
        for a, b in zip(got[key], want[key]):
            np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * np.abs(b).max())


@pytest.fixture
def sweeps(monkeypatch):
    """The sweeps that are run, in order: 'whole' or 'domains'."""
    run = []
    for name, kind in (("_solve_global_coupled", "whole"), ("_solve_per_domain", "domains")):
        real = getattr(FrequencyDomainSolver, name)

        def spy(self, *args, _real=real, _kind=kind, **kwargs):
            run.append(_kind)
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(FrequencyDomainSolver, name, spy)
    return run


class Interrupted(Exception):
    pass


@pytest.fixture
def stop_after(monkeypatch):
    """stop_after(n): stop the next sweep after its n-th sample; stop_after(None):
    count the samples in the returned list instead."""
    real = sc.SweepCheckpoint.write

    def arrange(n):
        computed = []

        def write(self, *args, **kwargs):
            real(self, *args, **kwargs)
            computed.append(1)
            if len(computed) == n:
                raise Interrupted
        monkeypatch.setattr(sc.SweepCheckpoint, "write", write)
        return computed
    return arrange


# --------------------------------------------------------------------------- #
# The kind that is missing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("reopened", [False, True], ids=["same session", "reopened"])
@BOTH
def test_the_missing_results_are_solved_for_and_the_others_stay(
        tmp_path, capsys, sweeps, per_domain, reopened):
    first, second = per_domain, not per_domain
    proj = project(tmp_path)
    solve(proj, first)
    before = results(proj, first)
    if reopened:
        proj = reopen(tmp_path)
    with pytest.raises(RuntimeError, match=f"per_domain={second}"):   # the call to run
        results(proj, second)
    capsys.readouterr()
    res = solve(proj, second)
    said = " ".join(capsys.readouterr().out.split())
    assert f"{3 if second else 2} port modes" in said   # port2 joins the domains
    assert f"the results of the {'whole model' if second else 'domains'} are kept" in said
    assert sweeps == (["domains", "whole"] if first else ["whole", "domains"])
    assert (res["S"] is None) == second                # what was asked for, nothing else
    assert ("S_per_domain" in res) == second

    alone = project(tmp_path, "alone")
    solve(alone, second)
    sweeps.clear()
    for p in (proj, reopen(tmp_path)):
        assert_same(results(p, first), before)
        assert_same(results(p, second), results(alone, second))
        solve(p, first)
        solve(p, second)
        p.fds.solve(config=CFG)                        # either will do
    assert sweeps == []


def test_domains_solved_after_the_whole_model_join_to_it(tmp_path):
    proj = project(tmp_path)
    solve(proj, False, order=2)
    solve(proj, True, order=2)
    joined = proj.fds.foms.reduce(tol=1e-10).concatenate()
    S = np.asarray(joined.solve(CFG["fmin"], CFG["fmax"], CFG["nsamples"])["S"])
    np.testing.assert_allclose(S, proj.fds.fom._S_matrix, atol=5e-3)
    assert reopen(tmp_path).fds.foms.roms.concat is not None


def test_without_per_domain_a_request_is_for_what_is_stored(tmp_path, sweeps):
    proj = project(tmp_path)
    S = solve(proj, False)["S"]
    np.testing.assert_array_equal(proj.fds.solve(config=CFG)["S"], S)
    assert sweeps == ["whole"]
    # a new solve is per domain, the default, and says what it replaces
    proj.fds.solve(config=dict(CFG, fmax=2.8))
    assert sweeps == ["whole", "domains"]


def test_fom_solve_solves_the_whole_model_again(tmp_path, sweeps):
    proj = project(tmp_path)
    solve(proj, False)
    res = proj.fds.fom.solve(config=dict(CFG, fmax=2.8))
    assert sweeps == ["whole", "whole"] and res["S"].shape == (2, 2, 2)


def test_rerun(tmp_path, sweeps):
    proj = project(tmp_path)
    S = solve(proj, False)["S"]
    with pytest.warns(CavsimWarning, match=r"do not match this request[\s\S]*per_domain"):
        stored = solve(proj, True, rerun=False)
    np.testing.assert_array_equal(stored["S"], S)
    assert sweeps == ["whole"]
    solve(proj, True)
    solve(proj, True, rerun=True)                      # nothing earlier is kept
    assert sweeps == ["whole", "domains", "domains"]
    with pytest.raises(RuntimeError, match="no result for the whole model"):
        proj.fds.fom


# --------------------------------------------------------------------------- #
# Another request
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("change", [dict(fmax=2.8), dict(order=2)], ids=["band", "order"])
@BOTH
def test_another_request_drops_both(tmp_path, capsys, per_domain, change):
    proj = project(tmp_path)
    solve(proj, True)
    solve(proj, False)
    capsys.readouterr()
    solve(proj, per_domain, **change)
    said = " ".join(capsys.readouterr().out.split())
    assert "This drops the stored results of the " + (
        "whole model." if per_domain else "domains.") in said
    for p in (proj, reopen(tmp_path)):
        assert results(p, per_domain)
        with pytest.raises(RuntimeError):
            results(p, not per_domain)


@pytest.mark.parametrize("change", [dict(fmax=2.8), dict(order=2)], ids=["band", "order"])
@BOTH
def test_an_interrupted_solve_does_not_bring_back_older_results(tmp_path, stop_after,
                                                                per_domain, change):
    proj = project(tmp_path)
    solve(proj, per_domain)
    stop_after(1)
    with pytest.raises(Interrupted):
        solve(proj, per_domain, **change)
    stop_after(None)
    proj = reopen(tmp_path)
    solve(proj, per_domain, **change)
    alone = project(tmp_path, "alone")
    solve(alone, per_domain, **change)
    assert_same(results(proj, per_domain), results(alone, per_domain))


def test_interrupted_while_the_domains_are_added(tmp_path, stop_after):
    proj = project(tmp_path)
    solve(proj, False)
    whole = results(proj, False)
    stop_after(3)                                      # both samples of a, one of b
    with pytest.raises(Interrupted):
        solve(proj, True)
    with pytest.raises(RuntimeError, match="No results per domain yet"):
        proj.fds.foms
    proj.save()
    proj = reopen(tmp_path)
    assert_same(results(proj, False), whole)
    computed = stop_after(None)
    solve(proj, True)                                  # the sample that was not finished
    assert len(computed) == 1 and list(results(proj, True)) == ["a", "b"]
    assert_same(results(reopen(tmp_path), False), whole)


def test_snapshots_of_another_band_are_not_kept(tmp_path):
    proj = project(tmp_path)
    solve(proj, False)
    solve(proj, False, fmax=2.8, store_snapshots=False)
    assert reopen(tmp_path).fds.snapshots == {}


@pytest.mark.parametrize("change", [dict(fmax=2.8), dict(order=2)], ids=["band", "order"])
def test_a_project_an_older_version_left_with_two_requests(tmp_path, sweeps, change):
    proj = project(tmp_path)
    solve(proj, False)
    fom = proj.project_path / "fds" / "fom"
    shutil.copytree(fom, tmp_path / "older")
    solve(proj, True, **change)
    assert not fom.exists()
    shutil.copytree(tmp_path / "older", fom)
    with pytest.warns(CavsimWarning, match="leave out the whole model"):
        proj = reopen(tmp_path)
    assert list(results(proj, True)) == ["a", "b"]
    sweeps.clear()
    solve(proj, False, **change)
    assert sweeps == ["whole"]
    alone = project(tmp_path, "alone")
    solve(alone, False, **change)
    assert_same(results(proj, False), results(alone, False))


# --------------------------------------------------------------------------- #
# Options asked for by name
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("option", ["store_snapshots", "compute_s_params"])
@BOTH
def test_an_option_asked_for_by_name_is_solved_for(tmp_path, sweeps, per_domain, option):
    proj = project(tmp_path)
    solve(proj, per_domain, **{option: False})
    solve(proj, per_domain)                            # left out: what is stored will do
    assert len(sweeps) == 1
    solve(proj, per_domain, **{option: True})
    solve(reopen(tmp_path), per_domain, **{option: True})
    assert len(sweeps) == 2
    for held in results(reopen(tmp_path), per_domain).values():     # Z, S, snapshots
        assert all(part is not None for part in held)


def test_the_calls_that_messages_name(tmp_path):
    """What to run for results that are missing, as each message says it."""
    proj = project(tmp_path)
    solve(proj, True, store_snapshots=False)
    with pytest.raises(ValueError, match=r"per_domain=True, store_snapshots=True\)"):
        proj.fds.foms.reduce(tol=1e-6)
    solve(proj, True, store_snapshots=True)
    proj.fds.foms.reduce(tol=1e-6)
    with pytest.raises(ValueError, match="per_domain=False"):
        proj.fds.plot_s_parameters()
    solve(proj, False, compute_s_params=False)
    with pytest.raises(ValueError, match=r"per_domain=False,\s+compute_s_params=True\)"):
        proj.fds.plot_s_parameters()
    solve(proj, False, compute_s_params=True)
    proj.fds.plot_s_parameters()
    with pytest.raises(ValueError, match=r"foms\.reduce"):   # one model of many domains
        proj.fds.fom.reduce(tol=1e-6)


@BOTH
def test_the_field_of_the_beam_asked_for_by_name(tmp_path, sweeps, per_domain):
    def beam_field():
        fom = proj.fds.foms[0] if per_domain else proj.fds.fom
        return fom.beam_field(0, total=False).vec.FV().NumPy().copy()

    proj = project(tmp_path)
    solve(proj, not per_domain)
    solve(proj, per_domain)
    proj.add_beam("beam", x=0.05, y=0.025)
    solve(proj, per_domain, store_snapshots=False)     # the beam only, without its field
    with pytest.raises(RuntimeError, match=rf"per_domain={per_domain},\s+store_snapshots=True"):
        beam_field()
    solve(proj, per_domain)                            # left out: what is stored will do
    assert len(sweeps) == 3
    solve(proj, per_domain, store_snapshots=True)
    first = beam_field()
    proj = reopen(tmp_path)
    solve(proj, per_domain, store_snapshots=True)
    assert len(sweeps) == 4 and np.abs(first).max() > 0
    np.testing.assert_array_equal(beam_field(), first)

    # another beam: the field of the earlier one is not returned for it
    proj.add_beam("beam", x=0.05, y=0.02)
    solve(proj, per_domain, store_snapshots=False)
    with pytest.raises(RuntimeError, match="was not stored"):
        beam_field()


# --------------------------------------------------------------------------- #
# What goes with the results
# --------------------------------------------------------------------------- #
def test_eigenmodes_stay_until_the_mesh_or_the_order_changes(tmp_path, recwarn):
    proj = project(tmp_path)
    solve(proj, False)
    f = proj.fds.get_resonant_frequencies(n_modes=3)
    solve(reopen(tmp_path), True)
    proj = reopen(tmp_path)
    assert not [w for w in recwarn if isinstance(w.message, CavsimWarning)]
    kept = np.sqrt(proj.fds._eigenvalues_cache["global"][:3]) / (2 * np.pi)
    np.testing.assert_allclose(kept, f)
    solve(proj, True, order=2)
    assert not reopen(tmp_path).fds._eigenvectors_cache


def test_beam_columns_of_both_kinds(tmp_path, sweeps):
    proj = project(tmp_path, beam=dict(x=0.05, y=0.025))
    solve(proj, False)
    solve(proj, True)
    port_results = results(proj, False)
    assert proj.fds.fom.has_beam and all(f.has_beam for f in proj.fds.foms)

    # another beam: its columns are added where they are asked for, and the columns of
    # the earlier one do not stay in the other results
    proj.add_beam("beam", x=0.05, y=0.02)
    solve(proj, True)
    assert all(f.has_beam for f in proj.fds.foms) and not proj.fds.fom.has_beam
    proj = reopen(tmp_path)
    assert not proj.fds.fom.has_beam
    solve(proj, False)
    assert sweeps == ["whole", "domains", "domains", "whole"]
    assert_same(results(proj, False), port_results)

    alone = project(tmp_path, "alone", beam=dict(x=0.05, y=0.02))
    solve(alone, False)
    proj = reopen(tmp_path)
    assert all(f.has_beam for f in proj.fds.foms)
    np.testing.assert_allclose(proj.fds.fom.beam_impedance(), alone.fds.fom.beam_impedance(),
                               rtol=1e-8)


class Coax(BaseGeometry):
    """A coaxial line of two solids, a and b, that meet at port3."""

    def __init__(self):
        super().__init__()
        self.build()
        self.generate_mesh(maxh=0.02)

    def build(self):
        solids = []
        for name, z0 in (("a", 0.0), ("b", 0.04)):
            solids.append(Cylinder(Axes((0, 0, z0), Z), r=0.023, h=0.04)
                          - Cylinder(Axes((0, 0, z0), Z), r=0.010, h=0.04))
            solids[-1].mat(name)
        self.geo = Glue(solids)
        for face in self.geo.faces:
            lo, hi = face.bounding_box
            at = round(lo.z, 4) if hi.z - lo.z < 1e-5 else None
            face.name = {0.0: "port1", 0.04: "port3", 0.08: "port2"}.get(at, "default")
        self.bc = "default"


@pytest.mark.filterwarnings("ignore:The geometry is not restored")
def test_the_reference_impedance_belongs_to_the_request(tmp_path, sweeps):
    proj = EMProject("p", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = Coax()
    solve(proj, False, impedance_reference="wave")
    wave = proj.fds.fom._Z_matrix
    proj = reopen(tmp_path)
    solve(proj, True)                                  # left out: that of the stored results
    assert proj.fds.impedance_reference == "wave" and sweeps == ["whole", "domains"]
    np.testing.assert_array_equal(proj.fds.fom._Z_matrix, wave)
    line = solve(proj, False, impedance_reference="line")["Z"]
    assert sweeps[2:] == ["whole"]
    ratio = np.log(0.023 / 0.010) / (2 * np.pi)        # line over wave impedance, TEM
    np.testing.assert_allclose(line, ratio * wave, rtol=1e-3)


# --------------------------------------------------------------------------- #
# Port settings: the results are of those they were solved with
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("older", [False, True], ids=["", "older project"])
def test_the_source_of_the_port_modes_belongs_to_the_request(tmp_path, sweeps, older):
    proj = project(tmp_path)
    solve(proj, False, mode_source="numeric")
    whole = results(proj, False)
    if older:                                          # its config.json does not say
        file = tmp_path / "p" / "fds" / "config.json"
        config = json.loads(file.read_text())
        for option in proj.fds.PORT_SETTINGS:
            del config[option]
        file.write_text(json.dumps(config))
    proj = reopen(tmp_path)
    solve(proj, False, mode_source="numeric")
    solve(proj, False)
    solve(proj, True, mode_source="numeric")           # beside the whole model's
    assert sweeps == ["whole", "domains"]
    assert_same(results(proj, False), whole)

    with pytest.warns(CavsimWarning, match="do not match this request"):
        solve(proj, True, mode_source="analytic", rerun=False)
    assert proj.fds.port_mode_source == "numeric" and proj.fds.port_modes
    solve(proj, True, mode_source="analytic")
    assert sweeps == ["whole", "domains", "domains"]
    assert reopen(tmp_path).fds.port_mode_source == "analytic"


def test_the_quasi_tem_ports_belong_to_the_request(tmp_path, sweeps):
    def microstrip(name):
        proj = EMProject(name, base_dir=str(tmp_path), overwrite=True)
        proj.geometry = MicrostripLine(maxh=4e-3)
        return proj

    def impedance(proj):
        return proj.fds.port_solver.port_line_impedance["port1"][0].real

    proj = microstrip("p")
    solve(proj, False)
    auto = impedance(proj)
    start, end = proj.geometry.qtem_voltage_path("port1")
    path = {"port1": (start, tuple(np.add(start, end) / 2))}      # half the way up
    solve(proj, False, qtem_voltage_path=path)
    half = impedance(proj)
    assert half < 0.6 * auto
    proj = reopen(tmp_path)
    solve(proj, False, qtem_voltage_path=path)
    assert len(sweeps) == 2 and impedance(proj) == pytest.approx(half)
    solve(proj, False, nsamples=3)                     # left out: as it was
    assert len(sweeps) == 3 and impedance(proj) == pytest.approx(half)
    solve(proj, False, order=2)
    assert impedance(proj) == pytest.approx(half, rel=0.1)
    proj.generate_mesh(maxh=3.5e-3, force=True)        # the path was of the former geometry
    solve(proj, False)
    assert impedance(proj) == pytest.approx(auto, rel=0.1)

    # quasi-TEM modes depend on the top frequency, also in a reopened project
    solve(microstrip("q"), False)
    proj = reopen(tmp_path, "q")
    solve(proj, False, fmax=12.0)
    fresh = microstrip("fresh")
    solve(fresh, False, fmax=12.0)
    assert impedance(fresh) > 1.05 * auto
    S, want = proj.fds.fom._S_matrix, fresh.fds.fom._S_matrix
    np.testing.assert_allclose(np.abs(S), np.abs(want), atol=1e-6)      # a mode's sign is free
