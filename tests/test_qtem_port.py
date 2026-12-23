"""Quasi-TEM (microstrip) port: grouping, mode selection/ordering, Z_PV.

Import order matters (see CLAUDE.md): core.em_project before rom.*.
"""
import numpy as np
import pytest

import cavsim3d.core.em_project  # noqa: F401  (import-order guard)
from cavsim3d.solvers.ports import (
    group_port_faces, sorted_logical_ports, logical_port_name,
)

# The qTEM eigenproblem used to be singular: fesEt is built with
# definedon=port_region, so FreeDofs() handed ArnoldiSolver thousands of
# identically-zero rows, and the shift sat exactly on the eigenvalue for a
# homogeneous cross-section. Both are fixed in _solve_port_qtem; an
# air-filled coax now returns eps_eff = 1.000000 (0.000% error).


def test_logical_port_name():
    assert logical_port_name('port1_substrate') == 'port1'
    assert logical_port_name('port12_air') == 'port12'
    assert logical_port_name('port3') == 'port3'
    assert logical_port_name('wall') == 'wall'


def test_group_port_faces():
    rm = group_port_faces(
        ['port1_substrate', 'port1_air', 'port2_air', 'port2_substrate', 'wall'])
    assert set(rm) == {'port1', 'port2'}
    assert rm['port1'] == 'port1_air|port1_substrate'      # sorted, '|'-joined
    assert sorted_logical_ports(rm) == ['port1', 'port2']


def test_group_simple_ports_identity():
    rm = group_port_faces(['port1', 'port2', 'top', 'bottom'])
    assert rm == {'port1': 'port1', 'port2': 'port2'}


@pytest.mark.slow
def test_microstrip_qtem_mode_selection(tmp_path):
    """One physical quasi-TEM mode per port, ordered like CST, with sane
    eps_eff / line impedance."""
    from cavsim3d.core.em_project import EMProject
    from cavsim3d.geometry import MicrostripLine

    geo = MicrostripLine(maxh=2.5e-3)          # coarse for speed
    proj = EMProject(name="ms_test", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = geo

    # Structure must be single-domain (substrate+air are ONE domain), so the
    # ends are external ports, not internal interfaces.
    assert not proj.fds.is_compound
    assert set(proj.fds.ports) == {'port1', 'port2'}

    proj.fds.solve(fmin=1.0, fmax=6.0, nsamples=2,
                   config=dict(order=2, nportmodes=1,
                               qtem_ports=['port1', 'port2'],
                               solver_type='direct', store_snapshots=False))

    ps = proj.fds.port_solver
    for p in ('port1', 'port2'):
        assert len(ps.port_modes[p]) == 1                 # exactly one mode kept
        assert ps.port_mode_types[p][0] == 'qTEM'
        eps_eff = ps.port_eps_eff[p][0].real
        zpv = ps.port_line_impedance[p][0].real
        assert 2.5 < eps_eff < 4.0, f"{p} eps_eff={eps_eff}"   # ~3.3 (eps_r=4.3)
        assert 30.0 < zpv < 75.0, f"{p} Z_PV={zpv}"           # ~50 ohm design

    # S-parameters exist and are passive (lossless PEC model => |S21| ~ 1).
    S = proj.fds._S_matrix
    assert S is not None and S.shape[1:] == (2, 2)
    assert np.all(np.abs(S) <= 1.0 + 1e-3)


@pytest.mark.slow
def test_qtem_persistence_roundtrip(tmp_path):
    """Port solver save/load preserves qTEM data so a reloaded model
    renormalises S to the same power-voltage impedance (no live solver)."""
    from cavsim3d.core.em_project import EMProject
    from cavsim3d.geometry import MicrostripLine
    from cavsim3d.solvers.ports import PortEigenmodeSolver, make_analytic_port_impedance

    geo = MicrostripLine(maxh=2.5e-3)
    proj = EMProject(name="ms_persist", base_dir=str(tmp_path), overwrite=True)
    proj.geometry = geo
    proj.fds.solve(fmin=1.0, fmax=6.0, nsamples=2,
                   config=dict(order=2, nportmodes=1, qtem_ports=["port1", "port2"],
                               solver_type="direct", store_snapshots=False))
    ps = proj.fds.port_solver

    # to_save_dict / from_save_dict round-trip
    data = ps.to_save_dict()
    ps2 = PortEigenmodeSolver.from_save_dict(data, geo.mesh)

    for p in ("port1", "port2"):
        assert ps2.port_face_region.get(p) == ps.port_face_region.get(p)
        assert ps2.port_mode_types[p][0] == "qTEM"
        assert np.isclose(ps2.port_beta[p][0].real, ps.port_beta[p][0].real, rtol=1e-9)
        assert np.isclose(ps2.port_eps_eff[p][0].real, ps.port_eps_eff[p][0].real, rtol=1e-9)
        z1 = ps.get_port_wave_impedance(p, 0, 5e9)
        z2 = ps2.get_port_wave_impedance(p, 0, 5e9)
        assert np.isclose(z1, z2, rtol=1e-9), f"{p}: {z1} != {z2}"

    # the reloaded-without-solver impedance path must agree too
    zpv = {p: {0: complex(ps.port_line_impedance[p][0])} for p in ("port1", "port2")}
    mtype = {p: {0: "qTEM"} for p in ("port1", "port2")}
    cutoff = {p: {0: 0.0} for p in ("port1", "port2")}
    imp = make_analytic_port_impedance({"cutoff": cutoff, "mtype": mtype,
                                        "eps": {}, "zpv": zpv})
    for p in ("port1", "port2"):
        assert np.isclose(imp(p, 0, 5e9), ps.get_port_wave_impedance(p, 0, 5e9), rtol=1e-9)


@pytest.mark.parametrize("path", [True, False])
def test_the_sign_of_a_mode_is_fixed(path):
    """An eigensolver returns a mode with either sign; S21 must not follow it."""
    from ngsolve import CF, GridFunction, HCurl, x, y
    from cavsim3d.geometry import MicrostripLine
    from cavsim3d.solvers.ports import PortEigenmodeSolver

    line = MicrostripLine(maxh=5e-3)
    solver = PortEigenmodeSolver(line.mesh, 1, line.bc)
    solver.port_face_region = group_port_faces(line.mesh.GetBoundaries())
    region = line.mesh.Boundaries(solver.port_face_region["port1"])
    field = GridFunction(HCurl(line.mesh, order=1, definedon=region))
    field.Set(CF((x, 1 + y, 0)), definedon=region)
    voltage = line.qtem_voltage_path("port1") if path else None
    signs = []
    for turn in (1, -1):
        field.vec.data *= turn
        signs.append(turn * solver._mode_direction(field, region, voltage, "port1"))
    assert signs == [1.0, 1.0]
