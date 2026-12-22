"""Failures that must be reported, and warnings the user must not be given."""
import warnings

import pytest

from cavsim3d.core.em_project import EMProject
from cavsim3d.geometry.primitives import Box, RectangularWaveguide
from cavsim3d.solvers.ports import PortEigenmodeSolver

CFG = dict(fmin=1.8, fmax=2.4, nsamples=3, order=1, solver_type="direct")


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    p = EMProject("reported", base_dir=tmp_path_factory.mktemp("reported"), overwrite=True)
    p.geometry = RectangularWaveguide(a=0.1, L=0.1, maxh=0.06)
    p.fds.solve(**CFG)
    return p


@pytest.mark.parametrize("geometry", [
    lambda: RectangularWaveguide(a=0.1, L=0.1, maxh=0.06), lambda: Box((0.1, 0.05, 0.1), maxh=0.06)])
def test_a_step_file_that_cannot_be_written_is_reported(tmp_path, geometry):
    geo = geometry()

    class Shape:
        def WriteStep(self, path):
            raise OSError("disk full")
    geo.geo = Shape()
    with pytest.warns(UserWarning, match="Could not write the STEP file"):
        geo.save_geometry(tmp_path)
    assert (tmp_path / "geometry" / "history.json").exists()      # the project still reopens


def test_eigenmodes_that_cannot_be_saved_are_reported(solved, monkeypatch):
    def full(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(solved.fds, "save_eigenmodes", full)
    with pytest.warns(UserWarning, match="Could not save the eigenmodes"):
        solved.fds.calculate_resonant_modes(domain="global", n_modes=3)


def test_resonances_of_a_reduced_model_give_no_deprecation_warning(solved):
    rom = solved.fds.fom.reduce(tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert len(rom.get_resonant_frequencies())
    with pytest.warns(DeprecationWarning, match="calculate_resonant_modes"):
        rom.get_eigenvalues()


def test_plot_eigenvalues_raises_the_actual_error(solved, monkeypatch):
    fom = solved.fds.fom

    def broken(**kwargs):
        raise ValueError("the actual error")
    monkeypatch.setattr(type(fom), "get_resonant_frequencies", lambda self, **k: broken())
    with pytest.raises(ValueError, match="the actual error"):
        fom.plot_eigenvalues()


def test_port_names_and_numbers_reach_the_same_data():
    key = PortEigenmodeSolver._port_key
    assert key("port1", {"port1": 0}) == "port1"
    assert key("port1", {1: 0}) == key("1", {1: 0}) == 1
    assert key("inlet", {1: 0}) == "inlet"
    assert key(2, {1: 0}) == 2
