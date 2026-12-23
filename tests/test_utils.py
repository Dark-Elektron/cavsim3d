"""
Utility tests.

Validates:
  - Z -> S conversion (ParameterConverter.z_to_s)
  - ConcatenatedSystem solver threshold logic (direct vs iterative)
  - Iterative solver progress reporting
"""

import numpy as np
import pytest
import unittest.mock as mock

from cavsim3d.solvers.concatenation import ConcatenatedSystem
from cavsim3d.solvers.base import ParameterConverter
from cavsim3d.rom.structures import ReducedStructure


def test_z_to_s_is_zero_when_z_equals_the_reference():
    Z0 = 50.0
    S = ParameterConverter.z_to_s(Z0 * np.eye(2), Z0)
    assert np.allclose(S, np.zeros_like(S), atol=1e-12)


# ===========================================================================
# Solver performance / threshold logic
# ===========================================================================

def _make_concat_system(size=600):
    """Create a minimal ConcatenatedSystem for threshold tests."""
    Ard = np.eye(size)
    Brd = np.ones((size, 2))

    struct = ReducedStructure(
        Ard=Ard, Brd=Brd,
        ports=['P1', 'P2'],
        port_modes={'P1': {0: None}, 'P2': {0: None}},
        domain='D1', r=size, n_full=size
    )

    cs = ConcatenatedSystem(structures=[struct], port_impedance_func=lambda p, m, f: 50.0)
    cs.A_coupled = Ard
    cs.B_coupled = Brd
    cs._n_external = 2
    cs._external_port_modes = [0, 1]
    cs._global_to_local = {0: (0, 'P1', 0), 1: (0, 'P2', 0)}
    return cs


class TestSolverThreshold:
    def test_small_system_uses_direct(self):
        """Systems below threshold should default to direct solver."""
        cs = _make_concat_system(size=600)

        with mock.patch('cavsim3d.utils.printing.debug') as mock_debug:
            cs.solve(1, 2, 5)
            # Check that the solver type message mentions 'direct'
            debug_calls = [str(c) for c in mock_debug.call_args_list]
            solver_msgs = [m for m in debug_calls if 'direct solver' in m]
            assert len(solver_msgs) > 0, (
                f"Expected 'direct' solver message, got: {debug_calls}"
            )

    def test_an_iterative_sweep_counts_its_frequencies(self):
        """The run around the solve counts one step per frequency."""
        from cavsim3d.utils import progress as live
        cs = _make_concat_system(size=10)
        counts = []
        each = live.each

        def counted(items):
            for item in each(items):
                counts.append((live.counting().count, live.counting().total))
                yield item

        with mock.patch.object(live, 'each', counted):
            cs.solve(1, 2, 10, solver_type='iterative')
        assert counts == [(k, 10) for k in range(10)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
