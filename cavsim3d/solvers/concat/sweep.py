"""The solve at each frequency: direct, lossy and iterative."""
from __future__ import annotations

from typing import List
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live


class SweepMixin:
    """The solve at each frequency: direct, lossy and iterative."""

    def _update_beam(self) -> None:
        """S~_CSC of the joined reduced sections at this sweep's frequencies
        (docs/theory/beam_reduction.md §12.7), unless it is there already."""
        join = getattr(self, '_beam_join', None)
        if join is None or getattr(self, 'frequencies', None) is None:
            return
        b = getattr(self, '_beam', None)
        if (b is not None and len(b['frequencies']) == len(self.frequencies)
                and np.allclose(b['frequencies'], self.frequencies, rtol=1e-9, atol=0.0)):
            return
        self._beam = join(self.frequencies)
        pr.debug("beam columns of the parts joined")

    def _solve_direct(self, omegas: np.ndarray, n_ext: int, r: int,
                      keep: bool = True) -> List[np.ndarray]:
        """Direct eigendecomposition-based solve (the states only if ``keep``)."""
        eigenvalues, V = np.linalg.eigh(self.A_coupled)
        C = V.T.conj() @ self.B_coupled
        D = self.B_coupled.T.conj() @ V

        d = 1.0 / (eigenvalues[None, :] - omegas[:, None] ** 2)

        x_all = []
        for k in range(len(omegas)):
            self._Z_matrix[k] = 1j * omegas[k] * (D * d[k, :]) @ C
            if keep:
                x_all.append(omegas[k] * V @ (d[k, :, None] * C))

        return x_all

    @property
    def is_lossy(self) -> bool:
        """True if any coupled section carries loss operators."""
        return (getattr(self, 'C_coupled', None) is not None
                or getattr(self, 'D_coupled', None) is not None)

    def _solve_lossy(self, omegas: np.ndarray, keep: bool = True) -> List[np.ndarray]:
        """Per-frequency dense solve of (A + jwC - w^2 (I - jD)) x = w B
        (the states returned only if ``keep``)."""
        r = self.A_coupled.shape[0]
        I = np.eye(r)
        C = self.C_coupled if self.C_coupled is not None else np.zeros((r, r))
        D = self.D_coupled if self.D_coupled is not None else np.zeros((r, r))
        x_all = []
        for k, w in enumerate(omegas):
            lhs = self.A_coupled + 1j * w * C - w ** 2 * (I - 1j * D)
            x = np.linalg.solve(lhs, w * self.B_coupled)
            if keep:
                x_all.append(x)
            # bilinear (B real): the lossy system is complex symmetric
            self._Z_matrix[k] = 1j * self.B_coupled.T @ x
        return x_all

    def _solve_iterative(self, omegas: np.ndarray, n_ext: int, r: int,
                         keep: bool = True) -> List[np.ndarray]:
        """GMRES-based iterative solve (the states returned only if ``keep``)."""
        I_ext = np.eye(n_ext, dtype=complex)
        x_all = []
        failures = 0

        for k, omega in enumerate(live.each(omegas)):
            lhs = self.A_coupled - omega ** 2 * np.eye(r, dtype=complex)
            rhs = omega * self.B_coupled @ I_ext

            lhs_sp = sp.csr_matrix(lhs)
            x = np.zeros_like(rhs)
            for col in range(n_ext):
                x[:, col], info = spla.gmres(lhs_sp, rhs[:, col])
                if info != 0:
                    failures += 1

            if keep:
                x_all.append(x)
            self._Z_matrix[k] = 1j * self.B_coupled.T.conj() @ x

        if failures > 0:
            pr.warning(f"{failures} of {len(omegas) * n_ext} solves of the joined model did "
                       f"not converge", context=self._subject(),
                       hint="`solver_type='direct'` solves them exactly.")

        return x_all
