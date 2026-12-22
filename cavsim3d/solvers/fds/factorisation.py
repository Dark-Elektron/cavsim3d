"""Sparse factorisation: which direct solver, its options, and the memory it needs."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Optional
import re
import platform
import numpy as np
import scipy.sparse as sp
from ngsolve import __version__ as _ngsolve_version

# PARDISO comes from MKL, which is not installed on macOS (the mkl package is a
# dependency elsewhere), so a fallback is needed there. UMFPACK is NOT it: it
# aborts with "Numeric factorization failed" on the near-singular A(w) of an
# open structure (the microstrip qTEM port), where PARDISO survives by
# perturbing tiny pivots.
# sparsecholesky is NGSolve's built-in LDL^T -- always compiled into the wheel,
# no external dependency -- and factors those systems fine.
_DIRECT_SOLVER = "sparsecholesky" if platform.system() == "Darwin" else "pardiso"

_NGSOLVE_VERSION = tuple(int(x) for x in re.findall(r"\d+", _ngsolve_version)[:3])
#: PARDISO takes options (Inverse(flags=...)) from NGSolve 6.2.2608 on
_PARDISO_OPTIONS = _DIRECT_SOLVER == "pardiso" and _NGSOLVE_VERSION >= (6, 2, 2608)

# PARDISO options: METIS ordering instead of minimum degree, and MKL's default
# refinement (two steps, only after perturbed pivots, as 6.2.2506 ran) instead
# of NGSolve's up to 16.  Measured on a 182k-unknown guide (order 2, first
# kind, 4 right-hand sides, 12 threads), with symmetric storage
# (_store_symmetric) and the factorisation updated in place (_update_in_place):
# 1.5 s and 1.1 GB per sample for a real A(w), 2.1 s and 1.7 GB for a complex
# one; NGSolve 6.2.2608's defaults took 5.1 s and 9.3 s, 6.2.2506 3.3 s and 8.7
# s with 1.9 GB and 3.3 GB.  Residuals 1e-13 throughout.
_PARDISO_FLAGS = {"ordering": "metis", "refinement": 0}


def _factorise(mat, freedofs):
    """Direct factorisation of ``mat`` on ``freedofs`` with ``_DIRECT_SOLVER``."""
    if _PARDISO_OPTIONS:
        return mat.Inverse(freedofs=freedofs, inverse="pardiso", flags=_PARDISO_FLAGS)
    return mat.Inverse(freedofs=freedofs, inverse=_DIRECT_SOLVER)


def _update_in_place(inv) -> bool:
    """Refactorise ``inv`` for its re-assembled matrix, keeping the ordering and
    the symbolic factorisation (PARDISO in NGSolve >= 6.2.2607: a quarter to two
    fifths of the factorisation time measured).  False if the solver cannot."""
    try:
        inv.Update()
        return True
    except Exception:              # "Update not overloaded"
        return False


def _available_memory() -> Optional[float]:
    """Free memory in bytes, or None if it cannot be read."""
    try:
        import psutil
        return float(psutil.virtual_memory().available)
    except Exception:
        return None


def direct_memory_estimate(n_free: int, nnz: int, complex_: bool = True,
                           symmetric: bool = True, inverse: str = "pardiso") -> float:
    """Bytes a sparse direct factorisation of A(w) is expected to take at its peak.

    Fitted to the peak memory (process peak above the assembled system) of 19
    PARDISO factorisations as the sweep runs them -- NGSolve 6.2.2608, METIS
    ordering, symmetric storage -- of H(curl) systems on curved tetrahedral
    meshes: a compact cylinder and a long guide, orders 1-3, both Nedelec
    kinds, real and complex, 133k to 884k free unknowns:
    0.625 GB (n_free / 1e5)^1.28 (nnz / n_free / 50)^0.35, times 1.77 for a
    complex system.  The constant is the compact geometry's, raised until no
    measurement lay above the fit; the long guide needed 20-30 % less.  The
    full matrix (``symmetric=False``) takes about 1.65 times as much, NGSolve's
    sparse Cholesky 1.2-1.5 times PARDISO.  Structured and hybrid meshes fill
    more (up to 30 % in earlier runs), hence ``_MEMORY_SAFETY``.  (The fit to
    NGSolve 6.2.2506's minimum-degree ordering, which first-kind full matrices
    exceeded by up to 2.6 times, is replaced.)
    """
    n = max(int(n_free), 1)
    density = max(float(nnz) / n, 1.0)
    gb = 0.625 * (n / 1e5) ** 1.276 * (density / 50.0) ** 0.349
    if complex_:
        gb *= 1.77
    if not symmetric:
        gb *= 1.65
    return gb * 1e9 * _INVERSE_MEMORY_FACTOR.get(inverse, 1.0) * _MEMORY_SAFETY


_INVERSE_MEMORY_FACTOR = {"pardiso": 1.0, "sparsecholesky": 1.55}
_MEMORY_SAFETY = 1.25


def _nnz(matrix) -> Optional[int]:
    """Stored entries of a scipy sparse matrix, None without one."""
    return int(matrix.nnz) if matrix is not None and hasattr(matrix, 'nnz') else None


def _real_csr(ngmat) -> sp.csr_matrix:
    """scipy CSR copy of an assembled NGSolve matrix.

    K, M, C and D all have real integrands; on a complex (lossy) space NGSolve
    still stores them as complex, with zero imaginary part.  The shape is
    passed explicitly: NGSolve >= 6.2.2604 stores only the entries a form's
    integrators touch, so a boundary form has empty trailing columns that
    scipy would otherwise drop.
    """
    m = sp.csr_matrix(ngmat.CSR(), shape=(ngmat.height, ngmat.width)).copy()
    if np.iscomplexobj(m.data):
        m = sp.csr_matrix(m.real)
    return m
