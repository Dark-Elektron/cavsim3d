"""Assembly of the system matrices K, M and B, per domain and for the whole mesh."""
from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from ngsolve import HCurl, BilinearForm, GridFunction, InnerProduct, TaskManager, curl, dx, ds
from cavsim3d.solvers.nedelec import hcurl_flags
from cavsim3d.core.constants import mu0, eps0
from cavsim3d.utils.names import region_pattern
import cavsim3d.utils.printing as pr
from cavsim3d.utils import progress as live
from cavsim3d.utils.views import modes_text
from cavsim3d.solvers.fds.factorisation import _real_csr


class AssemblyMixin:
    """Assembly of the system matrices K, M and B, per domain and for the whole mesh."""

    # === Matrix assembly ===

    def assemble_matrices(
        self,
        nportmodes: Union[int, List[int], Dict[str, int]] = 1,
        assemble_global: bool = True,
        assemble_per_domain: bool = True
    ) -> Dict[str, Tuple]:
        """
        Assemble frequency-independent system matrices.

        Parameters
        ----------
        nportmodes : int, list or dict
            Number of modes to compute per port, letting TEM ports use one mode
            while TE/TM ports use several (the way CST assigns them).

            * ``int``  -- the same count on every port.
            * ``list`` -- positional, in the order given by :meth:`port_map`;
              its length must equal the number of ports.
            * ``dict`` -- ``{'port1': 3, 'port2': 1}``; ports left out fall back
              to a ``'default'`` key, else 1. Unknown names raise.

            Call :meth:`print_port_map` first to see the port order and each
            port's geometry.
        assemble_global : bool
            Assemble global (full-structure) matrices for coupled solve.
            Required for global_method='coupled'.
        assemble_per_domain : bool
            Assemble per-domain matrices. Required for per_domain=True.

        Returns
        -------
        dict
            Dictionary summarizing assembled matrices
        """
        if self._geometry_diffs():
            self._take_geometry_mesh()
        if self._materials_changed():
            self._global_matrices_assembled = self._per_domain_matrices_assembled = False
            self._discard_results()                 # they belong to the former materials
        with live.progress('Frequency domain', self._subject()) as run:
            # For single (non-compound) structures, only global matrices are needed
            if not self.is_compound:
                assemble_global = True
                assemble_per_domain = False

            # Solve port eigenmodes if missing or if the solver is blank
            needs_port_solve = (self.port_modes is None)
            if not needs_port_solve and self.port_solver is not None:
                 # Check if the solver actually has the data for the modes we need
                 if not self.port_solver.port_cutoff_kc:
                     needs_port_solve = True

            if needs_port_solve:
                if self.port_solver is None:
                    self.port_solver = self._new_port_solver()
                # New port modes -> every B built from the old ones is stale.
                self._per_domain_matrices_assembled = False
                self._global_matrices_assembled = False

                qtem_kwargs = self._build_qtem_solve_kwargs()
                self.port_modes, self.port_basis = self.port_solver.solve(
                    nmodes=nportmodes,
                    internal_ports=self._internal_ports if self.is_compound else [],
                    **qtem_kwargs,
                )
                # Record the per-port mode specification.  Keep the scalar
                # _n_modes_per_port for the uniform case (back-compat); for a
                # per-port dict store the spec and derive a scalar fallback.
                self._nportmodes_spec = nportmodes
                if isinstance(nportmodes, (list, tuple)):
                    counts = [int(n) for n in nportmodes]
                    self._n_modes_per_port = max(counts) if counts else 1
                elif isinstance(nportmodes, dict):
                    counts = [len(m) for m in self.port_modes.values()] or [1]
                    self._n_modes_per_port = max(counts)
                else:
                    self._n_modes_per_port = nportmodes
                # Record the fmax the (qTEM) port modes were solved at, so a later
                # solve over a different band re-solves them (see _ensure_matrices_assembled).
                self._port_modes_fmax = (float(np.max(self.frequencies))
                                         if self.frequencies is not None
                                         and len(self.frequencies) else None)

            # Assemble per-domain matrices if requested
            if assemble_per_domain and not self._per_domain_matrices_assembled:
                self._assemble_per_domain_matrices()
                self._per_domain_matrices_assembled = True

            # Assemble global matrices if requested
            if assemble_global and not self._global_matrices_assembled:
                self._assemble_global_matrices()
                self._global_matrices_assembled = True

            self._persist()
            run.summary("matrices assembled", modes_text(self._n_port_modes()),
                        *self._unknowns_text())
        return self._get_matrix_summary()
    def _assemble_per_domain_matrices(self) -> None:
        """Assemble matrices for each domain independently.

        A domain may span multiple mesh materials (e.g. assembly components
        with ceramics and vacuum regions).  In that case the FES and bilinear
        forms are defined on the union of those materials, and each material
        contributes its own eps_r / mu_r.
        """
        for domain in self.domains:
            live.stage(f"assembling {domain}")
            mesh_mats = self._get_domain_mesh_materials(domain)

            # Build definedon region (union of all mesh materials in this domain)
            region = self.mesh.Materials(region_pattern(mesh_mats))

            # Create FES for this domain (complex when anything is lossy)
            lossy = self._is_lossy()
            fes = HCurl(
                self.mesh,
                order=self.order,
                **hcurl_flags(self.nedelec),
                dirichlet=self.bc,
                definedon=region,
                complex=lossy,
            )
            self._fes[domain] = fes

            u, v = fes.TnT()

            # Stiffness, mass and loss matrices with per-material properties
            k_form = BilinearForm(fes)
            m_form = BilinearForm(fes)
            c_form = BilinearForm(fes)
            d_form = BilinearForm(fes)
            has_c = has_d = False
            for mm in mesh_mats:
                eps_r, mu_r, sigma, tand = self._material_props(mm)
                if eps_r != 1.0 or mu_r != 1.0 or sigma or tand:
                    pr.debug(f"{mm}: eps_r {eps_r}, mu_r {mu_r}, "
                             f"sigma {sigma}, tan_delta {tand}")
                k_form += (1 / (mu0 * mu_r)) * curl(u) * curl(v) * dx(region_pattern([mm]))
                m_form += eps0 * eps_r * u * v * dx(region_pattern([mm]))
                if sigma:
                    c_form += sigma * u * v * dx(region_pattern([mm]))
                    has_c = True
                if tand:
                    d_form += eps0 * eps_r * tand * u * v * dx(region_pattern([mm]))
                    has_d = True

            with TaskManager():
                k_form.Assemble()
                m_form.Assemble()
                if has_c:
                    c_form.Assemble()
                if has_d:
                    d_form.Assemble()

            self.K[domain] = _real_csr(k_form.mat)
            self.M[domain] = _real_csr(m_form.mat)
            self.C.pop(domain, None)
            self.D.pop(domain, None)
            if has_c:
                self.C[domain] = _real_csr(c_form.mat)
            if has_d:
                self.D[domain] = _real_csr(d_form.mat)
            self._note_assembled()

            # Port basis matrix for this domain
            self._construct_domain_basis_matrix(domain, fes)

            pr.debug(f"{domain}: {fes.ndof:,} unknowns, K with {self.K[domain].nnz:,} and "
                     f"M with {self.M[domain].nnz:,} entries, B {self.B[domain].shape}")

    def _assemble_global_matrices(self) -> None:
        """Assemble matrices for the full (coupled) structure.

        If per-domain material properties are set, the bilinear forms are
        assembled as a sum of domain-specific contributions so that each
        domain can have its own eps_r / mu_r.
        """
        live.stage("assembling")
        # Create FES for entire mesh.  Losses make the system complex, so the
        # space must be complex too.
        self._fes_global = HCurl(
            self.mesh,
            order=self.order,
            **hcurl_flags(self.nedelec),
            complex=self._is_lossy(),
            dirichlet=self.bc
        )
        fes = self._fes_global
        u, v = fes.TnT()

        # Use CoefficientFunctions for material properties (handles special
        # characters in domain names and matches the frequency-loop assembly).
        eps_r_cf, mu_r_cf = self._build_material_cfs()
        k_form = BilinearForm((1 / (mu0 * mu_r_cf)) * curl(u) * curl(v) * dx)
        m_form = BilinearForm(eps0 * eps_r_cf * u * v * dx)

        sigma_cf, eps_tand_cf = self._build_loss_cfs()
        c_form = d_form = None
        if sigma_cf is not None:
            c_form = BilinearForm(sigma_cf * u * v * dx)
        if eps_tand_cf is not None:
            d_form = BilinearForm(eps0 * eps_tand_cf * u * v * dx)

        with TaskManager():
            k_form.Assemble()
            m_form.Assemble()
            for f in (c_form, d_form):
                if f is not None:
                    f.Assemble()

        self.K_global = _real_csr(k_form.mat)
        self.M_global = _real_csr(m_form.mat)
        self.C_global = _real_csr(c_form.mat) if c_form is not None else None
        self.D_global = _real_csr(d_form.mat) if d_form is not None else None
        self._note_assembled()

        # Port basis matrix for external ports
        self._construct_global_basis_matrix(fes)

        pr.debug(f"{fes.ndof:,} unknowns, K with {self.K_global.nnz:,} and M with "
                 f"{self.M_global.nnz:,} entries, B {self.B_global.shape}")

    def _construct_domain_basis_matrix(self, domain: str, fes: HCurl) -> None:
        """
        Construct port basis matrix B for a specific domain.

        B is mass-weighted on the boundary:
            b = M_bnd @ (port_mode embedded in fes)
        and is additionally multiplied by the port orientation factor sigma
        to keep FOM/ROM conventions consistent.
        """
        domain_ports = self.domain_port_map[domain]
        basis_vectors = []

        u, v = fes.TnT()

        for port in domain_ports:
            if port not in self.port_basis:
                continue

            # Boundary mass matrix for this port
            m_bnd_form = BilinearForm(InnerProduct(u.Trace(), v.Trace()) * ds(self._region(port)),
                                      check_unused=False)
            with TaskManager():
                m_bnd_form.Assemble()

            if self.port_solver is not None and hasattr(self.port_solver, 'port_orientation_factors'):
                sigma = self.port_solver.port_orientation_factors.get(port, 1.0)
            else:
                sigma = 1.0
            for mode in sorted(self.port_basis[port].keys()):
                port_mode_cf = self.port_modes[port][mode]

                gf = GridFunction(fes)
                gf.Set(port_mode_cf, definedon=self.mesh.Boundaries(self._region(port)))

                # Use NGSolve native mat-vec (handles definedon DOF mapping correctly)
                res = gf.vec.CreateVector()
                res.data = m_bnd_form.mat * gf.vec
                # port modes are real; a complex (lossy) space only adds 0j
                basis_vectors.append(sigma * np.real(res.FV().NumPy()).copy())

        if basis_vectors:
            self.B[domain] = np.array(basis_vectors).T
        else:
            self.B[domain] = np.zeros((fes.ndof, 0))

    def _construct_global_basis_matrix(self, fes: HCurl) -> None:
        """
        Construct port basis matrix for external ports in the global system.

        Uses the same boundary mass-weighting
        """
        target_ports = self._external_ports if self.is_compound else self._ports

        basis_vectors = []
        u, v = fes.TnT()

        for port in target_ports:
            if port not in self.port_basis:
                continue

            m_bnd_form = BilinearForm(InnerProduct(u.Trace(), v.Trace()) * ds(self._region(port)),
                                      check_unused=False)
            with TaskManager():
                m_bnd_form.Assemble()

            if self.port_solver is not None and hasattr(self.port_solver, 'port_orientation_factors'):
                sigma = self.port_solver.port_orientation_factors.get(port, 1.0)
            else:
                sigma = 1.0
            for mode in sorted(self.port_basis[port].keys()):
                port_mode_cf = self.port_modes[port][mode]

                gf = GridFunction(fes)
                gf.Set(port_mode_cf, definedon=self.mesh.Boundaries(self._region(port)))

                # Use NGSolve native mat-vec (handles DOF mapping correctly)
                res = gf.vec.CreateVector()
                res.data = m_bnd_form.mat * gf.vec
                # port modes are real; a complex (lossy) space only adds 0j
                basis_vectors.append(sigma * np.real(res.FV().NumPy()).copy())

        self.B_global = np.array(basis_vectors).T if basis_vectors else np.zeros((fes.ndof, 0))

    def _get_matrix_summary(self) -> Dict:
        """Return summary of assembled matrices."""
        summary = {'per_domain': {}, 'global': None}

        for d in self.domains:
            if d in self.M:
                summary['per_domain'][d] = {
                    'M_shape': self.M[d].shape,
                    'K_shape': self.K[d].shape,
                    'B_shape': self.B[d].shape,
                    'ndof': self._fes[d].ndof if d in self._fes else None
                }

        if self.M_global is not None:
            summary['global'] = {
                'M_shape': self.M_global.shape,
                'K_shape': self.K_global.shape,
                'B_shape': self.B_global.shape,
                'ndof': self._fes_global.ndof if self._fes_global else None
            }

        return summary

    def _ensure_matrices_assembled(
        self,
        per_domain: bool,
        global_method: Optional[str],
        nportmodes: Optional[int] = None
    ) -> None:
        """Ensure required matrices are assembled."""
        needs_global = (global_method == 'coupled')
        needs_per_domain = per_domain

        # Materials changed since the matrices were assembled -> re-assemble
        sig = self._material_signature()
        prev = getattr(self, '_assembled_signature', None)
        if sig is not None and sig != prev:      # prev is None: read from disk
            self._global_matrices_assembled = False
            self._per_domain_matrices_assembled = False

        # A flag restored from config.json whose matrices were never saved (a
        # solve interrupted before its results were written) -> assemble again
        if self._global_matrices_assembled and self.B_global is None:
            self._global_matrices_assembled = False
        if self._per_domain_matrices_assembled and not self.B:
            self._per_domain_matrices_assembled = False

        # Check if port modes exist or if we need a different number of modes.
        # Compare like with like: a dict/list spec against the stored spec,
        # not against its scalar summary (which never compares equal).
        needs_recompute = False
        current_spec = (self._nportmodes_spec if self._nportmodes_spec is not None
                        else self._n_modes_per_port)
        if nportmodes is not None and nportmodes != current_spec:
            needs_recompute = True
            self.port_modes = None # Force recompute

        # Quasi-TEM port modes are solved at a reference wavenumber k0 = 2*pi*fmax/c,
        # so a change in the frequency band invalidates them (unlike frequency-
        # independent TE/TM modes).  Re-solve when fmax moved.
        if (self.port_modes is not None and self.frequencies is not None
                and self._has_qtem_ports()):
            cur_fmax = float(np.max(self.frequencies))
            prev = getattr(self, '_port_modes_fmax', None)
            if prev is not None and not np.isclose(cur_fmax, prev, rtol=1e-6):
                needs_recompute = True
                self.port_modes = None

        # no modes yet, or a port without modes (a port solver saved before
        # its modes were computed): solve the port modes and assemble
        if not self.port_modes or not all(self.port_modes.values()):
            self.assemble_matrices(
                nportmodes=nportmodes or current_spec or 1,
                assemble_global=needs_global,
                assemble_per_domain=needs_per_domain
            )
            return

        # Assemble missing matrices
        if needs_global and (not self._global_matrices_assembled or needs_recompute):
            self._assemble_global_matrices()
            self._global_matrices_assembled = True

        if needs_per_domain and (not self._per_domain_matrices_assembled or needs_recompute):
            self._assemble_per_domain_matrices()
            self._per_domain_matrices_assembled = True
